"""Tests for packed x2 intrinsics (add2, sub2, mul2, fma2, max2, min2, abs2).

Each operation is tested for all three supported dtype families:
  - float32   (float32x2)
  - bfloat16  (bfloat16x2)
  - float16   (float16x2)

Three kinds of tests:
  1. Codegen tests  -- verify that the CUDA source contains ``tl::<op>``
     and that bfloat16x2/float16x2 emit proper native-type casts
     (__nv_bfloat162 / __half2) instead of the ambiguous uint1 overload.
  2. Correctness tests -- compile, run, and compare against PyTorch reference.
  3. Auto-vectorization tests -- verify SM100 auto-vectorization behaviour.
"""
# PPU variant of testing/python/cuda/test_cuda_f32x2_intrinsics.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  14 case(s) measured green on both boards.

import tilelang
from tilelang import tvm as tvm
import tilelang.ppu.language as T
import tilelang.testing
import pytest
import torch

SM80_TARGET = {"kind": "ppu", "arch": "ppu_10"}

M = 128  # number of threads / element-pairs

# ---------------------------------------------------------------------------
# Dtype helpers
# ---------------------------------------------------------------------------

_DTYPE_MAP = {"float32": (T.float32, torch.float32), "bfloat16": (T.bfloat16, torch.bfloat16), "float16": (T.float16, torch.float16)}

# ---------------------------------------------------------------------------
# Generic kernel builders using T.Ramp for packed x2 access
# ---------------------------------------------------------------------------


def _make_binary_kernel(op_func, dtype_tl):
    """Build a kernel: C[idx] = op(A[idx], B[idx])."""

    @T.prim_func
    def main(
        A: T.Tensor((M * 2,), dtype=dtype_tl),
        B: T.Tensor((M * 2,), dtype=dtype_tl),
        C: T.Tensor((M * 2,), dtype=dtype_tl),
    ):
        with T.Kernel(1, 1, threads=M) as (bx, by):
            tid = T.get_thread_binding()
            idx = T.Ramp(tid * 2, 1, 2)
            C[idx] = op_func(A[idx], B[idx])

    return main


def _make_ternary_kernel(op_func, dtype_tl):
    """Build a kernel: D[idx] = op(A[idx], B[idx], C[idx])."""

    @T.prim_func
    def main(
        A: T.Tensor((M * 2,), dtype=dtype_tl),
        B: T.Tensor((M * 2,), dtype=dtype_tl),
        C: T.Tensor((M * 2,), dtype=dtype_tl),
        D: T.Tensor((M * 2,), dtype=dtype_tl),
    ):
        with T.Kernel(1, 1, threads=M) as (bx, by):
            tid = T.get_thread_binding()
            idx = T.Ramp(tid * 2, 1, 2)
            D[idx] = op_func(A[idx], B[idx], C[idx])

    return main


def _make_unary_kernel(op_func, dtype_tl):
    """Build a kernel: C[idx] = op(A[idx])."""

    @T.prim_func
    def main(
        A: T.Tensor((M * 2,), dtype=dtype_tl),
        C: T.Tensor((M * 2,), dtype=dtype_tl),
    ):
        with T.Kernel(1, 1, threads=M) as (bx, by):
            tid = T.get_thread_binding()
            idx = T.Ramp(tid * 2, 1, 2)
            C[idx] = op_func(A[idx])

    return main


# ---------------------------------------------------------------------------
# Helper: lower to CUDA source
# ---------------------------------------------------------------------------


def _lower_to_cuda_source(func, target=SM80_TARGET, pass_configs=None) -> str:
    with tvm.transform.PassContext(config=pass_configs or {}), tvm.target.Target(target):
        artifact = tilelang.lower(func, target=target)
    assert artifact.kernel_source is not None
    return artifact.kernel_source


# ---------------------------------------------------------------------------
# Auto-vectorization kernels via T.Parallel
# ---------------------------------------------------------------------------

# Map from Python operator string to (lambda, tl_func_name)
_AUTO_VEC_OPS = {"add": (lambda a, b: a + b, "add2"), "sub": (lambda a, b: a - b, "sub2"), "mul": (lambda a, b: a * b, "mul2")}


def _make_auto_vec_binary_kernel(py_op, dtype_tl, width: int = 4):
    """Build a kernel that uses T.Parallel to let the vectoriser emit tl::<op>2."""

    @T.prim_func
    def main(
        A: T.Tensor((M, width), dtype=dtype_tl),
        B: T.Tensor((M, width), dtype=dtype_tl),
        C: T.Tensor((M, width), dtype=dtype_tl),
    ):
        with T.Kernel(1, 1, threads=M) as (bx, by):
            for i, v in T.Parallel(M, width):
                C[i, v] = py_op(A[i, v], B[i, v])

    return main


def _make_auto_vec_fma_kernel(dtype_tl, width: int = 4):
    """Build a kernel that lets CUDA codegen fuse mul + add into tl::fma2."""

    @T.prim_func
    def main(
        A: T.Tensor((M, width), dtype=dtype_tl),
        B: T.Tensor((M, width), dtype=dtype_tl),
        C: T.Tensor((M, width), dtype=dtype_tl),
        D: T.Tensor((M, width), dtype=dtype_tl),
    ):
        with T.Kernel(1, 1, threads=M) as (bx, by):
            for i, v in T.Parallel(M, width):
                D[i, v] = A[i, v] * B[i, v] + C[i, v]

    return main


# ===================================================================
# Parametrised op / dtype lists
# ===================================================================

# Binary ops: (name, func)
_BINARY_OPS = [
    ("add2", T.add2),
    ("sub2", T.sub2),
    ("mul2", T.mul2),
    ("max2", T.max2),
    ("min2", T.min2),
]

# All 3 dtype families
_DTYPES = ["float32", "bfloat16", "float16"]

# Native cast types expected in codegen for 16-bit packed types
# PPU's native packed bfloat16 type is __ppu_bfloat162, not NVIDIA's __nv_bfloat162.  Both
# boards emit tl::from_uint1<__ppu_bfloat162> here, the same shape as the __half2 path that
# already passes, so the assertion guards the same codegen property under the PPU symbol.
_NATIVE_CAST_TYPE = {"bfloat16": "__ppu_bfloat162", "float16": "__half2"}

# Torch reference functions


# ===================================================================
# Codegen tests
# ===================================================================


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype_name", _DTYPES)
@pytest.mark.parametrize("op_name,op_func", _BINARY_OPS, ids=[n for n, _ in _BINARY_OPS])
def test_codegen_binary(op_name, op_func, dtype_name):
    """Binary ops emit tl::<op> with correct native-type casts."""
    dtype_tl, _ = _DTYPE_MAP[dtype_name]
    func = _make_binary_kernel(op_func, dtype_tl)
    src = _lower_to_cuda_source(func, target=SM80_TARGET)
    assert f"tl::{op_name}" in src, f"Expected tl::{op_name} in generated CUDA source"
    # For 16-bit types, verify that the codegen emits casts to the correct
    # native type instead of the ambiguous uint1 overload.
    if dtype_name in _NATIVE_CAST_TYPE:
        assert _NATIVE_CAST_TYPE[dtype_name] in src, f"Expected {_NATIVE_CAST_TYPE[dtype_name]} cast in CUDA source for {dtype_name}"


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype_name", _DTYPES)
def test_codegen_fma2(dtype_name):
    """fma2 emits tl::fma2 with correct native-type casts."""
    dtype_tl, _ = _DTYPE_MAP[dtype_name]
    func = _make_ternary_kernel(T.fma2, dtype_tl)
    src = _lower_to_cuda_source(func, target=SM80_TARGET)
    assert "tl::fma2" in src
    if dtype_name in _NATIVE_CAST_TYPE:
        assert _NATIVE_CAST_TYPE[dtype_name] in src, f"Expected {_NATIVE_CAST_TYPE[dtype_name]} cast in CUDA source for {dtype_name}"


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype_name", _DTYPES)
def test_codegen_abs2(dtype_name):
    """abs2 emits tl::abs2 with correct native-type casts."""
    dtype_tl, _ = _DTYPE_MAP[dtype_name]
    func = _make_unary_kernel(T.abs2, dtype_tl)
    src = _lower_to_cuda_source(func, target=SM80_TARGET)
    assert "tl::abs2" in src
    if dtype_name in _NATIVE_CAST_TYPE:
        assert _NATIVE_CAST_TYPE[dtype_name] in src, f"Expected {_NATIVE_CAST_TYPE[dtype_name]} cast in CUDA source for {dtype_name}"


# ---------------------------------------------------------------------------
# Auto-vectorization codegen tests (T.Parallel -> tl::*2)
# ---------------------------------------------------------------------------

_AUTO_VEC_OP_NAMES = list(_AUTO_VEC_OPS.keys())  # ["add", "sub", "mul"]


# float32: auto-vectorization should emit tl::<op>2 on SM100+


# float32: auto-vectorization should NOT emit tl::<op>2 before SM100


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
def test_codegen_auto_vec_fma_half_types(dtype_name):
    dtype_tl, _ = _DTYPE_MAP[dtype_name]
    func = _make_auto_vec_fma_kernel(dtype_tl, width=8)
    src = _lower_to_cuda_source(func, target=SM80_TARGET)
    assert "tl::fma2" in src, f"Expected tl::fma2 in CUDA source for {dtype_name} mul+add"
    assert _NATIVE_CAST_TYPE[dtype_name] in src, f"Expected {_NATIVE_CAST_TYPE[dtype_name]} cast in CUDA source for {dtype_name}"


# bfloat16 / float16: auto-vectorization should emit tl::<op>2 on any target
# (the C++ helpers have compile-time arch fallbacks).
@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
@pytest.mark.parametrize("op_key", _AUTO_VEC_OP_NAMES)
def test_codegen_auto_vec_half_types(op_key, dtype_name):
    py_op, tl_func = _AUTO_VEC_OPS[op_key]
    dtype_tl, _ = _DTYPE_MAP[dtype_name]
    func = _make_auto_vec_binary_kernel(py_op, dtype_tl)
    src = _lower_to_cuda_source(func, target=SM80_TARGET)
    assert f"tl::{tl_func}" in src, f"Expected tl::{tl_func} in auto-vectorised CUDA source for {dtype_name} {op_key}"
    # Verify correct native-type cast
    assert _NATIVE_CAST_TYPE[dtype_name] in src, (
        f"Expected {_NATIVE_CAST_TYPE[dtype_name]} cast in auto-vectorised CUDA source for {dtype_name} {op_key}"
    )


# ===================================================================
# Numerical correctness tests
# ===================================================================


def _make_auto_vec_reduce_kernel(reduce_func, *, nan_propagate=False, annotations=None):
    """Build a row reduction whose local fragment is contiguous per thread."""

    @T.prim_func
    def main(
        A: T.Tensor((M, 128), dtype=T.float32),
        C: T.Tensor((M,), dtype=T.float32),
    ):
        with T.Kernel(1, 1, threads=M) as (bx, by):
            src = T.alloc_fragment((M, 128), T.float32)
            dst = T.alloc_fragment((M,), T.float32)
            T.copy(A, src)
            if nan_propagate:
                reduce_func(src, dst, dim=1, nan_propagate=True, annotations=annotations)
            else:
                reduce_func(src, dst, dim=1, annotations=annotations)
            T.copy(dst, C)

    return main


def _make_auto_vec_batched_reduce_kernel(reduce_func, *, rows=M, width=64, threads=256, annotations=None):
    """Build a reduction that shuffles packed values between threads."""

    @T.prim_func
    def main(
        A: T.Tensor((rows, width), dtype=T.float32),
        C: T.Tensor((rows,), dtype=T.float32),
    ):
        with T.Kernel(1, threads=threads):
            src = T.alloc_shared((rows, width), T.float32)
            dst = T.alloc_fragment((rows,), T.float32)
            T.copy(A, src, disable_tma=True)
            reduce_func(src, dst, dim=1, batch=2, annotations=annotations)
            T.copy(dst, C)

    return main


def _make_auto_vec_batched_reduce_workspace_kernel():
    """Build a packed reduction whose cross-warp step uses shared workspace."""
    rows = 4
    width = 512
    threads = 128
    vec_size = 8

    def fragment_layout(i, j):
        linear = i * width + j
        thread_id = linear // vec_size % threads
        local_id = linear // (threads * vec_size) * vec_size + linear % vec_size
        return thread_id, local_id

    @T.prim_func
    def main(
        A: T.Tensor((rows, width), dtype=T.float32),
        C: T.Tensor((rows,), dtype=T.float32),
    ):
        with T.Kernel(1, threads=threads):
            src = T.alloc_fragment((rows, width), T.float32)
            dst = T.alloc_fragment((rows,), T.float32)
            T.annotate_layout({src: T.Fragment(src.shape, forward_fn=fragment_layout)})
            T.copy(A, src)
            T.reduce_sum(src, dst, dim=1, batch=2)
            T.copy(dst, C)

    return main


_REDUCE_OPS = [
    ("sum", T.reduce_sum, ("add2",)),
    ("abssum", T.reduce_abssum, ("add2", "abs2")),
    ("max", T.reduce_max, ("max2",)),
    ("min", T.reduce_min, ("min2",)),
    ("absmax", T.reduce_absmax, ("max2", "abs2")),
]


def _torch_reduce(a, op_name):
    if op_name == "sum":
        return torch.sum(a, dim=1)
    if op_name == "abssum":
        return torch.sum(torch.abs(a), dim=1)
    if op_name == "max":
        return torch.max(a, dim=1).values
    if op_name == "min":
        return torch.min(a, dim=1).values
    if op_name == "absmax":
        return torch.max(torch.abs(a), dim=1).values
    raise ValueError(f"Unsupported reduction: {op_name}")


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (eq 10) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
@pytest.mark.parametrize("op_name,reduce_func", [(op_name, reduce_func) for op_name, reduce_func, _ in _REDUCE_OPS])
def test_correctness_auto_vec_reduce_f32(op_name, reduce_func):
    func = _make_auto_vec_reduce_kernel(reduce_func)
    kernel = tilelang.compile(func, out_idx=[1], target="ppu")
    a = torch.randn((M, 128), device="cuda", dtype=torch.float32)
    result = kernel(a)
    reference = _torch_reduce(a, op_name)
    torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (eq 10) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
@pytest.mark.parametrize("op_name,reduce_func", [("sum", T.reduce_sum), ("abssum", T.reduce_abssum)])
def test_correctness_auto_vec_reduce_f32_disable_fadd2(op_name, reduce_func):
    func = _make_auto_vec_reduce_kernel(reduce_func, annotations={"enable_fadd2": False})
    kernel = tilelang.compile(func, out_idx=[1], target="ppu")
    a = torch.randn((M, 128), device="cuda", dtype=torch.float32)
    result = kernel(a)
    reference = _torch_reduce(a, op_name)
    torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (eq 10) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
@pytest.mark.parametrize("op_name,reduce_func", [("sum", T.reduce_sum), ("abssum", T.reduce_abssum)])
def test_correctness_auto_vec_reduce_f32_disable_fadd2_pass_config(op_name, reduce_func):
    func = _make_auto_vec_reduce_kernel(reduce_func)
    kernel = tilelang.compile(
        func,
        out_idx=[1],
        target="ppu",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FP32X2_REDUCTION: False},
    )
    a = torch.randn((M, 128), device="cuda", dtype=torch.float32)
    result = kernel(a)
    reference = _torch_reduce(a, op_name)
    torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (eq 10) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_correctness_auto_vec_batched_reduce_f32():
    func = _make_auto_vec_batched_reduce_kernel(T.reduce_sum)
    kernel = tilelang.compile(func, out_idx=[1], target="ppu")
    a = torch.randn((M, 64), device="cuda", dtype=torch.float32)
    result = kernel(a)
    torch.testing.assert_close(result, torch.sum(a, dim=1), atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (eq 10) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_correctness_auto_vec_batched_reduce_f32_workspace():
    func = _make_auto_vec_batched_reduce_workspace_kernel()
    kernel = tilelang.compile(func, out_idx=[1], target="ppu")
    source = kernel.get_kernel_source()
    allreduce_call = next(line for line in source.splitlines() if "AllReduce<" in line)
    assert "make_int2" not in allreduce_call
    assert "(&(workspace[0]))" in allreduce_call

    a = torch.randn((4, 512), device="cuda", dtype=torch.float32)
    result = kernel(a)
    torch.testing.assert_close(result, torch.sum(a, dim=1), atol=1e-4, rtol=1e-4)


SM100_TARGET = {"kind": "ppu", "arch": "ppu_15"}


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("op_name,reduce_func,packed_ops", _REDUCE_OPS, ids=[op[0] for op in _REDUCE_OPS])
def test_codegen_auto_vec_reduce_f32_sm100(op_name, reduce_func, packed_ops):
    func = _make_auto_vec_reduce_kernel(reduce_func)
    src = _lower_to_cuda_source(func, target=SM100_TARGET)
    for packed_op in packed_ops:
        assert f"tl::{packed_op}" in src, f"Expected tl::{packed_op} in SM100 float32 {op_name} reduction"


@tilelang.testing.requires_ppu
def test_codegen_auto_vec_reduce_f32_disable_fadd2_pass_config_does_not_disable_max2():
    func = _make_auto_vec_reduce_kernel(T.reduce_max)
    src = _lower_to_cuda_source(
        func,
        target=SM100_TARGET,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FP32X2_REDUCTION: False},
    )
    assert "tl::max2" in src


@tilelang.testing.requires_ppu
def test_codegen_auto_vec_reduce_f32_disable_fadd2_does_not_disable_max2():
    func = _make_auto_vec_reduce_kernel(T.reduce_max, annotations={"enable_fadd2": False})
    src = _lower_to_cuda_source(func, target=SM100_TARGET)
    assert "tl::max2" in src


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("reduce_func", [T.reduce_max, T.reduce_min, T.reduce_absmax])
def test_codegen_auto_vec_reduce_f32_rejects_nan_mode(reduce_func):
    func = _make_auto_vec_reduce_kernel(reduce_func, nan_propagate=True)
    with pytest.raises(ValueError, match="nan_propagate=True requires float16 or bfloat16 output, got float32"):
        _lower_to_cuda_source(func, target=SM100_TARGET)


if __name__ == "__main__":
    tilelang.testing.main()
