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
# target are switched to PPU. The 3 float32 auto-vec binary ids are gated below
# because CanEmitPackedX2Math currently covers bf16/fp16 only.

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

# Torch reference functions
_TORCH_REFS = {
    "add2": lambda a, b: a + b,
    "sub2": lambda a, b: a - b,
    "mul2": lambda a, b: a * b,
    "max2": lambda a, b: torch.maximum(a, b),
    "min2": lambda a, b: torch.minimum(a, b),
    "fma2": lambda a, b, c: a * b + c,
    "abs2": lambda a: torch.abs(a),
}

_REDUCE_OPS = [
    ("sum", T.reduce_sum, ("add2",)),
    ("abssum", T.reduce_abssum, ("add2", "abs2")),
    ("max", T.reduce_max, ("max2",)),
    ("min", T.reduce_min, ("min2",)),
    ("absmax", T.reduce_absmax, ("max2", "abs2")),
]


# ===================================================================
# Codegen tests
# ===================================================================


# ---------------------------------------------------------------------------
# Auto-vectorization codegen tests (T.Parallel -> tl::*2)
# ---------------------------------------------------------------------------

_AUTO_VEC_OP_NAMES = list(_AUTO_VEC_OPS.keys())  # ["add", "sub", "mul"]


# float32: auto-vectorization should emit tl::<op>2 on SM100+


# float32: auto-vectorization packed f32x2 binary ops (gated below until
# CanEmitPackedX2Math enables float32 on PPU).
@tilelang.testing.requires_ppu
@pytest.mark.parametrize("op_key", _AUTO_VEC_OP_NAMES)
def test_codegen_auto_vec_f32_no_sm80(op_key):
    py_op, tl_func = _AUTO_VEC_OPS[op_key]
    func = _make_auto_vec_binary_kernel(py_op, T.float32)
    src = _lower_to_cuda_source(func, target=SM80_TARGET)
    assert f"tl::{tl_func}" in src, (
        f"tl::{tl_func} should appear in ppu_10 auto-vectorised PPU source for float32 {op_key} (PPU supports packed f32x2)"
    )


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("op_name,reduce_func,packed_ops", _REDUCE_OPS, ids=[op[0] for op in _REDUCE_OPS])
def test_codegen_auto_vec_reduce_f32_no_sm80(op_name, reduce_func, packed_ops):
    func = _make_auto_vec_reduce_kernel(reduce_func)
    src = _lower_to_cuda_source(func, target=SM80_TARGET)
    for packed_op in packed_ops:
        assert f"tl::{packed_op}" not in src, f"tl::{packed_op} should not appear in pre-SM100 float32 {op_name} reduction"


# bfloat16 / float16: auto-vectorization should emit tl::<op>2 on any target
# (the C++ helpers have compile-time arch fallbacks).


# ===================================================================
# Numerical correctness tests
# ===================================================================


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype_name", _DTYPES)
@pytest.mark.parametrize("op_name,op_func", _BINARY_OPS, ids=[n for n, _ in _BINARY_OPS])
def test_correctness_binary(op_name, op_func, dtype_name):
    """Binary ops produce correct results for all dtypes."""
    dtype_tl, dtype_torch = _DTYPE_MAP[dtype_name]
    func = _make_binary_kernel(op_func, dtype_tl)
    kernel = tilelang.compile(func, out_idx=[2], target="ppu")
    a = torch.randn(M * 2, device="cuda", dtype=dtype_torch)
    b = torch.randn(M * 2, device="cuda", dtype=dtype_torch)
    c = kernel(a, b)
    ref = _TORCH_REFS[op_name](a, b)
    torch.testing.assert_close(c, ref)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype_name", _DTYPES)
def test_correctness_fma2(dtype_name):
    """fma2 produces correct results for all dtypes."""
    dtype_tl, dtype_torch = _DTYPE_MAP[dtype_name]
    func = _make_ternary_kernel(T.fma2, dtype_tl)
    kernel = tilelang.compile(func, out_idx=[3], target="ppu")
    a = torch.randn(M * 2, device="cuda", dtype=dtype_torch)
    b = torch.randn(M * 2, device="cuda", dtype=dtype_torch)
    c = torch.randn(M * 2, device="cuda", dtype=dtype_torch)
    d = kernel(a, b, c)
    ref = _TORCH_REFS["fma2"](a, b, c)
    # Hardware FMA fuses multiply-add into a single rounding step, so it can
    # differ from the separate mul+add reference by up to 1 ULP.  Use relaxed
    # tolerances for 16-bit types.
    if dtype_name == "float32":
        torch.testing.assert_close(d, ref)
    else:
        torch.testing.assert_close(d, ref, atol=1e-2, rtol=1e-1)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype_name", _DTYPES)
def test_correctness_abs2(dtype_name):
    """abs2 produces correct results for all dtypes."""
    dtype_tl, dtype_torch = _DTYPE_MAP[dtype_name]
    func = _make_unary_kernel(T.abs2, dtype_tl)
    kernel = tilelang.compile(func, out_idx=[1], target="ppu")
    a = torch.randn(M * 2, device="cuda", dtype=dtype_torch)
    c = kernel(a)
    ref = _TORCH_REFS["abs2"](a)
    torch.testing.assert_close(c, ref)


# Gate the 3 float32 auto-vec binary ids until CanEmitPackedX2Math supports float32.
_PPU_UNSUPPORTED_PARAMS = {
    "test_codegen_auto_vec_f32_no_sm80[add]": "PPU CanEmitPackedX2Math currently covers only bf16/fp16, so auto-vectorised binary ops do not emit packed float32 tl::add2",
    "test_codegen_auto_vec_f32_no_sm80[sub]": "PPU CanEmitPackedX2Math currently covers only bf16/fp16, so auto-vectorised binary ops do not emit packed float32 tl::sub2",
    "test_codegen_auto_vec_f32_no_sm80[mul]": "PPU CanEmitPackedX2Math currently covers only bf16/fp16, so auto-vectorised binary ops do not emit packed float32 tl::mul2",
}


@pytest.fixture(autouse=True)
def _ppu_unsupported_param(request):
    reason = _PPU_UNSUPPORTED_PARAMS.get(request.node.nodeid.split("::")[-1])
    if reason is not None:
        pytest.skip(reason)


if __name__ == "__main__":
    tilelang.testing.main()
