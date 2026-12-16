"""PPU mirror of the float32 reduction fadd2-disable cases in
testing/python/cuda/test_cuda_f32x2_intrinsics.py.
"""

import pytest
import tilelang
from tilelang import tvm as tvm
import tilelang.ppu.language as T
import tilelang.testing

PPU_FP32X2_TARGET = {"kind": "ppu", "arch": "ppu_15"}

M = 128


def _lower_to_ppu_source(func, target=PPU_FP32X2_TARGET, pass_configs=None) -> str:
    with tvm.transform.PassContext(config=pass_configs or {}), tvm.target.Target(target):
        artifact = tilelang.lower(func, target=target)
    assert artifact.kernel_source is not None
    return artifact.kernel_source


def _make_auto_vec_reduce_kernel(reduce_func, *, annotations=None):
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


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("op_name,reduce_func", [("sum", T.reduce_sum), ("abssum", T.reduce_abssum)])
def test_codegen_auto_vec_reduce_f32_disable_fadd2(op_name, reduce_func):
    default_src = _lower_to_ppu_source(_make_auto_vec_reduce_kernel(reduce_func))
    assert "tl::add2" in default_src, f"Expected tl::add2 by default for float32 {op_name} reduction"

    func = _make_auto_vec_reduce_kernel(reduce_func, annotations={"enable_fadd2": False})
    src = _lower_to_ppu_source(func)
    assert "tl::add2" not in src, f"tl::add2 should be disabled for float32 {op_name} reduction"


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("op_name,reduce_func", [("sum", T.reduce_sum), ("abssum", T.reduce_abssum)])
def test_codegen_auto_vec_reduce_f32_disable_fadd2_pass_config(op_name, reduce_func):
    func = _make_auto_vec_reduce_kernel(reduce_func)
    src = _lower_to_ppu_source(
        func,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FP32X2_REDUCTION: False},
    )
    assert "tl::add2" not in src, f"tl::add2 should be disabled for float32 {op_name} reduction"


@tilelang.testing.requires_ppu
def test_codegen_auto_vec_batched_reduce_f32_disable_fadd2():
    default_src = _lower_to_ppu_source(_make_auto_vec_batched_reduce_kernel(T.reduce_sum))
    assert "SumOp_f32x2" in default_src, "Expected SumOp_f32x2 by default for batched float32 sum reduction"

    func = _make_auto_vec_batched_reduce_kernel(T.reduce_sum, annotations={"enable_fadd2": False})
    src = _lower_to_ppu_source(func)
    assert "tl::add2" not in src
    assert "SumOp_f32x2" not in src


@tilelang.testing.requires_ppu
def test_codegen_auto_vec_batched_reduce_f32_disable_fadd2_pass_config():
    func = _make_auto_vec_batched_reduce_kernel(T.reduce_sum)
    src = _lower_to_ppu_source(
        func,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FP32X2_REDUCTION: False},
    )
    assert "tl::add2" not in src
    assert "SumOp_f32x2" not in src


@tilelang.testing.requires_ppu
def test_codegen_auto_vec_reduce_f32_invalid_enable_fadd2_annotation():
    func = _make_auto_vec_reduce_kernel(T.reduce_sum, annotations={"enable_fadd2": "invalid"})
    with pytest.raises(tvm.TVMError, match="enable_fadd2"):
        _lower_to_ppu_source(func)


if __name__ == "__main__":
    tilelang.testing.main()
