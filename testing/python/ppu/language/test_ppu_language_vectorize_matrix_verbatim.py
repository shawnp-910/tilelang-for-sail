"""Compile matrix over dtype x op x vector width for vectorized global
memory patterns.

Every cell used to be an independent hand-written case in the codegen
(make_<type> constructors, operator= from ulonglong4, pack helpers), so a
new dtype or a wider vector width silently created nvcc-only failures:
fp4 x 64 lanes, int4 x 64 lanes, and fp16 x 16 lanes all broke when 256-bit
vectorization was enabled on sm_100+. This matrix compiles every
combination so the next gap fails in CI instead of on a user's machine.

On targets without 256-bit vectorization (< sm_100) the "256" width params
compile at 128 bits, which keeps the test portable and still covers the
128-bit half of the matrix.
"""
# PPU mirror of the 4 matrix-compile and 4-bit/pred_copy cases from
# testing/python/language/test_tilelang_language_vectorize_matrix.py
# (test_vectorize_matrix_compiles, test_pred_copy_fp4_numeric,
# test_pred_copy_int4_numeric, test_fill_scalar_var_fp4_numeric), with only
# the dialect import, device gate, and target switched to PPU.
# The other 4 numeric fill cases (int4 nonzero, fp8, int8, fp16) do not depend
# on this change and are covered in test_ppu_language_vectorize_matrix.py;
# test_fill_scalar_var_fp32_numeric exercises CUDA execution backends and is
# intentionally omitted here.

import pytest
import torch
import tilelang
import tilelang.testing
import tilelang.ppu.language as T

MATRIX_DTYPES = [
    "float4_e2m1fn",
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e8m0fnu",
    "float16",
    "bfloat16",
    "int8",
    "uint8",
    "int4",
    "uint4",
    "int32",
    "float32",
]

# copy: pure vector load/store, no broadcast.
# pred_copy: loop-invariant predicate materializes a typed vector temporary
#   (`condval = tl::load_global_...` assignment) and broadcasts the zero
#   else-value -- the shape that exposed the fp4/fp16/int4 gaps.
# fill_one: broadcast of a non-zero constant (exercises packed-nibble
#   constant folding for 4-bit dtypes).
MATRIX_OPS = ["copy", "pred_copy", "fill_one"]


def _matrix_kernel(dtype, op, disable_256):
    @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: disable_256})
    def factory():
        @T.prim_func
        def kern(
            src: T.Tensor((128, 128), dtype),
            predicate: T.Tensor((1,), T.int32),
            dst: T.Tensor((128, 128), dtype),
        ):
            with T.Kernel(1, threads=256):
                for row, col in T.Parallel(128, 128):
                    if op == "copy":
                        dst[row, col] = src[row, col]
                    elif op == "pred_copy":
                        dst[row, col] = src[row, col] if predicate[0] != 0 else 0
                    else:
                        dst[row, col] = 1

        return kern

    return factory()


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", MATRIX_DTYPES)
@pytest.mark.parametrize("op", MATRIX_OPS)
@pytest.mark.parametrize("width", ["128", "256"])
def test_vectorize_matrix_compiles(dtype, op, width):
    _matrix_kernel(dtype, op, disable_256=(width == "128"))


def _pred_copy_kernel(dtype):
    @tilelang.jit
    def factory():
        @T.prim_func
        def kern(
            src: T.Tensor((128, 128), dtype),
            predicate: T.Tensor((1,), T.int32),
            dst: T.Tensor((128, 128), dtype),
        ):
            with T.Kernel(1, threads=256):
                for row, col in T.Parallel(128, 128):
                    dst[row, col] = src[row, col] if predicate[0] != 0 else 0

        return kern

    return factory()


def _check_pred_copy_packed(kernel):
    """Run a predicated copy on byte-backed packed storage and check both
    predicate branches. src/dst are uint8 views so equality is bitwise."""
    src = torch.randint(0, 256, (128, 64), dtype=torch.uint8, device="cuda")
    dst = torch.full((128, 64), 0xEE, dtype=torch.uint8, device="cuda")
    packed = torch.float4_e2m1fn_x2
    pred1 = torch.tensor([1], dtype=torch.int32, device="cuda")
    pred0 = torch.tensor([0], dtype=torch.int32, device="cuda")

    kernel(src.view(packed), pred1, dst.view(packed))
    torch.cuda.synchronize()
    assert torch.equal(dst, src)

    kernel(src.view(packed), pred0, dst.view(packed))
    torch.cuda.synchronize()
    assert (dst == 0).all()


@tilelang.testing.requires_ppu
@pytest.mark.skipif(
    not hasattr(torch, "float4_e2m1fn_x2"),
    reason="PyTorch float4_e2m1fn_x2 dtype is unavailable",
)
def test_pred_copy_fp4_numeric():
    """fp4 predicated copy: on sm_100+ this vectorizes to 64 lanes (256 bits)
    and used to fail to compile (undefined make_fp4_e2_64_t, missing
    ulonglong4 assignment)."""
    _check_pred_copy_packed(_pred_copy_kernel("float4_e2m1fn"))


@tilelang.testing.requires_ppu
def test_pred_copy_int4_numeric():
    """int4 predicated copy: on sm_100+ this vectorizes to 64 lanes and used
    to emit the nonexistent CUDA type `int8` plus a 64-arg make_int8 call."""
    kernel = _pred_copy_kernel("int4")
    src = torch.randint(0, 256, (128, 64), dtype=torch.uint8, device="cuda")
    dst = torch.full((128, 64), 0xEE, dtype=torch.uint8, device="cuda")
    pred1 = torch.tensor([1], dtype=torch.int32, device="cuda")
    pred0 = torch.tensor([0], dtype=torch.int32, device="cuda")

    kernel(src, pred1, dst)
    torch.cuda.synchronize()
    assert torch.equal(dst, src)

    kernel(src, pred0, dst)
    torch.cuda.synchronize()
    assert (dst == 0).all()


def _fill_var_kernel(dtype, execution_backend=None):
    @tilelang.jit(execution_backend=execution_backend)
    def factory():
        @T.prim_func
        def kern(scalar: T.Tensor((2,), dtype), dst: T.Tensor((128, 128), dtype)):
            with T.Kernel(1, threads=256):
                for row, col in T.Parallel(128, 128):
                    dst[row, col] = scalar[0]

        return kern

    return factory()


@tilelang.testing.requires_ppu
@pytest.mark.skipif(
    not hasattr(torch, "float4_e2m1fn_x2"),
    reason="PyTorch float4_e2m1fn_x2 dtype is unavailable",
)
def test_fill_scalar_var_fp4_numeric():
    """fp4 fill from a runtime scalar: packed nibble read, then a
    non-constant nibble-pair broadcast."""
    kernel = _fill_var_kernel("float4_e2m1fn")
    # Both nibbles hold 0x4 (fp4 e2m1 value 2.0), so every destination byte
    # must equal 0x44.
    scalar = torch.full((1,), 0x44, dtype=torch.uint8, device="cuda")
    dst = torch.zeros((128, 64), dtype=torch.uint8, device="cuda")
    packed = torch.float4_e2m1fn_x2
    kernel(scalar.view(packed), dst.view(packed))
    torch.cuda.synchronize()
    assert (dst == 0x44).all()


if __name__ == "__main__":
    tilelang.testing.main()
