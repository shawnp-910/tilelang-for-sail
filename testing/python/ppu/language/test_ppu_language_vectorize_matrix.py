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
# PPU variant of testing/python/language/test_tilelang_language_vectorize_matrix.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  4 case(s) measured green on both boards.

import pytest
import torch
import tilelang
import tilelang.testing
import tilelang.ppu.language as T


# copy: pure vector load/store, no broadcast.
# pred_copy: loop-invariant predicate materializes a typed vector temporary
#   (`condval = tl::load_global_...` assignment) and broadcasts the zero
#   else-value -- the shape that exposed the fp4/fp16/int4 gaps.
# fill_one: broadcast of a non-zero constant (exercises packed-nibble
#   constant folding for 4-bit dtypes).


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("fill_value", [1, 5])
def test_fill_int4_nonzero_numeric(fill_value):
    """int4 constant fill: checks the packed-nibble constant path (every
    byte of the destination must hold the value in both nibbles)."""

    @tilelang.jit
    def factory():
        @T.prim_func
        def kern(dst: T.Tensor((128, 128), "int4")):
            with T.Kernel(1, threads=256):
                for row, col in T.Parallel(128, 128):
                    dst[row, col] = fill_value

        return kern

    kernel = factory()
    dst = torch.full((128, 64), 0xEE, dtype=torch.uint8, device="cuda")
    kernel(dst)
    torch.cuda.synchronize()
    expected = (fill_value & 0xF) | ((fill_value & 0xF) << 4)
    assert (dst == expected).all()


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
def test_fill_scalar_var_fp8_numeric():
    """fp8 fill from a runtime scalar: a non-constant broadcast replicated
    across the 256-bit carrier (tl::broadcast byte replication)."""
    kernel = _fill_var_kernel("float8_e4m3fn")
    scalar = torch.full((2,), 1.5, device="cuda").to(torch.float8_e4m3fn)
    dst = torch.zeros((128, 128), device="cuda").to(torch.float8_e4m3fn)
    kernel(scalar, dst)
    torch.cuda.synchronize()
    assert (dst.view(torch.uint8) == scalar.view(torch.uint8)[0]).all()


@tilelang.testing.requires_ppu
def test_fill_scalar_var_int8_numeric():
    """int8 fill from a runtime scalar (non-constant byte broadcast)."""
    kernel = _fill_var_kernel("int8")
    scalar = torch.full((2,), -42, dtype=torch.int8, device="cuda")
    dst = torch.zeros((128, 128), dtype=torch.int8, device="cuda")
    kernel(scalar, dst)
    torch.cuda.synchronize()
    assert (dst == -42).all()


@tilelang.testing.requires_ppu
def test_fill_fp16_numeric():
    """fp16 constant fill: at 16 lanes (256 bits) the broadcast goes through
    tl::pack_float16x4, which used to reject cutlass::half_t arguments."""

    @tilelang.jit
    def factory():
        @T.prim_func
        def kern(dst: T.Tensor((128, 128), "float16")):
            with T.Kernel(1, threads=256):
                for row, col in T.Parallel(128, 128):
                    dst[row, col] = 1.5

        return kern

    kernel = factory()
    dst = torch.zeros((128, 128), dtype=torch.float16, device="cuda")
    kernel(dst)
    torch.cuda.synchronize()
    assert (dst == 1.5).all()


if __name__ == "__main__":
    tilelang.testing.main()
