# PPU variant of testing/python/cuda/test_cuda_bfloat16_math_intrinsics.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  2 case(s) measured green on both boards.

import torch
import tilelang.testing
import tilelang.ppu.language as T


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (eq 8, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_bfloat16_rsqrt_compiles_and_runs():
    n = 32

    @T.prim_func
    def main(A: T.Tensor((n,), T.bfloat16), B: T.Tensor((n,), T.bfloat16)):
        with T.Kernel(1, threads=32):
            values = T.alloc_fragment((n,), T.bfloat16)
            for i in T.Parallel(n):
                values[i] = T.rsqrt(A[i])
            for i in T.Parallel(n):
                B[i] = values[i]

    kernel = tilelang.compile(main, out_idx=[1], target="ppu")
    inputs = torch.full((n,), 4.0, dtype=torch.bfloat16, device="cuda")
    actual = kernel(inputs)

    torch.testing.assert_close(actual, torch.full_like(actual, 0.5))


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (eq 8, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_bfloat16_exp_compiles_and_runs():
    n = 32

    @T.prim_func
    def main(A: T.Tensor((n,), T.bfloat16), B: T.Tensor((n,), T.bfloat16)):
        with T.Kernel(1, threads=32):
            values = T.alloc_fragment((n,), T.bfloat16)
            for i in T.Parallel(n):
                values[i] = T.exp(A[i])
            for i in T.Parallel(n):
                B[i] = values[i]

    kernel = tilelang.compile(main, out_idx=[1], target="ppu")
    inputs = torch.full((n,), 1.0, dtype=torch.bfloat16, device="cuda")
    actual = kernel(inputs)

    expected = torch.exp(inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    tilelang.testing.main()
