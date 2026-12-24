"""Backend-specific op hints are declared by the owning dialect.

Common tile ops (`T.copy`, `T.gemm`, ...) carry only target-neutral
parameters; each backend dialect shadows them with versions exposing that
backend's knobs as typed keywords (CUDA: TMA/cache hints, ROCm: k_pack, ...).
The hints are recorded as tile-op annotations, so a kernel written with one
dialect still compiles for targets that have no use for them.
"""
# PPU variant of testing/python/language/test_tilelang_language_dialect_op_hints.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  1 case(s) measured green on both boards.

import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing


@tilelang.testing.requires_ppu
def test_cuda_hinted_copy_compiles_and_runs():
    @tilelang.jit(out_idx=[-1])
    def add(N):
        @T.prim_func
        def main(A: T.Tensor((N,), "float32"), B: T.Tensor((N,), "float32")):
            with T.Kernel(T.ceildiv(N, 128), threads=128) as bx:
                s = T.alloc_shared((128,), "float32")
                T.copy(A[bx * 128], s, disable_tma=True, eviction_policy="evict_first")
                for i in T.Parallel(128):
                    s[i] = s[i] + 1.0
                T.copy(s, B[bx * 128])

        return main

    k = add(256)
    a = torch.randn(256, device="cuda")
    torch.testing.assert_close(k(a), a + 1)


if __name__ == "__main__":
    tilelang.testing.main()
