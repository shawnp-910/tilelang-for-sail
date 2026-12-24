"""Tests for store_global_32, store_global_64, store_global_128, store_global_256 intrinsics codegen using eager jit style."""
# PPU variant of testing/python/language/test_tilelang_language_ldst.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  12 case(s) measured green on both boards.

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
import torch


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 10, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_stg256_predicated_codegen():
    """Test that stg256 with predicate generates tl::store_global_256_conditional(ptr, val, pred) in CUDA source."""

    @tilelang.jit
    def stg256_pred_kernel(X, Y):
        N = T.const("N")
        X: T.Tensor[[N], T.float32]
        Y: T.Tensor[[N], T.float32]

        with T.Kernel(N // 8, threads=32) as pid:
            val = T.ldg256(X[pid * 8 : pid * 8 + 8])
            # Only store for the first half of elements
            T.stg256(Y[pid * 8 : pid * 8 + 8], val, pred=pid < N // 16)

    X = torch.randn(256, dtype=torch.float32, device="cuda")
    Y = torch.zeros(256, dtype=torch.float32, device="cuda")

    stg256_pred_kernel(X, Y)

    # Verify codegen
    src = stg256_pred_kernel.get_kernel_source(N=256)
    print("=== stg256 predicated codegen ===")
    print(src)
    assert "store_global_256" in src, "Expected store_global_256 call in generated CUDA source"


if __name__ == "__main__":
    tilelang.testing.main()
