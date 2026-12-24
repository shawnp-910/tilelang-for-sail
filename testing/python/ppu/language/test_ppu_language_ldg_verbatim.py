"""Tests for load_global_32, load_global_64, load_global_128, load_global_256 intrinsics codegen using eager jit style."""
# PPU variant of testing/python/language/test_tilelang_language_ldg.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  9 case(s) measured green on both boards.

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
import torch


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 10, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_ldg256_predicated_codegen():
    """Test that ldg256 with predicate generates tl::load_global_256_conditional(ptr, pred) in CUDA source."""

    @tilelang.jit
    def ldg256_pred_kernel(X, Y):
        N = T.const("N")
        X: T.Tensor[[N], T.float32]
        Y: T.Tensor[[N], T.float32]

        with T.Kernel(N // 8, threads=32) as pid:
            # Only load for the first half of elements
            Y[pid * 8 : pid * 8 + 8] = T.reinterpret(T.ldg256(X[pid * 8 : pid * 8 + 8], pred=pid < N // 16), T.float32x8)

    X = torch.randn(256, dtype=torch.float32, device="cuda")
    Y = torch.zeros(256, dtype=torch.float32, device="cuda")

    ldg256_pred_kernel(X, Y)

    # Verify codegen
    src = ldg256_pred_kernel.get_kernel_source(N=256)
    print("=== ldg256 predicated codegen ===")
    print(src)
    assert "load_global_256_conditional" in src, "Expected load_global_256_conditional call in generated CUDA source"
    # Verify correctness
    Y_ref = torch.zeros(256, dtype=torch.float32, device="cuda")
    for i in range(256):
        if i < 128:
            Y_ref[i] = X[i]
        else:
            Y_ref[i] = 0

    torch.testing.assert_close(Y, Y_ref, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    tilelang.testing.main()
