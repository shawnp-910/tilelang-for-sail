# PPU variant of testing/python/issue/test_tilelang_issue_2529.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  1 case(s) measured green on both boards.
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang.layout import make_linear_layout


def _make_tma_store_kernel(n, block, annotate_linear=False):
    @T.prim_func
    def main(b: T.Tensor((n,), T.float32)):
        with T.Kernel(T.ceildiv(n, block), threads=128) as bx:
            shared = T.alloc_shared((block,), T.float32)
            if annotate_linear:
                T.annotate_layout({shared: make_linear_layout(shared)})
            for i in T.Parallel(block):
                shared[i] = T.cast(bx * block + i, T.float32)
            T.copy(shared, b[bx * block])

    return main


# The upstream CUDA compute-version gate (eq 9, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
@tilelang.testing.requires_ppu
def test_tma_store_partial_tile_runtime():
    n, block = 1000, 256
    kernel = tilelang.compile(_make_tma_store_kernel(n, block, annotate_linear=True), target="ppu")

    sentinel = -1.0
    padded_n = (n + block - 1) // block * block
    backing = torch.full((padded_n,), sentinel, device="cuda")
    kernel(backing[:n])
    torch.cuda.synchronize()

    expected = torch.arange(n, dtype=torch.float32, device="cuda")
    torch.testing.assert_close(backing[:n], expected)
    assert torch.all(backing[n:] == sentinel)


if __name__ == "__main__":
    tilelang.testing.main()
