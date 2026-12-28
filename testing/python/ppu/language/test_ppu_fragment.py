"""Static PPU fragment schedules and warp-level transfers."""

import pytest
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang.ppu.language.fragment import make_swizzled_gather, mma_pipeline, warp_pair_exchange


@pytest.mark.parametrize(
    "banks, depth",
    [(1, None), (3, None), (12, None), (4, (2, 3, 2, 1, 4, 3, 2, 1))],
)
def test_fragment_lifetime(banks, depth):
    order = (0, 1, 2, 4, 6, 3, 5, 7)
    plan = mma_pipeline(len(order), banks, order=order, depth=depth)
    live = {}

    def issue(loads):
        for op, bank in loads:
            assert 0 <= bank < plan.banks and bank not in live
            live[bank] = op

    issue(plan.prologue)
    assert tuple(step.op for step in plan.steps) == order
    for i, step in enumerate(plan.steps):
        assert len(live) == min(len(order) - i, banks if depth is None else depth[i])
        assert live.pop(step.bank) == step.op
        issue(step.refill)
    assert not live


@pytest.mark.parametrize(
    "kwargs",
    [
        {"count": 0},
        {"banks": 0},
        {"order": (1, 1, 2, 3)},
        {"depth": (1, 1)},
        {"depth": (1, 1, 1, 0)},
        {"depth": (4, 3, 2, 1)},
        {"depth": (3, 1, 1, 1)},
    ],
)
def test_invalid_pipeline(kwargs):
    with pytest.raises(ValueError):
        mma_pipeline(**({"count": 4, "banks": 3} | kwargs))


@pytest.mark.parametrize("columns, lanes, stride", [(512, 4, 8192), (192, 16, 4096), (512, 8, 4096), (512, 8, 8193)])
def test_invalid_gather(columns, lanes, stride):
    with pytest.raises(ValueError):
        make_swizzled_gather(1024, columns, lanes=lanes, stride=stride, zero_fill=True)


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_warp_pair_exchange():
    @T.prim_func
    def kernel(X: T.Tensor((128, 8), "uint32"), Y: T.Tensor((128, 8), "uint32")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            scratch = T.alloc_shared((1024,), "uint32")
            regs = T.alloc_local((8,), "uint32")
            vectors = T.view(regs, (2,), dtype="uint32x4")
            for i in T.vectorized(8):
                regs[i] = X[tx, i]
            warp_pair_exchange(vectors, scratch, tx // 32, 1)
            for i in T.vectorized(8):
                Y[tx, i] = regs[i]

    fn = tilelang.compile(kernel, out_idx=[1], target="ppu")
    src = fn.get_kernel_source()
    assert src.count("__ppukernel_shared_store_bulk_b32x4(") == 2
    assert src.count("__ppukernel_shared_load_bulk_b32x4(") == 2
    x = torch.arange(1024, dtype=torch.int32, device="cuda").reshape(128, 8)
    torch.testing.assert_close(fn(x.view(torch.uint32)).view(torch.int32), x.reshape(2, 64, 8).roll(32, 1).reshape_as(x))


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.parametrize("lanes, zero_fill", [(8, True), (16, False)])
def test_swizzled_gather(lanes, zero_fill):
    # Two 16x256 slabs with a single padding tile between them.
    gather = make_swizzled_gather(32, 256, lanes=lanes, stride=5120, zero_fill=zero_fill)

    @T.prim_func
    def kernel(X: T.Tensor((32, 256), "bfloat16"), Id: T.Tensor((32,), "int32"), Y: T.Tensor((32, 256), "bfloat16")):
        with T.Kernel(1, threads=256):
            tx = T.get_thread_binding()
            buf = T.alloc_shared((10240,), "bfloat16")
            row = tx // lanes
            gather(buf, 0, X, Id[row], Id[row + 16] if lanes == 16 else Id[row], tx)
            T.ptx_wait_group(0)
            T.sync_threads()
            for r, c in T.Parallel(32, 256):
                offset = r // 16 * 5120 + c // 64 * 1024 + r % 16 * 64
                Y[r, c] = buf[offset + (c % 64 ^ (r % 8 * 8))]

    fn = tilelang.compile(kernel, out_idx=[2], target="ppu")
    x = torch.randn(32, 256, dtype=torch.bfloat16, device="cuda")
    idx = torch.arange(32, dtype=torch.int32, device="cuda") * 3 % 35 - 1
    expected = x[idx.clamp(0, 31).long()]
    if zero_fill:
        expected[(idx < 0) | (idx >= 32)] = 0
    torch.testing.assert_close(fn(x, idx), expected, rtol=0, atol=0)
