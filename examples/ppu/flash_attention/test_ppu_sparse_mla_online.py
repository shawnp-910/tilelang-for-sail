"""Online rescaling, chunk invariance and caller-owned graph capture."""

import torch

import tilelang.testing


def _same(expected, actual):
    assert torch.equal(expected[0].view(torch.uint8), actual[0].view(torch.uint8))
    assert torch.equal(expected[1], actual[1])
    assert torch.isfinite(actual[1]).all() and (actual[1] > 0).all()


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@torch.inference_mode()
def test_sparse_mla_online():
    from ppu_example_sparse_mla import prefill_fused_fp8

    device = torch.device("cuda", torch.cuda.current_device())
    m, n, k = 8192, 256, 640
    q = torch.ones((m, 64, 512), dtype=torch.bfloat16, device=device)
    kv = q.new_zeros((n, 512))
    idx = torch.zeros((m, k), dtype=torch.int32, device=device)
    sink = torch.zeros(64, dtype=torch.float32, device=device)
    table = torch.zeros((n, 64), dtype=torch.float32, device=device)
    table[:, :32] = 1
    pos = torch.zeros(m, dtype=torch.int32, device=device)
    args = (q, kv, idx, sink, table, pos)
    out = q.new_empty((m, 8, 4096), dtype=torch.float8_e4m3fn), sink.new_empty((m, 8, 1))
    rows = torch.arange(m, device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Compare a full launch with two independently scheduled chunks.
        # A late spike in one row must not affect other rows in the CTA grid.
        for case in ("empty", "mixed", "all", "cancel", "peaks", "hot", "masked", "one_mask", "mixed"):
            sink.zero_()
            q.fill_(1)
            kv.zero_()
            idx.zero_()
            if case in ("mixed", "all"):
                selected = rows[1::3] if case == "mixed" else rows
                kv[-1].fill_(64.0)
                idx[selected, -1] = n - 1
                if case == "mixed":
                    idx[2::3] = -1
            elif case == "cancel":
                # The final score shifts by more than six log2 units. A relaxed
                # cutoff changes the BF16 rounding of nearly cancelling values.
                q.zero_()
                q.view(m, 32, 64, 16)[:, 0, :, 0] = 114.5
                kv.fill_(-1024.0)
                kv[:, 0] = 0.0
                kv[-1].fill_(4096.0)
                kv[-1, 0] = 1.0
                idx[:, -1] = n - 1
            elif case == "peaks":
                # Make either side of the warp pair or the sink win for different
                # heads. Include rows with one or both first-tile halves masked.
                q.zero_()
                q.view(m, 32, 64, 16)[:, 0, ::2, 0] = 16.0
                q.view(m, 32, 64, 16)[:, 0, 1::2, 0] = -16.0
                kv[1, 0] = 2.0
                kv[2, 0] = -1.25
                kv[3, 0] = 0.25
                kv[3, 1] = 1.0
                sink.fill_(-0.5)
                sink[::3] = 3.0
                idx.fill_(3)
                idx[:, :64] = -1
                idx[0::4, 0] = 1
                idx[0::4, 16] = 2
                idx[1::4, 32] = 2
                idx[2::4, 63] = 1
                kv[0].fill_(float("nan"))
            elif case == "hot":
                kv.fill_(1.25)
                q.fill_(1.5)
            elif case == "one_mask":
                # Test every bit of all 20 ballots, including the last key. Each
                # invalid value clamps to a nonfinite row before PV clears it.
                idx.fill_(1)
                kv[1, 0] = 0.5
                kv[0].fill_(float("nan"))
                kv[-1].fill_(float("nan"))
                invalid = idx.new_tensor([-1, n, -(2**31), 2**31 - 1])
                idx[rows, rows % k] = invalid[(rows // k) % 4]
            elif case == "masked":
                idx.fill_(-1)
                kv[0].fill_(float("nan"))
            ref = prefill_fused_fp8(*args, chunk=4096)
            out[0].view(torch.uint8).fill_(255)
            out[1].fill_(float("nan"))
            result = prefill_fused_fp8(*args, out=out)
            assert result[0] is out[0] and result[1] is out[1]
            _same(ref, result)
            if case in ("mixed", "all"):
                values = result[0].view(torch.uint8)[selected].view(result[0].dtype).float() * result[1][selected]
                torch.testing.assert_close(values, torch.full_like(values, 64.0), rtol=1e-5, atol=0)

        # A caller-owned graph must remain capturable and see in-place changes.
        stream.synchronize()
        outer = torch.cuda.CUDAGraph()
        with torch.cuda.graph(outer, stream=stream):
            prefill_fused_fp8(*args, out=out)
        for value in (0.25, 64.0):
            kv[-1].fill_(value)
            outer.replay()
            _same(prefill_fused_fp8(*args, chunk=4096), out)
    torch.cuda.current_stream().wait_stream(stream)
