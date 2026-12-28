"""Numerical tests for sparse MLA using dense PyTorch attention on selected rows."""

import pytest
import torch

import tilelang.testing


def _rotate(x, cos, sin):
    even, odd = x[..., 448::2], x[..., 449::2]
    rotated = torch.stack((cos * even - sin * odd, sin * even + cos * odd), dim=-1)
    return torch.cat((x[..., :448], rotated.flatten(-2)), dim=-1)


def _reference(q, kv, idx, sink, cs, pos, scale):
    m = q.size(0)
    logical = q.reshape(m, 32, 64, 16).transpose(1, 2).reshape(m, 64, 512)
    rows = torch.where((pos >= 0) & (pos < cs.size(0)), pos, 0)
    cos, sin = cs[rows.long(), None, :64].chunk(2, dim=-1)
    query = _rotate(logical.float(), cos, sin).to(q.dtype).float()
    valid = (idx >= 0) & (idx < kv.size(0))
    selected = kv[torch.where(valid, idx, 0).long()].float().masked_fill(~valid[:, :, None], 0.0)
    logits = (query @ selected.transpose(1, 2)) * scale
    logits.masked_fill_(~valid[:, None, :], -torch.inf)
    with_sink = torch.cat((logits, sink[None, :, None].expand(m, -1, -1)), -1)
    values = with_sink.softmax(-1)[..., :-1] @ selected
    result = _rotate(values, cos, -sin)
    return result.reshape(m, 8, 8, 16, 32).transpose(2, 3).reshape(m, 8, 4096)


def _inputs(m, n, topk):
    torch.manual_seed(123)
    device = "cuda"
    # Leave padding between queries and between rows of the RoPE table.
    q = torch.randn(m, 65, 512, device=device, dtype=torch.bfloat16).mul_(0.25)[:, :64]
    kv = torch.randn(n, 512, device=device, dtype=q.dtype) * 0.25
    idx = torch.randint(n, (m, topk), device=device, dtype=torch.int32)
    sink = torch.linspace(-1.0, 1.0, 64, device=device)
    angles = torch.randn(m, 32, device=device)
    cs = torch.cat((angles.cos(), angles.sin(), angles), dim=1)[:, :64]
    pos = torch.arange(m, device=device, dtype=torch.int32)
    pos[1], pos[2] = -1, m
    return q, kv, idx, sink, cs, pos


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.parametrize(
    "topk,enable_fp8",
    [(k, False) for k in (64, 65, 128, 192, 256, 320, 640, 1024, 1088, 1408)] + [(k, True) for k in (128, 448, 576, 640, 704, 768, 1409)],
)
def test_sparse_mla(topk, enable_fp8):
    from ppu_example_sparse_mla import prefill_fused_fp8

    q, kv, idx, sink, cs, pos = _inputs(7, 193, topk)
    idx[0, :] = -1
    idx[1, :] = 2
    idx[2, 1::3] = kv.size(0)
    idx[3, :-1] = -1
    # Exercise a late peak after recycling multiple KV buffers.
    q[4].fill_(1.0)
    kv[-1].fill_(1.0)
    idx[4, :-1] = 0
    idx[4, -1] = kv.size(0) - 1
    if enable_fp8 and 576 <= topk <= 768:
        # Start with a large logit in the first tile, then force a second
        # peak in a late tile to exercise the single-tile retry.
        kv[-2].fill_(0.5)
        idx[4, 0] = kv.size(0) - 2
    if not enable_fp8:
        # Invalid indices must never multiply zero by a NaN from a clamped row.
        idx[idx == 0] = 1
        kv[0].fill_(float("nan"))
        # Force the final ballot to be the only one carrying a mask.
        idx[5].fill_(1)
        idx[5, -1] = -1
    scale = 0.05
    ref = _reference(q, kv, idx, sink, cs, pos, scale)
    out = q.new_empty((7, 8, 4096), dtype=torch.float8_e4m3fn)
    scales = sink.new_empty((7, 8, 1))
    y, sf = prefill_fused_fp8(q, kv, idx, sink, cs, pos, scale, out=(out, scales), enable_fp8=enable_fp8)
    assert y is out and sf is scales
    actual = y.float() * sf
    assert torch.isfinite(actual).all() and (sf > 0).all()
    assert actual[0].count_nonzero() == 0
    # The dense reference keeps unquantized probabilities, values and output.
    err = (actual - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1).clamp_min(1e-12)
    assert err.max() < (0.08 if enable_fp8 and topk <= 768 else 0.04), err.tolist()


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_sparse_mla_mask_words():
    from ppu_example_sparse_mla import prefill_fused_fp8

    # Exercise each half of every K64 tile in the largest cached list.
    # Each query has exactly one invalid key. Missing its bit leaks a NaN.
    topk = 1408
    words = topk // 32
    # Use the pipelined grid, but only materialize a reference for the probes.
    q, kv, idx, sink, cs, pos = _inputs(1024, 193, topk)
    kv[0].fill_(float("nan"))
    kv[-1].fill_(float("nan"))
    idx.clamp_(1, kv.size(0) - 2)
    row = torch.arange(words, device=idx.device)
    idx[row, row * 32 + 31] = torch.where(row % 2 == 0, -1, kv.size(0)).int()
    scale = 512**-0.5
    ref = _reference(q[:words], kv, idx[:words], sink, cs, pos[:words], scale)
    y, sf = prefill_fused_fp8(q, kv, idx, sink, cs, pos, scale)
    actual = y[:words].float() * sf[:words]
    assert torch.isfinite(actual).all()
    err = (actual - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1).clamp_min(1e-12)
    assert err.max() < 0.04, err.tolist()


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_sparse_mla_broadcast_and_empty():
    from ppu_example_sparse_mla import prefill_fused_fp8

    q, kv, idx, sink, cs, pos = _inputs(5, 64, 128)
    q = q[:1].expand_as(q)
    kv.zero_()
    for keys, ids in ((kv, idx), (kv[:0], idx), (kv, idx[:, :0])):
        y, sf = prefill_fused_fp8(q, keys, ids, sink, cs, pos, chunk=3, enable_fp8=True)
        assert y.float().count_nonzero() == 0
        torch.testing.assert_close(sf, torch.full_like(sf, 1e-12 / 448), atol=0, rtol=1e-5)
    y, sf = prefill_fused_fp8(q[:0], kv, idx[:0], sink, cs, pos[:0])
    assert y.shape == (0, 8, 4096) and sf.shape == (0, 8, 1)


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_sparse_mla_wide_gather():
    from ppu_example_sparse_mla import prefill_fused_fp8

    q, kv, idx, sink, cs, pos = _inputs(256, 524288, 640)
    idx[0, ::3] = -1
    idx[1, ::4] = kv.size(0)
    idx[2, -1] = kv.size(0) - 1
    y, sf = prefill_fused_fp8(q, kv, idx, sink, cs, pos)
    ref = _reference(q[:4], kv, idx[:4], sink, cs, pos[:4], 512**-0.5)
    err = (y[:4].float() * sf[:4] - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)
    assert err.max() < 0.04, err.tolist()


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.parametrize("topk", [576, 640, 704, 768])
def test_sparse_mla_paired_rescale(topk):
    from ppu_example_sparse_mla import prefill_fused_fp8

    # One launch includes both ordinary and large initial logits. Cover a final
    # pair and a final single tile with a maximum in the last physical tile.
    q, kv, idx, sink, cs, pos = _inputs(2048, 1024, topk)
    kv[-2].fill_(0.5)
    kv[-1].fill_(1.0)
    idx[:4].remainder_(kv.size(0) - 2)
    q[:3].fill_(1.0)
    idx[:3, 0] = kv.size(0) - 2
    idx[0, -1] = kv.size(0) - 1
    idx[1, 1::2] = -1
    # The last logical tile ends at the midpoint rounded down to a
    # complete tile. For 704/768 it reuses the first index slots.
    last = (topk // 128) * 64 - 1
    idx[2, last] = kv.size(0) - 1
    idx[3, :] = -1
    idx[3, last] = 1
    y, sf = prefill_fused_fp8(q, kv, idx, sink, cs, pos, enable_fp8=True)
    ref = _reference(q[:4], kv, idx[:4], sink, cs, pos[:4], 512**-0.5)
    err = (y[:4].float() * sf[:4] - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)
    assert err.max() < 0.08, err.tolist()


def _assert_same_output(result, expected):
    assert torch.equal(result[0].view(torch.uint8), expected[0].view(torch.uint8))
    assert torch.equal(result[1], expected[1])


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@pytest.mark.parametrize("enable_fp8", [False, True])
def test_sparse_mla_odd_rope_stride(enable_fp8):
    from ppu_example_sparse_mla import prefill_fused_fp8

    q, kv, idx, sink, cs, pos = _inputs(8, 193, 640)
    # A contiguous table can have rows that start at unaligned addresses.
    wide = torch.nn.functional.pad(cs, (0, 1))
    assert wide.is_contiguous() and wide.stride(0) == 65
    expected = prefill_fused_fp8(q, kv, idx, sink, cs, pos, enable_fp8=enable_fp8)
    _assert_same_output(prefill_fused_fp8(q, kv, idx, sink, wide, pos, enable_fp8=enable_fp8), expected)


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_sparse_mla_misaligned_indices_use_bf16():
    from ppu_example_sparse_mla import prefill_fused_fp8

    q, kv, idx, sink, cs, pos = _inputs(8, 193, 640)
    shifted = idx.new_empty(idx.numel() + 1)[1:].view_as(idx)
    shifted.copy_(idx)
    assert shifted.is_contiguous() and shifted.data_ptr() % 16
    expected = prefill_fused_fp8(q, kv, idx, sink, cs, pos)
    _assert_same_output(prefill_fused_fp8(q, kv, shifted, sink, cs, pos, enable_fp8=True), expected)


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_sparse_mla_sampled_kv_scale():
    from ppu_example_sparse_mla import _kv_scale, _quantize_kv

    kv = torch.ones((8, 512), device="cuda", dtype=torch.bfloat16)
    meta = kv.new_empty((3,), dtype=torch.float32)
    packed = torch.empty_like(kv, dtype=torch.float8_e4m3fn)
    # Column 8 is outside the scale sample. Finite values saturate like
    # the FP8 reference, whereas nonfinite values select BF16 before attention.
    for value in (1000.0, float("inf"), float("nan")):
        kv[0, 8] = value
        _kv_scale(8)(kv, meta)
        _quantize_kv(8)(kv, meta, packed)
        if value == 1000.0:
            assert meta[2].item() == 0
            assert packed[0, 8].float().item() == 448.0
        else:
            assert meta[2].item() != 0
