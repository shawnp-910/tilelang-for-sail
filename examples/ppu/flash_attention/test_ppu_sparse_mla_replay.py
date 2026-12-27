"""PPU regressions for first-tile scaling, replay and graph lifetime."""

import pytest
import torch

import tilelang.testing


def _same(expected, actual):
    assert torch.equal(expected[0].view(torch.uint8), actual[0].view(torch.uint8))
    assert torch.equal(expected[1], actual[1])
    assert torch.isfinite(actual[1]).all() and (actual[1] > 0).all()


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@torch.inference_mode()
def test_sparse_mla_replay():
    from ppu_example_sparse_mla import prefill_fused_fp8, sparse_mla

    device = torch.device("cuda", torch.cuda.current_device())
    m, n, k = 8192, 256, 640
    q = torch.ones((m, 64, 512), dtype=torch.bfloat16, device=device)
    kv = q.new_zeros((n, 512))
    idx = torch.zeros((m, k), dtype=torch.int32, device=device)
    sink = torch.zeros(64, dtype=torch.float32, device=device)
    table = torch.zeros((n, 64), dtype=torch.float32, device=device)
    table[:, :32] = 1
    pos = torch.zeros(m, dtype=torch.int32, device=device)
    key = (m, n, k, 512**-0.5, n, 64, q.stride(0), table.stride(0), False)
    regular, fast, correct = [sparse_mla(*key, mode) for mode in (0, 1, 2)]
    queue = idx.new_empty((m + 1,))
    args = (q, kv, idx, sink, table, pos)
    out = q.new_empty((m, 8, 4096), dtype=torch.float8_e4m3fn), sink.new_empty((m, 8, 1))
    ref = tuple(torch.empty_like(a) for a in out)
    rows = torch.arange(m, device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Exercise the empty queue, a non-multiple of 78, and every row.
        # The first query and both KV probe rows miss the late spike.
        for case in ("empty", "mixed", "all", "cancel", "peaks", "hot", "masked", "one_mask", "mixed"):
            sink.zero_()
            q.fill_(1)
            kv.zero_()
            idx.zero_()
            selected = rows[:0]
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
                selected = rows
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
            regular(*args, ref[0], sink, ref[1])
            queue[m].zero_()
            fast(*args, out[0], queue, out[1])
            count = int(queue[m])
            assert count == len(selected), (case, count)
            assert torch.equal(queue[:count].long().sort().values, selected)
            correct(*args, out[0], queue, out[1])
            _same(ref, out)
            out[0].view(torch.uint8).fill_(255)
            out[1].fill_(float("nan"))
            result = prefill_fused_fp8(*args, out=out)
            assert result[0] is out[0] and result[1] is out[1]
            _same(ref, result)
            if case == "mixed":
                _same(ref, prefill_fused_fp8(*args, chunk=4096))

        # A caller-owned graph must remain capturable and see in-place changes.
        stream.synchronize()
        outer = torch.cuda.CUDAGraph()
        with torch.cuda.graph(outer, stream=stream):
            prefill_fused_fp8(*args, out=out)
        for value in (0.25, 64.0):
            kv[-1].fill_(value)
            outer.replay()
            regular(*args, ref[0], sink, ref[1])
            _same(ref, out)
    torch.cuda.current_stream().wait_stream(stream)


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
@torch.inference_mode()
def test_sparse_mla_graph_bindings():
    import gc
    from unittest.mock import patch
    import weakref

    import ppu_example_sparse_mla as mla

    device = torch.cuda.current_device()
    if mla._conditional_runtime(device) is None:
        pytest.skip("Conditional graphs require a supported PPU runtime")

    m, n, k = 8192, 256, 640
    q = torch.ones((m, 64, 512), dtype=torch.bfloat16, device="cuda")
    kv = q.new_zeros((n, 512))
    idx = torch.zeros((m, k), dtype=torch.int32, device="cuda")
    pos = idx.new_zeros((m,))
    table = torch.zeros((n, 64), dtype=torch.float32, device="cuda")
    table[:, :32] = 1
    sink = table.new_zeros((64,))
    out = q.new_empty((m, 8, 4096), dtype=torch.float8_e4m3fn), sink.new_empty((m, 8, 1))
    another = tuple(torch.empty_like(t) for t in out)
    ref = tuple(torch.empty_like(t) for t in out)
    queues = [idx.new_empty((m + 1,)) for _ in range(2)]
    args = [q, kv, idx, sink, table, pos]
    new_empty = torch.Tensor.new_empty
    scale = 512**-0.5
    regular = mla.sparse_mla(m, n, k, scale, n, 64, q.stride(0), 64, False)
    base_stream = torch.cuda.current_stream()

    def compare(output, queue, reuse):
        previous = getattr(mla._capture_state, "graphs", {}).get(device)
        old = weakref.ref(previous) if previous is not None else None
        cleanup = previous.release if previous is not None else None
        del previous

        # Pin just the test workspace address so hits are deterministic even
        # when the allocator does not recycle the last scratch allocation.
        def workspace(t, size, *a, **kw):
            if t is args[2] and size == (m + 1,):
                return queue
            return new_empty(t, size, *a, **kw)

        regular(*args, ref[0], args[3], ref[1])
        output[0].view(torch.uint8).fill_(255)
        output[1].fill_(float("nan"))
        with patch.object(torch.Tensor, "new_empty", workspace):
            result = mla.prefill_fused_fp8(*args, out=output)
        _same(ref, result)
        current = mla._capture_state.graphs[device]
        assert current.release.alive
        if reuse:
            assert old is not None and old() is current
        elif old is not None:
            gc.collect()
            assert old() is None and not cleanup.alive

    compare(out, queues[0], False)
    kv[-1].fill_(64)
    idx[1::3, -1] = n - 1
    compare(out, queues[0], True)
    assert int(queues[0][m]) == 2731
    q.fill_(1.5)
    kv.fill_(1.25)
    compare(out, queues[0], True)
    assert int(queues[0][m]) == 0
    kv.zero_()
    kv[-1].fill_(64)
    compare(out, queues[0], True)
    assert int(queues[0][m]) == 2731
    kv.fill_(0.125)
    compare(out, queues[0], True)
    assert int(queues[0][m]) == 0
    compare(another, queues[0], False)
    compare(another, queues[1], False)
    args[3] = sink.new_full((64,), 2.0)
    compare(another, queues[1], False)
    stream = torch.cuda.Stream()
    stream.wait_stream(base_stream)
    with torch.cuda.stream(stream):
        compare(another, queues[1], False)
        compare(another, queues[1], True)
    base_stream.wait_stream(stream)
    compare(another, queues[1], False)
    # The cached graph must not keep the tensor objects or their storage alive.
    refs = [weakref.ref(t) for t in (q, kv, idx, args[3], table, pos, *another, queues[1])]
    args.clear()
    del another, q, kv, idx, table, pos, queues
    gc.collect()
    assert all(r() is None for r in refs)


@tilelang.testing.requires_ppu
@tilelang.testing.requires_ppu_compute_version_ge(1, 5)
def test_sparse_mla_reciprocal():
    import tilelang
    import tilelang.ppu.language as T
    from ppu_example_sparse_mla import CFG, FLAGS

    @tilelang.jit(pass_configs=CFG, compile_flags=FLAGS)
    def reciprocal_pair(size):
        @T.prim_func
        def check(
            Scale: T.Tensor((size,), "float32"),
            Native: T.Tensor((size,), "float32"),
            Standard: T.Tensor((size,), "float32"),
        ):
            with T.Kernel(size // 256, threads=256) as bx:
                i = bx * 256 + T.get_thread_binding()
                Native[i] = T.call_extern("float32", "__ppu_rcpf", Scale[i])
                Standard[i] = 1.0 / Scale[i]

        return check

    info = torch.finfo(torch.float32)
    limits = torch.tensor([1e-12, info.max], dtype=torch.float32, device="cuda") * (1.0 / 448.0)
    lo, hi = limits.view(torch.int32).tolist()
    # Sweep the entire exponent range with regularly spaced mantissas and
    # include both scale limits and their nearest in-range neighbors.
    bits = torch.linspace(lo, hi, 1 << 22, device="cuda", dtype=torch.float64).round().int()
    bits[:2] = lo
    bits[1] += 1
    bits[-2:] = hi
    bits[-2] -= 1
    scales = bits.view(torch.float32)
    native = torch.empty_like(scales)
    standard = torch.empty_like(scales)
    reciprocal_pair(scales.numel())(scales, native, standard)
    assert scales.min() >= info.tiny and scales.max() <= info.max
    assert native.min() >= info.tiny and native.max() <= info.max
    assert torch.equal(native.view(torch.int32), standard.view(torch.int32))
