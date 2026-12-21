import queue
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from tilelang.autotuner import AutoTuner
from tilelang.autotuner.param import CompileArgs
from tilelang.autotuner.tuner import _BenchmarkWorkerState
from tvm.target import Target


def test_ppu_grouped_compile_mode_and_fallback():
    tuner = AutoTuner(lambda: None, configs=[{}])
    target = Target({"kind": "ppu", "arch": "ppu_15"})
    tuner.compile_args = CompileArgs(target=target, execution_backend="tvm_ffi")
    assert tuner._resolve_grouped_compile_mode(True, 2) == ("ppu", "tvm_ffi", True, "")

    tuner.compile_args = CompileArgs(target=target, execution_backend="cython")
    kind, backend, active, reason = tuner._resolve_grouped_compile_mode(True, 2)
    assert (kind, backend, active) == ("ppu", "cython", False)
    assert "fallback to per-config mode" in reason


def test_ppu_benchmark_devices_are_deduplicated(monkeypatch):
    tuner = AutoTuner(lambda: None, configs=[{}])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    assert tuner._resolve_benchmark_devices(True, [1, 0, 1], "ppu") == (True, [1, 0])


@pytest.mark.parametrize("timeout", [0, 0.1])
def test_ppu_benchmark_worker_scopes_device_at_call_site(monkeypatch, timeout):
    state = {"current": 0}
    set_device_calls = []
    observed = []

    def set_device(device):
        set_device_calls.append(device)
        state["current"] = device

    @contextmanager
    def device_scope(device):
        previous = state["current"]
        state["current"] = device
        try:
            yield
        finally:
            state["current"] = previous

    def current_stream(device=None):
        index = state["current"] if device is None else torch.device(device).index
        return SimpleNamespace(cuda_stream=1000 + index)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", set_device)
    monkeypatch.setattr(torch.cuda, "device", device_scope)
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)

    def benchmark_target(jit_kernel, benchmark_state, benchmark_device):
        observed.append((benchmark_device, state["current"], torch.cuda.current_stream().cuda_stream))
        return 1.0, None

    tuner = AutoTuner(lambda: None, configs=[{}])
    worker_queue = queue.Queue()
    result_queue = queue.Queue()
    start_event = threading.Event()
    worker_queue.put((object(), {}, 0))
    worker_queue.put(None)
    start_event.set()

    tuner._benchmark_worker_loop(
        worker_device=1,
        worker_queue=worker_queue,
        result_queue=result_queue,
        start_event=start_event,
        target_kind="ppu",
        benchmark_target=benchmark_target,
        timeout=timeout,
        worker_state=_BenchmarkWorkerState(),
    )

    result = result_queue.get_nowait()
    assert result[0] == 0
    assert result[3] == 1.0
    assert result[5] is None
    assert set_device_calls == [1]
    assert observed == [(1, 1, 1001)]
