import ctypes
import importlib
from contextlib import contextmanager
from types import SimpleNamespace
import threading
from unittest.mock import Mock

import pytest
import torch

from tilelang.contrib import hgcc, hgrtc
from tilelang.jit.adapter.hgrtc import is_hgrtc_available, libgen
from tilelang.jit.adapter.hgrtc.adapter import HGRTCKernelAdapter
from tilelang.jit.adapter.hgrtc.wrapper import KERNEL_LAUNCH_FUNC_PY, PREDEF_HOST_FUNC_PY
from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter
from tilelang.testing import _ppu_device_available
from tvm.target import Target

tvm_ffi_adapter = importlib.import_module("tilelang.jit.adapter.tvm_ffi")


def test_hgrtc_availability_requires_compiler_and_loader(tmp_path, monkeypatch):
    sdk = tmp_path / "sdk"
    monkeypatch.setenv("PPU_SDK", str(sdk))
    assert not is_hgrtc_available()

    (sdk / "bin").mkdir(parents=True)
    (sdk / "bin" / "hgcc").write_bytes(b"compiler")
    assert not is_hgrtc_available()

    (sdk / "lib").mkdir()
    (sdk / "lib" / "libhggc.so").write_bytes(b"loader")
    assert is_hgrtc_available()


def test_hgrtc_adapter_uses_current_device_and_stream(monkeypatch):
    adapter = HGRTCKernelAdapter.__new__(HGRTCKernelAdapter)
    adapter.params = []
    adapter.result_idx = []
    adapter.dynamic_symbolic_map = {}
    adapter.kernels = {}
    adapter._device_lock = threading.Lock()
    adapter._execution_device = 1
    observed = {}

    class FakePyModule:
        def call(self, kernels, *args, ppu_device, stream):
            observed["ppu_device"] = ppu_device
            observed["stream"] = stream

    adapter.pymodule = FakePyModule()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)

    def current_stream(device):
        observed["stream_device"] = device
        return SimpleNamespace(cuda_stream=123)

    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    adapter._wrap_forward_from_prebuild_lib()

    assert observed == {"ppu_device": 1, "stream": 123, "stream_device": 1}


def _make_switchable_adapter():
    adapter = HGRTCKernelAdapter.__new__(HGRTCKernelAdapter)
    adapter._execution_device = 0
    adapter.function_names = ["kernel"]
    adapter.lib_generator = SimpleNamespace(
        _device_id=0,
        libpath="cached.hgbin",
        unload=Mock(),
        _load_module=Mock(),
        get_kernel=Mock(return_value="new_handle"),
    )
    adapter.kernels = {"kernel": "old_handle"}
    adapter._device_lock = threading.Lock()
    return adapter


def test_hgrtc_device_change_reloads_module():
    adapter = _make_switchable_adapter()
    adapter._ensure_execution_device(1)
    adapter._ensure_execution_device(1)

    adapter.lib_generator.unload.assert_called_once_with(strict=True)
    adapter.lib_generator._load_module.assert_called_once_with("cached.hgbin")
    adapter.lib_generator.get_kernel.assert_called_once_with("kernel")
    assert adapter.lib_generator._device_id == 1
    assert adapter.kernels == {"kernel": "new_handle"}
    assert adapter._execution_device == 1


@pytest.mark.parametrize("failure", ["load", "lookup"])
def test_failed_switch_invalidates_all_handles_and_allows_retry(failure):
    adapter = _make_switchable_adapter()
    adapter.function_names = ["kernel", "second"]
    generator = adapter.lib_generator
    if failure == "load":
        generator._load_module.side_effect = RuntimeError("load failed")
    else:
        generator.get_kernel.side_effect = ["partial", RuntimeError("lookup failed")]

    with pytest.raises(RuntimeError, match=failure):
        adapter._ensure_execution_device(1)
    assert adapter._execution_device is None
    assert adapter.kernels == {}
    generator.unload.assert_called_with()

    generator._load_module.side_effect = None
    generator.get_kernel.side_effect = ["fresh", "other"]
    adapter._ensure_execution_device(0)
    assert generator._load_module.call_count == 2
    assert adapter._execution_device == 0
    assert adapter.kernels == {"kernel": "fresh", "second": "other"}


def test_hgrtc_unload_failure_preserves_live_module(monkeypatch):
    adapter = _make_switchable_adapter()
    generator = libgen.HGRTCLibraryGenerator.__new__(libgen.HGRTCLibraryGenerator)
    adapter.lib_generator = generator
    generator._device_id = 0
    generator.hgmod = ctypes.c_void_p(42)
    generator.libpath = "cached.hgbin"
    generator.pymodule = SimpleNamespace(_ensure_hg_device=Mock())
    driver = Mock()
    driver.hgModuleUnload.return_value = 201
    monkeypatch.setattr(libgen, "_get_hg_driver", lambda: driver)

    with pytest.raises(RuntimeError, match="hgModuleUnload.*201"):
        adapter._ensure_execution_device(1)
    assert generator.hgmod.value == 42
    assert adapter._execution_device == 0
    assert adapter.kernels == {"kernel": "old_handle"}
    driver.hgModuleUnload.return_value = 0
    generator.unload(strict=True)
    assert generator.hgmod is None


def test_cold_load_uses_requested_device_and_shares_contexts(monkeypatch, tmp_path):
    driver = Mock()
    current = []
    loaded = []

    def retain(ctx, device):
        ctypes.cast(ctx, ctypes.POINTER(ctypes.c_void_p))[0] = device.value + 10
        return 0

    def load(module, image):
        loaded.append(current[-1])
        ctypes.cast(module, ctypes.POINTER(ctypes.c_void_p))[0] = 42
        return 0

    driver.hgInit.return_value = 0
    driver.hgDeviceGet.return_value = 0
    driver.hgDevicePrimaryCtxRetain.side_effect = retain
    driver.hgCtxSetCurrent.side_effect = lambda ctx: current.append(ctx.value) or 0
    driver.hgModuleLoadData.side_effect = load
    driver.hgModuleUnload.return_value = 0
    monkeypatch.setenv("PPU_SDK", str(tmp_path))
    monkeypatch.setattr(ctypes, "CDLL", lambda path: driver)
    monkeypatch.setattr(libgen, "_hg_driver_lib", None)
    monkeypatch.setattr(libgen, "_hg_primary_contexts", {})
    binary = tmp_path / "kernel.hgbin"
    binary.write_bytes(b"test")
    source = PREDEF_HOST_FUNC_PY.format(function_names="[]", def_args="kernels", kernel_launch_code="pass")
    binary.with_suffix(".py").write_text(source, encoding="utf-8")
    legacy = tmp_path / "legacy.hgbin"
    legacy.write_bytes(b"test")
    legacy.with_suffix(".py").write_text(
        "_hg_primary_contexts = {}\ndef _ensure_hg_device(device):\n    raise AssertionError('private context pool')\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(torch.cuda, "current_device", Mock(side_effect=[1, 0, 1]))
    for path in (binary, binary, legacy):
        generator = libgen.HGRTCLibraryGenerator(Target({"kind": "ppu", "arch": "ppu_15"}))
        generator.load_lib(str(path))
        generator.unload(strict=True)

    assert loaded == [11, 10, 11]
    driver.hgInit.assert_called_once_with(0)
    assert driver.hgDevicePrimaryCtxRetain.call_count == 2


def test_generated_launcher_is_valid_python():
    kernel_launch_code = "_ensure_hg_device(ppu_device)\n" + KERNEL_LAUNCH_FUNC_PY.format(
        "main",
        "ctypes.c_void_p(A.data_ptr())",
        1,
        1,
        1,
        1,
        1,
        1,
        0,
    )
    source = PREDEF_HOST_FUNC_PY.format(
        function_names="['main']",
        def_args="kernels, A, ppu_device=0, stream=0",
        kernel_launch_code=kernel_launch_code,
    )
    assert "_function_names = ['main']" in source
    compile(source, "<hgrtc-launcher>", "exec")


class _FakeTensor:
    __c_dlpack_exchange_api__ = object()

    def __init__(self, device):
        self.device = torch.device(device)


def _mock_ppu_torch_execution(monkeypatch):
    state = {"current": 0, "in_raw_stream": False}
    observed = {"calls": [], "stream": 456}

    @contextmanager
    def device_context(device):
        index = torch.device(device).index
        previous = state["current"]
        state["current"] = index
        try:
            yield
        finally:
            state["current"] = previous

    def current_stream(device):
        observed["stream_device"] = device
        return SimpleNamespace(cuda_stream=observed["stream"])

    @contextmanager
    def raw_stream(device, stream):
        observed["raw_device"] = (device.device_type, device.device_id)
        observed["raw_stream"] = stream
        previous = state["in_raw_stream"]
        state["in_raw_stream"] = True
        try:
            yield
        finally:
            state["in_raw_stream"] = previous

    monkeypatch.setattr(torch, "Tensor", _FakeTensor)
    monkeypatch.setattr(
        TVMFFIKernelAdapter, "get_current_stream_functor", staticmethod(lambda device: lambda: current_stream(device).cuda_stream)
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state["current"])
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(torch.cuda, "device", device_context)
    monkeypatch.setattr(
        tvm_ffi_adapter.runtime,
        "device",
        lambda device_type, device_id: SimpleNamespace(device_type=device_type, device_id=device_id),
    )
    monkeypatch.setattr(tvm_ffi_adapter, "use_raw_stream", raw_stream)
    return state, observed


def _mock_prim_func(monkeypatch, params):
    prim_func = SimpleNamespace(params=params, buffer_map={})
    monkeypatch.setattr(tvm_ffi_adapter, "retrieve_func_from_module", lambda _: prim_func)
    monkeypatch.setattr(tvm_ffi_adapter, "get_host_mapped_params", lambda _: [])


def test_tvm_ffi_ppu_binds_stream_and_restores_device(monkeypatch):
    state, observed = _mock_ppu_torch_execution(monkeypatch)

    def executable(*args):
        observed["calls"].append((state["current"], state["in_raw_stream"], len(args)))

    def torch_dtype():
        return torch.float32

    param = SimpleNamespace(shape=[], dtype=SimpleNamespace(bits=32, lanes=1), torch_dtype=torch_dtype)
    params = [param, param]
    _mock_prim_func(monkeypatch, [])
    adapter = TVMFFIKernelAdapter.__new__(TVMFFIKernelAdapter)
    adapter.params = params
    adapter.result_idx = []
    adapter.ir_module = object()
    adapter.target = Target({"kind": "ppu", "arch": "ppu_15"})
    adapter.dynamic_symbolic_map = {}
    adapter._ffi_callee_allocated_output_abi = False
    adapter._prepare_torch_device = Mock()
    adapter._get_executable = Mock(return_value=executable)

    func = adapter._convert_torch_func()
    inputs = [_FakeTensor("cuda:1"), _FakeTensor("cuda:1")]
    assert func(*inputs) == []

    assert observed["calls"] == [(1, True, 2)]
    assert observed["raw_device"] == (adapter.target.get_target_device_type(), 1)
    assert observed["raw_stream"] == 456
    assert observed["stream_device"] == torch.device("cuda:1")
    assert state == {"current": 0, "in_raw_stream": False}

    # Reusing a binding must read the new stream and switch to the actual input device.
    for index, stream in ((1, 789), (0, 123), (1, 234)):
        observed["stream"] = stream
        inputs = [_FakeTensor(f"cuda:{index}") for _ in range(2)]
        assert func(*inputs) == []
        assert observed["calls"][-1] == (index, True, 2)
        assert observed["raw_device"] == (adapter.target.get_target_device_type(), index)
        assert observed["raw_stream"] == stream
        assert state == {"current": 0, "in_raw_stream": False}


def test_tvm_ffi_ppu_callee_allocated_output_binds_stream_and_restores_device(monkeypatch):
    state, observed = _mock_ppu_torch_execution(monkeypatch)

    def executable(*args):
        observed["calls"].append((state["current"], state["in_raw_stream"], len(args)))
        return "output"

    params = [object(), object()]
    _mock_prim_func(monkeypatch, params)
    adapter = TVMFFIKernelAdapter.__new__(TVMFFIKernelAdapter)
    adapter.params = params
    adapter.result_idx = [1]
    adapter.ir_module = object()
    adapter.target = Target({"kind": "ppu", "arch": "ppu_15"})
    adapter._prepare_torch_device = Mock()
    adapter._get_executable = Mock(return_value=executable)

    func = adapter._convert_ffi_callee_allocated_output_func()
    assert func(_FakeTensor("cuda:1")) == "output"

    assert observed["calls"] == [(1, True, 2)]
    assert observed["raw_device"] == (adapter.target.get_target_device_type(), 1)
    assert observed["raw_stream"] == 456
    assert state == {"current": 0, "in_raw_stream": False}


def test_ppu_device_probe_uses_target_registered_device_type(monkeypatch):
    configs = []

    class FakeTarget:
        def __init__(self, config):
            configs.append(config)

        @staticmethod
        def current():
            return None

        @staticmethod
        def get_target_device_type():
            return 23

    device = Mock(return_value=SimpleNamespace(exist=True, compute_version="8.9"))
    monkeypatch.setattr(hgcc, "Target", FakeTarget)
    monkeypatch.setattr(hgcc.tvm.target, "Target", FakeTarget)
    monkeypatch.setattr(hgcc.tvm, "device", device)

    assert _ppu_device_available()
    assert hgcc.get_target_compute_version() == "1.5"
    assert configs == [{"kind": "ppu", "arch": "ppu_10"}] * 2
    assert device.call_count == 2
    device.assert_called_with(23, 0)


class _FakeHGRTC:
    def __init__(self, failure=None, destroy_result=0):
        self.failure = failure
        self.destroy_result = destroy_result
        self.destroy_calls = 0

    @staticmethod
    def _set_size(pointer, value):
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_size_t))[0] = value

    def hgrtcCreateProgram(self, *args):
        return 0

    def hgrtcCompileProgram(self, *args):
        return 0

    def hgrtcGetProgramLogSize(self, program, size):
        if self.failure == "log_size":
            return 9
        self._set_size(size, 2)
        return 0

    def hgrtcGetProgramLog(self, program, buffer):
        if self.failure == "log":
            return 9
        ctypes.memmove(buffer, b"L\0", 2)
        return 0

    def hgrtcGetHGBINSize(self, program, size):
        if self.failure == "binary_size":
            return 9
        self._set_size(size, 3)
        return 0

    def hgrtcGetHGBIN(self, program, buffer):
        if self.failure == "binary":
            return 9
        ctypes.memmove(buffer, b"abc", 3)
        return 0

    def hgrtcDestroyProgram(self, program):
        self.destroy_calls += 1
        return self.destroy_result

    @staticmethod
    def hgrtcGetErrorString(result):
        return b"fake failure"


def _compile_with_fake_hgrtc(monkeypatch, lib):
    monkeypatch.setattr(hgrtc, "default_compile_options", lambda: [])
    monkeypatch.setattr(hgrtc, "get_hgrtc_arch", lambda target: "ppu0015")
    monkeypatch.setattr(hgrtc, "_get_hgrtc_lib", lambda: lib)
    return hgrtc.compile_ppu("kernel")


def test_hgrtc_uses_independent_binary_size(monkeypatch):
    lib = _FakeHGRTC()
    assert _compile_with_fake_hgrtc(monkeypatch, lib) == b"abc"
    assert lib.destroy_calls == 1


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("log_size", "Failed to get hgrtc program log size"),
        ("log", "Failed to get hgrtc program log"),
        ("binary_size", "Failed to get hgrtc binary size"),
        ("binary", "Failed to get hgrtc binary"),
    ],
)
def test_hgrtc_checks_extraction_status(monkeypatch, failure, message):
    lib = _FakeHGRTC(failure=failure)
    with pytest.raises(RuntimeError, match=message):
        _compile_with_fake_hgrtc(monkeypatch, lib)
    assert lib.destroy_calls == 1


def test_hgrtc_destroy_failure_does_not_hide_binary(monkeypatch):
    lib = _FakeHGRTC(destroy_result=9)
    with pytest.warns(RuntimeWarning, match="Failed to destroy hgrtc program"):
        assert _compile_with_fake_hgrtc(monkeypatch, lib) == b"abc"
