from __future__ import annotations

import pytest

import tilelang
from tilelang import tvm
from tilelang.backend import get_backend
from tvm.target import Target
import tilelang.backend.target as target_registry
from tilelang.backend.target import (
    auto_detect_target,
    determine_target,
    list_target_detectors,
    register_target_detector,
)


def test_tilelang_does_not_export_target_wrapper():
    assert not hasattr(tilelang, "Target")


def test_default_target_env_accepts_json_string(monkeypatch):
    monkeypatch.setenv("TILELANG_DEFAULT_TARGET", '{"kind": "cuda", "arch": "sm_100f", "code": ["sm_100a", "sm_103a"]}')

    assert tilelang.env.get_default_target() == {
        "kind": "cuda",
        "arch": "sm_100f",
        "code": ["sm_100a", "sm_103a"],
    }


def test_default_target_env_rejects_unquoted_json_keys(monkeypatch):
    monkeypatch.setenv("TILELANG_DEFAULT_TARGET", '{kind: "cuda", arch: "sm_100f"}')

    with pytest.raises(ValueError, match="Use JSON syntax"):
        tilelang.env.get_default_target()


def test_default_target_env_keeps_plain_string(monkeypatch):
    monkeypatch.setenv("TILELANG_DEFAULT_TARGET", "cuda")

    assert tilelang.env.get_default_target() == "cuda"


def test_bare_cuda_target_uses_detected_exact_arch(monkeypatch):
    from tilelang.cuda import target as cuda_target

    monkeypatch.setattr(cuda_target, "_detect_torch_cuda_arch", lambda: "sm_90a")

    target = determine_target("cuda", return_object=True)

    assert isinstance(target, Target)
    assert target.kind.name == "cuda"
    assert str(target.attrs["arch"]) == "sm_90a"


def test_cuda_target_code_attr_survives_target_normalization():
    target = determine_target(
        {"kind": "cuda", "arch": "sm_100f", "code": ["sm_100a", "sm_103a"]},
        return_object=True,
    )

    assert isinstance(target, Target)
    assert target.kind.name == "cuda"
    assert str(target.attrs["arch"]) == "sm_100f"
    assert list(target.attrs["code"]) == ["sm_100a", "sm_103a"]
    assert list(target.export()["code"]) == ["sm_100a", "sm_103a"]


def test_cuda_target_code_attr_rejects_string_code():
    with pytest.raises(AssertionError, match="valid target config dict"):
        determine_target({"kind": "cuda", "arch": "sm_100f", "code": "sm_100a"}, return_object=True)


def test_cuda_target_rejects_compute_arch():
    with pytest.raises(AssertionError, match="valid target config dict"):
        determine_target({"kind": "cuda", "arch": "compute_90"}, return_object=True)


def test_auto_target_uses_registered_detectors():
    name = "unit-auto-target"
    old_detectors = dict(target_registry._TARGET_DETECTORS)
    try:
        target_registry._TARGET_DETECTORS.clear()
        register_target_detector(name, lambda: Target({"kind": "llvm", "mcpu": "native"}), override=True)

        target = auto_detect_target()

        assert isinstance(target, Target)
        assert target.kind.name == "llvm"
        assert str(target.attrs["mcpu"]) == "native"
        assert name in list_target_detectors()
    finally:
        target_registry._TARGET_DETECTORS.clear()
        target_registry._TARGET_DETECTORS.update(old_detectors)


def test_auto_target_detector_falls_through_none_result():
    first_name = "unit-auto-none"
    second_name = "unit-auto-fallback"
    old_detectors = dict(target_registry._TARGET_DETECTORS)
    try:
        target_registry._TARGET_DETECTORS.clear()
        register_target_detector(first_name, lambda: None, override=True)
        register_target_detector(second_name, lambda: "llvm", override=True)

        assert auto_detect_target() == "llvm"
        assert list_target_detectors() == (first_name, second_name)
    finally:
        target_registry._TARGET_DETECTORS.clear()
        target_registry._TARGET_DETECTORS.update(old_detectors)


def test_auto_target_preserves_registration_order_with_ppu_detector():
    old_detectors = dict(target_registry._TARGET_DETECTORS)
    try:
        target_registry._TARGET_DETECTORS.clear()
        register_target_detector("unit-first", lambda: "llvm", override=True)
        register_target_detector("ppu", lambda: "ppu", override=True)

        assert auto_detect_target() == "llvm"
    finally:
        target_registry._TARGET_DETECTORS.clear()
        target_registry._TARGET_DETECTORS.update(old_detectors)


def test_auto_target_detector_priority_and_fallback(monkeypatch):
    monkeypatch.setattr(target_registry, "_TARGET_DETECTORS", {})

    def unavailable():
        raise RuntimeError("device unavailable")

    register_target_detector("fallback", lambda: "llvm")
    register_target_detector("first", lambda: "cuda", priority=10)
    register_target_detector("second", lambda: "metal", priority=10)
    assert auto_detect_target() == "cuda"

    register_target_detector("first", unavailable, priority=10, override=True)
    assert auto_detect_target() == "metal"

    register_target_detector("second", lambda: None, priority=10, override=True)
    assert auto_detect_target() == "llvm"


def test_auto_target_prefers_available_ppu_over_cuda(monkeypatch):
    import torch

    from tilelang.cuda import target as cuda_target
    from tilelang.ppu import target as ppu_target

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda_target, "check_cuda_availability", lambda: True)
    monkeypatch.setattr(cuda_target, "_detect_torch_cuda_arch", lambda: "sm_89")
    monkeypatch.setattr(ppu_target, "check_ppu_availability", lambda: True)
    monkeypatch.setattr(ppu_target, "_detect_ppu_arch", lambda: "ppu_15")

    assert auto_detect_target().kind.name == "ppu"
    assert determine_target("cuda", return_object=True).kind.name == "cuda"
    monkeypatch.setattr(ppu_target, "check_ppu_availability", lambda: False)
    assert auto_detect_target().kind.name == "cuda"


@pytest.mark.parametrize("arch", ["ppu_15", "ppu0015"])
def test_ppu_normalization_preserves_target_metadata(arch):
    target = Target(
        {
            "kind": "ppu",
            "arch": arch,
            "keys": ["ppu", "custom"],
            "tag": "custom_ppu",
            "host": {"kind": "llvm", "mtriple": "aarch64-linux-gnu"},
        }
    )
    normalized = determine_target(target, return_object=True)
    assert normalized.attrs["arch"] == "ppu_15"
    assert list(normalized.keys) == list(target.keys)
    assert normalized.tag == target.tag
    assert normalized.host.attrs["mtriple"] == "aarch64-linux-gnu"


@pytest.mark.parametrize(
    "alias,canonical,version",
    [
        ("ppu_10", "ppu_10", "1.0"),
        ("ppu001", "ppu_10", "1.0"),
        ("ppu_15", "ppu_15", "1.5"),
        ("ppu0015", "ppu_15", "1.5"),
        ("ppu_10f", "ppu_10", "1.0"),
        ("ppu_15a", "ppu_15", "1.5"),
    ],
)
def test_ppu_arch_aliases_are_normalized(alias, canonical, version):
    from tilelang.contrib import hgcc

    for target in ({"kind": "ppu", "arch": alias}, Target({"kind": "ppu", "arch": alias})):
        normalized = determine_target(target, return_object=True)
        assert normalized.kind.name == "ppu"
        assert normalized.attrs["arch"] == canonical
        assert hgcc.get_target_compute_version(normalized) == version


@pytest.mark.parametrize("arch,expected", [("ppu_10", False), ("ppu_15", True)])
def test_ppu_mbarrier_capability_matches_arch(arch, expected):
    from tilelang.contrib import hgcc

    assert hgcc.have_mbarrier(Target({"kind": "ppu", "arch": arch})) is expected


@pytest.mark.parametrize("arch", ["ppu_10", "ppu_15"])
def test_ppu_async_copy_capability_uses_registered_target(arch):
    has_async_copy = tvm.ffi.get_global_func("tl.TargetHasAsyncCopy")
    assert has_async_copy(Target({"kind": "ppu", "arch": arch}))
    assert not has_async_copy(Target("llvm"))


def test_backend_module_resolves_execution_policy():
    backend = get_backend("cpu")
    c_target = Target("c")
    llvm_target = Target("llvm")

    assert backend.allowed_execution_backends(c_target) == ("cython", "tvm_ffi")
    assert backend.allowed_execution_backends(llvm_target) == ("tvm_ffi",)
    assert backend.resolve_execution_backend("auto", c_target).name == "cython"
    assert backend.resolve_execution_backend("auto", llvm_target).name == "tvm_ffi"


def test_execution_backend_registry_rejects_invalid_backend():
    target = Target("llvm")
    backend = get_backend("cpu")

    with pytest.raises(ValueError, match="Invalid execution backend"):
        backend.resolve_execution_backend("nvrtc", target)


def test_execution_backend_registry_rejects_removed_dlpack_backend():
    target = Target("llvm")
    backend = get_backend("cpu")

    with pytest.raises(ValueError, match="Invalid execution backend 'dlpack'"):
        backend.resolve_execution_backend("dlpack", target)
