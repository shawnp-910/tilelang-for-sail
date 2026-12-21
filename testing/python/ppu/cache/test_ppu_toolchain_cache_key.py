"""Kernel cache keys carry the PPU compiler's identity (upstream #4511).

tilelang/ppu/backend.py declares `BackendModule(toolchain_stamp=...)`, so the
cache key includes the stamp of the compiler that builds the device code. The
compiler follows the launcher: the cython launcher links with the hgcc binary;
tvm_ffi and hgrtc honor `tl.ppu_compiler` (default: hgcc).
"""

import pytest

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.cache import _resolve_cache_dispatch
from tilelang.contrib import hgcc, hgrtc
from tilelang.jit.adapter.hgrtc import is_hgrtc_available
from tilelang.ppu import backend as ppu_backend
from tilelang.ppu.pass_config import PassConfigKey
from tilelang.transform.pass_config import normalize_pass_configs

requires_hgrtc = pytest.mark.skipif(not is_hgrtc_available(), reason="PPU SDK is required for hgrtc")

# (launcher, tl.ppu_compiler or None, compiler module whose stamp the key must carry)
TOOLCHAINS = [
    ("tvm_ffi", None, "hgcc"),
    ("tvm_ffi", "hgrtc", "hgrtc"),
    ("cython", None, "hgcc"),
    ("cython", "hgrtc", "hgcc"),
    ("hgrtc", None, "hgcc"),
    ("hgrtc", "hgrtc", "hgrtc"),
]
MODULES = {"hgcc": hgcc, "hgrtc": hgrtc}


def _toolchain_params():
    return [pytest.param(*combo, marks=requires_hgrtc) if "hgrtc" in combo else combo for combo in TOOLCHAINS]


def _pass_configs(compiler):
    return {} if compiler is None else {PassConfigKey.TL_PPU_COMPILER: compiler}


@T.prim_func
def _add(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32"), C: T.Tensor((128,), "float32")):
    with T.Kernel(1, threads=128):
        for i in T.Parallel(128):
            C[i] = A[i] + B[i]


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    """Compile through the kernel cache, in a directory of this test's own."""
    from tilelang.env import CacheState, env

    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(env, "TILELANG_DISABLE_CACHE", "0")
    monkeypatch.setattr(CacheState, "_enabled", True)


@pytest.mark.parametrize("launcher, compiler, expected", _toolchain_params())
def test_ppu_toolchain_stamp_follows_dispatch(launcher, compiler, expected):
    stamp = ppu_backend.BACKEND.get_toolchain_stamp(launcher, normalize_pass_configs(_pass_configs(compiler)))
    assert stamp == MODULES[expected].toolchain_stamp()


def test_ppu_toolchain_stamp_rejects_unknown_compiler():
    with pytest.raises(ValueError, match="Unsupported PPU compiler"):
        ppu_backend.BACKEND.get_toolchain_stamp("tvm_ffi", normalize_pass_configs({PassConfigKey.TL_PPU_COMPILER: "nvcc"}))


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("launcher, compiler, expected", _toolchain_params())
def test_full_kernel_cache_tracks_ppu_compiler(isolated_cache, monkeypatch, launcher, compiler, expected):
    pass_configs = _pass_configs(compiler)
    first = tilelang.compile(_add, target="ppu", execution_backend=launcher, pass_configs=pass_configs)
    cache, context, _ = _resolve_cache_dispatch("ppu", None, launcher, False)
    cache._memory_cache.clear()

    def lookup():
        return cache.lookup(
            func=_add,
            out_idx=None,
            backend_context=context,
            pass_configs=normalize_pass_configs(pass_configs),
            compile_flags=None,
        )

    key, hit = lookup()
    assert key == first._tilelang_cache_key
    assert hit is not None and hit.artifact is None
    # A version change of the selected compiler must skip the restored memory entry.
    if expected == "hgcc":
        monkeypatch.setattr(hgcc, "get_hgcc_version", lambda: "99.0")
    else:
        monkeypatch.setattr(hgrtc, "get_hgrtc_version", lambda: (99, 0))
    next_key, hit = lookup()
    assert next_key != key
    assert hit is None


@tilelang.testing.requires_ppu
@requires_hgrtc
def test_ppu_compiler_choice_yields_distinct_cache_keys(isolated_cache):
    keys = {}
    for launcher, compiler, _ in TOOLCHAINS:
        kernel = tilelang.compile(_add, target="ppu", execution_backend=launcher, pass_configs=_pass_configs(compiler))
        # The key the compile stored the kernel under.
        keys[(launcher, compiler)] = kernel._tilelang_cache_key
    assert len(set(keys.values())) == len(TOOLCHAINS), keys


if __name__ == "__main__":
    tilelang.testing.main()
