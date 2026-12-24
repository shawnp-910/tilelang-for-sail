# Test Plan: Disk Cache Verification using PostProc Callback
#
# Purpose: Reliably test disk cache in CI by using postproc callbacks to detect
#          whether compilation actually happened or cache was used.
#
# Strategy:
# - postproc is ONLY called during codegen (cache miss)
# - postproc is NOT called when loading from cache (cache hit)
# - Use a counter in postproc to distinguish these cases
#
# CI Safety:
# - Use isolated cache/tmp directories per test (pytest tmp_path)
# - Use unique kernel identifiers (UUID + global_symbol) to avoid collisions
# - Clear memory cache between passes to force disk I/O
# - os.replace() requires source and dest on same filesystem (atomic rename)
#
# Technical Details:
# - Cache key is based on func.script(show_meta=True) hash
# - Python comments do NOT affect cache key (not in TIR)
# - Must use .with_attr("global_symbol", ...) to create unique cache keys

# PPU variant of testing/python/cache/test_tilelang_kernel_cache.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  1 case(s) measured green on both boards.
import tilelang
import tilelang.testing
import tilelang.ppu.language as T
import uuid
from pathlib import Path
from tilelang.env import env
from tilelang.cache import _dispatch_map


@tilelang.testing.requires_ppu
def test_tvm_ffi_export_library_after_disk_cache_hit(tmp_path, monkeypatch):
    cache_dir = tmp_path / "tilelang_cache"
    cache_dir.mkdir()
    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(cache_dir))

    cache = _dispatch_map["tvm_ffi"]
    cache._memory_cache.clear()

    @T.prim_func
    def vector_add(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
    ):
        with T.Kernel(128, threads=128) as i:
            B[i] = A[i] + 1.0

    kernel_func = vector_add.with_attr("global_symbol", f"export_library_{uuid.uuid4().hex[:8]}")
    cold_kernel = tilelang.compile(kernel_func, out_idx=[1], execution_backend="tvm_ffi")
    cold_library = tmp_path / "cold.so"
    cold_kernel.export_library(str(cold_library))

    cache._memory_cache.clear()
    cached_kernel = tilelang.compile(kernel_func, out_idx=[1], execution_backend="tvm_ffi")
    cached_library = tmp_path / "cached.so"
    cached_kernel.export_library(str(cached_library))

    assert cold_library.is_file()
    assert cached_kernel.artifact is None
    assert cached_library.read_bytes() == Path(cached_kernel.adapter.libpath).read_bytes()
    assert tilelang.tvm.runtime.load_module(str(cached_library)) is not None


if __name__ == "__main__":
    tilelang.testing.main()
