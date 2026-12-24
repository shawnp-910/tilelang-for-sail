# PPU variant of testing/python/language/test_tilelang_language_sync_threads.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  2 case(s) measured green on both boards.
import tilelang
import tilelang.testing
from tilelang.ppu import language as T


def _compile_ppu(func):
    with tilelang.testing.without_kernel_cache():
        return tilelang.compile(func, target="ppu", execution_backend="tvm_ffi")


@tilelang.testing.requires_ppu
def test_sync_threads_with_variable_barrier_id():
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=256) as (bx,):
            barrier_id = T.int32(1)
            T.sync_threads(barrier_id)
            T.sync_threads(barrier_id, 128)

    kernel = _compile_ppu(kernel)
    src = kernel.get_kernel_source()
    assert "tl::__sync_thread_partial(" in src, src


@tilelang.testing.requires_ppu
def test_sync_threads_with_computed_barrier_id():
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=256) as (bx,):
            tx = T.launch_thread("threadIdx.x", 256)
            barrier_id = tx % 4
            T.sync_threads(barrier_id, 256)

    kernel = _compile_ppu(kernel)
    src = kernel.get_kernel_source()
    assert "tl::__sync_thread_partial(" in src, src


if __name__ == "__main__":
    tilelang.testing.main()
