"""PPU mirror of the named-barrier and partial-thread-range cases of
testing/python/language/test_tilelang_language_reduce.py.

Only the dialect import, the device gate and the target construction differ from upstream."""

import tilelang
import tilelang as tl
import tilelang.ppu.language as T
import tilelang.testing
import pytest
import torch
from tilelang import tvm


def _make_offset_thread_reduce_kernel(keepdim=False, clear=True, batch=1):
    """Reduction whose participating threads occupy a non-zero thread range,
    i.e. tx in [32, 96) of a 128-thread block."""

    @tilelang.jit(
        out_idx=1,
        target="ppu",
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
    )
    def make_kernel():
        thread_offset = 32
        fragment_threads = 64
        rows = 2
        width = 512
        vector_size = 8
        sum_shape = (rows, 1) if keepdim else (rows,)

        @T.prim_func
        def offset_thread_reduce(
            x: T.Tensor((rows, width), "float32"),
            out: T.Tensor((rows, width), "float32"),
        ) -> None:
            with T.Kernel(1, threads=128):
                x_frag = T.alloc_fragment((rows, width), "float32")
                sum_frag = T.alloc_fragment(sum_shape, "float32")
                T.annotate_layout(
                    {
                        x_frag: T.Fragment(
                            x_frag.shape,
                            forward_fn=lambda i, j: (
                                thread_offset + j // vector_size,
                                i * vector_size + j % vector_size,
                            ),
                        ),
                        sum_frag: T.Fragment(
                            (rows,),
                            forward_fn=lambda i, rep: (thread_offset + rep, i),
                            replicate=fragment_threads,
                        ).reshape(sum_shape),
                    }
                )
                for i, j in T.Parallel(rows, width):
                    x_frag[i, j] = x[i, j]
                if not clear:
                    T.fill(sum_frag, 1)
                T.reduce_sum(x_frag, sum_frag, dim=1, clear=clear, batch=batch)
                for i, j in T.Parallel(rows, width):
                    if keepdim:
                        out[i, j] = x_frag[i, j] / sum_frag[i, 0]
                    else:
                        out[i, j] = x_frag[i, j] / sum_frag[i]

        return offset_thread_reduce

    return make_kernel()


def _make_warp_misaligned_base_reduce_kernel():
    """Partial reduction whose participating range base is not warp-aligned,
    i.e. tx in [16, 80). The shfl_xor_sync full-mask butterfly is only defined
    when every participating warp is fully covered, so lowering must reject it."""

    @tilelang.jit(
        out_idx=1,
        target="ppu",
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
    )
    def make_kernel():
        @T.prim_func
        def warp_misaligned_base_reduce(
            x: T.Tensor((1, 512), "float32"),
            out: T.Tensor((1,), "float32"),
        ) -> None:
            with T.Kernel(1, threads=128):
                x_frag = T.alloc_fragment((1, 512), "float32")
                sum_frag = T.alloc_fragment((1,), "float32")
                T.annotate_layout(
                    {
                        x_frag: T.Fragment(
                            x_frag.shape,
                            forward_fn=lambda i, j: (16 + j // 8, j % 8),
                        ),
                        sum_frag: T.Fragment(
                            sum_frag.shape,
                            forward_fn=lambda i, rep: (16 + rep, 0),
                            replicate=64,
                        ),
                    }
                )
                for i, j in T.Parallel(1, 512):
                    x_frag[i, j] = x[i, j]
                T.reduce_sum(x_frag, sum_frag, dim=1)
                for i in T.Parallel(1):
                    out[i] = sum_frag[i]

        return warp_misaligned_base_reduce

    return make_kernel()


def _make_large_unused_reduce_dimension_kernel():
    rows = 16385
    width = 512
    vector_size = 8

    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=128):
            src = T.alloc_fragment((rows, width), T.float32)
            dst = T.alloc_fragment((rows,), T.float32)
            T.annotate_layout(
                {
                    src: T.Fragment(
                        src.shape,
                        forward_fn=lambda i, j: (
                            j // vector_size,
                            i * vector_size + j % vector_size,
                        ),
                    ),
                    dst: T.Fragment(
                        dst.shape,
                        forward_fn=lambda i, rep: (rep, i),
                        replicate=64,
                    ),
                }
            )
            T.fill(src, 1.0)
            T.reduce_sum(src, dst, dim=1)

    return kernel


def _make_sm80_batch_reduce_kernel():
    @T.prim_func
    def kernel(
        A: T.Tensor((128, 64), T.float32),
        B: T.Tensor((128,), T.float32),
    ):
        with T.Kernel(1, threads=256):
            src = T.alloc_shared((128, 64), T.float32)
            dst = T.alloc_fragment((128,), T.float32)
            T.copy(A, src, disable_tma=True)
            T.reduce_sum(src, dst, dim=1, batch=4)
            T.copy(dst, B)

    return kernel


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "keepdim,clear,batch",
    [(False, True, 1), (True, True, 1), (True, False, 1), (False, True, 2)],
)
def test_reduce_partial_thread_barrier_offset_thread_range(keepdim, clear, batch):
    torch.manual_seed(3)
    x = torch.rand((2, 512), dtype=torch.float32, device="cuda")
    out = _make_offset_thread_reduce_kernel(keepdim=keepdim, clear=clear, batch=batch)(x)
    torch.cuda.synchronize()
    torch.testing.assert_close(
        out,
        x / (x.sum(dim=1, keepdim=True) + (0 if clear else 1)),
        rtol=1e-5,
        atol=1e-6,
    )


@tilelang.testing.requires_ppu
def test_reduce_partial_thread_barrier_ignores_large_unused_layout_dimension():
    """Barrier resolution enumerates CTA threads, not layout coordinates."""
    target = {"kind": "ppu", "arch": "ppu_10"}
    with tvm.transform.PassContext(), tvm.target.Target(target):
        artifact = tilelang.lower(_make_large_unused_reduce_dimension_kernel(), target=target)
    assert "tl::NamedBarrier<64>" in artifact.kernel_source


@tilelang.testing.requires_ppu
def test_sm80_batch_reduce_uses_named_barrier():
    target = {"kind": "ppu", "arch": "ppu_10"}
    with tvm.transform.PassContext(), tvm.target.Target(target):
        artifact = tilelang.lower(_make_sm80_batch_reduce_kernel(), target=target)
    assert "NamedBarrier<" in artifact.kernel_source
    assert "tl::SyncThreadsBarrier" not in artifact.kernel_source


@tilelang.testing.requires_ppu
def test_reduce_partial_thread_barrier_rejects_warp_misaligned_base():
    """A participating range whose base is not warp-aligned ([16, 80)) would
    leave partially-covered warps, making the full-mask shfl_xor_sync butterfly
    undefined. Lowering must reject it."""
    with pytest.raises(Exception, match="warp-aligned participating thread range"):
        _make_warp_misaligned_base_reduce_kernel()


_COMPILE_FLAGS = {
    tl.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tl.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
}


def _make_finalize_reducer_kernel(block_M, block_N, dtype, op, batch):
    @T.prim_func
    def kernel(A: T.Tensor((block_M, block_N), dtype), B: T.Tensor((block_M,), dtype)):
        with T.Kernel(1, threads=256):
            o_reducer = T.alloc_reducer(block_M, dtype, op=op, replication="all")
            T.clear(o_reducer)
            A_smem = T.alloc_shared((block_M, block_N), dtype)
            T.copy(A, A_smem)
            A_frag = T.alloc_fragment((block_M, block_N), dtype)
            T.copy(A_smem, A_frag)
            for i, j in T.Parallel(block_M, block_N):
                if op == "sum":
                    o_reducer[i] += A_frag[i, j]
                elif op == "max":
                    o_reducer[i] = T.max(o_reducer[i], A_frag[i, j])
                else:
                    o_reducer[i] = T.min(o_reducer[i], A_frag[i, j])
            T.finalize_reducer(o_reducer, batch=batch)
            T.copy(o_reducer, B)

    return kernel


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("batch", [1, 4])
def test_finalize_reducer_sm80_uses_named_barrier(batch):
    target = {"kind": "ppu", "arch": "ppu_10"}
    with tvm.transform.PassContext(config=_COMPILE_FLAGS), tvm.target.Target(target):
        artifact = tilelang.lower(
            _make_finalize_reducer_kernel(128, 64, T.float32, "sum", batch),
            target=target,
        )
    assert "NamedBarrier<" in artifact.kernel_source
    assert "tl::SyncThreadsBarrier" not in artifact.kernel_source
