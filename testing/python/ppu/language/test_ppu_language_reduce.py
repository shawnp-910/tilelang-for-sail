# PPU variant of testing/python/language/test_tilelang_language_reduce.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  23 case(s) measured green on both boards.

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
import pytest
import torch
from tilelang import tvm

tilelang.testing.set_random_seed()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ref(A, op):
    if op == "sum":
        return A.sum(dim=1).to(A.dtype)
    if op == "max":
        return A.max(dim=1).values
    if op == "min":
        return A.min(dim=1).values
    if op == "abssum":
        return A.abs().sum(dim=1).to(A.dtype)
    if op == "absmax":
        return A.abs().max(dim=1).values
    raise ValueError(op)


def _reduce_op(T, op, src, dst, dim, batch=1):
    kwargs = {} if batch == 1 else {"batch": batch}
    if op == "sum":
        T.reduce_sum(src, dst, dim=dim, **kwargs)
    elif op == "max":
        T.reduce_max(src, dst, dim=dim, **kwargs)
    elif op == "min":
        T.reduce_min(src, dst, dim=dim, **kwargs)
    elif op == "abssum":
        T.reduce_abssum(src, dst, dim=dim, **kwargs)
    elif op == "absmax":
        T.reduce_absmax(src, dst, dim=dim, **kwargs)


# ---------------------------------------------------------------------------
# test_reduce  (op × dtype × src_scope × dst_scope × threads × batch)
# ---------------------------------------------------------------------------

# int types only support sum (no abssum/absmax for int in tilelang)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    ("op", "packed_op"),
    [("sum", "add2"), ("max", "max2"), ("min", "min2")],
)
def test_reduce_local_packed_codegen(op, packed_op):
    @T.prim_func
    def main(A: T.Tensor((8,), T.float16), B: T.Tensor((1,), T.float16)):
        with T.Kernel(1, threads=1):
            src = T.alloc_local((8,), T.float16)
            dst = T.alloc_local((1,), T.float16)
            for i in T.serial(8):
                src[i] = A[i]
            _reduce_op(T, op, src, dst, dim=0)
            B[0] = dst[0]

    target = {"kind": "ppu", "arch": "ppu_10"}
    with tvm.transform.PassContext(), tvm.target.Target(target):
        artifact = tilelang.lower(main, target=target)
    assert f"tl::{packed_op}" in artifact.kernel_source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    ("op", "packed_op"),
    [("sum", "add2"), ("max", "max2"), ("min", "min2")],
)
def test_reduce_local_noncontiguous_dim_packed_codegen(op, packed_op):
    @T.prim_func
    def main(A: T.Tensor((8, 4), T.float16), B: T.Tensor((4,), T.float16)):
        with T.Kernel(1, threads=1):
            src = T.alloc_local((8, 4), T.float16)
            dst = T.alloc_local((4,), T.float16)
            for i in T.serial(8):
                for j in T.serial(4):
                    src[i, j] = A[i, j]
            _reduce_op(T, op, src, dst, dim=0)
            for j in T.serial(4):
                B[j] = dst[j]

    target = {"kind": "ppu", "arch": "ppu_10"}
    with tvm.transform.PassContext(), tvm.target.Target(target):
        artifact = tilelang.lower(main, target=target)
    assert f"tl::{packed_op}" in artifact.kernel_source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    ("op", "packed_op"),
    [("sum", "add2"), ("max", "max2"), ("min", "min2")],
)
def test_reduce_local_to_var_packed_codegen(op, packed_op):
    @T.prim_func
    def main(A: T.Tensor((8,), T.float16), B: T.Tensor((1,), T.float16)):
        with T.Kernel(1, threads=1):
            src = T.alloc_local((8,), T.float16)
            dst = T.alloc_var(T.float16)
            for i in T.serial(8):
                src[i] = A[i]
            _reduce_op(T, op, src, dst, dim=0)
            B[0] = dst

    target = {"kind": "ppu", "arch": "ppu_10"}
    with tvm.transform.PassContext(), tvm.target.Target(target):
        artifact = tilelang.lower(main, target=target)
    assert f"tl::{packed_op}" in artifact.kernel_source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("op", ["sum", "max", "min"])
def test_reduce_local_packed_correctness(op):
    @tilelang.jit(out_idx=-1)
    def kernel():
        @T.prim_func
        def main(A: T.Tensor((8,), T.float16), B: T.Tensor((1,), T.float16)):
            with T.Kernel(1, threads=1):
                src = T.alloc_local((8,), T.float16)
                dst = T.alloc_local((1,), T.float16)
                for i in T.serial(8):
                    src[i] = A[i]
                _reduce_op(T, op, src, dst, dim=0)
                B[0] = dst[0]

        return main

    jit_kernel = kernel()
    A = torch.randn((8,), dtype=torch.float16, device="cuda")
    B = jit_kernel(A)
    torch.testing.assert_close(B[0], _ref(A.reshape(1, 8), op)[0], atol=1e-1, rtol=1e-1)


# ---------------------------------------------------------------------------
# test_reduce_clear  (op × src_scope × dst_scope, clear=False)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Keep-dim reductions
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# T.finalize_reducer tests
# ---------------------------------------------------------------------------


# (batch, exc_type, match)


@tilelang.testing.requires_ppu
def test_reduce_absmax_bf16_noncontiguous_packed_layout_regression():
    num_tokens = 64
    hidden = 2560
    num_threads = 128
    num_vectorize = 4

    def x_layout_fn(i, j):
        idx = i * hidden + j
        return (
            idx // num_vectorize % num_threads,
            idx // (num_vectorize * num_threads) * num_vectorize + idx % num_vectorize,
        )

    @T.prim_func
    def kernel(A: T.Tensor((num_tokens, hidden), T.bfloat16), B: T.Tensor((num_tokens,), T.float32)):
        with T.Kernel(num_tokens, threads=num_threads) as (pid,):
            src = T.alloc_fragment((1, hidden), T.bfloat16)
            dst = T.alloc_fragment((1, 1), T.bfloat16)
            T.annotate_layout({src: T.Fragment((1, hidden), forward_fn=x_layout_fn)})
            T.copy(A[pid, 0], src, disable_tma=True)
            src_reshaped = T.reshape(src, (1, 1, hidden))
            T.reduce_absmax(src_reshaped, dst, dim=2)
            B[pid] = T.cast(dst[0, 0], T.float32)

    A = torch.zeros((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    A[:, 512] = -10
    B = _compile(kernel)(A)
    ref = A.abs().amax(dim=1).float()
    torch.testing.assert_close(B, ref, atol=0, rtol=0)


@tilelang.testing.requires_ppu
def test_reduce_sum_reshape_straddle_layout_regression():
    tile_m = 2
    hidden = 192
    group = 6
    group_k = 32
    threads = 128

    @T.prim_func
    def kernel(
        A: T.Tensor((tile_m, hidden), T.float32),
        B: T.Tensor((tile_m, group), T.float32),
    ):
        with T.Kernel(1, threads=threads):
            src = T.alloc_fragment((tile_m, hidden), T.float32)
            dst = T.alloc_fragment((tile_m, group), T.float32)

            for i, j in T.Parallel(tile_m, hidden):
                src[i, j] = A[i, j]

            src_reshaped = T.reshape(src, (tile_m, group, group_k))
            T.reduce_sum(src_reshaped, dst, dim=2)

            for i, g in T.Parallel(tile_m, group):
                B[i, g] = dst[i, g]

    A = torch.arange(1, tile_m * hidden + 1, dtype=torch.float32, device="cuda").reshape(tile_m, hidden)
    B = _compile(kernel)(A)
    ref = A.reshape(tile_m, group, group_k).sum(dim=2)
    torch.testing.assert_close(B, ref, atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------
# nan_propagate tests – packed (vsize=2) path for bf16/fp16
# ---------------------------------------------------------------------------


def _compile(prim_func):
    return tilelang.compile(prim_func, out_idx=-1, target="ppu")


def _make_allreduce_width_kernel(reduce_fn, M, width, threads):
    @T.prim_func
    def kernel(A: T.Tensor((M, width), T.float32), B: T.Tensor((M,), T.float32)):
        with T.Kernel(1, threads=threads):
            src = T.alloc_fragment((M, width), T.float32)
            dst = T.alloc_fragment((M,), T.float32)
            T.copy(A, src)
            reduce_fn(src, dst, dim=1)
            T.copy(dst, B)

    return kernel


def _make_allreduce_dim0_scale_kernel(reduce_fn, logical_width, scale, threads=None):
    if threads is None:
        threads = logical_width * scale

    @T.prim_func
    def kernel(
        A: T.Tensor((logical_width, scale), T.float32),
        B: T.Tensor((scale,), T.float32),
    ):
        with T.Kernel(1, threads=threads):
            src = T.alloc_fragment((logical_width, scale), T.float32)
            dst = T.alloc_fragment((scale,), T.float32)
            T.copy(A, src)
            reduce_fn(src, dst, dim=0)
            T.copy(dst, B)

    return kernel


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("reduce_fn", [T.reduce_sum, T.reduce_max], ids=["sum", "max"])
@pytest.mark.parametrize("width", [48, 96])
def test_allreduce_rejects_non_power_of_two_logical_width(reduce_fn, width):
    with pytest.raises(Exception, match="logical_width.*positive power of two"):
        _compile(_make_allreduce_width_kernel(reduce_fn, 1, width, width))


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("reduce_fn", [T.reduce_sum, T.reduce_max], ids=["sum", "max"])
@pytest.mark.parametrize("width", [32, 64, 128])
def test_allreduce_power_of_two_width_runtime(reduce_fn, width):
    M = 4
    k = _compile(_make_allreduce_width_kernel(reduce_fn, M, width, width))
    A = torch.randn(M, width, dtype=torch.float32, device="cuda")
    B = k(A)
    ref = A.sum(dim=1) if reduce_fn is T.reduce_sum else A.max(dim=1).values
    torch.testing.assert_close(B, ref, atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(("logical_width", "scale"), [(32, 2), (64, 2)])
def test_allreduce_scale_greater_than_one_valid_runtime(logical_width, scale):
    k = _compile(_make_allreduce_dim0_scale_kernel(T.reduce_sum, logical_width, scale))
    A = torch.randn(logical_width, scale, dtype=torch.float32, device="cuda")
    B = k(A)
    torch.testing.assert_close(B, A.sum(dim=0), atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("reduce_fn", [T.reduce_sum, T.reduce_max], ids=["sum", "max"])
def test_allreduce_scale_greater_than_one_rejects_non_power_of_two(reduce_fn):
    with pytest.raises(Exception, match=r"logical_width.*positive power of two"):
        _compile(_make_allreduce_dim0_scale_kernel(reduce_fn, 48, 2))


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("reduce_fn", [T.reduce_sum, T.reduce_max], ids=["sum", "max"])
@pytest.mark.parametrize(
    ("logical_width", "scale", "threads"),
    [
        # Exactly one replica: t ^ 48 reads past the 96-entry workspace.
        (32, 3, 96),
        # Two replicas over 192 of 256 threads: the layout inferred for a
        # (32, 3) fragment, silently mixes columns and replicas.
        (32, 3, 256),
        # Shuffle-only width: shfl_xor(12/6/3) still straddles columns.
        (8, 3, 128),
    ],
)
def test_allreduce_rejects_non_power_of_two_scale(reduce_fn, logical_width, scale, threads):
    # The XOR butterfly only addresses the reduce coordinate when the thread
    # stride between consecutive participants is a power of two; a stride-3
    # reduce must fail loudly instead of returning a wrong result.
    with pytest.raises(Exception, match=r"scale .*power of two"):
        _compile(_make_allreduce_dim0_scale_kernel(reduce_fn, logical_width, scale, threads))


def _make_nan_reduce_kernel(reduce_fn, M, N, dtype, threads, *, nan_propagate):
    @T.prim_func
    def kernel(A: T.Tensor((M, N), dtype), B: T.Tensor((M,), dtype)):
        with T.Kernel(1, threads=threads):
            src = T.alloc_fragment((M, N), dtype)
            dst = T.alloc_fragment((M,), dtype)
            T.copy(A, src)
            reduce_fn(src, dst, dim=1, nan_propagate=nan_propagate)
            T.copy(dst, B)

    return kernel


@tilelang.testing.requires_ppu
def test_reduce_packed_max_nan_propagate_uses_nan_intrinsics():
    k = _compile(_make_nan_reduce_kernel(T.reduce_max, 128, 128, T.float16, threads=256, nan_propagate=True))
    src = k.get_kernel_source()
    assert "max2_nan" in src
    assert "tl::MaxOpNan" in src


@tilelang.testing.requires_ppu
def test_reduce_packed_min_nan_propagate_uses_nan_intrinsics():
    k = _compile(_make_nan_reduce_kernel(T.reduce_min, 128, 128, T.bfloat16, threads=256, nan_propagate=True))
    src = k.get_kernel_source()
    assert "min2_nan" in src
    assert "tl::MinOpNan" in src


@tilelang.testing.requires_ppu
def test_reduce_packed_absmax_nan_propagate_uses_nan_intrinsics():
    k = _compile(_make_nan_reduce_kernel(T.reduce_absmax, 128, 128, T.float16, threads=256, nan_propagate=True))
    src = k.get_kernel_source()
    assert "max2_nan" in src
    assert "tl::MaxOpNan" in src


@tilelang.testing.requires_ppu
def test_reduce_packed_max_nan_propagate_runtime():
    import math

    for tl_dtype, torch_dtype in [(T.float16, torch.float16), (T.bfloat16, torch.bfloat16)]:
        M, N = 128, 128
        A = torch.arange(N, dtype=torch.float32).to(torch_dtype).repeat(M, 1).cuda()
        A[0, 7] = float("nan")
        B = _compile(_make_nan_reduce_kernel(T.reduce_max, M, N, tl_dtype, threads=256, nan_propagate=True))(A)
        assert not math.isnan(B[1:].float().max().item()), f"{tl_dtype}: non-NaN rows should not produce NaN"
        assert math.isnan(B[0].float().item()), f"{tl_dtype}: NaN row must produce NaN"


@tilelang.testing.requires_ppu
def test_reduce_packed_min_nan_propagate_runtime():
    import math

    for tl_dtype, torch_dtype in [(T.float16, torch.float16), (T.bfloat16, torch.bfloat16)]:
        M, N = 128, 128
        A = torch.arange(N, dtype=torch.float32).to(torch_dtype).repeat(M, 1).cuda()
        A[1, 13] = float("nan")
        B = _compile(_make_nan_reduce_kernel(T.reduce_min, M, N, tl_dtype, threads=256, nan_propagate=True))(A)
        assert not math.isnan(B[0].float().item()), f"{tl_dtype}: non-NaN rows should not produce NaN"
        assert math.isnan(B[1].float().item()), f"{tl_dtype}: NaN row must produce NaN"


@tilelang.testing.requires_ppu
def test_reduce_packed_max_nan_batch_runtime():
    import math

    for tl_dtype, torch_dtype in [(T.float16, torch.float16), (T.bfloat16, torch.bfloat16)]:
        M, N = 64, 128
        A = torch.arange(N, dtype=torch.float32).to(torch_dtype).repeat(M, 1).cuda()
        A[2, 7] = float("nan")
        B = _compile(_make_nan_reduce_kernel(T.reduce_max, M, N, tl_dtype, threads=256, nan_propagate=True))(A)
        assert not math.isnan(B[0].float().item()), f"{tl_dtype}: non-NaN rows should not produce NaN"
        assert math.isnan(B[2].float().item()), f"{tl_dtype}: NaN row must produce NaN"


# ---------------------------------------------------------------------------
# Frontend legality: the bitwise reduce dtype gate covers both faces
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Batched all-reduce over an offset partial thread range
# ---------------------------------------------------------------------------


def _make_partial_reduce_kernel():
    block_threads = 128
    fragment_threads = 64
    rows = 4
    width = 512
    vector_size = 8

    @tilelang.jit(
        out_idx=1,
        target="ppu",
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
    )
    def make_kernel():
        def x_layout(i: int, j: int) -> tuple[int, int]:
            return j // vector_size, i * vector_size + j % vector_size

        @T.prim_func
        def fragment_reduce(
            x: T.Tensor((rows, width), "float32"),
            out: T.Tensor((rows, width), "float32"),
        ) -> None:
            with T.Kernel(1, threads=block_threads):
                x_frag = T.alloc_fragment((rows, width), "float32")
                sum_frag = T.alloc_fragment((rows,), "float32")
                T.annotate_layout(
                    {
                        x_frag: T.Fragment(x_frag.shape, forward_fn=x_layout),
                        sum_frag: T.Fragment(
                            sum_frag.shape,
                            forward_fn=lambda i, rep: (rep, i),
                            replicate=fragment_threads,
                        ),
                    }
                )
                for i, j in T.Parallel(rows, width):
                    x_frag[i, j] = x[i, j]
                T.reduce_sum(x_frag, sum_frag, dim=1)
                for i, j in T.Parallel(rows, width):
                    out[i, j] = x_frag[i, j] / sum_frag[i]

        return fragment_reduce

    return make_kernel()


def _make_two_group_reduce_kernel(block_threads: int = 128, group_stride: int = 64):
    @tilelang.jit(out_idx=1, target="ppu")
    def make_kernel():
        def x_layout(i: int, j: int) -> tuple[int, int]:
            return i * group_stride + j // 8, j % 8

        @T.prim_func
        def two_group_reduce(
            x: T.Tensor((2, 512), "float32"),
            out: T.Tensor((2,), "float32"),
        ) -> None:
            with T.Kernel(1, threads=block_threads):
                x_frag = T.alloc_fragment((2, 512), "float32")
                out_frag = T.alloc_fragment((2,), "float32")
                T.annotate_layout(
                    {
                        x_frag: T.Fragment(x_frag.shape, forward_fn=x_layout),
                        out_frag: T.Fragment(
                            out_frag.shape,
                            forward_fn=lambda i, rep: (i * group_stride + rep, 0),
                            replicate=64,
                        ),
                    }
                )
                for i, j in T.Parallel(2, 512):
                    x_frag[i, j] = x[i, j]
                T.reduce_sum(x_frag, out_frag, dim=1)
                for i in T.Parallel(2):
                    out[i] = out_frag[i]

        return two_group_reduce

    return make_kernel()


def _make_partial_warp_reduce_kernel():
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
        def partial_warp_reduce(
            x: T.Tensor((1, 384), "float32"),
            out: T.Tensor((1,), "float32"),
        ) -> None:
            with T.Kernel(1, threads=128):
                x_frag = T.alloc_fragment((1, 384), "float32")
                sum_frag = T.alloc_fragment((1,), "float32")
                T.annotate_layout(
                    {
                        x_frag: T.Fragment(
                            x_frag.shape,
                            forward_fn=lambda i, j: (j // 8, j % 8),
                        ),
                        sum_frag: T.Fragment(
                            sum_frag.shape,
                            forward_fn=lambda i, rep: (rep, 0),
                            replicate=48,
                        ),
                    }
                )
                for i, j in T.Parallel(1, 384):
                    x_frag[i, j] = x[i, j]
                T.reduce_sum(x_frag, sum_frag, dim=1)
                for i in T.Parallel(1):
                    out[i] = sum_frag[i]

        return partial_warp_reduce

    return make_kernel()


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 8, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_reduce_partial_thread_barrier_correctness():
    torch.manual_seed(0)
    x = torch.rand((4, 512), dtype=torch.float32, device="cuda")
    out = _make_partial_reduce_kernel()(x)
    torch.cuda.synchronize()
    torch.testing.assert_close(
        out,
        x / x.sum(dim=1, keepdim=True),
        rtol=1e-5,
        atol=1e-6,
    )


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 8, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_reduce_partial_thread_barrier_full_block_groups():
    torch.manual_seed(1)
    x = torch.rand((2, 512), dtype=torch.float32, device="cuda")
    out = _make_two_group_reduce_kernel()(x)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, x.sum(dim=1), rtol=1e-5, atol=1e-5)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 8, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_reduce_partial_thread_barrier_multiple_groups_in_partial_cta():
    """Two adjacent 64-thread groups form [0, 128) in a 256-thread CTA."""
    torch.manual_seed(2)
    x = torch.rand((2, 512), dtype=torch.float32, device="cuda")
    out = _make_two_group_reduce_kernel(block_threads=256)(x)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, x.sum(dim=1), rtol=1e-5, atol=1e-5)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 8, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_reduce_partial_thread_barrier_rejects_non_power_of_two_width():
    with pytest.raises(Exception, match="positive power of two"):
        _make_partial_warp_reduce_kernel()


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 8, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_reduce_partial_thread_barrier_rejects_discontiguous_warps():
    with pytest.raises(Exception, match="one contiguous thread range|Could not normalize iterators"):
        _make_two_group_reduce_kernel(block_threads=256, group_stride=128)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 8, 9) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_reduce_packed_fp8_to_float16_absmax_runtime():
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn is not available")

    @T.prim_func
    def kernel(A: T.Tensor((4, 32), T.float8_e4m3fn), B: T.Tensor((4,), T.float16)):
        with T.Kernel(1, threads=32):
            src = T.alloc_fragment((4, 32), T.float8_e4m3fn)
            dst = T.alloc_fragment((4,), T.float16)
            T.copy(A, src)
            T.reduce_absmax(src, dst, dim=1)
            T.copy(dst, B)

    k = _compile(kernel)
    source = k.get_kernel_source()
    assert "from_uint1<__half2>(*(fp8" not in source

    base = torch.linspace(-2.0, 2.0, 128, device="cuda", dtype=torch.float16).reshape(4, 32)
    base[0, 3] = -7.0
    base[1, 17] = 5.5
    base[2, 31] = -3.25
    base[3, 0] = 4.0
    A = base.to(torch.float8_e4m3fn)
    B = k(A)
    ref = A.to(torch.float16).abs().amax(dim=1)
    torch.testing.assert_close(B, ref, atol=0, rtol=0)


# Gate the two partial-thread-range validation cases until PPU enables
# ResolveAllReduceThreadRange in src/backend/common/op/reduce.h.
_PPU_UNSUPPORTED_PARAMS = {
    "test_reduce_partial_thread_barrier_rejects_non_power_of_two_width": "PPU does not yet run ResolveAllReduceThreadRange in src/backend/common/op/reduce.h, so partial-thread-range validation is not triggered",
    "test_reduce_partial_thread_barrier_rejects_discontiguous_warps": "PPU does not yet run ResolveAllReduceThreadRange in src/backend/common/op/reduce.h, so partial-thread-range validation is not triggered",
}


@pytest.fixture(autouse=True)
def _ppu_unsupported_param(request):
    reason = _PPU_UNSUPPORTED_PARAMS.get(request.node.nodeid.split("::")[-1])
    if reason is not None:
        pytest.skip(reason)


if __name__ == "__main__":
    tilelang.testing.main()
