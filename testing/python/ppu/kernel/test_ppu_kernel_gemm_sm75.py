# PPU variant of testing/python/kernel/test_tilelang_kernel_gemm_sm75.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  2 case(s) measured green on both boards.
import pytest
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing


def _make_pipelined_gemm_kernel(
    M, N, K, block_M, block_N, block_K, num_stages, transpose_B, in_dtype=T.float16, out_dtype=T.float32, accum_dtype=T.float32
):
    B_shape = (N, K) if transpose_B else (K, N)
    B_shared_shape = (block_N, block_K) if transpose_B else (block_K, block_N)

    @T.prim_func
    def main(
        A: T.Tensor((M, K), in_dtype),
        B: T.Tensor(B_shape, in_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), in_dtype)
            B_shared = T.alloc_shared(B_shared_shape, in_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                if transpose_B:
                    T.copy(B[bx * block_N, ko * block_K], B_shared)
                else:
                    T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=transpose_B)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (eq 7, 5) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
@pytest.mark.parametrize("transpose_B", [True, False])
def test_sm75_f16_gemm_pipelined_multi_stage_matches_torch(transpose_B):
    M = N = K = 128
    kernel = tilelang.compile(
        _make_pipelined_gemm_kernel(M, N, K, 64, 64, 32, 2, transpose_B),
        target="ppu",
        out_idx=[2],
    )
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b_shape = (N, K) if transpose_B else (K, N)
    b = torch.randn(b_shape, device="cuda", dtype=torch.float16)
    c = kernel(a, b)
    ref = a.float() @ (b.float().T if transpose_B else b.float())

    tilelang.testing.torch_assert_close(c, ref, rtol=1e-2, atol=1e-2, max_mismatched_ratio=0.01)


from tilelang import tvm

from tvm.tirx.stmt_functor import post_order_visit


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    "in_dtype, accum_dtype, block_K, transpose_B",
    [
        (T.float16, T.float32, 32, True),
        (T.float16, T.float32, 32, False),
        (T.int8, T.int32, 64, True),
        (T.int4, T.int32, 64, True),
    ],
)
def test_sm75_ldmatrix_shared_reads_stay_in_bounds(in_dtype, accum_dtype, block_K, transpose_B):
    # Cross-compiles for sm_75, so it guards the Turing address math on any
    # CUDA runner. The ldmatrix lane maps step past the shared tile unless the
    # emitter wraps them (see mma_macro_generator.py).
    M = N = K = 128
    with tilelang.testing.without_kernel_cache():
        kernel = tilelang.compile(
            _make_pipelined_gemm_kernel(M, N, K, 64, 64, block_K, 0, transpose_B, in_dtype, accum_dtype, accum_dtype),
            target={"kind": "ppu", "arch": "ppu_10"},
            out_idx=[2],
        )
    (func,) = kernel.artifact.device_mod.functions.values()

    analyzer = tvm.arith.Analyzer()
    buffer_sizes = {}
    ldmatrix_calls = []

    def visit(node):
        if isinstance(node, tvm.tirx.AttrStmt) and str(node.attr_key) == "thread_extent":
            analyzer.update(node.node.var, tvm.arith.ConstIntBound(0, int(node.value) - 1))
        elif isinstance(node, tvm.tirx.For):
            analyzer.update(
                node.loop_var,
                tvm.arith.ConstIntBound(int(node.min), int(node.min) + int(node.extent) - 1),
            )
        elif isinstance(node, (tvm.tirx.AllocBuffer, tvm.tirx.DeclBuffer)):
            size = 1
            for extent in node.buffer.shape:
                size *= int(extent)
            buffer_sizes[node.buffer.data] = size
        elif isinstance(node, tvm.tirx.Call) and str(getattr(node.op, "name", "")) == "tl.ptx_ldmatrix":
            ldmatrix_calls.append(node)

    post_order_visit(func.body, visit)
    assert ldmatrix_calls, "expected ldmatrix lowering for sm_75"

    for call in ldmatrix_calls:
        src = call.args[2]
        assert str(src.op.name) == "tirx.tvm_access_ptr"
        data, offset, extent = src.args[1], src.args[2], int(src.args[3])
        assert data in buffer_sizes, f"ldmatrix source {data.name} has no visible allocation"
        bound = analyzer.const_int_bound(offset)
        assert bound.min_value >= 0
        assert bound.max_value + extent <= buffer_sizes[data], (
            f"ldmatrix reads past the shared tile: offset up to {bound.max_value} + extent {extent} exceeds {buffer_sizes[data]} elements"
        )


# Parametrisations measured NOT supported on PPU in a PPU-only build.  The test bodies
# and the parametrize lists above are verbatim upstream copies; only these ids are gated, each with its
# measured cause, and each already has its own row in the board skip list.  Every other parametrisation of
# the same function runs here and is covered by this mirror.
_PPU_UNSUPPORTED_PARAMS = {
    "test_sm75_ldmatrix_shared_reads_stay_in_bounds[int4-int32-64-True]": "PPU gap: T.gemm has no native PPU MMA atom for int4 x int4 -> int32 (supported: fp16/bf16/fp32/tf32 and int8 -> int32, plus fp8/fp4 -> fp32 on compute >= 1.5)",
}


@pytest.fixture(autouse=True)
def _ppu_unsupported_param(request):
    reason = _PPU_UNSUPPORTED_PARAMS.get(request.node.nodeid.split("::")[-1])
    if reason is not None:
        pytest.skip(reason)


if __name__ == "__main__":
    tilelang.testing.main()
