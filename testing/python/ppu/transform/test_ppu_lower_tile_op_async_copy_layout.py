"""PPU mirror of testing/python/transform/test_tilelang_transform_lower_tile_op.py: cp.async partitioned-layout contiguity and shifted-modulo fragment rejection.

Bodies are copied verbatim from the upstream file; only the dialect import, the target
and the @requires_cuda -> @requires_ppu gate differ.  The upstream copies stay skip-listed
on PPU-only builds because they are driven with the CUDA target.
"""

from tilelang.backend.target import determine_target
import pytest

import tilelang as tl

import tilelang.ppu.language as T
import tilelang.ppu.transform

import tilelang.testing

from tilelang import tvm

from tvm.tirx.stmt_functor import post_order_visit


def _collect_calls(root, op_name: str):
    calls = []

    def _visit(node):
        if isinstance(node, tvm.tirx.Call) and isinstance(node.op, tvm.ir.Op) and str(node.op.name).endswith(op_name):
            calls.append(node)

    post_order_visit(root.body if hasattr(root, "body") else root, _visit)
    return calls


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("enable_let_inline", [False, True])
@pytest.mark.parametrize(
    "cols,vector_size,dtype",
    [(1024, 8, "bfloat16"), (1024, 4, "bfloat16"), (1024, 4, "float32"), (3072, 8, "bfloat16")],
)
def test_lower_tile_op_async_copy_with_partitioned_layout(cols, vector_size, dtype, enable_let_inline):
    """Simplify inverse-layout indices enough to prove cp.async contiguity."""
    target = determine_target("ppu", return_object=True)
    layout = T.Fragment(
        (4, cols),
        forward_fn=lambda i, j: (
            i * 64 + (j // vector_size) % 64,
            j % vector_size + (j // (64 * vector_size)) * vector_size,
        ),
    )

    @T.prim_func
    def main(A: T.Tensor((4, cols), dtype), B: T.Tensor((4, cols), dtype)):
        with T.Kernel(1, threads=256):
            shared = T.alloc_shared((4, cols), dtype)
            T.async_copy(A, shared, loop_layout=layout)
            T.ptx_wait_group(0)
            T.sync_threads()
            T.copy(shared, B)

    config = {tl.PassConfigKey.TL_SIMPLIFY: {tl.PassConfigKey.TL_SIMPLIFY_ENABLE_LET_INLINE: enable_let_inline}}
    with target, tvm.transform.PassContext(config=config):
        mod = tvm.IRModule.from_expr(main)
        mod = tvm.tirx.transform.BindTarget(target)(mod)
        mod = tl.transform.MaterializeKernelLaunch()(mod)
        mod = tl.transform.Simplify()(mod)
        mod = tilelang.ppu.transform.LayoutInference()(mod)
        mod = tilelang.ppu.transform.LowerTileOp()(mod)

    func = mod["main"]
    _assert_no_unexpected_free_vars(func)
    assert len(_collect_calls(func, "tl.ptx_cp_async")) == 1
    async_vector_loops = []

    def collect(node):
        if isinstance(node, tvm.tirx.For) and node.kind == tvm.tirx.ForKind.VECTORIZED and _collect_calls(node, "tl.ptx_cp_async"):
            async_vector_loops.append(node)

    post_order_visit(func.body, collect)
    assert len(async_vector_loops) == 1
    assert int(async_vector_loops[0].extent) == vector_size


@tilelang.testing.requires_ppu
def test_lower_tile_op_rejects_shifted_modulo_fragment_index():
    """Reject #2948 instead of silently dropping a fragment index rotation."""
    size = 128
    target = determine_target("ppu", return_object=True)

    @T.prim_func
    def before(
        A: T.Tensor((size,), T.int32),
        B: T.Tensor((size,), T.int32),
    ):
        with T.Kernel(1, threads=size):
            fragment = T.alloc_fragment((size,), T.int32)
            T.copy(A, fragment)
            for i in T.Parallel(size):
                B[i] = fragment[(i + 1) % size]

    mod = tvm.IRModule.from_expr(before)
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tl.transform.MaterializeKernelLaunch()(mod)
    with target:
        mod = tilelang.ppu.transform.LayoutInference()(mod)
        with pytest.raises(Exception, match="non-round-tripping inverse"):
            tilelang.ppu.transform.LowerTileOp()(mod)


def _assert_no_unexpected_free_vars(func: tvm.tirx.PrimFunc):
    """Every free var must be a buffer_map data var; nothing synthetic may leak.

    Right after LowerTileOp/SplitHostDevice the buffer data vars still appear
    "undefined" to var-use analysis (they are declared via match_buffer and
    lowered later), so the assertion filters them out — by object identity,
    not by name — and checks that no *other* free variable (e.g. a synthetic
    thread placeholder) survives.
    """
    buffer_data_vars = [buffer.data for buffer in func.buffer_map.values()]
    unexpected = [
        var
        for var in tvm.tirx.analysis.undefined_vars(func.body, func.params)
        if not any(var.same_as(data_var) for data_var in buffer_data_vars)
    ]
    assert not unexpected, f"unexpected free variables: {unexpected}"


if __name__ == "__main__":
    tilelang.testing.main()
