import pytest
from tilelang import tvm as tvm
import tilelang as tl
import tilelang.language as T
import tilelang.testing
from tvm.tirx.stmt_functor import post_order_visit


@pytest.fixture(
    params=[
        pytest.param({"kind": "cuda", "arch": "sm_80"}, marks=tilelang.testing.requires_cuda.marks(), id="cuda"),
        pytest.param({"kind": "hip", "mcpu": "gfx942"}, marks=tilelang.testing.requires_rocm.marks(), id="rocm"),
    ]
)
def copy_target(request):
    # These diagnostics come from SIMT copy vectorization. Ascend DMA copies
    # do not use the coalesced-width planner.
    return tvm.target.Target(request.param)


def _lower_without_device_compile(func, target):
    with target:
        return tl.lower(func, target=target, enable_device_compile=False)


def test_ragged_copy_coalesced_width_clamps_with_warning(capfd, copy_target):
    m, n = 32, 33
    block_m, block_n = 32, 32

    @T.prim_func
    def main(
        A: T.Tensor((m, n), T.float32),
        B: T.Tensor((m, n), T.float32),
    ):
        with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), threads=128) as (bx, by):
            shared = T.alloc_shared((block_m, block_n), T.float32)
            T.copy(A[by * block_m, bx * block_n], shared, coalesced_width=2)
            T.copy(shared, B[by * block_m, bx * block_n], coalesced_width=2)

    artifact = _lower_without_device_compile(main, copy_target)

    warnings = capfd.readouterr().err
    assert "Requested coalesced_width=2" in warnings
    assert "using 1 instead" in warnings
    assert artifact.kernel_source


@pytest.mark.parametrize("coalesced_width", [8, 257])
def test_full_tile_oversized_coalesced_width_clamps_with_warning(capfd, copy_target, coalesced_width):
    # A 128x128 fp32 tile over 128 threads vectorizes to 4 elements per thread;
    # any wider request must fall back to that width, not below it.
    m, n = 128, 128

    @T.prim_func
    def main(
        A: T.Tensor((m, n), T.float32),
        B: T.Tensor((m, n), T.float32),
    ):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((m, n), T.float32)
            T.copy(A, shared, coalesced_width=coalesced_width)
            T.copy(shared, B, coalesced_width=coalesced_width)

    artifact = _lower_without_device_compile(main, copy_target)

    warnings = capfd.readouterr().err
    assert f"Requested coalesced_width={coalesced_width}" in warnings
    assert "using 4 instead" in warnings
    assert "float4" in artifact.kernel_source


def _infer_parallel_thread_layout(min_width=None):
    n = 514
    threads = 128

    @T.prim_func
    def main(A: T.Tensor((n,), T.float32), B: T.Tensor((n,), T.float32)):
        with T.Kernel(1, threads=threads):
            T.launch_thread("threadIdx.x", threads)
            annotations = {} if min_width is None else {"min_coalesced_width": T.int32(min_width)}
            for i in T.Parallel(n, annotations=annotations):
                B[i] = A[i]

    target = tvm.target.Target({"kind": "cuda", "arch": "sm_80"})
    with target:
        mod = tvm.tirx.transform.BindTarget(target)(tvm.IRModule.from_expr(main))
        mod = tl.transform.MaterializeKernelLaunch()(mod)
        mod = tl.transform.LayoutInference()(mod)

    layouts = []

    def visit(node):
        if isinstance(node, tvm.tirx.For) and "parallel_loop_layout" in node.annotations:
            layouts.append(node.annotations["parallel_loop_layout"])

    post_order_visit(mod["main"].body, visit)
    assert len(layouts) == 1
    return layouts[0]


def test_min_coalesced_width_preserves_default_and_sets_floor():
    default = _infer_parallel_thread_layout()
    explicit_one = _infer_parallel_thread_layout(1)
    minimum_two = _infer_parallel_thread_layout(2)

    tvm.ir.assert_structural_equal(default, explicit_one)
    # A backend hint must not force an incompatible or oversized width.
    for width in (3, 1024):
        tvm.ir.assert_structural_equal(default, _infer_parallel_thread_layout(width))
    assert [int(default.map_forward_thread([i])[0]) for i in range(4)] == [0, 1, 2, 3]
    assert [int(minimum_two.map_forward_thread([i])[0]) for i in range(4)] == [0, 0, 1, 1]
