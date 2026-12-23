import inspect
from pathlib import Path

import pytest

import tilelang
import tilelang.language.common as common
import tilelang.ppu.language as T
from tvm import tirx
from tvm.target import Target
from tvm.tirx.stmt_functor import post_order_visit


def _keywords(func):
    return set(inspect.signature(func).parameters)


@tilelang.testing.requires_ppu(support_required="compile-only")
def test_ppu_compile_only_feature_runs_without_device():
    assert tilelang.testing.ppu_backend_compiled()


def test_ppu_dialect_declares_target_hints():
    expected = {
        "Parallel": {"prefer_async"},
        "reduce_max": {"nan_propagate"},
        "reduce_min": {"nan_propagate"},
        "reduce_absmax": {"nan_propagate"},
        "unroll": {"unroll_factor"},
        "Unroll": {"unroll_factor"},
    }
    for name, extra in expected.items():
        assert _keywords(getattr(T, name)) - _keywords(getattr(common, name)) == extra
        assert getattr(T, name) is not getattr(common, name)
        assert name in T.__all__


def test_ppu_loop_hints_are_recorded():
    @T.prim_func
    def loops(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32")):
        with T.Kernel(1, threads=64):
            for i in T.Parallel(64, prefer_async=True):
                B[i] = A[i]
            for j in T.Unroll(4, unroll_factor=2):
                B[j] = A[j]

    annotations = {}

    def visit(node):
        if isinstance(node, tirx.For):
            annotations.update({str(key): value for key, value in node.annotations.items()})

    post_order_visit(loops.body, visit)
    assert bool(annotations["parallel_prefer_async"])
    assert int(annotations["pragma_unroll_factor"]) == 2


def test_ppu_reduce_nan_hint_is_recorded():
    @T.prim_func
    def reductions():
        with T.Kernel(1):
            src = T.alloc_local((4,), "float16")
            dst = T.alloc_local((1,), "float16")
            T.reduce_max(src, dst, nan_propagate=True)
            T.reduce_min(src, dst, nan_propagate=True)
            T.reduce_absmax(src, dst, nan_propagate=True)

    calls = []
    post_order_visit(
        reductions.body,
        lambda node: calls.append(node) if isinstance(node, tirx.Call) and getattr(node.op, "name", "") == "tl.tileop.reduce" else None,
    )
    assert len(calls) == 3
    assert all(bool(call.annotations["nan_propagate"]) for call in calls)


def test_ppu_specific_facades_stay_in_ppu_namespace():
    assert callable(tilelang.ppu.make_ppu_swizzled_layout)
    assert not hasattr(tilelang.layout, "make_ppu_swizzled_layout")
    assert "ppu_aiu_load" in T.__all__

    common_tir_stub = Path(tilelang.__file__).parent / "language" / "tir" / "ir.pyi"
    assert "def ppu_aiu_load(" not in common_tir_stub.read_text(encoding="utf-8")


def test_ppu_pass_configs_use_ppu_namespace():
    expected = {
        "TL_DISABLE_AIU_LOWER": "tl.disable_aiu_lower",
        "TL_DISABLE_LDMAT_SWZL": "tl.disable_ldmat_swzl",
        "TL_DISABLE_LDMAT_SWZL_COST_MODEL": "tl.disable_ldmat_swzl_cost_model",
        "TL_PPU_ENABLE_N8_COMPAT": "tl.ppu_enable_n8_compat",
        "TL_PPU_FORCE_GEMM_N8": "tl.ppu_force_gemm_n8",
        "TL_PPU_COMPILER": "tl.ppu_compiler",
    }
    for name, value in expected.items():
        assert getattr(tilelang.ppu.PassConfigKey, name).value == value
        assert not hasattr(tilelang.PassConfigKey, name)


def test_ppu_intrinsics_construct_registered_ops():
    pointer = tirx.Var("pointer", "handle")
    swizzle = T.tix_ldmatrix_swzl(False, 4, pointer, pointer, 0)
    assert swizzle.op.name == "tl.tix_ldmatrix_swzl"
    aiu = T.ppu_aiu_load(pointer, pointer, 32, 32, 16, 16, 64, 0, 0, 0)
    assert aiu.op.name == "tl.ppu_aiu_load"
    scaled = T.tix_mma_scaled(
        "m16n16k32",
        "row",
        "col",
        "e2m1",
        "e2m1",
        "fp32",
        pointer,
        0,
        pointer,
        0,
        pointer,
        0,
        False,
        1,
        2,
        0,
        1,
        dtype="float32",
    )
    assert scaled.op.name == "tirx.ptx_mma"
    assert len(scaled.args) == 17
    assert T.rng_init(42, 0).op.name == "tl.rng_init"
    assert T.pdl_trigger().op.name == "tl.pdl_trigger"


def test_ppu_rng_rejects_cuda_generator():
    with pytest.raises(ValueError, match="Unsupported PPU random generator"):
        T.rng_init(42, 0, generator="curandStatePhilox4_32_10_t")


@tilelang.testing.requires_ppu(support_required="compile-only")
def test_ppu_lower_owns_target_context():
    """Verify PPU lowering establishes and restores target scope (upstream #4055)."""

    @T.prim_func
    def main(A: T.Tensor((64,), T.float32), B: T.Tensor((64,), T.float32)):
        with T.Kernel(1, threads=64):
            for i in T.Parallel(64):
                B[i] = A[i]

    target = {"kind": "ppu", "arch": "ppu_15"}
    assert Target.current(allow_none=True) is None
    tilelang.lower(main, target=target)
    assert Target.current(allow_none=True) is None

    with Target("c") as ambient:
        tilelang.lower(main, target=target)
        assert Target.current().same_as(ambient)
    assert Target.current(allow_none=True) is None
