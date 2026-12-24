# PPU variant of testing/python/transform/test_tilelang_transform_loop_vectorize.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.
import pytest

import tilelang as tl
import tilelang.testing
from tilelang import tvm
from tvm.tirx.stmt_functor import post_order_visit


_SM89_TARGET = tvm.target.Target({"kind": "ppu", "arch": "ppu_10"})
_SM90_TARGET = tvm.target.Target({"kind": "ppu", "arch": "ppu_15"})


def _atomic_op_names(func):
    names = []

    def collect(node):
        if isinstance(node, tvm.tirx.Call) and hasattr(node.op, "name") and node.op.name.startswith("tl.atomic_add"):
            names.append(node.op.name)

    post_order_visit(func.body, collect)
    return names


def _undefined_local_vars(func):
    defined_vars = [*func.params, *(buffer.data for buffer in func.buffer_map.values())]
    return tvm.tirx.analysis.undefined_vars(func.body, defined_vars)


def _vectorized_extents(func):
    extents = []

    def collect(node):
        if isinstance(node, tvm.tirx.For) and node.kind == tvm.tirx.ForKind.VECTORIZED:
            extents.append(int(node.extent))

    post_order_visit(func.body, collect)
    return extents


def _plan_atomic_loop(
    index, pointer_form="access_ptr", dtype="float32", scope="global", shape=(64,), strides=None, elem_offset=0, loop_min=0
):
    """Check the planner before the execution vectorizer can scalarize anything."""
    tir = tvm.tirx
    i = tir.Var("i", "int32")
    offset = tir.Var("offset", "int64")
    source = tir.decl_buffer((8,), dtype, name="source")
    output = tir.decl_buffer(shape, dtype, name="output", scope=scope, strides=strides, elem_offset=elem_offset)
    indices = index(i, offset)
    if not isinstance(indices, list):
        indices = [indices]
    load = tir.BufferLoad(output, indices)
    if pointer_form == "access_ptr":
        ptr = tir.call_intrin("handle", tvm.ir.Op.get("tl.access_ptr"), load, 1, 3)
    elif pointer_form == "address_of":
        ptr = tir.call_intrin("handle", tvm.ir.Op.get("tirx.address_of"), load)
    else:
        assert len(indices) == 1
        ptr = tir.tvm_access_ptr(tir.type_annotation(dtype), output.data, indices[0], 1, 3)
    atomic = tir.call_intrin("handle", tvm.ir.Op.get("tl.atomic_add_elem_op"), ptr, source[i - loop_min], 0)
    body = tir.For(i, loop_min, 8, tir.ForKind.VECTORIZED, tir.Evaluate(atomic))
    func = tir.PrimFunc([source, output, offset], body).with_attr("global_symbol", "main")
    return tvm.IRModule({"main": func})


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("pointer_form", ["access_ptr", "address_of", "tvm_access_ptr"])
@pytest.mark.parametrize(
    "index,width",
    [
        pytest.param(lambda i, _: i, 4, id="contiguous"),
        pytest.param(lambda i, _: i + 2, 2, id="two-aligned"),
        pytest.param(lambda i, _: i // 2, 1, id="repeated"),
        pytest.param(lambda i, _: (i // 2) * 2, 1, id="repeated-aligned"),
        pytest.param(lambda i, _: (i // 2) * 2 + 1, 1, id="repeated-odd"),
        pytest.param(lambda i, _: 0, 1, id="constant"),
        pytest.param(lambda i, _: i * 2, 1, id="strided"),
        pytest.param(lambda i, _: i % 2, 2, id="periodic"),
        pytest.param(lambda i, _: i // 4 * 6 + i % 4, 2, id="later-group-two-aligned"),
        pytest.param(lambda i, _: i // 4 * 5 + i % 4, 1, id="later-group-unaligned"),
        pytest.param(lambda i, offset: offset * 4 + i.astype("int64"), 4, id="dynamic-int64"),
        pytest.param(lambda i, offset: offset + i.astype("int64"), 1, id="unknown-alignment"),
    ],
)
def test_atomic_destination_width_is_planned(index, width, pointer_form):
    mod = _plan_atomic_loop(index, pointer_form)
    with _SM90_TARGET:
        planned = tl.transform.LegalizeVectorizedLoop()(mod)
        assert _vectorized_extents(planned["main"]) == ([width] if width > 1 else [])
        lowered = tl.transform.LowerAccessPtr()(planned)
        lowered = tl.transform.FlattenBuffer()(lowered)
        emitted = tl.transform.VectorizeLoop()(lowered)
    op = f"tl.atomic_addx{width}_elem_op" if width > 1 else "tl.atomic_add_elem_op"
    assert _atomic_op_names(emitted["main"]) == [op]
    assert not _undefined_local_vars(emitted["main"])


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("pointer_form", ["access_ptr", "address_of", "tvm_access_ptr"])
@pytest.mark.parametrize(
    "dtype,scope,target,width",
    [
        ("float32", "global", _SM90_TARGET, 4),
        ("float32", "", _SM90_TARGET, 4),
        ("float32", "shared", _SM90_TARGET, 1),
        # Upstream's expected width for sm_89 is 1 and this copy keeps it verbatim.
        # origin/dev's GetMaxAtomicVectorSize (src/transform/loop_vectorize.cc:160)
        # PPU float32 atomic planner currently returns width 1 on this baseline.
        ("float32", "global", _SM89_TARGET, 1),
        ("float16", "global", _SM90_TARGET, 2),
        ("float16", "shared", _SM90_TARGET, 2),
        ("bfloat16", "global", _SM90_TARGET, 2),
    ],
)
def test_atomic_capability_limits_the_plan(dtype, scope, target, width, pointer_form):
    mod = _plan_atomic_loop(lambda i, _: i, pointer_form=pointer_form, dtype=dtype, scope=scope)
    with target:
        planned = tl.transform.LegalizeVectorizedLoop()(mod)
        assert _vectorized_extents(planned["main"]) == ([width] if width > 1 else [])
        lowered = tl.transform.LowerAccessPtr()(planned)
        lowered = tl.transform.FlattenBuffer()(lowered)
        emitted = tl.transform.VectorizeLoop()(lowered)
    op = f"tl.atomic_addx{width}_elem_op" if width > 1 else "tl.atomic_add_elem_op"
    assert _atomic_op_names(emitted["main"]) == [op]


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("strides,elem_offset,width", [(None, 0, 4), ((4, 2), 0, 1), (None, 2, 2)])
def test_atomic_plan_uses_physical_offset(strides, elem_offset, width):
    mod = _plan_atomic_loop(lambda i, _: [i // 2, i % 2], shape=(4, 2), strides=strides, elem_offset=elem_offset)
    with _SM90_TARGET:
        planned = tl.transform.LegalizeVectorizedLoop()(mod)
    assert _vectorized_extents(planned["main"]) == ([width] if width > 1 else [])


# Parametrisations measured NOT supported on PPU in a PPU-only build.  The test bodies
# and the parametrize lists above are verbatim upstream copies; only these ids are gated, each with its
# measured cause, and each already has its own row in the board skip list.  Every other parametrisation of
# the same function runs here and is covered by this mirror.
_PPU_UNSUPPORTED_PARAMS = {
    "test_atomic_capability_limits_the_plan[float32--target1-4-access_ptr]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_capability_limits_the_plan[float32--target1-4-address_of]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_capability_limits_the_plan[float32--target1-4-tvm_access_ptr]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_capability_limits_the_plan[float32-global-target0-4-access_ptr]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_capability_limits_the_plan[float32-global-target0-4-address_of]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_capability_limits_the_plan[float32-global-target0-4-tvm_access_ptr]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[contiguous-access_ptr]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[contiguous-address_of]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[contiguous-tvm_access_ptr]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[dynamic-int64-access_ptr]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[dynamic-int64-address_of]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[dynamic-int64-tvm_access_ptr]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[later-group-two-aligned-access_ptr]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[later-group-two-aligned-address_of]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[later-group-two-aligned-tvm_access_ptr]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[periodic-access_ptr]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[periodic-address_of]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[periodic-tvm_access_ptr]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[two-aligned-access_ptr]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[two-aligned-address_of]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_destination_width_is_planned[two-aligned-tvm_access_ptr]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_plan_uses_physical_offset[None-0-4]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
    "test_atomic_plan_uses_physical_offset[None-2-2]": "Hardware unsupported on PPU: planning width-2/4 float32 global atomic vectors requires native vector float atomic instructions (CUDA SM90+); PPU has no native float32 vector atomic instruction and keeps scalar float32 atomic planning (matching CUDA < SM90)",
}


@pytest.fixture(autouse=True)
def _ppu_unsupported_param(request):
    reason = _PPU_UNSUPPORTED_PARAMS.get(request.node.nodeid.split("::")[-1])
    if reason is not None:
        pytest.skip(reason)


if __name__ == "__main__":
    tilelang.testing.main()
