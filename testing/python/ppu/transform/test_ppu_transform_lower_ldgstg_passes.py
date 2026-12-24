"""PPU mirror of the direct LowerLDGSTG pass cases of
testing/python/transform/test_tilelang_transform_lower_ldgstg.py.

Only the dialect import, the target construction and the pass namespace differ from upstream:
the pass is registered as tl.ppu.transform.LowerLDGSTG in a PPU-only build."""

import pytest
from tilelang import tvm as tvm
import tilelang as tl
import tilelang.ppu.language as T
import tilelang.testing
from tilelang.testing.ir import assert_call_count, collect_calls, collect_nodes
from tilelang.transform import PassConfigKey
from tvm import tirx


from tilelang.backend.target import determine_target


def _apply_passes(mod, enable_non_predicated=False, enable_predicated=False):
    """Apply the LowerLDGSTG pass and related lowering passes."""
    mod = tvm.tirx.transform.BindTarget(determine_target("ppu", return_object=True))(mod)
    mod = tl.transform.FlattenBuffer()(mod)
    mod = tl.transform.VectorizeLoop()(mod)
    with tvm.transform.PassContext(
        config={
            PassConfigKey.TL_ENABLE_LOWER_LDGSTG: enable_non_predicated,
            PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: enable_predicated,
        }
    ):
        mod = tl.ppu.transform.LowerLDGSTG()(mod)
    return mod


requires_ldgstg = pytest.mark.skipif(
    tvm.get_global_func("tl.ppu.transform.LowerLDGSTG", allow_missing=True) is None,
    reason="LowerLDGSTG is not compiled into this build",
)


def _assert_global_access(func, direction, bits, buffer_index, predicate=None):
    """Check this pass's pointer, packed value and predicate contract."""
    op_name = f"tl.{direction}{bits}"
    assert_call_count(func, op=op_name, count=1)
    call = collect_calls(func, op=op_name)[0]
    is_load = direction == "ldg"
    assert len(call.args) == (1 if is_load else 2) + (predicate is not None)
    packed_dtype = "uint32" if bits == 32 else f"uint32x{bits // 32}"
    assert (call.dtype if is_load else call.args[1].dtype) == packed_dtype
    ptr = call.args[0]
    assert isinstance(ptr, tirx.Call) and ptr.op.same_as(tvm.ir.Op.get("tirx.tvm_access_ptr"))
    buffer = func.buffer_map[func.params[buffer_index]]
    assert ptr.args[1].same_as(buffer.data)
    assert ptr.args[4].value == (1 if is_load else 2)
    if predicate is not None:
        tvm.ir.assert_structural_equal(call.args[-1], predicate)
    return call


def _assert_no_global_intrinsics(func):
    for direction in ("ldg", "stg"):
        for bits in (32, 64, 128, 256):
            assert_call_count(func, op=f"tl.{direction}{bits}", count=0)


@tilelang.testing.requires_ppu
@requires_ldgstg
def test_lower_ldg32_default_off():
    """Test that non-predicated ldg/stg lowering is OFF by default."""

    @T.prim_func
    def func(A: T.Buffer((128,), "float32"), B: T.Buffer((128,), "float32")):
        for i in T.thread_binding(128, "threadIdx.x"):
            B[i] = A[i]

    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = _apply_passes(mod)  # Default: enable_non_predicated=False
    print("=== test_lower_ldg32_default_off ===")
    print(mod)
    # By default, non-predicated lowering is OFF
    _assert_no_global_intrinsics(mod["main"])


@tilelang.testing.requires_ppu
@requires_ldgstg
def test_lower_ldg32_enabled():
    """Test that ldg32/stg32 works when enabled."""

    @T.prim_func
    def func(A: T.Buffer((128,), "float32"), B: T.Buffer((128,), "float32")):
        for i in T.thread_binding(128, "threadIdx.x"):
            B[i] = A[i]

    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = _apply_passes(mod, enable_non_predicated=True)
    print("=== test_lower_ldg32_enabled ===")
    print(mod)
    _assert_global_access(mod["main"], "ldg", 32, 0)
    _assert_global_access(mod["main"], "stg", 32, 1)


@tilelang.testing.requires_ppu
@requires_ldgstg
def test_lower_ldg64_enabled():
    """Test that ldg64/stg64 works when enabled."""

    @T.prim_func
    def func(A: T.Buffer((128,), "float32"), B: T.Buffer((128,), "float32")):
        for i in T.thread_binding(64, "threadIdx.x"):
            for j in T.vectorized(2):
                B[i * 2 + j] = A[i * 2 + j]

    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = _apply_passes(mod, enable_non_predicated=True)
    print("=== test_lower_ldg64_enabled ===")
    print(mod)
    _assert_global_access(mod["main"], "ldg", 64, 0)
    _assert_global_access(mod["main"], "stg", 64, 1)


@tilelang.testing.requires_ppu
@requires_ldgstg
def test_lower_ldg128_enabled():
    """Test that ldg128/stg128 works when enabled."""

    @T.prim_func
    def func(A: T.Buffer((128,), "float32"), B: T.Buffer((128,), "float32")):
        for i in T.thread_binding(32, "threadIdx.x"):
            for j in T.vectorized(4):
                B[i * 4 + j] = A[i * 4 + j]

    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = _apply_passes(mod, enable_non_predicated=True)
    print("=== test_lower_ldg128_enabled ===")
    print(mod)
    _assert_global_access(mod["main"], "ldg", 128, 0)
    _assert_global_access(mod["main"], "stg", 128, 1)


@tilelang.testing.requires_ppu
@requires_ldgstg
def test_lower_ldg256_enabled():
    """Test that ldg256/stg256 works when enabled."""

    @T.prim_func
    def func(A: T.Buffer((256,), "float32"), B: T.Buffer((256,), "float32")):
        for i in T.thread_binding(32, "threadIdx.x"):
            for j in T.vectorized(8):
                B[i * 8 + j] = A[i * 8 + j]

    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = _apply_passes(mod, enable_non_predicated=True)
    print("=== test_lower_ldg256_enabled ===")
    print(mod)
    _assert_global_access(mod["main"], "ldg", 256, 0)
    _assert_global_access(mod["main"], "stg", 256, 1)


@tilelang.testing.requires_ppu
@requires_ldgstg
def test_lower_ldg32_predicated():
    """Test predicated ldg32 for single element load."""

    @T.prim_func
    def func(A: T.Buffer((128,), "float32"), B: T.Buffer((128,), "float32"), pred: T.int32):
        for i in T.thread_binding(128, "threadIdx.x"):
            # Predicate doesn't depend on loop var, so it can be lowered
            B[i] = T.if_then_else(pred > 0, A[i], T.float32(0))

    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = _apply_passes(mod, enable_predicated=True)
    print("=== test_lower_ldg32_predicated ===")
    print(mod)
    _assert_global_access(mod["main"], "ldg", 32, 0, predicate=mod["main"].params[-1] > 0)


@tilelang.testing.requires_ppu
@requires_ldgstg
def test_lower_stg32_predicated():
    """Test predicated stg32 for single element store."""

    @T.prim_func
    def func(A: T.Buffer((128,), "float32"), B: T.Buffer((128,), "float32"), pred: T.int32):
        for i in T.thread_binding(128, "threadIdx.x"):
            # Predicate doesn't depend on loop var, so it can be lowered
            with T.If(pred > 0), T.Then():
                B[i] = A[i]

    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = _apply_passes(mod, enable_predicated=True)
    print("=== test_lower_stg32_predicated ===")
    print(mod)
    _assert_global_access(mod["main"], "stg", 32, 1, predicate=mod["main"].params[-1] > 0)


@tilelang.testing.requires_ppu
@requires_ldgstg
def test_lower_ldg128_predicated():
    """Test predicated ldg128 for vectorized load."""

    @T.prim_func
    def func(A: T.Buffer((128,), "float32"), B: T.Buffer((128,), "float32"), pred: T.int32):
        for i in T.thread_binding(32, "threadIdx.x"):
            for j in T.vectorized(4):
                # Predicate doesn't depend on vectorized loop var
                B[i * 4 + j] = T.if_then_else(pred > 0, A[i * 4 + j], T.float32(0))

    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = _apply_passes(mod, enable_predicated=True)
    print("=== test_lower_ldg128_predicated ===")
    print(mod)
    _assert_global_access(mod["main"], "ldg", 128, 0, predicate=mod["main"].params[-1] > 0)


@tilelang.testing.requires_ppu
@requires_ldgstg
def test_lower_stg128_predicated():
    """Test predicated stg128 for vectorized store."""

    @T.prim_func
    def func(A: T.Buffer((128,), "float32"), B: T.Buffer((128,), "float32"), pred: T.int32):
        for i in T.thread_binding(32, "threadIdx.x"):
            for j in T.vectorized(4):
                # Predicate doesn't depend on vectorized loop var
                with T.If(pred > 0), T.Then():
                    B[i * 4 + j] = A[i * 4 + j]

    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = _apply_passes(mod, enable_predicated=True)
    print("=== test_lower_stg128_predicated ===")
    print(mod)
    _assert_global_access(mod["main"], "stg", 128, 1, predicate=mod["main"].params[-1] > 0)


@tilelang.testing.requires_ppu
@requires_ldgstg
def test_predicated_store_with_load():
    """Test that when a predicated store contains a load, the load also gets predicated.

    This tests the pattern: if (pred) { B[i] = A[i] }
    Both the store and the load should use predicated versions to avoid
    out-of-bounds memory access when pred is false.
    """

    @T.prim_func
    def func(A: T.Buffer((128,), "float32"), B: T.Buffer((128,), "float32"), pred: T.int32):
        for i in T.thread_binding(32, "threadIdx.x"):
            for j in T.vectorized(4):
                with T.If(pred > 0), T.Then():
                    B[i * 4 + j] = A[i * 4 + j]

    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = _apply_passes(mod, enable_predicated=True)
    print("=== test_predicated_store_with_load ===")
    print(mod)
    # Both load and store should be predicated
    load = _assert_global_access(mod["main"], "ldg", 128, 0, predicate=mod["main"].params[-1] > 0)
    store = _assert_global_access(mod["main"], "stg", 128, 1, predicate=mod["main"].params[-1] > 0)
    stored_loads = collect_calls(store.args[1], op="tl.ldg128")
    assert len(stored_loads) == 1 and stored_loads[0].same_as(load)


@tilelang.testing.requires_ppu
@requires_ldgstg
def test_predicated_store_with_shared_load_keeps_explicit_guard():
    """Do not hoist shared-memory loads out of a predicated global store."""

    @T.prim_func
    def func(B: T.Buffer((128,), "float32"), pred: T.int32):
        S = T.alloc_buffer((128,), dtype=T.float32, scope="shared")
        for i in T.thread_binding(32, "threadIdx.x"):
            for j in T.vectorized(4):
                with T.If(pred > 0), T.Then():
                    B[i * 4 + j] = S[i * 4 + j]

    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = _apply_passes(mod, enable_predicated=True)
    print("=== test_predicated_store_with_shared_load_keeps_explicit_guard ===")
    print(mod)

    func = mod["main"]
    guards = collect_nodes(func, tirx.IfThenElse)
    assert len(guards) == 1
    guard = guards[0]
    tvm.ir.assert_structural_equal(guard.condition, func.params[-1] > 0)
    shared_loads = [load for load in collect_nodes(func, tirx.BufferLoad) if load.buffer.scope() == "shared"]
    assert shared_loads, "Expected a shared-memory load"
    guarded_loads = collect_nodes(guard.then_case, tirx.BufferLoad)
    assert all(any(load.same_as(guarded) for guarded in guarded_loads) for load in shared_loads)
    stores = collect_nodes(func, tirx.BufferStore)
    guarded_stores = collect_nodes(guard.then_case, tirx.BufferStore)
    assert len(stores) == len(guarded_stores) == 1
    assert stores[0].same_as(guarded_stores[0])
    # FlattenBuffer can create a new Buffer handle for the same storage.
    assert stores[0].buffer.data.same_as(func.buffer_map[func.params[0]].data)
    _assert_no_global_intrinsics(mod["main"])


@tilelang.testing.requires_ppu
@requires_ldgstg
def test_predicated_disabled():
    """Test that predicated lowering can be disabled."""

    @T.prim_func
    def func(A: T.Buffer((128,), "float32"), B: T.Buffer((128,), "float32"), N: T.int32):
        for i in T.thread_binding(32, "threadIdx.x"):
            for j in T.vectorized(4):
                idx = i * 4 + j
                B[idx] = T.if_then_else(idx < N, A[idx], T.float32(0))

    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = _apply_passes(mod, enable_predicated=False)
    _assert_no_global_intrinsics(mod["main"])
    assert collect_nodes(mod["main"], tirx.BufferLoad)
    assert collect_nodes(mod["main"], tirx.BufferStore)


@tilelang.testing.requires_ppu
@requires_ldgstg
def test_non_cuda_target_skip():
    """Test that the pass is skipped for non-CUDA targets."""

    @T.prim_func
    def func(A: T.Buffer((128,), "float32"), B: T.Buffer((128,), "float32")):
        for i in T.thread_binding(32, "threadIdx.x"):
            for j in T.vectorized(4):
                B[i * 4 + j] = A[i * 4 + j]

    # Use a CPU target
    cpu_target = tvm.target.Target("llvm")
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(cpu_target)(mod)
    mod = tl.transform.FlattenBuffer()(mod)
    mod = tl.transform.VectorizeLoop()(mod)
    with tvm.transform.PassContext(config={PassConfigKey.TL_ENABLE_LOWER_LDGSTG: True}):
        mod = tl.ppu.transform.LowerLDGSTG()(mod)
    print("=== test_non_cuda_target_skip ===")
    print(mod)
    # The load should NOT be lowered to ldg because target is not CUDA
    _assert_no_global_intrinsics(mod["main"])
