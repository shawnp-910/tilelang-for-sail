"""PPU mirror of testing/python/issue/test_tilelang_issue_2994.py.

All upstream test bodies, decorators, and parametrize lists are mirrored verbatim
with only the dialect import, device gate, and target construction switched to PPU
(using target.build.tilelang_ppu_without_compile for source inspection; torch keeps
device="cuda" because PPU exposes the CUDA device API).  The trailing
test_packed_int4x4_* tests are PPU-specific additions covering tl_pack_int4x4 and
tl_pack_uint4x4 codegen and runtime lane packing.
"""

import pytest
import torch

import tilelang
import tilelang.testing
from tilelang import tvm
from tilelang.ppu import language as T
from tvm import tirx

from tilelang.ppu.target import _detect_ppu_target as _PPU_TARGET


@pytest.fixture(autouse=True)
def _disable_tilelang_cache():
    with tilelang.testing.without_kernel_cache():
        yield


def _generated_call_lines(source, function):
    return [line for line in source.splitlines() if f"{function}(" in line and not line.lstrip().startswith("TL_DEVICE")]


def _generated_call_count(source, function):
    return sum(line.count(f"{function}(") for line in _generated_call_lines(source, function))


def _packed_input(dtype, n):
    values = [(((byte // 8) % 8) << 4) | (byte % 8) for byte in range(n // 2)]
    packed = torch.tensor(values, dtype=torch.uint8, device="cuda")
    return packed if dtype == "uint4" else packed.view(torch.int8)


def _copy_kernel(dtype, n, threads):
    @T.prim_func
    def kernel(A: T.Tensor((n,), dtype), B: T.Tensor((n,), dtype)):
        with T.Kernel(1, threads=threads):
            T.copy(A, B)

    return kernel


def _packed_x2_select_source(dtype):
    on_true = tirx.Var("on_true", f"{dtype}x2")
    on_false = tirx.Var("on_false", f"{dtype}x2")
    ramp = tirx.Ramp(0, 1, 2)
    limit = tirx.Broadcast(tirx.const(1, "int32"), 2)
    selected = tirx.Select(ramp < limit, on_true, on_false)
    func = tirx.PrimFunc([on_true, on_false], tirx.Evaluate(selected))
    func = func.with_attr("global_symbol", "packed_x2_select")
    func = func.with_attr("calling_conv", tvm.ir.CallingConv.DEVICE_KERNEL_LAUNCH)
    mod = tvm.IRModule({"packed_x2_select": func})
    build = tvm.get_global_func("target.build.tilelang_ppu_without_compile")
    return build(mod, tvm.target.Target(_PPU_TARGET())).inspect_source()


def _packed_x2_constructor_source(dtype, constructor):
    name = f"packed_{dtype}_x2_{constructor}"
    if constructor == "broadcast":
        value = -3 if dtype == "int4" else 13
        func = tirx.PrimFunc([], tirx.Evaluate(tirx.Broadcast(tirx.const(value, dtype), 2)))
    elif constructor == "scalar_load":
        buffer = tirx.decl_buffer((4,), dtype=dtype, name="input")
        index = tirx.Ramp(tirx.const(0, "int32"), tirx.const(2, "int32"), 2)
        func = tirx.PrimFunc(
            [buffer.data],
            tirx.Evaluate(tirx.BufferLoad(buffer, [index])),
            buffer_map={buffer.data: buffer},
        )
    elif constructor == "shuffle":
        low = tirx.Var("low", dtype)
        high = tirx.Var("high", dtype)
        func = tirx.PrimFunc([low, high], tirx.Evaluate(tirx.Shuffle([low, high], [0, 1])))
    elif constructor == "ramp":
        ramp = tirx.Ramp(tirx.const(0, dtype), tirx.const(1, dtype), 2)
        func = tirx.PrimFunc([], tirx.Evaluate(ramp))
    else:
        raise ValueError(f"Unknown constructor: {constructor}")

    func = func.with_attr("global_symbol", name)
    func = func.with_attr("calling_conv", tvm.ir.CallingConv.DEVICE_KERNEL_LAUNCH)
    mod = tvm.IRModule({name: func})
    build = tvm.get_global_func("target.build.tilelang_ppu_without_compile")
    return build(mod, tvm.target.Target(_PPU_TARGET())).inspect_source()


def _packed_vector_load_source(
    dtype,
    base,
    stride,
    *,
    dynamic_base=False,
    dynamic_scale=1,
    lanes=2,
):
    name = f"packed_{dtype}_x{lanes}_load"
    buffer = tirx.decl_buffer((64,), dtype=dtype, name="input")
    params = [buffer.data]

    if dynamic_base:
        dynamic = tirx.Var("base", "int32")
        params.append(dynamic)
        base_expr = dynamic * tirx.const(dynamic_scale, "int32") + tirx.const(
            base,
            "int32",
        )
    else:
        base_expr = tirx.const(base, "int32")

    index = tirx.Ramp(
        base_expr,
        tirx.const(stride, "int32"),
        lanes,
    )
    func = tirx.PrimFunc(
        params,
        tirx.Evaluate(tirx.BufferLoad(buffer, [index])),
        buffer_map={buffer.data: buffer},
    )
    func = func.with_attr("global_symbol", name)
    func = func.with_attr(
        "calling_conv",
        tvm.ir.CallingConv.DEVICE_KERNEL_LAUNCH,
    )
    mod = tvm.IRModule({name: func})
    build = tvm.get_global_func("target.build.tilelang_ppu_without_compile")
    return build(mod, tvm.target.Target(_PPU_TARGET())).inspect_source()


def _packed_vector_store_source(
    dtype,
    base,
    stride,
    *,
    dynamic_base=False,
    dynamic_scale=1,
    lanes=2,
):
    name = f"packed_{dtype}_x{lanes}_store"
    buffer = tirx.decl_buffer((64,), dtype=dtype, name="output")
    value = tirx.Var("value", f"{dtype}x{lanes}")
    params = [buffer.data, value]

    if dynamic_base:
        dynamic = tirx.Var("base", "int32")
        params.append(dynamic)
        base_expr = dynamic * tirx.const(dynamic_scale, "int32") + tirx.const(
            base,
            "int32",
        )
    else:
        base_expr = tirx.const(base, "int32")

    index = tirx.Ramp(
        base_expr,
        tirx.const(stride, "int32"),
        lanes,
    )
    func = tirx.PrimFunc(
        params,
        tirx.BufferStore(buffer, value, [index]),
        buffer_map={buffer.data: buffer},
    )
    func = func.with_attr("global_symbol", name)
    func = func.with_attr(
        "calling_conv",
        tvm.ir.CallingConv.DEVICE_KERNEL_LAUNCH,
    )
    mod = tvm.IRModule({name: func})
    build = tvm.get_global_func("target.build.tilelang_ppu_without_compile")
    return build(mod, tvm.target.Target(_PPU_TARGET())).inspect_source()


def _packed_x2_broadcast_kernel(dtype, value):
    @T.prim_func
    def kernel(output: T.Tensor((2,), dtype)):
        with T.Kernel(1, threads=1):
            for i in T.vectorized(2):
                output[i] = T.cast(value, dtype)

    return kernel


def _packed_x2_ramp_kernel(dtype, offset):
    @T.prim_func
    def kernel(output: T.Tensor((2,), dtype)):
        with T.Kernel(1, threads=1):
            for i in T.vectorized(2):
                output[i] = T.cast(i + offset, dtype)

    return kernel


def _packed_x2_gather_kernel(dtype):
    @T.prim_func
    def kernel(
        source: T.Tensor((8,), dtype),
        output: T.Tensor((2,), dtype),
    ):
        with T.Kernel(1, threads=1):
            output[T.Ramp(0, 1, 2)] = source[T.Ramp(0, 2, 2)]

    return kernel


def _packed_vector_gather_kernel(dtype, lanes, base, stride):
    @T.prim_func
    def kernel(
        source: T.Tensor((64,), dtype),
        output: T.Tensor((lanes,), dtype),
    ):
        with T.Kernel(1, threads=1):
            output[T.Ramp(0, 1, lanes)] = source[T.Ramp(base, stride, lanes)]

    return kernel


def _packed_x2_store_kernel(dtype):
    @T.prim_func
    def kernel(
        source: T.Tensor((2,), dtype),
        output: T.Tensor((8,), dtype),
    ):
        with T.Kernel(1, threads=1):
            output[T.Ramp(2, 1, 2)] = source[T.Ramp(0, 1, 2)]

    return kernel


def _packed_int4_scalar_load_kernel():
    @T.prim_func
    def kernel(
        source: T.Tensor((4,), "int4"),
        output: T.Tensor((4,), "int32"),
    ):
        with T.Kernel(1, threads=1):
            for i in T.serial(4):
                output[i] = T.cast(source[i], "int32")

    return kernel


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(("dtype", "storage_type"), [("int4", "int8_t"), ("uint4", "uint8_t")])
def test_packed_int4x2_copy_round_trip(dtype, storage_type):
    n = 256
    kernel = _copy_kernel(dtype, n, threads=128)
    compiled = tilelang.compile(kernel, out_idx=[1])

    assert storage_type in compiled.get_kernel_source()
    source = _packed_input(dtype, n)
    result = compiled(source)
    assert torch.equal(result.view(torch.uint8), source.view(torch.uint8))


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
def test_packed_int4x2_lane_select_codegen(dtype):
    source = _packed_x2_select_source(dtype)
    assignments = [line for line in source.splitlines() if "on_true" in line and "on_false" in line and "=" in line]

    assert len(assignments) == 2
    assert all("((const unsigned char*)" in line for line in assignments)
    assert all(line.startswith("  ((unsigned char*)") for line in assignments)
    assert all(f"on_true.{lane}" not in source for lane in "xy")
    assert all(f"on_false.{lane}" not in source for lane in "xy")
    assert ">> 0" in assignments[0] and "<< 0" in assignments[0]
    assert ">> 4" in assignments[1] and "<< 4" in assignments[1]
    assert all(("^ 8) - 8" in line) == (dtype == "int4") for line in assignments)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("constructor", ["broadcast", "scalar_load", "shuffle", "ramp"])
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
def test_packed_int4x2_constructor_codegen(dtype, constructor):
    source = _packed_x2_constructor_source(dtype, constructor)
    helper = "tl_pack_uint4x2" if dtype == "uint4" else "tl_pack_int4x2"
    calls = [line for line in source.splitlines() if f"{helper}(" in line and not line.lstrip().startswith("TL_DEVICE")]

    assert len(calls) == 1
    assert "make_int8_t(" not in source
    assert "make_uint8_t(" not in source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
@pytest.mark.parametrize(
    ("base", "stride", "dynamic_base"),
    [
        (0, 2, False),
        (1, 1, False),
        (0, 1, True),
    ],
)
def test_packed_int4x2_gather_uses_logical_indices(
    dtype,
    base,
    stride,
    dynamic_base,
):
    source = _packed_vector_load_source(
        dtype,
        base,
        stride,
        dynamic_base=dynamic_base,
    )

    pack_lines = _generated_call_lines(source, f"tl_pack_{dtype}x2")
    assert _generated_call_count(source, f"tl_{dtype}_packed_load") == 2
    assert len(pack_lines) == 1
    pack_line = pack_lines[0]
    assert pack_line.count("v_.x") == 1
    assert pack_line.count("v_.y") == 1


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    ("dtype", "storage_type"),
    [
        ("int4", "int8_t"),
        ("uint4", "uint8_t"),
    ],
)
def test_packed_int4x2_aligned_load_keeps_direct_path(dtype, storage_type):
    source = _packed_vector_load_source(dtype, base=2, stride=1)

    assert f"*((({storage_type}*)input) + 1);" in source
    assert f"tl_{dtype}_packed_load(" not in source
    assert f"tl_pack_{dtype}x2(" not in source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    ("dtype", "storage_type"),
    [
        ("int4", "int8_t"),
        ("uint4", "uint8_t"),
    ],
)
def test_packed_int4x2_symbolic_aligned_load_keeps_direct_path(dtype, storage_type):
    source = _packed_vector_load_source(
        dtype,
        base=0,
        stride=1,
        dynamic_base=True,
        dynamic_scale=2,
    )

    assert f"(({storage_type}*)input)" in source
    assert not _generated_call_lines(source, f"tl_{dtype}_packed_load")
    assert not _generated_call_lines(source, f"tl_pack_{dtype}x2")


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    ("dtype", "storage_type"),
    [
        ("int4", "int8_t"),
        ("uint4", "uint8_t"),
    ],
)
@pytest.mark.parametrize(
    ("base", "dynamic_base", "dynamic_scale"),
    [
        (2, False, 1),
        (0, True, 2),
        (2, True, 4),
    ],
)
def test_packed_int4x2_aligned_store_keeps_direct_path(
    dtype,
    storage_type,
    base,
    dynamic_base,
    dynamic_scale,
):
    source = _packed_vector_store_source(
        dtype,
        base,
        stride=1,
        dynamic_base=dynamic_base,
        dynamic_scale=dynamic_scale,
    )

    assert f"(({storage_type}*)output)" in source
    assert f"tl_{dtype}_packed_store(" not in source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
@pytest.mark.parametrize(
    ("base", "stride", "dynamic_base", "dynamic_scale"),
    [
        (1, 1, False, 1),
        (0, 2, False, 1),
        (0, 1, True, 1),
        (1, 1, True, 2),
    ],
)
def test_packed_int4x2_unsafe_store_rejected(
    dtype,
    base,
    stride,
    dynamic_base,
    dynamic_scale,
):
    with pytest.raises(tvm.TVMError, match="provably divisible by the vector lane count"):
        _packed_vector_store_source(
            dtype,
            base,
            stride,
            dynamic_base=dynamic_base,
            dynamic_scale=dynamic_scale,
        )


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
@pytest.mark.parametrize("lanes", [4, 8, 16, 32])
@pytest.mark.parametrize("access", ["load", "store"])
def test_packed_int4_wide_aligned_access_keeps_direct_path(
    dtype,
    lanes,
    access,
):
    if access == "load":
        constant_source = _packed_vector_load_source(
            dtype,
            base=lanes,
            stride=1,
            lanes=lanes,
        )
        symbolic_source = _packed_vector_load_source(
            dtype,
            base=0,
            stride=1,
            dynamic_base=True,
            dynamic_scale=lanes,
            lanes=lanes,
        )
    else:
        constant_source = _packed_vector_store_source(
            dtype,
            base=lanes,
            stride=1,
            lanes=lanes,
        )
        symbolic_source = _packed_vector_store_source(
            dtype,
            base=0,
            stride=1,
            dynamic_base=True,
            dynamic_scale=lanes,
            lanes=lanes,
        )

    carrier_type = {
        ("int4", 4): "int16_t",
        ("uint4", 4): "uint16_t",
        ("int4", 8): "int",
        ("uint4", 8): "uint",
        ("int4", 16): "int2",
        ("uint4", 16): "uint2",
        ("int4", 32): "int4",
        ("uint4", 32): "uint4",
    }[(dtype, lanes)]
    buffer_name = "input" if access == "load" else "output"
    expected_access = f"*((({carrier_type}*){buffer_name}) + 1)"

    if access == "load":
        assert f"{expected_access};" in constant_source
    else:
        assert f"{expected_access} = value;" in constant_source
    assert f"tl_{dtype}_packed_load(" not in constant_source
    assert f"tl_{dtype}_packed_store(" not in constant_source

    helper = f"tl_{dtype}_packed_load" if access == "load" else f"tl_{dtype}_packed_store"
    assert f"(({carrier_type}*){buffer_name})" in symbolic_source
    assert not _generated_call_lines(symbolic_source, helper)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
@pytest.mark.parametrize("lanes", [4, 8, 16, 32])
def test_packed_int4_wide_unsafe_store_rejected(dtype, lanes):
    unsafe_cases = [
        (1, 1, False, 1),
        (lanes // 2, 1, False, 1),
        (0, 2, False, 1),
        (0, 1, True, 1),
    ]
    for base, stride, dynamic_base, dynamic_scale in unsafe_cases:
        with pytest.raises(
            tvm.TVMError,
            match="provably divisible by the vector lane count",
        ):
            _packed_vector_store_source(
                dtype,
                base,
                stride,
                dynamic_base=dynamic_base,
                dynamic_scale=dynamic_scale,
                lanes=lanes,
            )


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
@pytest.mark.parametrize("lanes", [4, 8, 16, 32])
@pytest.mark.parametrize(
    ("base", "stride", "dynamic_base"),
    [
        (1, 1, False),
        (0, 2, False),
        (0, 1, True),
    ],
)
def test_packed_int4_wide_unaligned_load_uses_logical_indices(
    dtype,
    lanes,
    base,
    stride,
    dynamic_base,
):
    source = _packed_vector_load_source(
        dtype,
        base,
        stride,
        dynamic_base=dynamic_base,
        lanes=lanes,
    )

    assert _generated_call_count(source, f"tl_{dtype}_packed_load") == lanes


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
@pytest.mark.parametrize("lanes", [4, 8])
def test_packed_int4_wide_strided_gather_runtime(dtype, lanes):
    base = 1
    stride = 2
    compiled = tilelang.compile(
        _packed_vector_gather_kernel(dtype, lanes, base, stride),
        out_idx=[1],
    )
    logical = [i % 16 for i in range(64)]
    packed = [logical[i] | (logical[i + 1] << 4) for i in range(0, 64, 2)]
    source = torch.tensor(packed, dtype=torch.uint8, device="cuda")
    if dtype == "int4":
        source = source.view(torch.int8)

    result = compiled(source)
    gathered = [logical[base + i * stride] for i in range(lanes)]
    expected = torch.tensor(
        [gathered[i] | (gathered[i + 1] << 4) for i in range(0, lanes, 2)],
        dtype=torch.uint8,
        device="cuda",
    )

    assert torch.equal(result.view(torch.uint8), expected)
    assert _generated_call_count(compiled.get_kernel_source(), f"tl_{dtype}_packed_load") == lanes


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    ("dtype", "values", "expected"),
    [
        ("int4", [0xF8, 0x72, 0x05, 0x00], 0x28),
        ("uint4", [0x21, 0x43, 0x65, 0x07], 0x31),
    ],
)
def test_packed_int4x2_strided_gather_runtime(dtype, values, expected):
    compiled = tilelang.compile(_packed_x2_gather_kernel(dtype), out_idx=[1])
    source = torch.tensor(values, dtype=torch.uint8, device="cuda")
    if dtype == "int4":
        source = source.view(torch.int8)

    result = compiled(source)
    kernel_source = compiled.get_kernel_source()

    assert _generated_call_count(kernel_source, f"tl_{dtype}_packed_load") == 2
    assert len(_generated_call_lines(kernel_source, f"tl_pack_{dtype}x2")) == 1
    assert result.view(torch.uint8).item() == expected


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
def test_packed_int4x2_aligned_store_preserves_neighboring_bytes(dtype):
    compiled = tilelang.compile(_packed_x2_store_kernel(dtype))
    source = torch.tensor([0x21], dtype=torch.uint8, device="cuda")
    output = torch.tensor(
        [0xBA, 0xDC, 0xFE, 0x98],
        dtype=torch.uint8,
        device="cuda",
    )
    if dtype == "int4":
        source = source.view(torch.int8)
        output = output.view(torch.int8)

    compiled(source, output)

    expected = torch.tensor(
        [0xBA, 0x21, 0xFE, 0x98],
        dtype=torch.uint8,
        device="cuda",
    )
    assert torch.equal(output.view(torch.uint8), expected)
    assert f"tl_{dtype}_packed_store(" not in compiled.get_kernel_source()


@tilelang.testing.requires_ppu
def test_packed_int4_scalar_load_sign_extension():
    compiled = tilelang.compile(_packed_int4_scalar_load_kernel(), out_idx=[1])
    source = torch.tensor(
        [0xF8, 0x70],
        dtype=torch.uint8,
        device="cuda",
    ).view(torch.int8)

    result = compiled(source)
    expected = torch.tensor(
        [-8, -1, 0, 7],
        dtype=torch.int32,
        device="cuda",
    )

    assert torch.equal(result, expected)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(("dtype", "value"), [("int4", -3), ("uint4", 13)])
def test_packed_int4x2_broadcast_runtime(dtype, value):
    compiled = tilelang.compile(_packed_x2_broadcast_kernel(dtype, value))
    storage_dtype = torch.uint8 if dtype == "uint4" else torch.int8
    output = torch.empty((1,), dtype=storage_dtype, device="cuda")

    compiled(output)

    assert output.view(torch.uint8).item() == 0xDD
    assert f"tl_pack_{dtype}x2(" in compiled.get_kernel_source()


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(("dtype", "offset", "expected"), [("int4", -3, 0xED), ("uint4", 2, 0x32)])
def test_packed_int4x2_distinct_lane_runtime(dtype, offset, expected):
    compiled = tilelang.compile(_packed_x2_ramp_kernel(dtype, offset))
    storage_dtype = torch.uint8 if dtype == "uint4" else torch.int8
    output = torch.empty((1,), dtype=storage_dtype, device="cuda")

    compiled(output)

    assert output.view(torch.uint8).item() == expected
    assert f"tl_pack_{dtype}x2(" in compiled.get_kernel_source()


def _packed_x4_constructor_source(dtype, constructor):
    name = f"packed_{dtype}_x4_{constructor}"
    if constructor == "shuffle":
        lanes = [tirx.Var(f"v{i}", dtype) for i in range(4)]
        func = tirx.PrimFunc(lanes, tirx.Evaluate(tirx.Shuffle(lanes, [0, 1, 2, 3])))
    elif constructor == "ramp":
        ramp = tirx.Ramp(tirx.const(0, dtype), tirx.const(1, dtype), 4)
        func = tirx.PrimFunc([], tirx.Evaluate(ramp))
    else:
        raise ValueError(f"Unknown constructor: {constructor}")

    func = func.with_attr("global_symbol", name)
    func = func.with_attr("calling_conv", tvm.ir.CallingConv.DEVICE_KERNEL_LAUNCH)
    mod = tvm.IRModule({name: func})
    build = tvm.get_global_func("target.build.tilelang_ppu_without_compile")
    return build(mod, tvm.target.Target(_PPU_TARGET())).inspect_source()


def _packed_x4_ramp_kernel(dtype, offset):
    @T.prim_func
    def kernel(output: T.Tensor((4,), dtype)):
        with T.Kernel(1, threads=1):
            for i in T.vectorized(4):
                output[i] = T.cast(i + offset, dtype)

    return kernel


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("constructor", ["shuffle", "ramp"])
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
def test_packed_int4x4_constructor_codegen(dtype, constructor):
    source = _packed_x4_constructor_source(dtype, constructor)
    helper = "tl_pack_uint4x4" if dtype == "uint4" else "tl_pack_int4x4"
    calls = [line for line in source.splitlines() if f"{helper}(" in line and not line.lstrip().startswith("TL_DEVICE")]

    assert len(calls) == 1
    assert "make_int16_t(" not in source
    assert "make_uint16_t(" not in source


@tilelang.testing.requires_ppu
@pytest.mark.parametrize(
    ("dtype", "offset", "expected"),
    [("int4", -3, [0xED, 0x0F]), ("uint4", 2, [0x32, 0x54])],
)
def test_packed_int4x4_distinct_lane_runtime(dtype, offset, expected):
    compiled = tilelang.compile(_packed_x4_ramp_kernel(dtype, offset))
    storage_dtype = torch.uint8 if dtype == "uint4" else torch.int8
    output = torch.empty((2,), dtype=storage_dtype, device="cuda")

    compiled(output)

    assert output.view(torch.uint8).tolist() == expected
    assert f"tl_pack_{dtype}x4(" in compiled.get_kernel_source()


def _compile_packed_shuffle_primfunc(name, dtype, lanes, case):
    out_buf = tirx.decl_buffer((lanes,), dtype=dtype, name="output")
    params = [out_buf.data]
    if case == "extract_ramp":
        src = tirx.Ramp(tirx.const(0, dtype), tirx.const(1, dtype), lanes)
        expr = tirx.Shuffle([src], [lanes - 1])
        body = tirx.BufferStore(out_buf, expr, [tirx.const(0, "int32")])
    elif case == "extract_shuffle":
        lane_vars = [tirx.Var(f"v{i}", dtype) for i in range(lanes)]
        params.extend(lane_vars)
        src = tirx.Shuffle(lane_vars, list(range(lanes)))
        expr = tirx.Shuffle([src], [lanes - 1])
        body = tirx.BufferStore(out_buf, expr, [tirx.const(0, "int32")])
    elif case == "permute_ramp":
        src = tirx.Ramp(tirx.const(0, dtype), tirx.const(1, dtype), lanes)
        expr = tirx.Shuffle([src], list(reversed(range(lanes))))
        body = tirx.BufferStore(out_buf, expr, [tirx.Ramp(tirx.const(0, "int32"), tirx.const(1, "int32"), lanes)])
    elif case == "concat_pairs":
        assert lanes == 4
        lo = tirx.Ramp(tirx.const(0, dtype), tirx.const(1, dtype), 2)
        hi = tirx.Ramp(tirx.const(2, dtype), tirx.const(1, dtype), 2)
        expr = tirx.Shuffle([lo, hi], [0, 1, 2, 3])
        body = tirx.BufferStore(out_buf, expr, [tirx.Ramp(tirx.const(0, "int32"), tirx.const(1, "int32"), 4)])
    else:
        raise ValueError(f"Unknown case: {case}")

    func = tirx.PrimFunc(params, body, buffer_map={out_buf.data: out_buf})
    func = func.with_attr("global_symbol", name)
    func = func.with_attr("calling_conv", tvm.ir.CallingConv.DEVICE_KERNEL_LAUNCH)
    mod = tvm.IRModule({name: func})
    build = tvm.get_global_func("target.build.tilelang_ppu")
    return build(mod, tvm.target.Target(_PPU_TARGET())).inspect_source()


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
@pytest.mark.parametrize(
    ("lanes", "case"),
    [
        (4, "extract_ramp"),
        (4, "extract_shuffle"),
        (4, "permute_ramp"),
        (4, "concat_pairs"),
        (2, "extract_ramp"),
        (2, "permute_ramp"),
    ],
)
def test_packed_int4_shuffle_on_rvalue_compiles(dtype, lanes, case):
    """Regression: extracting/shuffling packed int4/uint4 rvalues must bind to SSA lvalues."""
    name = f"packed_{dtype}_x{lanes}_{case}"
    source = _compile_packed_shuffle_primfunc(name, dtype, lanes, case)
    helper = f"tl_pack_{dtype}x{lanes}"

    assert f"{helper}(" in source
    assert "&((tl_pack_" not in source
    assert "&(tl_pack_" not in source
    if case == "permute_ramp":
        # Source constructor is bound once via SSA, then packed once for the permuted result.
        assert _generated_call_count(source, helper) == 2


def _compile_ppu_tir(name, buffers, body):
    func = tirx.PrimFunc([b.data for b in buffers], body, buffer_map={b.data: b for b in buffers})
    func = func.with_attr("global_symbol", name).with_attr("calling_conv", tvm.ir.CallingConv.DEVICE_KERNEL_LAUNCH)
    return tvm.get_global_func("target.build.tilelang_ppu")(tvm.IRModule({name: func}), tvm.target.Target(_PPU_TARGET())).inspect_source()


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
@pytest.mark.parametrize("lanes", [2, 4])
def test_packed_int4_shuffle_reloads_after_intervening_store(dtype, lanes):
    buf = tirx.decl_buffer((lanes,), dtype=dtype, name="buf")
    unused_buf = tirx.decl_buffer((lanes,), dtype=dtype, name="unused_buf")
    out_buf = tirx.decl_buffer((2,), dtype="int32", name="out")
    idx = [tirx.Ramp(tirx.const(0, "int32"), tirx.const(1, "int32"), lanes)]
    extract = tirx.Cast("int32", tirx.Shuffle([tirx.BufferLoad(buf, idx), tirx.BufferLoad(unused_buf, idx)], [1]))
    stmts = [
        tirx.BufferStore(out_buf, extract, [tirx.const(0, "int32")]),
        tirx.BufferStore(buf, tirx.Broadcast(tirx.const(5, dtype), lanes), idx),
        tirx.BufferStore(out_buf, extract, [tirx.const(1, "int32")]),
    ]
    src = _compile_ppu_tir(f"packed_{dtype}_x{lanes}_shuf_reload", [buf, unused_buf, out_buf], tirx.SeqStmt(stmts))
    carrier = ("uint" if dtype == "uint4" else "int") + ("8_t" if lanes == 2 else "16_t")
    assert sum(f"({carrier}*)buf)" in line and "= *(" in line for line in src.splitlines()) == 2
    assert f"({carrier}*)unused_buf)" not in src


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
def test_packed_int4_shuffle_effectful_scalar_single_eval_and_no_merge(dtype):
    out_buf = tirx.decl_buffer((2,), dtype=dtype, name="output")
    idx = [tirx.Ramp(tirx.const(0, "int32"), tirx.const(1, "int32"), 2)]
    rng_args = [tirx.const(42, "uint64"), tirx.const(0, "uint64"), tirx.const(0, "uint64"), tirx.StringImm("acrandStatePhilox4_32_10_t")]
    rng_init = tirx.Evaluate(tirx.Call("void", tvm.ir.Op.get("tl.rng_init"), rng_args))

    def rng():
        return tirx.Cast(dtype, tirx.Call("uint32", tvm.ir.Op.get("tl.rng_rand"), []))

    dup_store = tirx.BufferStore(out_buf, tirx.Shuffle([rng(), rng()], [0, 0]), idx)
    two_store = tirx.BufferStore(out_buf, tirx.Shuffle([rng(), rng()], [0, 1]), idx)
    src_dup = _compile_ppu_tir(f"p_{dtype}_dup", [out_buf], tirx.SeqStmt([rng_init, dup_store]))
    src_two = _compile_ppu_tir(f"p_{dtype}_two", [out_buf], tirx.SeqStmt([rng_init, two_store]))
    assert _generated_call_count(src_dup, "acrand") == 1
    assert _generated_call_count(src_two, "acrand") == 2


if __name__ == "__main__":
    tilelang.testing.main()
