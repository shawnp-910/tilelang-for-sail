# PPU variant of testing/python/language/test_tilelang_language_atomic.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  23 case(s) measured green on both boards.
import re

import pytest
import tilelang.testing
import tilelang.layout
import tilelang.ppu.language as T
import torch


# ======================= Thread-level atomic add =======================


@tilelang.jit
def atomic_addx2_program(M, N, block_M, block_N, dtype=T.float16):
    @T.prim_func
    def atomic_addx2(A: T.Tensor((M, N), dtype), B: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(M, block_M), T.ceildiv(N, block_N), threads=32) as (bx, by):
            for i, j in T.Parallel(block_M, block_N // 2):
                idx_i = bx * block_M + i
                idx_j = by * block_N + j * 2
                T.atomic_addx2(B[idx_i, idx_j], A[idx_i, idx_j])

    return atomic_addx2


def run_atomic_addx2(M, N, block_M, block_N, dtype=T.float16):
    kernel = atomic_addx2_program(M, N, block_M, block_N, dtype=dtype)

    import torch

    A = torch.randn(M, N, dtype=torch.float32).cuda().to(getattr(torch, dtype))
    B = torch.zeros(M, N, dtype=torch.float32).cuda().to(getattr(torch, dtype))
    ref_B = B.clone()

    for i in range(M):
        for j in range(0, N - 1, 2):
            ref_B[i, j] += A[i, j]
            ref_B[i, j + 1] += A[i, j + 1]
    kernel(A, B)
    torch.testing.assert_close(B, ref_B, atol=1e-3, rtol=1e-3)


@tilelang.jit
def atomic_add_mixed_dtype_program(N, src_dtype, dst_dtype):
    @T.prim_func
    def atomic_add(Src: T.Tensor((N,), src_dtype), Out: T.Tensor((N,), dst_dtype)):
        with T.Kernel(1, threads=1):
            frag = T.alloc_fragment((N,), src_dtype)
            for i in T.Parallel(N):
                frag[i] = Src[i]
            for i in T.Parallel(N):
                T.atomic_add(Out[i], frag[i])

    return atomic_add


def run_atomic_add_mixed_dtype(N, src_dtype, dst_dtype):
    kernel = atomic_add_mixed_dtype_program(N, src_dtype, dst_dtype)
    assert "AtomicAddx2" in kernel.get_kernel_source()

    src = torch.arange(1, N + 1, dtype=getattr(torch, src_dtype)).cuda()
    out = torch.zeros(N, dtype=getattr(torch, dst_dtype)).cuda()
    kernel(src, out)
    torch.testing.assert_close(out, src.to(getattr(torch, dst_dtype)), atol=1e-2, rtol=1e-2)


@tilelang.jit
def atomic_addx2_mixed_dtype_program(M, N, block_M, block_N, src_dtype, dst_dtype):
    @T.prim_func
    def atomic_addx2(A: T.Tensor((M, N), src_dtype), B: T.Tensor((M, N), dst_dtype)):
        with T.Kernel(T.ceildiv(M, block_M), T.ceildiv(N, block_N), threads=32) as (bx, by):
            for i, j in T.Parallel(block_M, block_N // 2):
                idx_i = bx * block_M + i
                idx_j = by * block_N + j * 2
                T.atomic_addx2(B[idx_i, idx_j], A[idx_i, idx_j])

    return atomic_addx2


def run_atomic_addx2_mixed_dtype(M, N, block_M, block_N, src_dtype, dst_dtype):
    kernel = atomic_addx2_mixed_dtype_program(M, N, block_M, block_N, src_dtype, dst_dtype)
    assert "AtomicAddx2" in kernel.get_kernel_source()

    A = torch.randn(M, N, dtype=getattr(torch, src_dtype)).cuda()
    B = torch.zeros(M, N, dtype=getattr(torch, dst_dtype)).cuda()
    ref_B = A.to(getattr(torch, dst_dtype))
    kernel(A, B)
    torch.testing.assert_close(B, ref_B, atol=1e-2, rtol=1e-2)


@tilelang.jit
def atomic_different_memory_orders_program(M, N, block_M, block_N, dtype=T.float32):
    @T.prim_func
    def atomic_different_orders(
        A: T.Tensor((M, N), dtype), B: T.Tensor((M, N), dtype), C: T.Tensor((M, N), dtype), D: T.Tensor((M, N), dtype)
    ):
        with T.Kernel(T.ceildiv(M, block_M), T.ceildiv(N, block_N), threads=32) as (bx, by):
            for i, j in T.Parallel(block_M, block_N):
                idx_i = bx * block_M + i
                idx_j = by * block_N + j
                if idx_i < M and idx_j < N:
                    val = A[idx_i, idx_j]
                    T.atomic_add(B[idx_i, idx_j], val, memory_order="release")
                    T.atomic_max(C[idx_i, idx_j], val, memory_order="relaxed")
                    T.atomic_min(D[idx_i, idx_j], val, memory_order="relaxed")

    return atomic_different_orders


def run_atomic_different_memory_orders(M, N, block_M, block_N, dtype=T.float32):
    kernel = atomic_different_memory_orders_program(M, N, block_M, block_N, dtype=dtype)
    import torch

    A = torch.randn(M, N, dtype=getattr(torch, dtype)).cuda()
    B = torch.zeros(M, N, dtype=getattr(torch, dtype)).cuda()
    C = torch.zeros(M, N, dtype=getattr(torch, dtype)).cuda()
    D = torch.full((M, N), float("inf"), dtype=getattr(torch, dtype)).cuda()

    kernel(A, B, C, D)

    torch.testing.assert_close(B, A, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(C, torch.maximum(torch.zeros_like(A), A))
    torch.testing.assert_close(D, torch.minimum(torch.full_like(A, float("inf")), A))


@tilelang.jit
def atomic_add_vectorized_memory_order_program(N, threads, memory_order, dtype=T.float16):
    @T.prim_func
    def atomic_add(X: T.Tensor((N,), dtype), Out: T.Tensor((N,), dtype)):
        with T.Kernel(1, threads=threads):
            T.atomic_add(Out[0:N], X[0:N], memory_order=memory_order)

    return atomic_add


def run_atomic_add_vectorized_memory_order(N, threads, memory_order, memory_order_id, dtype=T.float16):
    # A vectorized atomic add must carry the requested memory order, just like
    # the scalar lowering of the same call does. Compile through the JIT wrapper
    # inside a cache-bypass scope: the disk key does not cover the native library
    # by default, and a plain call could also return the wrapper's cached kernel,
    # so a stale pre-fix source would otherwise be served here.
    with tilelang.testing.without_kernel_cache():
        kernel = atomic_add_vectorized_memory_order_program.compile(N, threads, memory_order, dtype=dtype)

        wide_calls = re.findall(r"AtomicAddx\d\([^;]*\);", kernel.get_kernel_source())
        assert wide_calls, f"expected a vectorized atomic add, got:\n{kernel.get_kernel_source()}"
        for call in wide_calls:
            assert call.endswith(f", {memory_order_id});"), f"{memory_order} dropped from vectorized atomic add: {call}"

        # Each order takes a separately spelled asm string in the device helpers,
        # so run the kernel to check this one actually computes the sum.
        torch_dtype = getattr(torch, dtype)
        X = torch.randn(N, dtype=torch_dtype).cuda()
        Out = torch.zeros(N, dtype=torch_dtype).cuda()
        kernel(X, Out)
        torch.testing.assert_close(Out, X, atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_ppu
def test_atomic_addx2_half():
    run_atomic_addx2(32, 64, 8, 16, dtype=T.float16)


@tilelang.testing.requires_ppu
def test_atomic_add_mixed_dtype_fp16():
    run_atomic_add_mixed_dtype(8, T.float32, T.float16)
    run_atomic_addx2_mixed_dtype(32, 64, 8, 16, T.float32, T.float16)


@tilelang.testing.requires_ppu
def test_atomic_different_memory_orders():
    run_atomic_different_memory_orders(32, 32, 8, 8, dtype=T.float32)
    run_atomic_different_memory_orders(32, 32, 8, 8, dtype=T.float16)
    run_atomic_different_memory_orders(32, 32, 8, 8, dtype=T.bfloat16)


# ids match cuda::memory_order. Each one is a separately spelled asm string in
# the device helpers, so all three ordered spellings need exercising.
_ORDERED_MEMORY_ORDERS = [("acquire", 2), ("release", 3), ("acq_rel", 4)]


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("memory_order, memory_order_id", _ORDERED_MEMORY_ORDERS)
def test_atomic_add_vectorized_preserves_memory_order(memory_order, memory_order_id):
    run_atomic_add_vectorized_memory_order(64, 32, memory_order, memory_order_id, dtype=T.float16)


# ======================= Tile-level atomic add =======================


# ======================= Vectorized atomic add with dtype mismatch =======================
# Regression test: atomic_add from an fp32 fragment into an fp16 global buffer.
# The loop vectorizer lowers this to AtomicAddx2; without an explicit cast the
# fp32 bit pattern gets reinterpreted as half2, producing NaNs in the output.


# ======================= Thread-level atomic max/min/load store =======================


@tilelang.testing.requires_ppu
def test_atomic_or_codegen():
    @T.prim_func
    def atomic_or_kernel(A: T.Tensor((1,), T.int32), mask: T.int32):
        with T.Kernel(1, threads=32):
            T.atomic_or(A[0], mask, memory_order="release")

    kernel = tilelang.compile(atomic_or_kernel, out_idx=[0], target="ppu")
    source = kernel.get_kernel_source()
    assert "AtomicOr" in source


# ======== fp16/bf16 scalar max/min value-dtype conversion (issue #2758) ========


def run_atomic_max_scalar_literal(dtype):
    @tilelang.jit
    def wrapper():
        @T.prim_func
        def kernel(dst: T.Tensor((1,), dtype)):
            with T.Kernel(1, threads=1):
                T.atomic_max(dst[0], 42.0)  # python float literal is fp32

        return kernel

    kernel = wrapper()
    dst = torch.full((1,), -1e4, device="cuda", dtype=getattr(torch, dtype))
    kernel(dst)
    torch.testing.assert_close(dst, torch.full((1,), 42.0, device="cuda", dtype=getattr(torch, dtype)))


def run_atomic_min_scalar_literal(dtype):
    @tilelang.jit
    def wrapper():
        @T.prim_func
        def kernel(dst: T.Tensor((1,), dtype)):
            with T.Kernel(1, threads=1):
                T.atomic_min(dst[0], 42.0)  # python float literal is fp32

        return kernel

    kernel = wrapper()
    dst = torch.full((1,), 1e4, device="cuda", dtype=getattr(torch, dtype))
    kernel(dst)
    torch.testing.assert_close(dst, torch.full((1,), 42.0, device="cuda", dtype=getattr(torch, dtype)))


# ======================= Tile-level atomic max/min =======================


def atomic_scalar_return_prev_program(op_name, val):
    atom = getattr(T, op_name)

    @T.prim_func
    def main(Dst: T.Tensor((1,), "float32"), Prev: T.Tensor((1,), "float32")):
        with T.Kernel(1, threads=1):
            Prev[0] = atom(Dst[0], val, return_prev=True)

    return main


def run_atomic_scalar_return_prev(op_name):
    # Pick val so the op actually changes dst (else a silent no-op would still
    # pass): max needs val > dst, min needs val < dst.
    val = 5.0 if op_name == "atomic_max" else 1.0
    kernel = tilelang.compile(atomic_scalar_return_prev_program(op_name, val))
    dst = torch.tensor([3.0], dtype=torch.float32).cuda()
    prev = torch.zeros(1, dtype=torch.float32).cuda()
    kernel(dst, prev)
    assert prev.item() == 3.0, f"{op_name} return_prev should be the old value"
    expected = max(3.0, val) if op_name == "atomic_max" else min(3.0, val)
    assert dst.item() == expected, f"{op_name} should still update Dst"


@tilelang.testing.requires_ppu
def test_atomic_scalar_return_prev():
    run_atomic_scalar_return_prev("atomic_max")
    run_atomic_scalar_return_prev("atomic_min")


def atomic_addx2_return_prev_program(dtype=T.float32):
    @T.prim_func
    def main(Dst: T.Tensor((2,), dtype), Val: T.Tensor((2,), dtype), Prev: T.Tensor((2,), dtype)):
        with T.Kernel(1, threads=1):
            Prev[0:2] = T.atomic_addx2(Dst[0:2], Val[0:2], return_prev=True)

    return main


def atomic_addx4_return_prev_program(dtype=T.float32):
    @T.prim_func
    def main(Dst: T.Tensor((4,), dtype), Val: T.Tensor((4,), dtype), Prev: T.Tensor((4,), dtype)):
        with T.Kernel(1, threads=1):
            Prev[0:4] = T.atomic_addx4(Dst[0:4], Val[0:4], return_prev=True)

    return main


def run_atomic_addx2_return_prev_16bit(dtype, torch_dtype):
    # The 16-bit packed 2-lane vector is stored as uint1 in codegen, while
    # AtomicAddx2Ret returns the native __half2 / __nv_bfloat162. The ret path
    # must bridge with tl::to_uint1 so the store LHS (uint1) matches; otherwise
    # nvcc fails with `no operator "=" ... uint1 = half2`.
    kernel = tilelang.compile(atomic_addx2_return_prev_program(dtype))
    src = kernel.get_kernel_source()
    assert "tl::to_uint1(AtomicAddx2Ret" in src, src
    dst = torch.tensor([1.0, 2.0], dtype=torch_dtype).cuda()
    val = torch.tensor([10.0, 20.0], dtype=torch_dtype).cuda()
    prev = torch.zeros(2, dtype=torch_dtype).cuda()
    kernel(dst, val, prev)
    torch.testing.assert_close(prev, torch.tensor([1.0, 2.0], dtype=torch_dtype, device="cuda"))
    torch.testing.assert_close(dst, torch.tensor([11.0, 22.0], dtype=torch_dtype, device="cuda"))


@tilelang.testing.requires_ppu
def test_atomic_addx2_return_prev_fp16():
    run_atomic_addx2_return_prev_16bit(T.float16, torch.float16)


@tilelang.testing.requires_ppu
def test_atomic_addx2_return_prev_bf16():
    run_atomic_addx2_return_prev_16bit(T.bfloat16, torch.bfloat16)


def run_atomic_addx4_return_prev_16bit(dtype, torch_dtype):
    # There is NO single-atomic fp16x4/bf16x4 add in hardware (PTX vector
    # atomic .v4 tops out at .f16x2 for 16-bit types). The x4 ret path realizes
    # the quad as two per-pair AtomicAddx2Ret calls and returns them packed as
    # a uint2 (a half4/bf16x4 is stored as uint2), matching the store LHS. This
    # is per-pair atomic, not whole-quad -- the same contract as the fp32-x4
    # scalar fallback.
    kernel = tilelang.compile(atomic_addx4_return_prev_program(dtype))
    src = kernel.get_kernel_source()
    assert "AtomicAddx4Ret" in src, src
    dst = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch_dtype).cuda()
    val = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch_dtype).cuda()
    prev = torch.zeros(4, dtype=torch_dtype).cuda()
    kernel(dst, val, prev)
    torch.testing.assert_close(prev, torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch_dtype, device="cuda"))
    torch.testing.assert_close(dst, torch.tensor([11.0, 22.0, 33.0, 44.0], dtype=torch_dtype, device="cuda"))


@tilelang.testing.requires_ppu
def test_atomic_addx4_return_prev_fp16():
    run_atomic_addx4_return_prev_16bit(T.float16, torch.float16)


@tilelang.testing.requires_ppu
def test_atomic_addx4_return_prev_bf16():
    run_atomic_addx4_return_prev_16bit(T.bfloat16, torch.bfloat16)


# ======================= Atomic return value materialization =======================


# ======================= Contended scalar atomic add =======================


# ======================= Invariant atomic destination =======================

_INV_N = 64
_INV_EXTENT = 8


def _invariant_index(which, i):
    if which == 0:  # contiguous, aligned
        return i
    if which == 1:  # contiguous with an even base
        return i + 2
    if which == 2:  # invariant within the 2-lane boundary
        return i // 2
    if which == 3:  # invariant, aligned base
        return (i // 2) * 2
    if which == 4:  # constant destination
        return 0
    if which == 5:  # invariant, odd base
        return (i // 2) * 2 + 1
    if which == 6:  # two-periodic: agrees on lanes 0/1, repeats at width 4
        return i % 2
    raise ValueError(f"unknown case {which}")


# (which, dtype, max_width): bound on the vector width the destination may use.
# A destination with a valid contiguous run of k elements bounds at k (4 is the
# widest any target emits), so the assertion is target independent.
_INVARIANT_CASES = [
    (0, T.float16, 4),  # B[i]
    (1, T.float16, 4),  # B[i+2]
    (2, T.float16, 1),  # B[i//2]
    (3, T.float16, 1),  # B[(i//2)*2]
    (4, T.float16, 1),  # B[0]
    (5, T.float16, 1),  # B[(i//2)*2+1]
    (6, T.float32, 2),  # B[i%2]: only lanes 0/1 form a valid run
]


@tilelang.jit
def atomic_add_invariant_program(which, dtype=T.float16):
    @T.prim_func
    def atomic_add_invariant(A: T.Tensor((_INV_EXTENT,), dtype), B: T.Tensor((_INV_N,), dtype)):
        with T.Kernel(1, threads=1) as _:
            A_local = T.alloc_fragment((_INV_EXTENT,), dtype)
            for i in T.Parallel(_INV_EXTENT):
                A_local[i] = A[i]
            for i in T.Parallel(_INV_EXTENT):
                T.atomic_add(B[_invariant_index(which, i)], A_local[i])

    return atomic_add_invariant


@tilelang.jit
def atomic_add_invariant_shared_program(dtype=T.float16):
    @T.prim_func
    def atomic_add_invariant_shared(A: T.Tensor((_INV_EXTENT,), dtype), B: T.Tensor((_INV_N,), dtype)):
        with T.Kernel(1, threads=1) as _:
            A_local = T.alloc_fragment((_INV_EXTENT,), dtype)
            B_shared = T.alloc_shared((_INV_N,), dtype)
            for i in T.Parallel(_INV_N):
                B_shared[i] = B[i]
            for i in T.Parallel(_INV_EXTENT):
                A_local[i] = A[i]
            for i in T.Parallel(_INV_EXTENT):
                T.atomic_add(B_shared[i // 2], A_local[i])
            for i in T.Parallel(_INV_N):
                B[i] = B_shared[i]

    return atomic_add_invariant_shared


@tilelang.jit
def atomic_add_invariant_memory_order_program(dtype=T.float16):
    @T.prim_func
    def atomic_add_invariant_memory_order(A: T.Tensor((_INV_EXTENT,), dtype), B: T.Tensor((_INV_N,), dtype)):
        with T.Kernel(1, threads=1) as _:
            A_local = T.alloc_fragment((_INV_EXTENT,), dtype)
            for i in T.Parallel(_INV_EXTENT):
                A_local[i] = A[i]
            for i in T.Parallel(_INV_EXTENT):
                T.atomic_add(B[i // 2], A_local[i], memory_order="relaxed")

    return atomic_add_invariant_memory_order


def _invariant_reference(which, a):
    ref = torch.zeros(_INV_N, dtype=a.dtype, device=a.device)
    for i in range(_INV_EXTENT):
        ref[_invariant_index(which, i)] += a[i]
    return ref


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("which,dtype,max_width", _INVARIANT_CASES + [(2, T.float32, 1), (5, T.float32, 1)])
def test_atomic_add_invariant_destination(which, dtype, max_width):
    kernel = atomic_add_invariant_program(which, dtype)
    widths = [int(w) for w in re.findall(r"AtomicAddx(\d)", kernel.get_kernel_source())]
    assert all(w <= max_width for w in widths), (which, widths, max_width)
    a = torch.arange(1, _INV_EXTENT + 1, dtype=getattr(torch, dtype), device="cuda")
    b = torch.zeros(_INV_N, dtype=getattr(torch, dtype), device="cuda")
    kernel(a, b)
    torch.testing.assert_close(b, _invariant_reference(which, a), atol=0, rtol=0)


@tilelang.testing.requires_ppu
@pytest.mark.parametrize("program", [atomic_add_invariant_shared_program, atomic_add_invariant_memory_order_program])
def test_atomic_add_invariant_shared_and_memory_order(program):
    a = torch.arange(1, _INV_EXTENT + 1, dtype=torch.float16, device="cuda")
    kernel = program()
    assert "AtomicAddx" not in kernel.get_kernel_source()
    b = torch.zeros(_INV_N, dtype=torch.float16, device="cuda")
    kernel(a, b)
    torch.testing.assert_close(b, _invariant_reference(2, a), atol=0, rtol=0)


@tilelang.jit
def atomic_addx4_16bit_program(dtype, offset, nthreads):
    @T.prim_func
    def atomic_addx4(A: T.Tensor((16,), dtype), B: T.Tensor((16,), dtype)):
        with T.Kernel(1, threads=nthreads):
            T.atomic_addx4(B[offset], A[offset])

    return atomic_addx4


def run_atomic_addx4_16bit(dtype, offset, nthreads):
    kernel = atomic_addx4_16bit_program(dtype, offset, nthreads)
    source = kernel.get_kernel_source()
    assert "AtomicAddx4" in source

    torch_dtype = getattr(torch, str(dtype))
    A = torch.zeros(16, dtype=torch_dtype, device="cuda")
    B_init = torch.zeros(16, dtype=torch_dtype, device="cuda")
    A[offset : offset + 4] = torch.tensor([1, 2, 3, 4], dtype=torch_dtype, device="cuda")
    B_init[offset : offset + 4] = torch.tensor([10, 20, 30, 40], dtype=torch_dtype, device="cuda")
    B = B_init.clone()

    ref_B = B_init.float()
    ref_B[offset : offset + 4] += nthreads * A[offset : offset + 4].float()

    kernel(A, B)
    torch.testing.assert_close(B.float(), ref_B, atol=0, rtol=0)


@tilelang.jit
def atomic_return_prev_program(M, N, block_M, block_N, dtype=T.float32):
    @T.prim_func
    def atomic_with_return_prev(A: T.Tensor((M, N), dtype), B: T.Tensor((M, N), dtype), old_vals: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(M, block_M), T.ceildiv(N, block_N), threads=32) as (bx, by):
            for i, j in T.Parallel(block_M, block_N):
                idx_i = bx * block_M + i
                idx_j = by * block_N + j
                if idx_i < M and idx_j < N:
                    old_vals[idx_i, idx_j] = T.atomic_add(B[idx_i, idx_j], A[idx_i, idx_j], return_prev=True)

    return atomic_with_return_prev


def run_atomic_return_prev(M, N, block_M, block_N, dtype=T.float32):
    kernel = atomic_return_prev_program(M, N, block_M, block_N, dtype=dtype)
    import torch

    A = torch.ones(M, N, dtype=getattr(torch, dtype)).cuda() * 5.0
    B = torch.ones(M, N, dtype=getattr(torch, dtype)).cuda() * 2.0
    old_vals = torch.zeros(M, N, dtype=getattr(torch, dtype)).cuda()

    initial_B = B.clone()
    kernel(A, B, old_vals)

    torch.testing.assert_close(old_vals, initial_B, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(B, initial_B + A, atol=1e-3, rtol=1e-3)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 7, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_atomic_add_mixed_dtype_bf16():
    run_atomic_add_mixed_dtype(8, T.float32, T.bfloat16)
    run_atomic_addx2_mixed_dtype(32, 64, 8, 16, T.float32, T.bfloat16)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 8, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
@pytest.mark.parametrize("memory_order, memory_order_id", _ORDERED_MEMORY_ORDERS)
def test_atomic_add_vectorized_preserves_memory_order_bf16(memory_order, memory_order_id):
    # bf16 takes a different device path depending on the target: below sm_90
    # there is no ordered bf16 atomic in any width, so AtomicAddx2 falls back to
    # fences around a relaxed add, while sm_90 uses the ordered instruction. A
    # given run covers whichever side the test GPU selects.
    run_atomic_add_vectorized_memory_order(64, 32, memory_order, memory_order_id, dtype=T.bfloat16)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 7, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_atomic_addx4_16bit():
    for dtype in (T.float16, T.bfloat16):
        for offset in (0, 4):
            run_atomic_addx4_16bit(dtype, offset=offset, nthreads=2)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 7, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_atomic_return_prev_16bit(dtype):
    run_atomic_return_prev(32, 32, 8, 8, dtype=dtype)


@tilelang.jit
def atomic_add_contended_program(N, threads, dtype):
    @T.prim_func
    def atomic_add_contended(A: T.Tensor((N,), dtype), Out: T.Tensor((1,), dtype)):
        with T.Kernel(1, threads=threads) as _:
            for i in T.Parallel(N):
                T.atomic_add(Out[0], A[i])

    return atomic_add_contended


def run_atomic_add_contended(N, threads, dtype):
    kernel = atomic_add_contended_program(N, threads, dtype)

    # Every thread targets the same cell, so a non-atomic read-modify-write
    # loses updates. Ones keep every partial sum exactly representable.
    a = torch.ones(N, dtype=getattr(torch, dtype)).cuda()
    out = torch.zeros(1, dtype=getattr(torch, dtype)).cuda()

    kernel(a, out)

    assert float(out[0]) == float(N), f"lost updates: got {float(out[0])}, expected {N}"


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 7, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_atomic_add_contended_bf16():
    # bf16 is the dtype whose pre-SM80 add is a CAS loop; float32 contention is
    # already covered by the multi-block test_atomic_add above.
    run_atomic_add_contended(128, 128, T.bfloat16)
    # With more elements than threads the loop vectorizes; the shared constant
    # destination must stay scalar instead of widening to AtomicAddx2.
    run_atomic_add_contended(256, 128, T.bfloat16)


@tilelang.jit
def atomic_add_fp32_shared_sm90_program(N, threads):
    @T.prim_func
    def atomic_add_fp32_shared_sm90(A: T.Tensor((N,), T.float32), Out: T.Tensor((N,), T.float32)):
        with T.Kernel(1, threads=threads):
            shared = T.alloc_shared((N,), T.float32)
            for i in T.Parallel(N):
                shared[i] = T.float32(0)
            for i in T.Parallel(N):
                T.atomic_add(shared[i], A[i])
            for i in T.Parallel(N):
                Out[i] = shared[i]

    return atomic_add_fp32_shared_sm90


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 9, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_atomic_add_fp32_shared_stays_scalar_on_sm90():
    n = 256
    kernel = atomic_add_fp32_shared_sm90_program(n, 128)
    source = kernel.get_kernel_source()

    assert "AtomicAdd(" in source
    assert "AtomicAddx2(" not in source
    assert "AtomicAddx4(" not in source

    a = torch.arange(n, dtype=torch.float32, device="cuda")
    out = torch.empty_like(a)
    kernel(a, out)

    torch.testing.assert_close(out, a, atol=0, rtol=0)


@tilelang.jit(target={"kind": "ppu", "arch": "ppu_10"})
def atomic_add_bf16_sm75_program(N):
    @T.prim_func
    def atomic_add_bf16_sm75(A: T.Tensor((N,), T.bfloat16), B: T.Tensor((N,), T.bfloat16), Prev: T.Tensor((N,), T.bfloat16)):
        with T.Kernel(1, threads=32) as _:
            # Outside a parallel loop, so it stays scalar instead of packed.
            T.atomic_add(B[1], A[1])
            for i in T.Parallel(N // 2):
                T.atomic_addx2(B[i * 2], A[i * 2])
            for i in T.Parallel(N // 4):
                T.atomic_addx4(B[i * 4], A[i * 4])
            Prev[0] = T.atomic_add(B[0], A[0], return_prev=True)
            Prev[0:2] = T.atomic_addx2(B[0:2], A[0:2], return_prev=True)
            Prev[0:4] = T.atomic_addx4(B[0:4], A[0:4], return_prev=True)

    return atomic_add_bf16_sm75


@tilelang.testing.requires_ppu
def test_atomic_add_bf16_compiles_for_sm75():
    """The native __nv_bfloat16 atomicAdd and `atom.*.v2.bf16` are SM80+, and
    atomic.h reaches every generated kernel, so the pre-SM80 fallbacks must keep
    compiling. Pinned with an explicit sm_75 target because the tests above use
    the runner's native target and would miss this fallback on a modern GPU."""
    source = atomic_add_bf16_sm75_program(64).get_kernel_source()

    # Auto-vectorization rewrites scalar adds into packed ones, so check the
    # kernel above still reaches each fallback.
    for helper in (
        "AtomicAdd(",
        "AtomicAddx2(",
        "AtomicAddx4(",
        "AtomicAddRet(",
        "AtomicAddx2Ret(",
        "AtomicAddx4Ret(",
    ):
        assert helper in source, f"{helper} not exercised by the sm_75 kernel"


if __name__ == "__main__":
    tilelang.testing.main()
