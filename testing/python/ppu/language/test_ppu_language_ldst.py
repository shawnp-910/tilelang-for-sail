# PPU variant of the stg256 case in
# testing/python/language/test_tilelang_language_ldst.py: 256-bit global
# store is emitted as tl::store_global_256 (two 128-bit halves on PPU).
import torch
import tilelang
import tilelang.ppu.language as T
import tilelang.testing


@tilelang.testing.requires_ppu
def test_stg256_codegen():
    """stg256 generates tl::store_global_256 in PPU source."""

    @tilelang.jit(target="ppu")
    def stg256_kernel(X, Y):
        N = T.const("N")
        X: T.Tensor[[N], T.float32]
        Y: T.Tensor[[N], T.float32]

        with T.Kernel(N // 8, threads=32) as pid:
            val = T.ldg256(X[pid * 8 : pid * 8 + 8])
            T.stg256(Y[pid * 8 : pid * 8 + 8], val)

    X = torch.randn(256, dtype=torch.float32, device="cuda")
    Y = torch.empty(256, dtype=torch.float32, device="cuda")

    stg256_kernel(X, Y)

    src = stg256_kernel.get_kernel_source(N=256)
    assert "store_global_256" in src, "Expected store_global_256 call in generated PPU source"
    torch.testing.assert_close(Y, X, atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_ppu
def test_stg32_codegen():
    """Test that stg32 generates tl::store_global_32 in CUDA source."""

    @tilelang.jit
    def stg32_kernel(X, Y):
        N = T.const("N")
        X: T.Tensor[[N], T.float32]
        Y: T.Tensor[[N], T.float32]

        with T.Kernel(N, threads=32) as pid:
            val = T.reinterpret(X[pid], T.uint32)
            T.stg32(Y[pid], val)

    X = torch.randn(128, dtype=torch.float32, device="cuda")
    Y = torch.empty(128, dtype=torch.float32, device="cuda")

    stg32_kernel(X, Y)
    src = stg32_kernel.get_kernel_source(N=128)
    print("=== stg32 codegen ===")
    print(src)
    # Verify codegen
    assert "store_global_32" in src, "Expected store_global_32 call in generated CUDA source"

    # Verify correctness
    torch.testing.assert_close(Y, X, atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_ppu
def test_stg64_codegen():
    """Test that stg64 generates tl::store_global_64 in CUDA source."""

    @tilelang.jit
    def stg64_kernel(X, Y):
        N = T.const("N")
        X: T.Tensor[[N], T.float32]
        Y: T.Tensor[[N], T.float32]

        with T.Kernel(N // 2, threads=32) as pid:
            val = T.ldg64(X[pid * 2 : pid * 2 + 2])
            T.stg64(Y[pid * 2 : pid * 2 + 2], val)

    X = torch.randn(128, dtype=torch.float32, device="cuda")
    Y = torch.empty(128, dtype=torch.float32, device="cuda")

    stg64_kernel(X, Y)

    # Verify codegen
    src = stg64_kernel.get_kernel_source(N=128)
    print("=== stg64 codegen ===")
    print(src)
    assert "store_global_64" in src, "Expected store_global_64 call in generated CUDA source"

    # Verify correctness
    torch.testing.assert_close(Y, X, atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_ppu
def test_stg128_codegen():
    """Test that stg128 generates tl::store_global_128 in CUDA source."""

    @tilelang.jit
    def stg128_kernel(X, Y):
        N = T.const("N")
        X: T.Tensor[[N], T.float32]
        Y: T.Tensor[[N], T.float32]

        with T.Kernel(N // 4, threads=32) as pid:
            val = T.ldg128(X[pid * 4 : pid * 4 + 4])
            T.stg128(Y[pid * 4 : pid * 4 + 4], val)

    X = torch.randn(128, dtype=torch.float32, device="cuda")
    Y = torch.empty(128, dtype=torch.float32, device="cuda")

    stg128_kernel(X, Y)

    # Verify codegen
    src = stg128_kernel.get_kernel_source(N=128)
    print("=== stg128 codegen ===")
    print(src)
    assert "store_global_128" in src, "Expected store_global_128 call in generated CUDA source"

    # Verify correctness
    torch.testing.assert_close(Y, X, atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_ppu
def test_lds_sts32_codegen():
    """Test that lds32/sts32 generate shared memory helper calls."""

    @tilelang.jit
    def lds_sts32_kernel(X, Y):
        N = T.const("N")
        X: T.Tensor[[N], T.float32]
        Y: T.Tensor[[N], T.float32]

        with T.Kernel(N, threads=32) as pid:
            S = T.alloc_shared((N,), T.float32)
            T.sts32(S[pid], T.reinterpret(X[pid], T.uint32))
            T.sync_threads()
            val = T.lds32(S[pid])
            T.stg32(Y[pid], val)

    X = torch.randn(128, dtype=torch.float32, device="cuda")
    Y = torch.empty(128, dtype=torch.float32, device="cuda")

    lds_sts32_kernel(X, Y)
    src = lds_sts32_kernel.get_kernel_source(N=128)
    print("=== lds/sts32 codegen ===")
    print(src)
    assert "store_shared_32" in src
    assert "load_shared_32" in src
    torch.testing.assert_close(Y, X, atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_ppu
def test_lds_sts64_codegen():
    """Test that lds64/sts64 generate shared memory helper calls."""

    @tilelang.jit
    def lds_sts64_kernel(X, Y):
        N = T.const("N")
        X: T.Tensor[[N], T.float32]
        Y: T.Tensor[[N], T.float32]

        with T.Kernel(N // 2, threads=32) as pid:
            S = T.alloc_shared((N,), T.float32)
            val = T.ldg64(X[pid * 2 : pid * 2 + 2])
            T.sts64(S[pid * 2 : pid * 2 + 2], val)
            T.sync_threads()
            val = T.lds64(S[pid * 2 : pid * 2 + 2])
            T.stg64(Y[pid * 2 : pid * 2 + 2], val)

    X = torch.randn(128, dtype=torch.float32, device="cuda")
    Y = torch.empty(128, dtype=torch.float32, device="cuda")

    lds_sts64_kernel(X, Y)
    src = lds_sts64_kernel.get_kernel_source(N=128)
    print("=== lds/sts64 codegen ===")
    print(src)
    assert "store_shared_64" in src
    assert "load_shared_64" in src
    torch.testing.assert_close(Y, X, atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_ppu
def test_lds_sts128_codegen():
    """Test that lds128/sts128 generate shared memory helper calls."""

    @tilelang.jit
    def lds_sts128_kernel(X, Y):
        N = T.const("N")
        X: T.Tensor[[N], T.float32]
        Y: T.Tensor[[N], T.float32]

        with T.Kernel(N // 4, threads=32) as pid:
            S = T.alloc_shared((N,), T.float32)
            val = T.ldg128(X[pid * 4 : pid * 4 + 4])
            T.sts128(S[pid * 4 : pid * 4 + 4], val)
            T.sync_threads()
            val = T.lds128(S[pid * 4 : pid * 4 + 4])
            T.stg128(Y[pid * 4 : pid * 4 + 4], val)

    X = torch.randn(128, dtype=torch.float32, device="cuda")
    Y = torch.empty(128, dtype=torch.float32, device="cuda")

    lds_sts128_kernel(X, Y)
    src = lds_sts128_kernel.get_kernel_source(N=128)
    print("=== lds/sts128 codegen ===")
    print(src)
    assert "store_shared_128" in src
    assert "load_shared_128" in src
    torch.testing.assert_close(Y, X, atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (lt 10, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_implicit_256_bit_vector_store_fallback_on_pre_sm100():
    """Test that an explicit 256-bit vector value falls back on pre-SM100."""

    @tilelang.jit
    def implicit_stg256_fallback_kernel(X, Y):
        N = T.const("N")
        X: T.Tensor[[1], T.float32]
        Y: T.Tensor[[N], T.float32]

        with T.Kernel(1, threads=1):
            # Keep this as a regular vector BufferStore rather than T.stg256:
            # the codegen path must also lower frontend-created 256-bit values.
            value = T.Broadcast(X[0], N)
            Y[0:N] = value

    X = torch.tensor([3.5], dtype=torch.float32, device="cuda")
    Y = torch.zeros(8, dtype=torch.float32, device="cuda")

    implicit_stg256_fallback_kernel(X, Y)

    torch.testing.assert_close(Y, torch.full_like(Y, 3.5), atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_ppu
def test_stg32_predicated_codegen():
    """Test that stg32 with predicate generates tl::store_global_32_conditional(ptr, val, pred) in CUDA source."""

    @tilelang.jit
    def stg32_pred_kernel(X, Y):
        N = T.const("N")
        X: T.Tensor[[N], T.float32]
        Y: T.Tensor[[N], T.float32]

        with T.Kernel(N, threads=32) as pid:
            val = T.reinterpret(X[pid], T.uint32)
            # Only store for the first half of elements
            T.stg32(Y[pid], val, pred=pid < N // 2)

    X = torch.randn(128, dtype=torch.float32, device="cuda")
    Y = torch.zeros(128, dtype=torch.float32, device="cuda")

    stg32_pred_kernel(X, Y)
    src = stg32_pred_kernel.get_kernel_source(N=128)
    print("=== stg32 predicated codegen ===")
    print(src)
    # Verify codegen - should have store_global_32 with predicate
    assert "store_global_32" in src, "Expected store_global_32 call in generated CUDA source"


@tilelang.testing.requires_ppu
def test_stg64_predicated_codegen():
    """Test that stg64 with predicate generates tl::store_global_64_conditional(ptr, val, pred) in CUDA source."""

    @tilelang.jit
    def stg64_pred_kernel(X, Y):
        N = T.const("N")
        X: T.Tensor[[N], T.float32]
        Y: T.Tensor[[N], T.float32]

        with T.Kernel(N // 2, threads=32) as pid:
            val = T.ldg64(X[pid * 2 : pid * 2 + 2])
            # Only store for the first half of elements
            T.stg64(Y[pid * 2 : pid * 2 + 2], val, pred=pid < N // 4)

    X = torch.randn(128, dtype=torch.float32, device="cuda")
    Y = torch.zeros(128, dtype=torch.float32, device="cuda")

    stg64_pred_kernel(X, Y)

    # Verify codegen
    src = stg64_pred_kernel.get_kernel_source(N=128)
    print("=== stg64 predicated codegen ===")
    print(src)
    assert "store_global_64" in src, "Expected store_global_64 call in generated CUDA source"


@tilelang.testing.requires_ppu
def test_stg128_predicated_codegen():
    """Test that stg128 with predicate generates tl::store_global_128_conditional(ptr, val, pred) in CUDA source."""

    @tilelang.jit
    def stg128_pred_kernel(X, Y):
        N = T.const("N")
        X: T.Tensor[[N], T.float32]
        Y: T.Tensor[[N], T.float32]

        with T.Kernel(N // 4, threads=32) as pid:
            val = T.ldg128(X[pid * 4 : pid * 4 + 4])
            # Only store for the first half of elements
            T.stg128(Y[pid * 4 : pid * 4 + 4], val, pred=pid < N // 8)

    X = torch.randn(128, dtype=torch.float32, device="cuda")
    Y = torch.zeros(128, dtype=torch.float32, device="cuda")

    stg128_pred_kernel(X, Y)

    # Verify codegen
    src = stg128_pred_kernel.get_kernel_source(N=128)
    print("=== stg128 predicated codegen ===")
    print(src)
    assert "store_global_128" in src, "Expected store_global_128 call in generated CUDA source"


@tilelang.testing.requires_ppu_compute_version(1, 5)
def test_shared_bulk_exchange():
    """Two warps exchange four words per lane using one address per warp."""

    @T.prim_func
    def kernel(X: T.Tensor((64, 4), "uint32"), Y: T.Tensor((64, 4), "uint32")):
        with T.Kernel(1, threads=64):
            tx = T.get_thread_binding()
            warp = tx // 32
            scratch = T.alloc_shared((256,), "uint32")
            regs = T.alloc_local((4,), "uint32")
            vector = T.view(regs, (1,), dtype="uint32x4")
            for i in T.vectorized(4):
                regs[i] = X[tx, i]
            T.ppu_shared_store_bulk_b32x4(T.access_ptr(scratch[warp * 128], "w", extent=128), vector[0])
            T.sync_threads()
            vector[0] = T.ppu_shared_load_bulk_b32x4(T.access_ptr(scratch[(1 - warp) * 128], "r", extent=128))
            for i in T.vectorized(4):
                Y[tx, i] = regs[i]

    fn = tilelang.compile(kernel, out_idx=[1], target="ppu")
    source = fn.get_kernel_source()
    assert source.count("__ppukernel_shared_load_bulk_b32x4(") == 1
    assert source.count("__ppukernel_shared_store_bulk_b32x4(") == 1
    x = torch.arange(256, dtype=torch.int32, device="cuda").reshape(64, 4)
    torch.testing.assert_close(fn(x.view(torch.uint32)).view(torch.int32), x.roll(32, 0))


if __name__ == "__main__":
    tilelang.testing.main()
