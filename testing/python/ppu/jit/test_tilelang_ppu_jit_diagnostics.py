"""PPU mirror of the explicit-arch runtime probe of testing/python/jit/test_tilelang_jit_diagnostics.py.

Upstream pins the literal sm_120 behind requires_cuda_compute_version_eq(12, 0) and only asserts the
numerical result, so the property ("an explicitly pinned arch target completes compile + run") carries
over.  PPU has exactly two arch literals, so each generation gets its own node with the matching eq
gate.

The hanging-compiler timeout node of the same upstream file is not mirrored here because it
requires HGCC TimeoutExpired diagnostic formatting in hgcc.compile_ppu.
"""

import pytest

import tilelang.ppu.language as T
import tilelang.testing


def _make_ppu_compile_probe():
    @T.prim_func
    def add_one(a: T.Tensor((128,), "float32"), b: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=128) as _:
            i = T.get_thread_binding(0)
            b[i] = a[i] + 1.0

    return add_one


@tilelang.testing.requires_ppu_compute_version_eq(1, 5)
def test_explicit_ppu_arch_runtime_probe_completes_ppu15():
    import torch

    kernel = tilelang.compile(
        _make_ppu_compile_probe(),
        out_idx=-1,
        target={"kind": "ppu", "arch": "ppu_15"},
    )
    x = torch.ones(128, device="cuda", dtype=torch.float32)
    y = kernel(x)
    torch.cuda.synchronize()
    torch.testing.assert_close(y, x + 1)


@tilelang.testing.requires_ppu_compute_version_eq(1, 0)
def test_explicit_ppu_arch_runtime_probe_completes_ppu10():
    import torch

    kernel = tilelang.compile(
        _make_ppu_compile_probe(),
        out_idx=-1,
        target={"kind": "ppu", "arch": "ppu_10"},
    )
    x = torch.ones(128, device="cuda", dtype=torch.float32)
    y = kernel(x)
    torch.cuda.synchronize()
    torch.testing.assert_close(y, x + 1)


if __name__ == "__main__":
    pytest.main([__file__])
