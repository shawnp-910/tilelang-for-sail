"""PPU mirror of examples/gdn/test_example_gdn_compilation.py::test_example_chunk_delta_bwd_compilation.

Upstream gates that one case with @requires_cuda because the kernel uses T.tfloat32 ("tfloat32 is an
NVIDIA-only dtype and has no CDNA lowering").  The PPU backend does lower tfloat32 -- src/ppu/op/gemm.cc
emits the tf32 atom for float32/tfloat32 operands -- and the case compiles and runs across PPU
generations with the CUDA gate bypassed.

Only the gate and the test name differ from upstream.  The kernel builder, the configuration and the
call are the upstream ones, imported from examples/gdn, so there is no second copy of the kernel here
that could drift.  The other seven cases of that file are ungated and already run on PPU.
"""

from pathlib import Path

import torch

import tilelang.testing
from tilelang.ppu import language as T

# examples/ppu/gdn/<this file> -> parents[2] is examples/, whose gdn/ sibling holds the upstream
# example.  That example imports its own sibling test_utils, so the directory must be importable.
_UPSTREAM_GDN = Path(__file__).resolve().parents[2] / "gdn"

B = 1
S = 1024  # small but for test only.
H = 32
DK = 128
DV = 128
input_dtype = T.bfloat16
output_dtype = T.bfloat16
accum_dtype = T.float32
gate_dtype = T.float32
state_dtype = T.float32
chunk_size = 64
use_g = True
use_initial_state = True
use_final_state_gradient = True
block_DV = 32
threads = 128
num_stages = 0


@tilelang.testing.requires_ppu
def test_ppu_example_chunk_delta_bwd_compilation(monkeypatch):
    monkeypatch.syspath_prepend(str(_UPSTREAM_GDN))
    from example_chunk_delta_bwd import tilelang_chunk_gated_delta_rule_bwd_dhu, prepare_input

    Q, K, W, G, h0, dht, dO, dv = prepare_input(
        B,
        S,
        H,
        DK,
        DV,
        chunk_size,
        getattr(torch, input_dtype),
        getattr(torch, output_dtype),
        getattr(torch, accum_dtype),
        getattr(torch, gate_dtype),
        getattr(torch, state_dtype),
    )
    kernel = tilelang_chunk_gated_delta_rule_bwd_dhu(
        B,
        S,
        H,
        DK,
        DV,
        input_dtype,
        output_dtype,
        accum_dtype,
        gate_dtype,
        state_dtype,
        chunk_size,
        1.0,
        use_g,
        use_initial_state,
        use_final_state_gradient,
        block_DV,
        threads,
        num_stages,
    )
    dh_tilelang, dh0_tilelang, dv2_tilelang = kernel(Q, K, W, G, h0, dht, dO, dv)  # noqa: F841


if __name__ == "__main__":
    tilelang.testing.main()
