# PPU variant of examples/deepseek_v4/test_tilelang_example_deepseek_v4.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  2 case(s) measured green on both boards.
import importlib.util
from pathlib import Path

_UPSTREAM_DIR = Path(__file__).resolve().parents[2] / "deepseek_v4"


def _load_example(name):
    """Load the upstream example module by path: it is a sibling of the upstream test, not a package."""
    spec = importlib.util.spec_from_file_location(name, _UPSTREAM_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import tilelang.testing

act_quant = _load_example("act_quant")


@tilelang.testing.requires_ppu
def test_example_act_quant():
    act_quant.test_fp8_act_quant(M=64, N=256, block_size=128)
    act_quant.test_fp4_act_quant(M=64, N=256, block_size=32)
    act_quant.test_round_trip_error()


sparse_attn_fwd_sm90 = _load_example("sparse_attn_fwd_sm90")


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (eq 9, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_example_sparse_attn_fwd_sm90():
    sparse_attn_fwd_sm90.test_correctness()


if __name__ == "__main__":
    tilelang.testing.main()
