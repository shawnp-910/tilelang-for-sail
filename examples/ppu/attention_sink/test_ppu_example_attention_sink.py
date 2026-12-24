# PPU variant of examples/attention_sink/test_example_attention_sink.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  7 case(s) measured green on both boards.
import importlib.util
from pathlib import Path

_UPSTREAM_DIR = Path(__file__).resolve().parents[2] / "attention_sink"


def _load_example(name):
    """Load the upstream example module by path: it is a sibling of the upstream test, not a package."""
    spec = importlib.util.spec_from_file_location(name, _UPSTREAM_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import tilelang.testing

example_mha_sink_fwd_bhsd = _load_example("example_mha_sink_fwd_bhsd")
example_mha_sink_bwd_bhsd = _load_example("example_mha_sink_bwd_bhsd")
example_gqa_sink_bwd_bhsd = _load_example("example_gqa_sink_bwd_bhsd")


@tilelang.testing.requires_ppu
def test_example_mha_sink_fwd_bhsd_full_attn():
    example_mha_sink_fwd_bhsd.main()


@tilelang.testing.requires_ppu
def test_example_mha_sink_fwd_bhsd_sliding_window():
    example_mha_sink_fwd_bhsd.main(window_size=128)


@tilelang.testing.requires_ppu
def test_example_mha_sink_bwd_bhsd():
    example_mha_sink_bwd_bhsd.main()


@tilelang.testing.requires_ppu
def test_example_mha_sink_bwd_bhsd_sliding_window():
    example_mha_sink_bwd_bhsd.main(window_size=128)


@tilelang.testing.requires_ppu
def test_example_gqa_sink_bwd_bhsd():
    example_gqa_sink_bwd_bhsd.main()


@tilelang.testing.requires_ppu
def test_example_gqa_sink_bwd_bhsd_sliding_window():
    example_gqa_sink_bwd_bhsd.main(window_size=128)


example_gqa_sink_fwd_varlen = _load_example("example_gqa_sink_fwd_varlen")

example_gqa_sink_bwd_varlen = _load_example("example_gqa_sink_bwd_varlen")


@tilelang.testing.requires_ppu
# The upstream CUDA compute-version gate (ge 9, 0) is vacuous on PPU:
# this backend always takes that branch, so the assertion below is the same one.
def test_example_gqa_sink_varlen():
    example_gqa_sink_fwd_varlen.main()  # non-causal
    example_gqa_sink_bwd_varlen.main()  # causal


if __name__ == "__main__":
    tilelang.testing.main()
