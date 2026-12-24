# PPU variant of examples/convolution/test_example_convolution.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  2 case(s) measured green on both boards.
import importlib.util
from pathlib import Path

_UPSTREAM_DIR = Path(__file__).resolve().parents[2] / "convolution"


def _load_example(name):
    """Load the upstream example module by path: it is a sibling of the upstream test, not a package."""
    spec = importlib.util.spec_from_file_location(name, _UPSTREAM_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import tilelang.testing

example_convolution = _load_example("example_convolution")
example_convolution_autotune = _load_example("example_convolution_autotune")


@tilelang.testing.requires_ppu
def test_example_convolution():
    example_convolution.main([])


@tilelang.testing.requires_ppu
def test_example_convolution_autotune():
    example_convolution_autotune.main()


if __name__ == "__main__":
    tilelang.testing.main()
