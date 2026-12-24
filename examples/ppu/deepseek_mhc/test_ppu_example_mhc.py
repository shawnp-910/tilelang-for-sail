# PPU variant of examples/deepseek_mhc/test_example_mhc.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  2 case(s) measured green on both boards.
import importlib.util
from pathlib import Path

_UPSTREAM_DIR = Path(__file__).resolve().parents[2] / "deepseek_mhc"


def _load_example(name):
    """Load the upstream example module by path: it is a sibling of the upstream test, not a package."""
    spec = importlib.util.spec_from_file_location(name, _UPSTREAM_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import tilelang.testing

main_post = _load_example("example_mhc_post").main
main_pre = _load_example("example_mhc_pre").main


@tilelang.testing.requires_ppu
def test_mhc_post():
    main_post()


@tilelang.testing.requires_ppu
def test_mhc_pre():
    main_pre()


if __name__ == "__main__":
    tilelang.testing.main()
