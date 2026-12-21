from __future__ import annotations

import tilelang.testing

SKIP_REASON = "PPU backend is not built into this library (configure with USE_PPU=ON)"
PPU_SUITE_GATED = not tilelang.testing.ppu_backend_compiled()

if PPU_SUITE_GATED:
    collect_ignore_glob = ["*"]


def pytest_collection_modifyitems(config, items):
    if PPU_SUITE_GATED:
        config._ppu_suite_gated = True
