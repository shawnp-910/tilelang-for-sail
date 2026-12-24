from __future__ import annotations

import tilelang.testing

if not tilelang.testing.ppu_backend_compiled():
    collect_ignore_glob = ["*"]
