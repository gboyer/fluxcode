# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Import this before signewton.prune in a benchmark or report script: it points numba's cache at a
directory named by a hash of the signewton.prune sources.

numba's cache=True checks only the timestamp of the file defining a kernel, not the helpers and
constants it inlines from other modules, so editing a helper leaves a cached kernel running the
old code. Keyed on every signewton.prune source file, an edit anywhere starts a fresh cache, and
unchanged code keeps a warm one. The tests use a throwaway cache instead (tests/conftest.py).
An explicit NUMBA_CACHE_DIR is respected.
"""

import hashlib
import os
from pathlib import Path

if "NUMBA_CACHE_DIR" not in os.environ:
    _root = Path(__file__).resolve().parents[1]
    _sources = sorted((_root / "signewton" / "prune").glob("*.py"))
    _digest = hashlib.sha256(
        b"".join(p.name.encode() + p.read_bytes() for p in _sources)
    ).hexdigest()[:16]
    _cache = Path(os.environ.get("TMPDIR", "/tmp")) / f"signewton-prune-numba-{_digest}"
    os.environ["NUMBA_CACHE_DIR"] = str(_cache)
