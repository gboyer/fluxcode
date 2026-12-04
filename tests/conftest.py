# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
import atexit
import os
import shutil
import tempfile

# Compile signewton.prune's numba kernels from source on each run (signewton.codec itself is pure Rust).
# numba's cache=True checks only the timestamp of the file defining a function, not the constants
# and helpers it uses from other modules, so a warm cache can keep testing stale code. Must be set
# before numba is imported.
_cache_dir = tempfile.mkdtemp(prefix="signewton-prune-numba-")
os.environ["NUMBA_CACHE_DIR"] = _cache_dir
atexit.register(shutil.rmtree, _cache_dir, ignore_errors=True)
