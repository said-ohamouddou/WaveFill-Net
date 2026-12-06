"""Resumable caches of the slow test-set fills (HyperImpute, DiffPuter).

Each cache stores the `key` (data signatures and settings) it was made with: a partial
fill with another key is discarded, a finished one stops the run. Depends only on numpy
and json so it also imports in the hyperimpute environment.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def _meta(npz: Path) -> Path:
    return npz.with_suffix(".json")


def load_partial(npz: Path, key: dict) -> tuple[dict, dict]:
    """(arrays, ms per tree per wavelength) of an interrupted fill with this key, else
    two empty dicts; a cache written with another key is deleted."""
    if not npz.exists():
        return {}, {}
    meta = json.loads(_meta(npz).read_text()) if _meta(npz).exists() else {}
    if meta.get("key") != key:
        print(f"{npz.name}: written by a run with other data or settings; discarded", flush=True)
        npz.unlink()
        _meta(npz).unlink(missing_ok=True)
        return {}, {}
    return dict(np.load(npz)), meta["ms"]


def save_partial(npz: Path, key: dict, arrays: dict, ms: dict) -> None:
    np.savez(npz, **arrays)
    _meta(npz).write_text(json.dumps({"key": key, "ms": ms}))


def finished(npz: Path, key: dict) -> bool:
    """True if the final fill exists and was made with this key; exits if it exists with
    another one."""
    if not npz.exists():
        return False
    meta = json.loads(_meta(npz).read_text()) if _meta(npz).exists() else {}
    if meta.get("key") != key:
        diff = sorted(k for k in set(key) | set(meta.get("key", {}))
                      if key.get(k) != meta.get("key", {}).get(k))
        sys.exit(f"{npz} was made with other data or settings ({', '.join(diff) or 'no key'});"
                 " delete it to fill again")
    return True
