"""Small helpers shared by the adapters: locating the repository root, putting a third-party repository on
sys.path, a stable hash split. Standard library only."""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
from pathlib import Path


def pa_world_root() -> Path:
    """Repository root. The environment variable PA_WORLD_ROOT takes precedence; otherwise the root is derived from the
    location of this file."""
    env = os.environ.get("PA_WORLD_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


def third_party_repo(name: str) -> Path | None:
    """Source checkout of a third-party package, if one is vendored next to this repo; otherwise None and the
    package is imported from site-packages (e.g. `pip install meta-agents-research-environments==1.2.0`)."""
    p = pa_world_root() / "reference_repos" / name
    return p if p.is_dir() else None


@contextlib.contextmanager
def import_from(repo: Path):
    """Temporarily put the root of a third-party repository at the front of sys.path and turn off .pyc writing, so
    that no __pycache__ is written into the read-only original.

    The repository root stays on sys.path (lazy imports of the imported modules still need it); only
    dont_write_bytecode is restored.
    """
    s = str(repo) if repo is not None else None
    if s is not None and s not in sys.path:
        sys.path.insert(0, s)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = old


def hash_split(key: str, test_ratio: float = 0.2) -> str:
    """Stable train/test split by the sha256 of key. The same key gives the same result on any machine and any
    Python version."""
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return "test" if (h % 10_000) < int(test_ratio * 10_000) else "train"
