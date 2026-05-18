"""Shared diskcache factory for enrichers.

Each enricher gets its own sub-directory under data/raw/<name>/ so caches stay
separate and can be independently cleared without touching other sources.
"""

from pathlib import Path
from diskcache import Cache

_ROOT = Path(__file__).parent.parent.parent / "data" / "raw"


def get_cache(name: str) -> Cache:
    """Return a persistent Cache stored at data/raw/<name>/."""
    d = _ROOT / name
    d.mkdir(parents=True, exist_ok=True)
    return Cache(str(d))
