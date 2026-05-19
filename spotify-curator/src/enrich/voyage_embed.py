"""Semantic embeddings using Voyage AI — premium opt-in backend.

Higher quality than local sentence-transformers for music/aesthetic text,
especially for large libraries (10k+ tracks) where subtle distinctions matter.

Model: voyage-3.5 (1024-dim)
Cost:  paid API — check dash.voyageai.com for current pricing
Free tier: limited; a 5k-track library will exhaust it in one run

Activate by setting EMBED_BACKEND=voyage in .env.
Default backend is local (sentence-transformers + MPS, free).

Cache: per track_id, same pattern as local_embed.py.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import voyageai
from dotenv import load_dotenv

from ._cache import get_cache
from ._embed_text import build_description

load_dotenv(Path(__file__).parent.parent.parent / ".env")

_cache = get_cache("voyage_embed")
_MODEL = "voyage-3.5"
EMBED_DIM = 1024
_BATCH_SIZE = 128  # Voyage API max per request


def _client() -> voyageai.Client:
    return voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])


def embed_single(track: dict, enriched: dict) -> np.ndarray:
    """Return a 1024-dim embedding for one track. Cached by track_id."""
    track_id = track.get("id") or track.get("track", {}).get("id", "")

    if track_id and track_id in _cache:
        return np.array(_cache[track_id])

    description = build_description(track, enriched)
    result = _client().embed([description], model=_MODEL, input_type="document")
    vector = np.array(result.embeddings[0], dtype=np.float32)

    if track_id:
        _cache[track_id] = vector.tolist()

    return vector


def embed_batch(
    items: list[tuple[dict, dict]],
    show_progress: bool = True,
) -> np.ndarray:
    """Embed a list of (track, enriched) pairs. Returns (N, 1024) array.

    Batches API calls to stay within Voyage's per-request limit.
    """
    n = len(items)
    result = np.zeros((n, EMBED_DIM), dtype=np.float32)

    uncached_indices: list[int] = []
    uncached_descriptions: list[str] = []

    for i, (track, enriched) in enumerate(items):
        track_id = track.get("id") or track.get("track", {}).get("id", "")
        if track_id and track_id in _cache:
            result[i] = np.array(_cache[track_id])
        else:
            uncached_indices.append(i)
            uncached_descriptions.append(build_description(track, enriched))

    if uncached_descriptions:
        client = _client()
        if show_progress:
            print(f"[voyage_embed] embedding {len(uncached_descriptions)} tracks...")

        all_vectors: list[list[float]] = []
        for start in range(0, len(uncached_descriptions), _BATCH_SIZE):
            batch = uncached_descriptions[start : start + _BATCH_SIZE]
            r = client.embed(batch, model=_MODEL, input_type="document")
            all_vectors.extend(r.embeddings)

        for j, i in enumerate(uncached_indices):
            vec = np.array(all_vectors[j], dtype=np.float32)
            result[i] = vec
            track, _ = items[i]
            track_id = track.get("id") or track.get("track", {}).get("id", "")
            if track_id:
                _cache[track_id] = all_vectors[j]

    return result


def is_active() -> bool:
    """Return True if EMBED_BACKEND is 'voyage'."""
    return os.environ.get("EMBED_BACKEND", "local").lower() == "voyage"
