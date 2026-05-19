"""Semantic embeddings using sentence-transformers on Apple Silicon MPS.

The free, fully local embedding backend. Runs on M1's GPU via Metal Performance
Shaders — no API calls, no cost, works offline.

Model: all-mpnet-base-v2 (768-dim, strong semantic quality for music descriptions)
Device: MPS if available, CPU fallback.

Supports both single-track and batch embedding. audit.py uses batch for the
initial full-library run (much faster than one-at-a-time).

Cache: per track_id. Stored as lists (JSON-serialisable) in diskcache.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from ._cache import get_cache
from ._embed_text import build_description

load_dotenv(Path(__file__).parent.parent.parent / ".env")

_cache = get_cache("local_embed")
_MODEL_NAME = "all-mpnet-base-v2"
EMBED_DIM = 768


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    """Lazy-load the model on first use (downloads ~420 MB on first run)."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[local_embed] loading {_MODEL_NAME} on {device}...")
    m = SentenceTransformer(_MODEL_NAME, device=device)
    print(f"[local_embed] ready ({EMBED_DIM}d, device={device})")
    return m


def embed_single(track: dict, enriched: dict) -> np.ndarray:
    """Return a 768-dim embedding for one track. Cached by track_id."""
    track_id = track.get("id") or track.get("track", {}).get("id", "")

    if track_id and track_id in _cache:
        return np.array(_cache[track_id])

    description = build_description(track, enriched)
    vector = _model().encode(description, normalize_embeddings=True)

    if track_id:
        _cache[track_id] = vector.tolist()

    return vector


def embed_batch(
    items: list[tuple[dict, dict]],
    show_progress: bool = True,
) -> np.ndarray:
    """Embed a list of (track, enriched) pairs in one batched call.

    Returns a (N, 768) float32 array. Items already in cache are returned
    from cache; only cache misses are sent to the model.

    Args:
        items:         List of (track_dict, enriched_dict) pairs.
        show_progress: Show tqdm progress bar during encoding.

    Returns np.ndarray of shape (N, 768).
    """
    n = len(items)
    result = np.zeros((n, EMBED_DIM), dtype=np.float32)

    # Split into cached and uncached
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
        vectors = _model().encode(
            uncached_descriptions,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            batch_size=64,
        )
        for j, i in enumerate(uncached_indices):
            result[i] = vectors[j]
            track, _ = items[i]
            track_id = track.get("id") or track.get("track", {}).get("id", "")
            if track_id:
                _cache[track_id] = vectors[j].tolist()

    return result


def is_active() -> bool:
    """Return True if EMBED_BACKEND is 'local' (the default)."""
    return os.environ.get("EMBED_BACKEND", "local").lower() == "local"


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    test_track = {"id": "test_001", "name": "Creep", "artists": [{"name": "Radiohead"}],
                  "album": {"name": "Pablo Honey", "release_date": "1993"}}
    test_enriched = {
        "artist_names": ["Radiohead"],
        "spotify_genres": ["alternative rock", "art rock", "oxford indie"],
        "lastfm_track_tags": ["melancholy", "sad", "classic", "90s"],
        "lastfm_artist_tags": ["alternative", "britpop", "experimental"],
        "rb_energy": 0.52, "rb_valence": 0.18,
        "language": "en",
    }

    vec = embed_single(test_track, test_enriched)
    print(f"shape:  {vec.shape}")
    print(f"norm:   {np.linalg.norm(vec):.4f}  (should be ~1.0)")
    print(f"device: {'MPS' if torch.backends.mps.is_available() else 'CPU'}")
    print(f"sample: {vec[:6]}")
