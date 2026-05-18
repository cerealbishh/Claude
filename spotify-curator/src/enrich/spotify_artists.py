"""Enrich tracks with Spotify artist micro-genre tags.

Spotify's artist objects carry the richest categorical genre signal available —
granular micro-genres like 'glitchcore', 'indie sleaze', 'filmi', 'desi hip hop'.
These come from artist pages, not the deprecated audio-features endpoint.

Cache: per artist_id. Many tracks share artists so cache hit rate is high after
the first pass. We batch up to 50 artist IDs per API call to stay efficient.
"""

import time
from typing import TYPE_CHECKING

import spotipy

from ._cache import get_cache

if TYPE_CHECKING:
    pass

_cache = get_cache("spotify_artists")

# Spotify allows up to 50 artist IDs per batch call
_BATCH = 50


def enrich(track: dict, sp: spotipy.Spotify) -> dict:
    """Return genre tags and metadata for all artists on a track.

    Args:
        track: Raw Spotify track object (the 'track' key inside a saved-track item).
        sp:    Authenticated Spotify client.

    Returns dict with keys:
        spotify_genres     list[str]  — deduplicated micro-genres from all artists
        artist_ids         list[str]
        artist_names       list[str]
        artist_popularities list[int] — 0–100 Spotify popularity per artist
    """
    artists = track.get("artists", [])
    if not artists:
        return {"spotify_genres": [], "artist_ids": [], "artist_names": [], "artist_popularities": []}

    artist_ids = [a["id"] for a in artists if a.get("id")]
    artist_names = [a.get("name", "") for a in artists]

    # Split into those we have cached vs those we need to fetch
    cached: dict[str, dict] = {}
    missing: list[str] = []
    for aid in artist_ids:
        if aid in _cache:
            cached[aid] = _cache[aid]
        else:
            missing.append(aid)

    # Batch-fetch missing artists
    if missing:
        for i in range(0, len(missing), _BATCH):
            batch = missing[i : i + _BATCH]
            result = sp.artists(batch)
            for artist in result.get("artists") or []:
                if artist:
                    _cache[artist["id"]] = artist
                    cached[artist["id"]] = artist
            if i + _BATCH < len(missing):
                time.sleep(0.05)  # gentle pacing between batches

    # Accumulate genres (deduplicate, preserve order)
    seen: set[str] = set()
    genres: list[str] = []
    popularities: list[int] = []

    for aid in artist_ids:
        artist = cached.get(aid, {})
        popularities.append(artist.get("popularity", 0))
        for g in artist.get("genres", []):
            if g not in seen:
                seen.add(g)
                genres.append(g)

    return {
        "spotify_genres": genres,
        "artist_ids": artist_ids,
        "artist_names": artist_names,
        "artist_popularities": popularities,
    }


if __name__ == "__main__":
    import os, sys
    from pathlib import Path
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent.parent.parent / ".env")
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from spotify_client import get_spotify

    sp = get_spotify()
    # Fetch a well-known track to test
    track = sp.track("11dFghVXANMlKmJXsNCbNl")  # "Cut to the Feeling" — Carly Rae Jepsen
    result = enrich(track, sp=sp)
    print("genres:     ", result["spotify_genres"])
    print("artists:    ", result["artist_names"])
    print("popularity: ", result["artist_popularities"])
