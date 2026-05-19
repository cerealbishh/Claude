"""Enrich tracks with ReccoBeats audio features.

ReccoBeats is a free community API that provides the same audio feature metrics
Spotify deprecated in November 2024: valence, energy, danceability, acousticness,
instrumentalness, liveness, speechiness, loudness, tempo, key, mode.

API: https://api.reccobeats.com  (no auth required)
Docs: https://reccobeats.com/docs

⚠  Methodology is undocumented and accuracy is unvalidated — treat as directional
   signal, not ground truth. Values correlate with the old Spotify features but
   aren't identical.

Rate limit: minimum 0.5s between requests (enforced here as 0.55s to stay safe).
Cache: per Spotify track_id.
"""

import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from ._cache import get_cache

load_dotenv(Path(__file__).parent.parent.parent / ".env")

_cache = get_cache("reccobeats")
_REQ_GAP = 0.55  # seconds between requests

# ReccoBeats endpoint — verify against current docs if this returns 404
_BASE = "https://api.reccobeats.com/v1"


@retry(
    retry=retry_if_exception_type(httpx.HTTPStatusError),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=False,
)
def _fetch_raw(track_id: str) -> dict | None:
    """Make a single API request. Returns None on 404 (track not in dataset)."""
    url = f"{_BASE}/track/{track_id}"
    with httpx.Client(timeout=10) as client:
        resp = client.get(url)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()


def enrich(track: dict) -> dict:
    """Return ReccoBeats audio features for a track.

    Returns dict with keys (all float | None):
        rb_valence        — musical positiveness (0 = sad, 1 = happy)
        rb_energy         — perceptual intensity and activity
        rb_danceability   — suitability for dancing
        rb_acousticness   — acoustic instrument confidence
        rb_instrumentalness — lack of vocals
        rb_liveness       — presence of live audience
        rb_speechiness    — spoken word presence
        rb_loudness       — overall loudness in dB (typically -60 to 0)
        rb_tempo          — estimated BPM
        rb_key            — int (0=C, 1=C#, ..., 11=B)
        rb_mode           — int (0=minor, 1=major)
        rb_found          — bool
    """
    track_id = track.get("id") or track.get("track", {}).get("id")
    if not track_id:
        return _empty()

    key = f"track:{track_id}"
    if key in _cache:
        return _cache[key]

    time.sleep(_REQ_GAP)
    try:
        data = _fetch_raw(track_id)
    except Exception:
        data = None

    if not data:
        result = _empty()
        _cache[key] = result
        return result

    # ReccoBeats response keys may vary — try common patterns
    def _get(*names: str) -> float | None:
        for n in names:
            if n in data:
                try:
                    return float(data[n])
                except (TypeError, ValueError):
                    pass
        return None

    result = {
        "rb_valence":          _get("valence"),
        "rb_energy":           _get("energy"),
        "rb_danceability":     _get("danceability"),
        "rb_acousticness":     _get("acousticness"),
        "rb_instrumentalness": _get("instrumentalness"),
        "rb_liveness":         _get("liveness"),
        "rb_speechiness":      _get("speechiness"),
        "rb_loudness":         _get("loudness"),
        "rb_tempo":            _get("tempo"),
        "rb_key":              int(data["key"]) if "key" in data else None,
        "rb_mode":             int(data["mode"]) if "mode" in data else None,
        "rb_found":            True,
    }

    _cache[key] = result
    return result


def _empty() -> dict:
    return {
        "rb_valence": None, "rb_energy": None, "rb_danceability": None,
        "rb_acousticness": None, "rb_instrumentalness": None, "rb_liveness": None,
        "rb_speechiness": None, "rb_loudness": None, "rb_tempo": None,
        "rb_key": None, "rb_mode": None, "rb_found": False,
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent.parent / ".env")

    # "Blinding Lights" by The Weeknd — well-known Spotify ID for testing
    test_track = {"id": "0VjIjW4GlUZAMYd2vXMi3b"}
    result = enrich(test_track)
    print(f"found:        {result['rb_found']}")
    if result["rb_found"]:
        print(f"energy:       {result['rb_energy']}")
        print(f"valence:      {result['rb_valence']}")
        print(f"danceability: {result['rb_danceability']}")
        print(f"tempo:        {result['rb_tempo']} BPM")
    else:
        print("Track not in ReccoBeats dataset (API may use different endpoint — check docs)")
