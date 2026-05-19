"""Fetch song lyrics from Genius.

Lyrics are only fetched for tracks flagged as theme-critical (emotionally
specific clusters where lyrical content matters — Bollywood yearning, breakup
pop, etc.). Skipped by default for genre-only clusters like gym, dance.

The lyrics text feeds into claude_lyrics.py for emotional scoring.

Cache: per (artist, track) normalised. Lyrics don't change, so cache is permanent.
"""

import os
import re
from pathlib import Path

import lyricsgenius
from dotenv import load_dotenv

from ._cache import get_cache

load_dotenv(Path(__file__).parent.parent.parent / ".env")

_cache = get_cache("genius")


def _client() -> lyricsgenius.Genius | None:
    token = os.environ.get("GENIUS_CLIENT_ACCESS_TOKEN") or os.environ.get("GENIUS_ACCESS_TOKEN")
    if not token:
        return None
    return lyricsgenius.Genius(
        token,
        verbose=False,
        remove_section_headers=True,
        skip_non_songs=True,
        timeout=10,
        retries=2,
    )


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().strip())


def enrich(track: dict) -> dict:
    """Return lyrics text for a track (if available and Genius is configured).

    Returns dict with keys:
        genius_lyrics   str | None   — full lyrics text
        genius_url      str | None   — Genius song URL
        genius_found    bool
    """
    artist_name = (track.get("artists") or [{}])[0].get("name", "")
    track_name  = track.get("name", "")

    if not artist_name or not track_name:
        return _empty()

    key = f"lyrics:{_norm(artist_name)}::{_norm(track_name)}"
    if key in _cache:
        return _cache[key]

    genius = _client()
    if genius is None:
        return _empty(note="GENIUS_ACCESS_TOKEN not set")

    try:
        song = genius.search_song(track_name, artist_name)
    except Exception:
        song = None

    if not song or not song.lyrics:
        result = _empty()
    else:
        # Strip the "X Embed" artifact Genius appends
        lyrics = re.sub(r"\d+EmbedShare URLCopyEmbedCopy$", "", song.lyrics).strip()
        # Remove "[Verse 1]", "[Chorus]" etc section markers
        lyrics = re.sub(r"\[.*?\]", "", lyrics).strip()
        result = {
            "genius_lyrics": lyrics,
            "genius_url":    song.url,
            "genius_found":  True,
        }

    _cache[key] = result
    return result


def _empty(note: str = "") -> dict:
    return {
        "genius_lyrics": None,
        "genius_url":    None,
        "genius_found":  False,
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    test_track = {"name": "Creep", "artists": [{"name": "Radiohead"}]}
    result = enrich(test_track)
    print(f"found: {result['genius_found']}")
    if result["genius_found"]:
        print(f"url:   {result['genius_url']}")
        snippet = (result["genius_lyrics"] or "")[:300]
        print(f"lyrics snippet:\n{snippet}...")
    else:
        print("(GENIUS_ACCESS_TOKEN not set or track not found)")
