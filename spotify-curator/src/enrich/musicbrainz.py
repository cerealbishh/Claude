"""Enrich tracks with MusicBrainz metadata.

MusicBrainz provides:
  - Original release year (not the Spotify album date, which reflects re-releases)
  - Language of the lyrics (from the Work entity)
  - Canonical MusicBrainz recording/release IDs

Rate limit: 1 req/s strictly enforced. musicbrainzngs handles this automatically
via set_rate_limit(), but we also sleep explicitly to be safe.

Cache: keyed by (artist, track) normalised. MBIDs are stable forever once found.
"""

import os
import re
import time
from pathlib import Path

import musicbrainzngs
from dotenv import load_dotenv

from ._cache import get_cache

load_dotenv(Path(__file__).parent.parent.parent / ".env")

_cache = get_cache("musicbrainz")

# Set user-agent (required by MusicBrainz API terms of service)
_CONTACT = os.environ.get("MUSICBRAINZ_CONTACT", "spotify-curator-user")
musicbrainzngs.set_useragent("spotify-curator", "0.1", _CONTACT)
musicbrainzngs.set_rate_limit(limit_or_interval=1.0)  # 1 req/s


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().strip())


def enrich(track: dict) -> dict:
    """Return MusicBrainz metadata for a track.

    Returns dict with keys:
        mb_recording_id  str | None   — MusicBrainz recording MBID
        mb_release_id    str | None   — earliest known release MBID
        mb_original_year int | None   — year of original release
        mb_language      str | None   — ISO 639-3 language code (e.g. 'eng', 'hin')
        mb_found         bool
    """
    artist_name = (track.get("artists") or [{}])[0].get("name", "")
    track_name  = track.get("name", "")

    if not artist_name or not track_name:
        return _empty()

    key = f"rec:{_norm(artist_name)}::{_norm(track_name)}"
    if key in _cache:
        return _cache[key]

    result = _fetch(artist_name, track_name)
    _cache[key] = result
    return result


def _fetch(artist_name: str, track_name: str) -> dict:
    try:
        resp = musicbrainzngs.search_recordings(
            recording=track_name,
            artist=artist_name,
            limit=5,
        )
        time.sleep(1.0)
    except Exception:
        return _empty()

    recordings = resp.get("recording-list", [])
    if not recordings:
        return _empty()

    # Pick the best match: prefer exact title+artist case-insensitively
    recording = _best_match(recordings, artist_name, track_name)
    if not recording:
        return _empty()

    mb_recording_id = recording.get("id")
    mb_release_id, mb_original_year = _earliest_release(recording)
    mb_language = _get_language(recording)

    return {
        "mb_recording_id":  mb_recording_id,
        "mb_release_id":    mb_release_id,
        "mb_original_year": mb_original_year,
        "mb_language":      mb_language,
        "mb_found":         True,
    }


def _best_match(recordings: list[dict], artist: str, title: str) -> dict | None:
    """Return the recording that best matches artist + title."""
    artist_l = artist.lower()
    title_l  = title.lower()

    # Exact title match with artist present
    for rec in recordings:
        if rec.get("title", "").lower() == title_l:
            credits = rec.get("artist-credit", [])
            for credit in credits:
                if isinstance(credit, dict):
                    name = credit.get("artist", {}).get("name", "").lower()
                    if name and artist_l in name or name in artist_l:
                        return rec

    # Fallback: first result with matching title
    for rec in recordings:
        if rec.get("title", "").lower() == title_l:
            return rec

    # Last resort: first result
    return recordings[0] if recordings else None


def _earliest_release(recording: dict) -> tuple[str | None, int | None]:
    """Return (release_id, year) of the earliest release of a recording."""
    releases = recording.get("release-list", [])
    best_year: int | None = None
    best_id:   str | None = None

    for rel in releases:
        date = rel.get("date", "")
        if date:
            try:
                year = int(date[:4])
                if best_year is None or year < best_year:
                    best_year = year
                    best_id = rel.get("id")
            except ValueError:
                pass

    return best_id, best_year


def _get_language(recording: dict) -> str | None:
    """Try to get lyrics language from the associated Work entity.

    This requires an extra API call; we skip it if work relations aren't
    included in the recording (they usually aren't in search results — only
    in get_recording_by_id with includes=['work-rels']).
    """
    work_rels = recording.get("work-relation-list", [])
    if not work_rels:
        return None

    try:
        work_id = work_rels[0]["work"]["id"]
        time.sleep(1.0)
        work_resp = musicbrainzngs.get_work_by_id(work_id, includes=["languages"])
        language = work_resp["work"].get("language")
        return language
    except Exception:
        return None


def _empty() -> dict:
    return {
        "mb_recording_id":  None,
        "mb_release_id":    None,
        "mb_original_year": None,
        "mb_language":      None,
        "mb_found":         False,
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    test_track = {
        "name": "Creep",
        "artists": [{"name": "Radiohead"}],
    }
    result = enrich(test_track)
    print(f"found:         {result['mb_found']}")
    print(f"recording ID:  {result['mb_recording_id']}")
    print(f"original year: {result['mb_original_year']}")
    print(f"language:      {result['mb_language']}")
