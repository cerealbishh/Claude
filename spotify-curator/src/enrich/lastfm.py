"""Enrich tracks with Last.fm community tags and play counts.

Last.fm community tags are free-form labels applied by millions of listeners:
  track-level: 'melancholy', 'driving', 'rainy day', 'late night', 'breakup'
  artist-level: 'female vocalists', 'indie', '90s', 'british'

These tags carry cultural/emotional meaning that Spotify genre tags don't — they
describe *context and feeling* rather than genre family.

Rate limit: 5 req/s max. We sleep between calls to stay well under.
Cache: keyed by (artist, track) normalised lower-case.
"""

import os
import re
import time
from pathlib import Path

import pylast
from dotenv import load_dotenv

from ._cache import get_cache

load_dotenv(Path(__file__).parent.parent.parent / ".env")

_cache = get_cache("lastfm")
_REQ_GAP = 0.22  # seconds between API calls (staying safely under 5/s)
_TOP_TAGS = 15   # number of top tags to fetch per track/artist


def _network() -> pylast.LastFMNetwork:
    return pylast.LastFMNetwork(api_key=os.environ["LASTFM_API_KEY"])


def _norm(s: str) -> str:
    """Normalise a string for use as a cache key."""
    return re.sub(r"\s+", " ", s.lower().strip())


def enrich(track: dict) -> dict:
    """Return Last.fm tags and play count for a track.

    Returns dict with keys:
        lastfm_track_tags   list[str]       — top community track tags
        lastfm_artist_tags  list[str]       — top community artist tags
        lastfm_playcount    int | None      — global track play count
        lastfm_listeners    int | None      — unique listeners
        lastfm_found        bool            — False if track not found on Last.fm
    """
    artist_name = (track.get("artists") or [{}])[0].get("name", "")
    track_name  = track.get("name", "")

    if not artist_name or not track_name:
        return _empty(found=False)

    key = f"track:{_norm(artist_name)}::{_norm(track_name)}"
    if key in _cache:
        return _cache[key]

    net = _network()
    result = _fetch(net, artist_name, track_name)
    _cache[key] = result
    return result


def _fetch(net: pylast.LastFMNetwork, artist_name: str, track_name: str) -> dict:
    track_tags:  list[str] = []
    artist_tags: list[str] = []
    playcount:   int | None = None
    listeners:   int | None = None
    found = False

    # ── Track tags + stats ───────────────────────────────────────────────────
    try:
        lfm_track = net.get_track(artist_name, track_name)
        time.sleep(_REQ_GAP)

        top = lfm_track.get_top_tags(limit=_TOP_TAGS)
        track_tags = [t.item.name for t in top if t.item]
        time.sleep(_REQ_GAP)

        playcount = lfm_track.get_playcount()
        time.sleep(_REQ_GAP)

        listeners = lfm_track.get_listener_count()
        time.sleep(_REQ_GAP)

        found = True
    except pylast.WSError:
        # Track not found on Last.fm — not an error, just missing
        pass
    except Exception:
        pass

    # ── Artist tags (valuable even when track isn't found) ───────────────────
    try:
        lfm_artist = net.get_artist(artist_name)
        time.sleep(_REQ_GAP)
        top = lfm_artist.get_top_tags(limit=_TOP_TAGS)
        artist_tags = [t.item.name for t in top if t.item]
        time.sleep(_REQ_GAP)
        found = found or bool(artist_tags)
    except (pylast.WSError, Exception):
        pass

    return {
        "lastfm_track_tags":  track_tags,
        "lastfm_artist_tags": artist_tags,
        "lastfm_playcount":   playcount,
        "lastfm_listeners":   listeners,
        "lastfm_found":       found,
    }


def _empty(found: bool = False) -> dict:
    return {
        "lastfm_track_tags":  [],
        "lastfm_artist_tags": [],
        "lastfm_playcount":   None,
        "lastfm_listeners":   None,
        "lastfm_found":       found,
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    # Test with a well-known track
    test_track = {
        "name": "Creep",
        "artists": [{"name": "Radiohead"}],
    }
    result = enrich(test_track)
    print(f"found:        {result['lastfm_found']}")
    print(f"track tags:   {result['lastfm_track_tags']}")
    print(f"artist tags:  {result['lastfm_artist_tags']}")
    print(f"playcount:    {result['lastfm_playcount']:,}" if result['lastfm_playcount'] else "playcount: n/a")
