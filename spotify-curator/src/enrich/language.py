"""Detect primary language of a track from its title and artist name.

Uses langdetect (pure Python, no API calls, no cache needed — it's fast).
Also applies hard-coded heuristics for Hindi/Bollywood tracks that langdetect
frequently misclassifies (short Devanagari-transliterated titles look ambiguous).

The language code is a key hard-split signal in cluster.py: English and
Hindi-Bollywood cluster independently regardless of other feature similarity.
"""

import re
from langdetect import detect, DetectorFactory, LangDetectException

# Seed for reproducibility — langdetect is non-deterministic by default
DetectorFactory.seed = 42

# Common Bollywood/Hindi artist name fragments (transliterated) that langdetect
# can't see because they're in Roman script. Extend this list as needed.
_HINDI_ARTIST_HINTS = {
    "arijit singh", "lata mangeshkar", "kishore kumar", "rafi", "asha bhosle",
    "shreya ghoshal", "sonu nigam", "udit narayan", "alka yagnik", "kumar sanu",
    "sunidhi chauhan", "shankar mahadevan", "a.r. rahman", "ar rahman",
    "pritam", "vishal shekhar", "vishal-shekhar", "amit trivedi",
    "nucleya", "badshah", "yo yo honey singh", "divine", "raftaar",
    "neha kakkar", "darshan raval", "jubin nautiyal", "b praak",
    "guru randhawa", "diljit dosanjh", "ap dhillon", "satinder sartaj",
}

# Common Bollywood film keywords in track titles
_HINDI_TITLE_HINTS = re.compile(
    r"\b(pyaar|mohabbat|dil|ishq|zindagi|yaar|tujhe|mujhe|kuch|tera|mera|"
    r"woh|tum|hum|aaja|aa ja|jaana|jaane|raat|subah|sapna|duniya|kal|aaj|"
    r"naina|aankhein|khushi|gham|alvida|intezaar|judaai|bewafa|dilbar|"
    r"nachna|naach|bhangra|filmi|bollywood)\b",
    re.IGNORECASE,
)


def enrich(track: dict) -> dict:
    """Detect the primary language of a track.

    Returns dict with keys:
        language          str   — ISO 639-1 code: 'en', 'hi', 'es', 'fr', etc.
        language_source   str   — 'heuristic' | 'detected' | 'fallback'
        is_english        bool
        is_hindi          bool  — includes Punjabi (shares Devanagari script origin)
    """
    artist_name = " ".join(a.get("name", "") for a in (track.get("artists") or []))
    track_name  = track.get("name", "")
    album_name  = (track.get("album") or {}).get("name", "")
    combined    = f"{artist_name} {track_name} {album_name}".strip()

    # ── Heuristic: known Hindi/Bollywood artists ─────────────────────────────
    artist_lower = artist_name.lower()
    if any(hint in artist_lower for hint in _HINDI_ARTIST_HINTS):
        return _result("hi", "heuristic")

    # ── Heuristic: Hindi keyword in title ────────────────────────────────────
    if _HINDI_TITLE_HINTS.search(track_name):
        return _result("hi", "heuristic")

    # ── langdetect on combined text ───────────────────────────────────────────
    if len(combined) >= 4:
        try:
            lang = detect(combined)
            return _result(lang, "detected")
        except LangDetectException:
            pass

    # ── Fallback: assume English ──────────────────────────────────────────────
    return _result("en", "fallback")


def _result(lang: str, source: str) -> dict:
    return {
        "language":        lang,
        "language_source": source,
        "is_english":      lang in ("en",),
        "is_hindi":        lang in ("hi", "pa"),  # Hindi + Punjabi cluster together
    }


if __name__ == "__main__":
    tests = [
        {"name": "Creep",              "artists": [{"name": "Radiohead"}]},
        {"name": "Tum Hi Ho",          "artists": [{"name": "Arijit Singh"}]},
        {"name": "Raataan Lambiyan",   "artists": [{"name": "Jubin Nautiyal"}]},
        {"name": "Blinding Lights",    "artists": [{"name": "The Weeknd"}]},
        {"name": "Despacito",          "artists": [{"name": "Luis Fonsi"}]},
        {"name": "Pyaar Ki Ek Kahani", "artists": [{"name": "KK"}]},
        {"name": "Levitating",         "artists": [{"name": "Dua Lipa"}]},
    ]
    for t in tests:
        r = enrich(t)
        flag = "🇮🇳" if r["is_hindi"] else ("🇬🇧" if r["is_english"] else "🌐")
        print(f"{flag}  {r['language']} ({r['language_source']:<10})  {t['artists'][0]['name']} — {t['name']}")
