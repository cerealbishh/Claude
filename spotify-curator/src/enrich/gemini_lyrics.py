"""Score song lyrics on emotional/thematic dimensions using Gemini Flash.

Produces 0.0–1.0 scores for ten dimensions that directly inform clustering:
  yearning · rage · defiance · dissociation · hedonism · nostalgia
  devotion · despair · eros · alienation

Only runs when lyrics are available from genius.py. Skipped automatically for
tracks where Genius didn't return lyrics.

Model: gemini-2.0-flash (free tier, 1,500 req/day).
Cache: keyed by a hash of the lyrics text — same lyrics never scored twice.
"""

import hashlib
import json
import os
import re
from pathlib import Path

import google.generativeai as genai
from dotenv import load_dotenv

from ._cache import get_cache

load_dotenv(Path(__file__).parent.parent.parent / ".env")

_cache = get_cache("gemini_lyrics")

_DIMENSIONS = [
    "yearning", "rage", "defiance", "dissociation", "hedonism",
    "nostalgia", "devotion", "despair", "eros", "alienation",
]

_SYSTEM = """You are scoring song lyrics for emotional and thematic content.
Return ONLY a valid JSON object — no explanation, no markdown, no extra text.
All values must be floats between 0.0 (absent) and 1.0 (strongly present)."""

_PROMPT_TEMPLATE = """Score these lyrics on each dimension (0.0 = absent, 1.0 = strongly present):

Dimensions: {dims}

Lyrics:
{lyrics}

Return exactly this JSON structure:
{{{json_keys}}}"""


def _model() -> genai.GenerativeModel:
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    return genai.GenerativeModel(
        model_name="gemini-2.0-flash",
        system_instruction=_SYSTEM,
    )


def enrich(track: dict, enriched_so_far: dict | None = None) -> dict:
    """Return lyrical dimension scores for a track.

    Reads lyrics from enriched_so_far["genius_lyrics"]. Returns all-None
    scores if lyrics are unavailable.

    Returns dict with keys:
        lyric_yearning, lyric_rage, lyric_defiance, lyric_dissociation,
        lyric_hedonism, lyric_nostalgia, lyric_devotion, lyric_despair,
        lyric_eros, lyric_alienation  — each float | None
        lyric_scored  bool
    """
    lyrics = (enriched_so_far or {}).get("genius_lyrics")
    if not lyrics:
        return _empty()

    # Cache by lyrics hash so identical lyrics (remasters, etc.) reuse results
    key = f"lyrics:{hashlib.sha256(lyrics.encode()).hexdigest()[:16]}"
    if key in _cache:
        return _cache[key]

    result = _score(lyrics)
    _cache[key] = result
    return result


def _score(lyrics: str) -> dict:
    # Truncate very long lyrics to ~2000 chars to stay within token budget
    excerpt = lyrics[:2000] if len(lyrics) > 2000 else lyrics

    json_keys = ", ".join(f'"{d}": 0.0' for d in _DIMENSIONS)
    prompt = _PROMPT_TEMPLATE.format(
        dims=", ".join(_DIMENSIONS),
        lyrics=excerpt,
        json_keys=json_keys,
    )

    try:
        response = _model().generate_content(prompt)
        raw = response.text.strip()

        # Strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        scores = json.loads(raw)
        result = {
            f"lyric_{dim}": float(scores.get(dim, 0.0))
            for dim in _DIMENSIONS
        }
        result["lyric_scored"] = True
        return result

    except Exception:
        return _empty()


def _empty() -> dict:
    return {f"lyric_{d}": None for d in _DIMENSIONS} | {"lyric_scored": False}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    # Test with known lyrics snippet
    fake_enriched = {
        "genius_lyrics": (
            "I don't care if it hurts, I wanna have control\n"
            "I want a perfect body, I want a perfect soul\n"
            "I want you to notice when I'm not around\n"
            "You're so fucking special, I wish I was special\n"
            "But I'm a creep, I'm a weirdo\n"
            "What the hell am I doing here? I don't belong here"
        )
    }
    result = enrich({}, enriched_so_far=fake_enriched)
    print(f"scored: {result['lyric_scored']}")
    for dim in _DIMENSIONS:
        val = result.get(f"lyric_{dim}")
        bar = "█" * int((val or 0) * 20)
        print(f"  {dim:<14} {val:.2f}  {bar}")
