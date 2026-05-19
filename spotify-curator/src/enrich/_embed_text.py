"""Build a structured natural-language description of a track for embedding.

This is the text that gets fed into sentence-transformers or Voyage AI.
The quality of this description directly determines clustering quality — it
should capture genre, mood, energy, lyrical themes, era, and cultural context
in a way that a language model's semantic space can reason about.

Used by both local_embed.py and voyage_embed.py.
"""

from __future__ import annotations


def build_description(track: dict, enriched: dict) -> str:
    """Compose a ~150–250 token description of a track from all enrichment data.

    Args:
        track:    Raw Spotify track object.
        enriched: Merged enrichment dict from all prior enrichers.

    Returns a multi-line string ready to embed.
    """
    # ── Core identity ─────────────────────────────────────────────────────────
    artist = ", ".join(
        enriched.get("artist_names")
        or [a.get("name", "") for a in (track.get("artists") or [])]
    )
    title  = track.get("name", "")
    album  = (track.get("album") or {}).get("name", "")

    # Prefer MusicBrainz original year; fall back to Spotify album release date
    year: int | None = enriched.get("mb_original_year")
    if not year:
        date_str = (track.get("album") or {}).get("release_date", "")
        try:
            year = int(date_str[:4]) if date_str else None
        except ValueError:
            year = None

    # ── Categorical tags ──────────────────────────────────────────────────────
    genres      = enriched.get("spotify_genres", [])[:8]
    track_tags  = enriched.get("lastfm_track_tags", [])[:10]
    artist_tags = enriched.get("lastfm_artist_tags", [])[:6]
    all_tags    = list(dict.fromkeys(track_tags + artist_tags))[:12]

    # ── Audio character (ReccoBeats) ──────────────────────────────────────────
    energy       = enriched.get("rb_energy")
    valence      = enriched.get("rb_valence")
    danceability = enriched.get("rb_danceability")
    acousticness = enriched.get("rb_acousticness")
    tempo        = enriched.get("rb_tempo")

    audio_words: list[str] = []
    if energy is not None:
        if energy > 0.72:   audio_words.append("high energy")
        elif energy < 0.28: audio_words.append("low energy")
    if valence is not None:
        if valence > 0.70:   audio_words.append("uplifting")
        elif valence < 0.30: audio_words.append("melancholy")
    if danceability is not None and danceability > 0.70:
        audio_words.append("danceable")
    if acousticness is not None and acousticness > 0.60:
        audio_words.append("acoustic")
    if tempo is not None:
        if tempo > 145: audio_words.append("fast tempo")
        elif tempo < 78: audio_words.append("slow tempo")

    # ── Lyrical themes (Claude scoring) ──────────────────────────────────────
    # Keys look like "lyric_yearning", "lyric_rage", etc.
    themes = {
        k.replace("lyric_", ""): v
        for k, v in enriched.items()
        if k.startswith("lyric_") and isinstance(v, (int, float)) and v >= 0.35
    }
    top_themes = sorted(themes.items(), key=lambda x: -x[1])[:4]

    # ── Language ──────────────────────────────────────────────────────────────
    lang = enriched.get("language", "en")

    # ── Assemble ─────────────────────────────────────────────────────────────
    lines: list[str] = []

    year_str = f" ({year})" if year else ""
    lines.append(f"{artist} — {title}")
    if album:
        lines.append(f"Album: {album}{year_str}")

    if genres:
        lines.append(f"Genres: {', '.join(genres)}")

    if all_tags:
        lines.append(f"Tags: {', '.join(all_tags)}")

    if audio_words:
        lines.append(f"Sound: {', '.join(audio_words)}")

    if top_themes:
        theme_str = ", ".join(f"{name} ({score:.2f})" for name, score in top_themes)
        lines.append(f"Themes: {theme_str}")

    if lang and lang not in ("en", ""):
        lines.append(f"Language: {lang}")

    return "\n".join(lines)
