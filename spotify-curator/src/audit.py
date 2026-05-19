"""Phase 1: pull full Spotify library, enrich every track, write tracks.parquet.

Outputs
───────
  data/enriched/tracks.parquet    one row per unique track, all enrichment fields
  reports/audit_<timestamp>.md    coverage stats, top genres/tags, language breakdown

Usage
─────
  python -m audit           # normal run (uses disk cache for Spotify + all enrichers)
  python -m audit --force   # re-fetch from Spotify API (enricher caches still apply)
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)

_ROOT = Path(__file__).parent.parent
load_dotenv(_ROOT / ".env")
sys.path.insert(0, str(Path(__file__).parent))

from spotify_client import (
    get_liked_songs,
    get_playlists,
    get_saved_albums,
    get_spotify,
)
from enrich import (
    every_noise,
    gemini_lyrics,
    genius,
    language,
    lastfm,
    local_embed,
    musicbrainz,
    reccobeats,
    spotify_artists,
    voyage_embed,
)

console = Console()

ENRICH_DIR  = _ROOT / "data" / "enriched"
REPORTS_DIR = _ROOT / "reports"


# ── Library collection ────────────────────────────────────────────────────────

def collect_library(
    sp, force: bool = False
) -> tuple[list[dict], dict[str, list[str]]]:
    """Return (items, cooccurrence).

    items        — deduplicated list of track items (liked + saved album tracks)
    cooccurrence — track_id → list of legacy playlist IDs the track already sits in
    """
    liked     = get_liked_songs(sp, force=force)
    albums    = get_saved_albums(sp, force=force)
    playlists = get_playlists(sp, force=force)

    # Build co-occurrence from existing playlists (soft clustering constraint)
    cooccurrence: dict[str, list[str]] = {}
    for pl in playlists:
        pl_id = pl["id"]
        for item in pl.get("_tracks", []):
            t = (item.get("track") or {})
            tid = t.get("id")
            if tid:
                cooccurrence.setdefault(tid, [])
                if pl_id not in cooccurrence[tid]:
                    cooccurrence[tid].append(pl_id)

    # Deduplicate tracks — liked songs are the primary source (richer metadata)
    seen: dict[str, dict] = {}

    for item in liked:
        t = item.get("track") or {}
        tid = t.get("id")
        if tid and tid not in seen:
            seen[tid] = item

    for album_item in albums:
        album = album_item.get("album") or {}
        for t in (album.get("tracks", {}).get("items") or []):
            if not t:
                continue
            tid = t.get("id")
            if tid and tid not in seen:
                t_with_album = dict(t, album=album)
                seen[tid] = {
                    "track": t_with_album,
                    "added_at": album_item.get("added_at", ""),
                }

    items = list(seen.values())

    liked_ids  = {(i.get("track") or {}).get("id") for i in liked}
    album_only = sum(1 for tid in seen if tid not in liked_ids)

    console.print(f"[bold green]Library: {len(items):,} unique tracks[/bold green]")
    console.print(f"  [dim]{len(liked):,} liked songs[/dim]")
    console.print(f"  [dim]{album_only:,} from saved albums only[/dim]")
    console.print(
        f"  [dim]{sum(1 for v in cooccurrence.values() if v):,}"
        " already in ≥1 legacy playlist[/dim]"
    )

    return items, cooccurrence


# ── Enrichment ────────────────────────────────────────────────────────────────

def _enrich_one(item: dict) -> dict:
    """Run all enrichers for a single track. Returns flat enriched dict.

    Wave 1 enrichers (independent, parallel):
        spotify_artists, lastfm, musicbrainz, reccobeats, genius

    Wave 2 enrichers (depend on wave 1 results, sequential):
        every_noise (needs spotify_genres)
        language    (standalone but fast, no API)
        gemini_lyrics (needs genius_lyrics)
    """
    track: dict = item.get("track") or item
    enriched: dict = {}

    wave1: dict[str, object] = {
        "spotify_artists": lambda: spotify_artists.enrich(track),
        "lastfm":          lambda: lastfm.enrich(track),
        "musicbrainz":     lambda: musicbrainz.enrich(track),
        "reccobeats":      lambda: reccobeats.enrich(track),
        "genius":          lambda: genius.enrich(track),
    }
    with ThreadPoolExecutor(max_workers=5) as ex:
        futures = {ex.submit(fn): name for name, fn in wave1.items()}  # type: ignore[arg-type]
        for fut in as_completed(futures):
            try:
                enriched.update(fut.result())
            except Exception:
                pass  # partial enrichment is fine — missing fields become NaN

    enriched.update(every_noise.enrich(track, enriched_so_far=enriched))
    enriched.update(language.enrich(track))
    enriched.update(gemini_lyrics.enrich(track, enriched_so_far=enriched))

    return enriched


def run_enrichment(items: list[dict]) -> list[dict]:
    """Enrich all tracks. Sequential across tracks, parallel across enricher types."""
    results: list[dict] = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    ) as progress:
        task = progress.add_task("enriching", total=len(items))
        for item in items:
            results.append(_enrich_one(item))
            progress.advance(task)
    return results


# ── Embeddings ────────────────────────────────────────────────────────────────

def build_embeddings(
    items: list[dict], enriched_list: list[dict]
) -> np.ndarray:
    """Compute embedding for every track. Returns (N, D) float32 array."""
    pairs = [(item.get("track") or item, e) for item, e in zip(items, enriched_list)]
    if voyage_embed.is_active():
        console.print("[cyan]embedding with Voyage AI (voyage-3.5)...[/cyan]")
        return voyage_embed.embed_batch(pairs)
    console.print("[cyan]embedding with local sentence-transformers (MPS)...[/cyan]")
    return local_embed.embed_batch(pairs)


# ── DataFrame assembly ────────────────────────────────────────────────────────

def _serialize(v: object) -> object:
    """Coerce types that parquet/pyarrow can't store natively."""
    if isinstance(v, dict):
        return json.dumps(v)
    if isinstance(v, tuple):
        return json.dumps(list(v))
    return v


def to_dataframe(
    items: list[dict],
    enriched_list: list[dict],
    cooccurrence: dict[str, list[str]],
    embeddings: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict] = []
    for i, (item, enriched) in enumerate(zip(items, enriched_list)):
        track = item.get("track") or item
        tid   = track.get("id", "")

        row: dict = {
            "track_id":              tid,
            "track_name":            track.get("name", ""),
            "artist_names":          ", ".join(
                a.get("name", "") for a in (track.get("artists") or [])
            ),
            "album_name":            (track.get("album") or {}).get("name", ""),
            "duration_ms":           track.get("duration_ms"),
            "explicit":              track.get("explicit", False),
            "popularity":            track.get("popularity"),
            "added_at":              item.get("added_at", ""),
            "track_uri":             track.get("uri", ""),
            "legacy_playlist_ids":   json.dumps(cooccurrence.get(tid, [])),
            "legacy_playlist_count": len(cooccurrence.get(tid, [])),
            "embedding":             embeddings[i].tolist(),
        }

        # Merge enrichment — serialise nested types for parquet
        for k, v in enriched.items():
            if k == "genius_lyrics":
                continue  # large blob; stored in genius diskcache only
            row[k] = _serialize(v)

        rows.append(row)

    return pd.DataFrame(rows)


# ── Audit report ──────────────────────────────────────────────────────────────

def _col_sum(df: pd.DataFrame, col: str) -> str:
    if col not in df.columns:
        return "n/a"
    return f"{df[col].sum():,}"


def write_report(df: pd.DataFrame, ts: str) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"audit_{ts}.md"

    lines: list[str] = [
        f"# Library Audit — {ts.replace('_', ' ')}",
        "",
        "## Overview",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Total tracks | {len(df):,} |",
        f"| In ≥1 legacy playlist | {(df['legacy_playlist_count'] > 0).sum():,} |",
        f"| Last.fm found | {_col_sum(df, 'lastfm_found')} |",
        f"| ReccoBeats found | {_col_sum(df, 'rb_found')} |",
        f"| Genius lyrics | {_col_sum(df, 'genius_found')} |",
        f"| Lyric scored | {_col_sum(df, 'lyric_scored')} |",
        f"| MusicBrainz found | {_col_sum(df, 'mb_found')} |",
        f"| Every Noise available | {_col_sum(df, 'every_noise_available')} |",
        "",
    ]

    # Language breakdown
    if "language" in df.columns:
        lang_counts = df["language"].value_counts()
        lines += ["## Languages", "", "| Language | Tracks |", "|----------|--------|"]
        for lang, count in lang_counts.head(15).items():
            lines.append(f"| {lang} | {count:,} |")
        lines.append("")

    # Top genres
    if "spotify_genres" in df.columns:
        genre_counter: Counter = Counter()
        for v in df["spotify_genres"].dropna():
            genres = v if isinstance(v, list) else (json.loads(v) if isinstance(v, str) else [])
            genre_counter.update(genres)
        if genre_counter:
            lines += [
                "## Top 20 Spotify Genres", "",
                "| Genre | Tracks |", "|-------|--------|",
            ]
            for g, c in genre_counter.most_common(20):
                lines.append(f"| {g} | {c:,} |")
            lines.append("")

    # Top Last.fm tags
    if "lastfm_track_tags" in df.columns:
        tag_counter: Counter = Counter()
        for v in df["lastfm_track_tags"].dropna():
            tags = v if isinstance(v, list) else (json.loads(v) if isinstance(v, str) else [])
            tag_counter.update(tags)
        if tag_counter:
            lines += [
                "## Top 25 Last.fm Tags", "",
                "| Tag | Tracks |", "|-----|--------|",
            ]
            for t, c in tag_counter.most_common(25):
                lines.append(f"| {t} | {c:,} |")
            lines.append("")

    # Audio feature distributions (ReccoBeats)
    rb_cols = ["rb_energy", "rb_valence", "rb_danceability", "rb_acousticness"]
    rb_present = [c for c in rb_cols if c in df.columns]
    if rb_present:
        lines += ["## Audio Features (ReccoBeats — mean ± std)", "", "| Feature | Mean | Std |", "|---------|------|-----|"]
        for col in rb_present:
            series = df[col].dropna()
            if not series.empty:
                label = col.replace("rb_", "")
                lines.append(f"| {label} | {series.mean():.2f} | {series.std():.2f} |")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ── Entry point ───────────────────────────────────────────────────────────────

def main(force: bool = False) -> None:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    console.rule("[bold]Phase 1 · Library Audit[/bold]")

    sp = get_spotify()
    items, cooccurrence = collect_library(sp, force=force)

    console.rule("[bold]Enriching[/bold]")
    enriched_list = run_enrichment(items)

    console.rule("[bold]Embedding[/bold]")
    embeddings = build_embeddings(items, enriched_list)

    console.rule("[bold]Writing parquet[/bold]")
    df = to_dataframe(items, enriched_list, cooccurrence, embeddings)

    ENRICH_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = ENRICH_DIR / "tracks.parquet"
    df.to_parquet(parquet_path, index=False)
    console.print(f"[green]✓[/green] {parquet_path}")

    report_path = write_report(df, ts)
    console.print(f"[green]✓[/green] {report_path}")

    console.rule("[bold green]Done[/bold green]")
    console.print(f"  Tracks:    {len(df):,}")
    console.print(f"  Parquet:   {parquet_path}")
    console.print(f"  Report:    {report_path}")
    console.print()
    console.print("[dim]Next: python -m cluster[/dim]")


if __name__ == "__main__":
    import typer

    app = typer.Typer(add_completion=False)

    @app.command()
    def _cmd(
        force: bool = typer.Option(
            False, "--force", "-f", help="Re-fetch library from Spotify (ignores JSON cache)"
        ),
    ) -> None:
        main(force=force)

    app()
