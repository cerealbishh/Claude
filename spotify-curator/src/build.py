"""Phase 4: build Spotify playlists from proposals. Phase 5: re-audit diff.

Safety rails
────────────
- Dry-run by default — pass --apply to actually touch Spotify
- Only modifies playlists recorded in data/owned_by_pipeline.json
- All new playlists are private, no exceptions (enforced in spotify_client.py)
- Legacy playlists are never read, renamed, modified, or deleted
- Write operations are gated behind an explicit --apply flag at every step

Multi-playlist assignment
─────────────────────────
Tracks can belong in more than one playlist when they genuinely fit.
After primary assignment (from propose.py), each track is checked against
all other cluster centroids. Tracks with cosine_similarity > 0.82 to a
second centroid are added to that playlist too (max 2 extras per track).

Usage
─────
  python -m build                            # dry run, latest proposal
  python -m build --apply                    # create / update playlists
  python -m build --proposal PATH            # use specific proposal JSON
  python -m build --apply --proposal PATH    # apply a specific proposal
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

_ROOT = Path(__file__).parent.parent
load_dotenv(_ROOT / ".env")
sys.path.insert(0, str(Path(__file__).parent))

from spotify_client import (
    add_tracks_to_playlist,
    create_playlist,
    get_spotify,
)

console = Console()

PROPOSAL_DIR  = _ROOT / "data" / "proposals"
ENRICH_DIR    = _ROOT / "data" / "enriched"
OWNED_PATH    = _ROOT / "data" / "owned_by_pipeline.json"
BUILD_LOG_DIR = _ROOT / "data" / "build_logs"
REPORTS_DIR   = _ROOT / "reports"

# Multi-playlist: add a track to a second cluster if similarity exceeds this
_SECONDARY_THRESHOLD = 0.82
_MAX_SECONDARY       = 2     # max extra playlists per track beyond its primary


# ── Proposal loading ──────────────────────────────────────────────────────────

def find_latest_proposal() -> Path:
    paths = sorted(PROPOSAL_DIR.glob("proposal_*.json")) if PROPOSAL_DIR.exists() else []
    if not paths:
        console.print("[red]✗[/red] no proposal JSON found — run propose.py first")
        sys.exit(1)
    return paths[-1]


def load_proposal(path: Path) -> list[dict]:
    proposals = json.loads(path.read_text())
    active = [p for p in proposals if not p.get("skip", False)]
    skipped = len(proposals) - len(active)
    console.print(
        f"[green]✓[/green] loaded {path.name} — "
        f"{len(active)} active proposals"
        + (f", {skipped} skipped" if skipped else "")
    )
    return active


# ── Ownership ledger ──────────────────────────────────────────────────────────

def load_owned() -> dict:
    """Returns {'by_cluster': {str(cid): pl_id}, 'playlists': {pl_id: {...}}}."""
    if OWNED_PATH.exists():
        return json.loads(OWNED_PATH.read_text())
    return {"by_cluster": {}, "playlists": {}}


def save_owned(owned: dict) -> None:
    OWNED_PATH.parent.mkdir(parents=True, exist_ok=True)
    OWNED_PATH.write_text(json.dumps(owned, indent=2, ensure_ascii=False))


# ── Multi-playlist assignment ─────────────────────────────────────────────────

def compute_secondary(proposals: list[dict]) -> dict[str, list[int]]:
    """Return {track_id: [extra_cluster_ids]} for tracks that fit multiple playlists.

    Loads embeddings from tracks.parquet, computes per-cluster centroids,
    then checks each track against all non-primary centroids.
    """
    tracks_path = ENRICH_DIR / "tracks.parquet"
    if not tracks_path.exists():
        console.print("[dim]tracks.parquet not found — skipping multi-playlist pass[/dim]")
        return {}

    df = pd.read_parquet(tracks_path, columns=["track_id", "embedding"])
    if "embedding" not in df.columns:
        return {}

    # Build embedding map
    emb_map: dict[str, np.ndarray] = {}
    for row in df.itertuples(index=False):
        tid = getattr(row, "track_id", "")
        v   = getattr(row, "embedding", None)
        if tid and v is not None:
            vec = np.array(v, dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                emb_map[tid] = vec / norm

    if not emb_map:
        return {}

    # Per-cluster centroids (from proposal track lists)
    centroids: dict[int, np.ndarray] = {}
    for p in proposals:
        cid  = p["cluster_id"]
        vecs = [emb_map[tid] for tid in p["track_ids"] if tid in emb_map]
        if vecs:
            c = np.vstack(vecs).mean(axis=0)
            norm = np.linalg.norm(c)
            centroids[cid] = c / norm if norm > 0 else c

    if not centroids:
        return {}

    cid_list  = list(centroids.keys())
    c_matrix  = np.vstack([centroids[c] for c in cid_list])  # (K, D)

    # Primary assignment map
    primary: dict[str, int] = {
        tid: p["cluster_id"]
        for p in proposals
        for tid in p["track_ids"]
    }

    secondary: dict[str, list[int]] = {}
    for tid, vec in emb_map.items():
        p_cid = primary.get(tid)
        if p_cid is None:
            continue
        sims  = c_matrix @ vec                              # (K,) cosine similarities
        order = np.argsort(sims)[::-1]
        extras: list[int] = []
        for idx in order:
            candidate = cid_list[idx]
            if candidate == p_cid:
                continue
            if sims[idx] < _SECONDARY_THRESHOLD:
                break
            extras.append(candidate)
            if len(extras) >= _MAX_SECONDARY:
                break
        if extras:
            secondary[tid] = extras

    n_multi = sum(1 for v in secondary.values() if v)
    n_pairs  = sum(len(v) for v in secondary.values())
    if n_multi:
        console.print(
            f"[cyan]multi-playlist:[/cyan] {n_multi:,} tracks fit ≥2 playlists "
            f"({n_pairs:,} extra track-playlist pairs)"
        )
    return secondary


# ── Dry-run output ────────────────────────────────────────────────────────────

def print_dry_run(proposals: list[dict], secondary: dict[str, list[int]], owned: dict) -> None:
    console.rule("[bold yellow]DRY RUN — no changes made[/bold yellow]")

    by_cluster = owned.get("by_cluster", {})
    tbl = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    tbl.add_column("Action",   style="cyan",   width=8)
    tbl.add_column("ID",       style="dim",    width=5)
    tbl.add_column("Name",                     width=36)
    tbl.add_column("Tracks",   justify="right", width=7)
    tbl.add_column("+ multi",  justify="right", width=8)

    total_primary   = 0
    total_secondary = 0

    for p in proposals:
        cid    = p["cluster_id"]
        action = "update" if str(cid) in by_cluster else "create"
        n_sec  = sum(1 for v in secondary.values() if cid in v)
        tbl.add_row(
            action,
            str(cid),
            p["playlist_name"],
            str(p["size"]),
            f"+{n_sec}" if n_sec else "—",
        )
        total_primary   += p["size"]
        total_secondary += n_sec

    console.print(tbl)
    console.print()
    console.print(
        f"  {len(proposals)} playlists · "
        f"{total_primary:,} primary tracks · "
        f"{total_secondary:,} secondary additions"
    )
    console.print()
    console.print("[dim]Run with --apply to execute.[/dim]")


# ── Playlist create / update ──────────────────────────────────────────────────

def _clear_playlist(sp, pl_id: str) -> None:
    """Remove all tracks from an existing pipeline playlist."""
    import spotipy

    results = sp.playlist_tracks(pl_id, limit=100)
    uris: list[str] = []
    while results:
        for item in results.get("items", []):
            t = (item or {}).get("track")
            if t and t.get("uri"):
                uris.append(t["uri"])
        results = sp.next(results) if results.get("next") else None

    # Remove in batches of 100
    for i in range(0, len(uris), 100):
        sp.playlist_remove_all_occurrences_of_items(pl_id, uris[i : i + 100])
        time.sleep(0.1)


def create_or_update(
    sp,
    proposal: dict,
    uris: list[str],
    owned: dict,
) -> tuple[str, str]:
    """Create a new playlist or update an existing one. Returns (pl_id, action)."""
    cid       = proposal["cluster_id"]
    name      = proposal["playlist_name"]
    desc      = proposal.get("playlist_description", "")
    by_cluster = owned.get("by_cluster", {})
    playlists  = owned.get("playlists", {})

    if str(cid) in by_cluster:
        pl_id = by_cluster[str(cid)]
        if pl_id in playlists:
            # Update: clear + re-add
            _clear_playlist(sp, pl_id)
            sp.playlist_change_details(pl_id, name=name, description=desc)
            add_tracks_to_playlist(sp, pl_id, uris)
            playlists[pl_id]["name"]        = name
            playlists[pl_id]["track_count"] = len(uris)
            playlists[pl_id]["updated_at"]  = datetime.now().isoformat()
            return pl_id, "updated"

    # Create new
    pl_id = create_playlist(sp, name, desc)
    add_tracks_to_playlist(sp, pl_id, uris)

    by_cluster[str(cid)] = pl_id
    playlists[pl_id] = {
        "name":        name,
        "cluster_id":  cid,
        "created_at":  datetime.now().isoformat(),
        "track_count": len(uris),
    }
    return pl_id, "created"


# ── Main build loop ───────────────────────────────────────────────────────────

def run_build(
    sp,
    proposals: list[dict],
    secondary: dict[str, list[int]],
    owned: dict,
    ts: str,
) -> dict:
    """Create/update all playlists. Returns build stats."""
    stats = {
        "created": 0, "updated": 0,
        "tracks_primary": 0, "tracks_secondary": 0,
        "playlists": [],
    }

    for p in proposals:
        cid  = p["cluster_id"]
        name = p["playlist_name"]

        # Build deduplicated URI list: primary + secondary tracks
        primary_set = set(p["track_ids"])
        secondary_tids = [
            tid for tid, extras in secondary.items()
            if cid in extras and tid not in primary_set
        ]
        all_tids = list(primary_set) + secondary_tids
        uris = [f"spotify:track:{tid}" for tid in all_tids if tid]

        try:
            pl_id, action = create_or_update(sp, p, uris, owned)
            stats[action] += 1
            stats["tracks_primary"]   += len(primary_set)
            stats["tracks_secondary"] += len(secondary_tids)
            stats["playlists"].append({
                "cluster_id": cid,
                "playlist_id": pl_id,
                "name": name,
                "action": action,
                "tracks": len(uris),
            })
            console.print(
                f"  [green]✓[/green] [{action}] {name!r} "
                f"({len(uris)} tracks)"
                + (f" +{len(secondary_tids)} multi" if secondary_tids else "")
            )
        except Exception as exc:
            console.print(f"  [red]✗[/red] {name!r} — {exc}")
            stats["playlists"].append({
                "cluster_id": cid,
                "name": name,
                "action": "error",
                "error": str(exc),
            })

        time.sleep(0.2)

    save_owned(owned)
    return stats


# ── Phase 5: re-audit diff report ─────────────────────────────────────────────

def write_build_report(
    stats: dict,
    proposals: list[dict],
    secondary: dict[str, list[int]],
    ts: str,
) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"build_{ts}.md"

    n_created  = stats["created"]
    n_updated  = stats["updated"]
    n_primary  = stats["tracks_primary"]
    n_secondary = stats["tracks_secondary"]
    n_errors   = sum(1 for p in stats["playlists"] if p.get("action") == "error")

    # Coverage: how many unique tracks ended up in ≥1 pipeline playlist
    all_assigned = {tid for p in proposals for tid in p["track_ids"]}
    secondary_tids = set(secondary.keys())
    covered = all_assigned | secondary_tids

    lines: list[str] = [
        f"# Build Report — {ts.replace('_', ' ')}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Playlists created | {n_created} |",
        f"| Playlists updated | {n_updated} |",
        f"| Errors | {n_errors} |",
        f"| Primary track assignments | {n_primary:,} |",
        f"| Secondary (multi-playlist) additions | {n_secondary:,} |",
        f"| Unique tracks covered | {len(covered):,} |",
        "",
    ]

    # Playlist detail table
    lines += [
        "## Playlists",
        "",
        "| Action | Name | Tracks |",
        "|--------|------|--------|",
    ]
    for p in stats["playlists"]:
        action = p.get("action", "?")
        name   = p.get("name", "")
        tracks = p.get("tracks", "—")
        err    = p.get("error", "")
        if err:
            lines.append(f"| ⚠ error | {name} | {err[:60]} |")
        else:
            lines.append(f"| {action} | {name} | {tracks} |")

    lines.append("")

    # Multi-playlist tracks
    n_multi = sum(1 for v in secondary.values() if v)
    if n_multi:
        lines += [
            "## Multi-Playlist Tracks",
            "",
            f"{n_multi:,} tracks appear in more than one playlist "
            f"(cosine similarity > {_SECONDARY_THRESHOLD}).",
            "",
        ]

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_build_log(stats: dict, ts: str) -> Path:
    BUILD_LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = BUILD_LOG_DIR / f"build_{ts}.json"
    payload = {
        "timestamp": ts,
        "mode": "apply",
        "created":          stats["created"],
        "updated":          stats["updated"],
        "tracks_primary":   stats["tracks_primary"],
        "tracks_secondary": stats["tracks_secondary"],
        "playlists":        stats["playlists"],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return path


# ── Entry point ───────────────────────────────────────────────────────────────

def main(apply: bool = False, proposal_path: Path | None = None) -> None:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    console.rule(
        f"[bold]Phase 4 · Build — {'[red]APPLY[/red]' if apply else '[yellow]DRY RUN[/yellow]'}[/bold]"
    )

    # ── Load ──────────────────────────────────────────────────────────────────
    if proposal_path is None:
        proposal_path = find_latest_proposal()
    proposals = load_proposal(proposal_path)
    owned     = load_owned()

    # ── Multi-playlist assignment ─────────────────────────────────────────────
    console.print("[cyan]computing multi-playlist assignments...[/cyan]")
    secondary = compute_secondary(proposals)

    if not apply:
        print_dry_run(proposals, secondary, owned)
        return

    # ── Apply ─────────────────────────────────────────────────────────────────
    console.rule("[bold]Building playlists[/bold]")
    sp    = get_spotify()
    stats = run_build(sp, proposals, secondary, owned, ts)

    # ── Phase 5: reports ──────────────────────────────────────────────────────
    console.rule("[bold]Phase 5 · Re-audit diff[/bold]")
    report_path = write_build_report(stats, proposals, secondary, ts)
    log_path    = write_build_log(stats, ts)

    console.print(f"[green]✓[/green] {report_path}")
    console.print(f"[green]✓[/green] {log_path}")

    console.rule("[bold green]Done[/bold green]")
    console.print(f"  Created:    {stats['created']} playlists")
    console.print(f"  Updated:    {stats['updated']} playlists")
    console.print(f"  Tracks:     {stats['tracks_primary']:,} primary + {stats['tracks_secondary']:,} secondary")
    errors = sum(1 for p in stats["playlists"] if p.get("action") == "error")
    if errors:
        console.print(f"  [red]Errors:     {errors}[/red]")
    console.print()
    console.print(f"  Ledger:     {OWNED_PATH}")
    console.print(f"  Report:     {report_path}")


if __name__ == "__main__":
    import typer

    app = typer.Typer(add_completion=False)

    @app.command()
    def _cmd(
        apply: bool = typer.Option(
            False,
            "--apply",
            help="Actually create/update Spotify playlists. Without this flag, dry run only.",
        ),
        proposal: str = typer.Option(
            "",
            "--proposal",
            help="Path to proposal JSON. Defaults to the most recent one.",
        ),
    ) -> None:
        p = Path(proposal) if proposal else None
        main(apply=apply, proposal_path=p)

    app()
