"""Phase 3: name clusters via Gemini and generate human-reviewable proposals.

Pipeline
────────
1. Load assignments.parquet + cluster_summary.json + tracks.parquet
2. Apply overrides.yaml (moves, merges, splits, deletes, name_overrides)
3. Re-derive cluster metadata from modified assignments
4. Name each cluster via Gemini 2.0 Flash (cached by track-set fingerprint)
5. Write data/proposals/proposal_<ts>.json   ← build.py reads this
6. Write data/proposals/proposal_<ts>.md     ← human review

Overrides schema (data/overrides.yaml)
──────────────────────────────────────
moves:
  - track_id: "spotify_track_id"
    to_cluster: 3

merges:
  - cluster_ids: [12, 17]       # 17 is absorbed into 12

splits:
  - cluster_id: 5
    into: 2                     # re-cluster into N groups (needs embeddings)

deletes:
  - cluster_id: 8               # scatter tracks to nearest remaining cluster

name_overrides:
  - cluster_id: 3
    name: "your name here"
    description: "optional one-liner"
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
)
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import normalize

_ROOT = Path(__file__).parent.parent
load_dotenv(_ROOT / ".env")
sys.path.insert(0, str(Path(__file__).parent))

import google.generativeai as genai

console = Console()

CLUSTER_DIR   = _ROOT / "data" / "clusters"
PROPOSAL_DIR  = _ROOT / "data" / "proposals"
ENRICH_DIR    = _ROOT / "data" / "enriched"
OVERRIDES_PATH = _ROOT / "data" / "overrides.yaml"
NAME_CACHE    = PROPOSAL_DIR / "name_cache.json"

PERSONA_PATH  = Path(__file__).parent / "curator_persona.md"

_GEMINI_SLEEP = 1.2  # seconds between Gemini calls (free tier safety)


# ── Persona ───────────────────────────────────────────────────────────────────

def _persona() -> str:
    if PERSONA_PATH.exists():
        return PERSONA_PATH.read_text(encoding="utf-8").strip()
    return "You are an expert music curator. Name playlists with a cool, specific, understated voice."


# ── Data loading ──────────────────────────────────────────────────────────────

def load_assignments() -> dict[str, int]:
    """Returns {track_id: cluster_id}."""
    path = CLUSTER_DIR / "assignments.parquet"
    if not path.exists():
        console.print("[red]✗[/red] assignments.parquet not found — run cluster.py first")
        sys.exit(1)
    df = pd.read_parquet(path)
    return dict(zip(df["track_id"].tolist(), df["cluster_id"].tolist()))


def load_track_rows(df_tracks: pd.DataFrame) -> dict[str, dict]:
    """Index df_tracks by track_id → plain dict for fast lookups."""
    index: dict[str, dict] = {}
    for row in df_tracks.to_dict("records"):
        tid = row.get("track_id") or ""
        if tid:
            index[tid] = row
    return index


def load_embeddings(df_tracks: pd.DataFrame) -> dict[str, np.ndarray]:
    """Returns {track_id: embedding_vector}. Only called when overrides need it."""
    result: dict[str, np.ndarray] = {}
    if "embedding" not in df_tracks.columns:
        return result
    for row in df_tracks.itertuples(index=False):
        tid = getattr(row, "track_id", "")
        emb = getattr(row, "embedding", None)
        if tid and emb is not None:
            result[tid] = np.array(emb, dtype=np.float32)
    return result


def load_overrides() -> dict:
    if not OVERRIDES_PATH.exists():
        return {}
    with open(OVERRIDES_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_name_cache() -> dict[str, dict]:
    if NAME_CACHE.exists():
        return json.loads(NAME_CACHE.read_text())
    return {}


def save_name_cache(cache: dict[str, dict]) -> None:
    PROPOSAL_DIR.mkdir(parents=True, exist_ok=True)
    NAME_CACHE.write_text(json.dumps(cache, indent=2, ensure_ascii=False))


# ── Override application ───────────────────────────────────────────────────────

def _cluster_tids(assignments: dict[str, int], cid: int) -> list[str]:
    return [tid for tid, c in assignments.items() if c == cid]


def _centroids(assignments: dict[str, int], embeddings: dict[str, np.ndarray]) -> dict[int, np.ndarray]:
    """Compute per-cluster mean embedding."""
    buckets: dict[int, list[np.ndarray]] = {}
    for tid, cid in assignments.items():
        if tid in embeddings:
            buckets.setdefault(cid, []).append(embeddings[tid])
    return {cid: np.vstack(vecs).mean(axis=0) for cid, vecs in buckets.items() if vecs}


def apply_overrides(
    assignments: dict[str, int],
    overrides: dict,
    embeddings: dict[str, np.ndarray],
) -> dict[str, int]:
    """Mutate assignments in-place. Returns updated dict."""
    assignments = dict(assignments)

    # ── moves ─────────────────────────────────────────────────────────────────
    for mv in overrides.get("moves", []):
        tid = str(mv.get("track_id", ""))
        to_c = int(mv.get("to_cluster", -1))
        if tid in assignments and to_c >= 0:
            assignments[tid] = to_c

    # ── merges ────────────────────────────────────────────────────────────────
    for mg in overrides.get("merges", []):
        ids = [int(c) for c in mg.get("cluster_ids", [])]
        if len(ids) < 2:
            continue
        keep = ids[0]
        for dissolve in ids[1:]:
            for tid, cid in assignments.items():
                if cid == dissolve:
                    assignments[tid] = keep

    # ── splits ────────────────────────────────────────────────────────────────
    next_id = max(assignments.values(), default=-1) + 1
    for sp in overrides.get("splits", []):
        cid  = int(sp.get("cluster_id", -1))
        into = int(sp.get("into", 2))
        tids = _cluster_tids(assignments, cid)
        if len(tids) < into or not embeddings:
            continue
        vecs = np.vstack([
            normalize(embeddings[tid].reshape(1, -1))[0]
            for tid in tids if tid in embeddings
        ])
        if vecs.shape[0] < into:
            continue
        sub_labels = AgglomerativeClustering(
            n_clusters=into, metric="euclidean", linkage="ward"
        ).fit_predict(vecs)
        for j, tid in enumerate([t for t in tids if t in embeddings]):
            assignments[tid] = next_id + int(sub_labels[j])
        next_id += into
        # tracks without embeddings stay in original cluster — reassign to first split
        for tid in tids:
            if tid not in embeddings:
                assignments[tid] = next_id - into

    # ── deletes ───────────────────────────────────────────────────────────────
    for dl in overrides.get("deletes", []):
        cid  = int(dl.get("cluster_id", -1))
        tids = _cluster_tids(assignments, cid)
        if not tids:
            continue

        if embeddings:
            # Scatter each track to its nearest remaining cluster
            remaining_centroids = _centroids(
                {tid: c for tid, c in assignments.items() if c != cid},
                embeddings,
            )
            if remaining_centroids:
                c_ids   = list(remaining_centroids.keys())
                c_mat   = np.vstack([remaining_centroids[c] for c in c_ids])
                for tid in tids:
                    if tid in embeddings:
                        vec  = normalize(embeddings[tid].reshape(1, -1))[0]
                        dists = np.linalg.norm(c_mat - vec, axis=1)
                        assignments[tid] = c_ids[int(np.argmin(dists))]
                    else:
                        assignments[tid] = c_ids[0]
                continue

        # Fallback: scatter to the smallest remaining cluster
        other = [c for c in set(assignments.values()) if c != cid]
        if other:
            for tid in tids:
                assignments[tid] = other[0]

    return assignments


# ── Cluster metadata derivation ───────────────────────────────────────────────

def _parse_list_col(v) -> list:
    if v is None:
        return []
    if isinstance(v, float) and pd.isna(v):
        return []
    if isinstance(v, list):
        return v
    if isinstance(v, str):
        try:
            parsed = json.loads(v)
            return parsed if isinstance(parsed, list) else []
        except (json.JSONDecodeError, ValueError):
            return []
    try:
        return list(v)
    except Exception:
        return []


def derive_cluster_meta(
    assignments: dict[str, int],
    track_rows: dict[str, dict],
) -> list[dict]:
    """Rebuild cluster metadata from current assignments (post-override)."""
    buckets: dict[int, list[str]] = {}
    for tid, cid in assignments.items():
        buckets.setdefault(cid, []).append(tid)

    metas: list[dict] = []
    for cid, tids in sorted(buckets.items()):
        rows = [track_rows[tid] for tid in tids if tid in track_rows]
        if not rows:
            continue

        genre_ctr: Counter = Counter()
        tag_ctr:   Counter = Counter()
        audio_sums: dict[str, list] = {}
        lang_ctr:  Counter = Counter()

        for r in rows:
            genre_ctr.update(_parse_list_col(r.get("spotify_genres")))
            tag_ctr.update(_parse_list_col(r.get("lastfm_track_tags")))
            for col in ("rb_energy", "rb_valence", "rb_danceability", "rb_acousticness", "rb_tempo"):
                v = r.get(col)
                if v is not None and not (isinstance(v, float) and pd.isna(v)):
                    audio_sums.setdefault(col, []).append(float(v))
            lang = r.get("language") or "en"
            lang_ctr[lang] += 1

        # Lyrical themes: average scores across tracks that have them
        lyric_dims = [
            "yearning", "rage", "defiance", "dissociation", "hedonism",
            "nostalgia", "devotion", "despair", "eros", "alienation",
        ]
        lyric_avgs: dict[str, float] = {}
        for dim in lyric_dims:
            col = f"lyric_{dim}"
            vals = [
                float(r[col]) for r in rows
                if r.get(col) is not None and not (isinstance(r.get(col), float) and pd.isna(r.get(col)))
            ]
            if vals:
                lyric_avgs[dim] = round(sum(vals) / len(vals), 3)

        audio_profile = {
            col.replace("rb_", ""): round(sum(v) / len(v), 3)
            for col, v in audio_sums.items()
        }

        # Sample tracks: top by Spotify popularity
        sorted_rows = sorted(
            rows,
            key=lambda r: int(r.get("popularity") or 0),
            reverse=True,
        )
        samples = [
            f"{r.get('artist_names', '')} — {r.get('track_name', '')}"
            for r in sorted_rows[:6]
        ]

        metas.append({
            "cluster_id":         cid,
            "size":               len(tids),
            "track_ids":          tids,
            "top_genres":         [g for g, _ in genre_ctr.most_common(8)],
            "top_tags":           [t for t, _ in tag_ctr.most_common(12)],
            "audio_profile":      audio_profile,
            "lyric_profile":      lyric_avgs,
            "language_breakdown": dict(lang_ctr),
            "sample_tracks":      samples,
        })

    return metas


# ── Gemini naming ─────────────────────────────────────────────────────────────

def _sound_desc(audio: dict) -> str:
    words: list[str] = []
    e = audio.get("energy")
    v = audio.get("valence")
    d = audio.get("danceability")
    a = audio.get("acousticness")
    if e is not None:
        words.append("high energy" if e > 0.70 else ("low energy" if e < 0.30 else "mid energy"))
    if v is not None:
        words.append("uplifting" if v > 0.65 else ("melancholy" if v < 0.35 else "bittersweet"))
    if d is not None and d > 0.68:
        words.append("danceable")
    if a is not None and a > 0.55:
        words.append("acoustic")
    return ", ".join(words) if words else "mixed"


def _lyric_desc(lyric: dict) -> str:
    strong = sorted(
        [(k, v) for k, v in lyric.items() if v >= 0.38],
        key=lambda x: -x[1],
    )[:4]
    return ", ".join(k for k, _ in strong)


def _lang_note(lang_breakdown: dict) -> str:
    total = sum(lang_breakdown.values())
    if not total:
        return ""
    hi_frac = (lang_breakdown.get("hi", 0) + lang_breakdown.get("pa", 0)) / total
    if hi_frac >= 0.5:
        return "Note: primarily Hindi / Bollywood tracks."
    return ""


def _gemini_model() -> genai.GenerativeModel:
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    return genai.GenerativeModel(
        model_name="gemini-2.0-flash",
        system_instruction=_persona(),
    )


_NAMING_PROMPT = """\
Name this Spotify playlist cluster.

Sample tracks:
{tracks}

Genres: {genres}
Mood / community tags: {tags}
Sound character: {sound}
{lyric_line}{lang_line}
Return ONLY valid JSON — no explanation, no markdown:
{{"name": "...", "description": "..."}}

Rules:
- name: 2–5 words, no quotes, no emoji
- description: one sentence, ≤15 words, evocative not explanatory
- voice: cool, understated, specific — like a friend with great taste named it\
"""


def _gemini_name(meta: dict, model: genai.GenerativeModel) -> dict[str, str]:
    lyric_line = ""
    if meta["lyric_profile"]:
        desc = _lyric_desc(meta["lyric_profile"])
        if desc:
            lyric_line = f"Lyrical themes: {desc}\n"

    lang_line = _lang_note(meta["language_breakdown"])
    if lang_line:
        lang_line = lang_line + "\n"

    prompt = _NAMING_PROMPT.format(
        tracks="\n".join(f"- {t}" for t in meta["sample_tracks"][:6]),
        genres=", ".join(meta["top_genres"][:5]) or "mixed",
        tags=", ".join(meta["top_tags"][:8]) or "—",
        sound=_sound_desc(meta["audio_profile"]),
        lyric_line=lyric_line,
        lang_line=lang_line,
    )

    try:
        import re
        response = model.generate_content(prompt)
        raw = response.text.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        result = json.loads(raw)
        return {
            "name":        str(result.get("name", "")).strip(),
            "description": str(result.get("description", "")).strip(),
        }
    except Exception:
        # Fallback: construct from top genre + top tag
        name = meta["top_genres"][0] if meta["top_genres"] else "uncategorised"
        return {"name": name, "description": ""}


def _fingerprint(track_ids: list[str]) -> str:
    return hashlib.sha256(",".join(sorted(track_ids)).encode()).hexdigest()[:20]


def name_clusters(
    metas: list[dict],
    overrides: dict,
) -> list[dict]:
    """Name all clusters. Returns list of {cluster_id, name, description, source}."""
    name_overrides: dict[int, dict] = {
        int(o["cluster_id"]): o
        for o in overrides.get("name_overrides", [])
    }
    name_cache = load_name_cache()

    results: list[dict] = []
    need_gemini = [m for m in metas if int(m["cluster_id"]) not in name_overrides and
                   _fingerprint(m["track_ids"]) not in name_cache]

    # Initialise model only if we need it
    model = _gemini_model() if need_gemini else None

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("naming clusters", total=len(metas))

        for meta in metas:
            cid  = int(meta["cluster_id"])
            fp   = _fingerprint(meta["track_ids"])

            if cid in name_overrides:
                ov = name_overrides[cid]
                results.append({
                    "cluster_id":  cid,
                    "name":        str(ov.get("name", f"cluster {cid}")),
                    "description": str(ov.get("description", "")),
                    "source":      "override",
                })

            elif fp in name_cache:
                cached = name_cache[fp]
                results.append({
                    "cluster_id":  cid,
                    "name":        cached["name"],
                    "description": cached["description"],
                    "source":      "cache",
                })

            else:
                assert model is not None
                named = _gemini_name(meta, model)
                name_cache[fp] = named
                results.append({
                    "cluster_id":  cid,
                    "name":        named["name"],
                    "description": named["description"],
                    "source":      "gemini",
                })
                time.sleep(_GEMINI_SLEEP)

            progress.advance(task)

    save_name_cache(name_cache)
    return results


# ── Output writers ────────────────────────────────────────────────────────────

def write_proposal_json(
    metas: list[dict],
    names: list[dict],
    ts: str,
) -> Path:
    PROPOSAL_DIR.mkdir(parents=True, exist_ok=True)
    path = PROPOSAL_DIR / f"proposal_{ts}.json"

    name_by_cid = {n["cluster_id"]: n for n in names}
    proposals: list[dict] = []

    for meta in metas:
        cid = meta["cluster_id"]
        n   = name_by_cid.get(cid, {})
        proposals.append({
            "cluster_id":        cid,
            "playlist_name":     n.get("name", f"cluster {cid}"),
            "playlist_description": n.get("description", ""),
            "name_source":       n.get("source", "gemini"),
            "track_ids":         meta["track_ids"],
            "size":              meta["size"],
            "top_genres":        meta["top_genres"],
            "top_tags":          meta["top_tags"],
            "audio_profile":     meta["audio_profile"],
            "language_breakdown": meta["language_breakdown"],
            "sample_tracks":     meta["sample_tracks"],
            "skip":              False,
        })

    path.write_text(json.dumps(proposals, indent=2, ensure_ascii=False))
    return path


def write_proposal_md(
    metas: list[dict],
    names: list[dict],
    ts: str,
) -> Path:
    PROPOSAL_DIR.mkdir(parents=True, exist_ok=True)
    path = PROPOSAL_DIR / f"proposal_{ts}.md"

    name_by_cid = {n["cluster_id"]: n for n in names}
    n_tracks = sum(m["size"] for m in metas)

    lines: list[str] = [
        f"# Playlist Proposals — {ts.replace('_', ' ')}",
        "",
        f"**{len(metas)} playlists · {n_tracks:,} tracks**",
        "",
        "To override a name: edit `data/overrides.yaml` → `name_overrides`.",
        "To re-run naming with changes: `python -m propose`.",
        "",
        "---",
        "",
    ]

    # Summary table
    lines += [
        "## Summary",
        "",
        "| ID | Proposed Name | Tracks | Top Genres | Source |",
        "|----|--------------|--------|------------|--------|",
    ]
    for meta in metas:
        cid = meta["cluster_id"]
        n   = name_by_cid.get(cid, {})
        nm  = n.get("name", f"cluster {cid}")
        genres = ", ".join(meta["top_genres"][:2]) or "—"
        src = n.get("source", "?")
        lines.append(f"| {cid} | **{nm}** | {meta['size']} | {genres} | {src} |")

    lines += ["", "---", ""]

    # Detailed sections
    for meta in metas:
        cid = meta["cluster_id"]
        n   = name_by_cid.get(cid, {})
        nm  = n.get("name", f"cluster {cid}")
        desc = n.get("description", "")
        src  = n.get("source", "?")

        header_src = f"*({src})*"
        lines += [
            f"## Cluster {cid} — \"{nm}\" {header_src}",
            "",
        ]
        if desc:
            lines += [f"*{desc}*", ""]

        meta_parts = [f"{meta['size']} tracks"]
        if meta["top_genres"][:3]:
            meta_parts.append(", ".join(meta["top_genres"][:3]))
        sound = _sound_desc(meta["audio_profile"])
        if sound and sound != "mixed":
            meta_parts.append(sound)
        lines += [" · ".join(meta_parts), ""]

        # Sample tracks
        if meta["sample_tracks"]:
            lines += ["| Artist — Track |", "|----------------|"]
            for t in meta["sample_tracks"][:5]:
                lines.append(f"| {t} |")
            remaining = meta["size"] - 5
            if remaining > 0:
                lines.append(f"| *+ {remaining:,} more* |")
        lines += ["", "---", ""]

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    console.rule("[bold]Phase 3 · Propose[/bold]")

    # ── Load ──────────────────────────────────────────────────────────────────
    console.print("[cyan]loading data...[/cyan]")
    assignments = load_assignments()

    df_tracks_path = ENRICH_DIR / "tracks.parquet"
    if not df_tracks_path.exists():
        console.print("[red]✗[/red] tracks.parquet not found — run audit.py first")
        sys.exit(1)
    df_tracks = pd.read_parquet(df_tracks_path)
    track_rows = load_track_rows(df_tracks)

    overrides = load_overrides()

    # ── Apply overrides ───────────────────────────────────────────────────────
    if overrides:
        needs_embed = bool(
            overrides.get("splits") or overrides.get("deletes")
        )
        embeddings: dict[str, np.ndarray] = {}
        if needs_embed:
            console.print("[cyan]loading embeddings for override operations...[/cyan]")
            embeddings = load_embeddings(df_tracks)

        console.print("[cyan]applying overrides...[/cyan]")
        assignments = apply_overrides(assignments, overrides, embeddings)
    else:
        console.print("[dim]no overrides.yaml or empty — using raw cluster assignments[/dim]")

    # ── Re-derive metadata ────────────────────────────────────────────────────
    console.rule("[bold]Deriving cluster metadata[/bold]")
    metas = derive_cluster_meta(assignments, track_rows)
    console.print(f"[green]✓[/green] {len(metas)} clusters · {sum(m['size'] for m in metas):,} tracks")

    # ── Name clusters ─────────────────────────────────────────────────────────
    console.rule("[bold]Naming clusters[/bold]")
    names = name_clusters(metas, overrides)

    gemini_count = sum(1 for n in names if n["source"] == "gemini")
    cache_count  = sum(1 for n in names if n["source"] == "cache")
    ovrd_count   = sum(1 for n in names if n["source"] == "override")
    console.print(
        f"[green]✓[/green] named {len(names)} clusters "
        f"({gemini_count} Gemini · {cache_count} cache · {ovrd_count} override)"
    )

    # ── Write outputs ─────────────────────────────────────────────────────────
    console.rule("[bold]Writing proposals[/bold]")
    json_path = write_proposal_json(metas, names, ts)
    md_path   = write_proposal_md(metas, names, ts)

    console.print(f"[green]✓[/green] {json_path}")
    console.print(f"[green]✓[/green] {md_path}")

    console.rule("[bold green]Done[/bold green]")
    console.print(f"  Proposals: {len(metas)}")
    console.print(f"  Review:    {md_path}")
    console.print()
    console.print("[dim]Review the markdown, add name_overrides to data/overrides.yaml if needed,[/dim]")
    console.print("[dim]then run: python -m build[/dim]")


if __name__ == "__main__":
    main()
