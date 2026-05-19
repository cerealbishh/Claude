"""Phase 2: cluster the enriched library into emotionally coherent groups.

Algorithm
─────────
1. Load data/enriched/tracks.parquet — embedding column drives everything
2. Ward agglomerative clustering → initial k proportional to library size
3. Quality gates: split clusters > 120 tracks, absorb clusters < 8 tracks
4. HDBSCAN density check → flag semantic outliers within each cluster
5. UMAP 2D projection for the visualisation report
6. Build cluster summary (top genres, tags, audio profile, sample tracks)

Outputs
───────
  data/clusters/assignments.parquet    track_id, cluster_id, outlier, umap_x, umap_y
  data/clusters/cluster_summary.json  per-cluster metadata (used by propose.py)
  reports/clusters_<ts>.html          interactive UMAP scatter (open in browser)

Note: UMAP triggers a numba JIT compile on first run — expect 30–60 s.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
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
)
from sklearn.cluster import AgglomerativeClustering, HDBSCAN
from sklearn.preprocessing import normalize

_ROOT = Path(__file__).parent.parent
load_dotenv(_ROOT / ".env")
sys.path.insert(0, str(Path(__file__).parent))

console = Console()

ENRICH_DIR  = _ROOT / "data" / "enriched"
CLUSTER_DIR = _ROOT / "data" / "clusters"
REPORTS_DIR = _ROOT / "reports"

PARQUET_IN   = ENRICH_DIR / "tracks.parquet"
PARQUET_OUT  = CLUSTER_DIR / "assignments.parquet"
SUMMARY_OUT  = CLUSTER_DIR / "cluster_summary.json"

# Quality gate thresholds
_MIN_CLUSTER  = 8    # absorb clusters smaller than this
_MAX_CLUSTER  = 120  # split clusters larger than this
_HDBSCAN_MIN  = 10   # HDBSCAN min_cluster_size for outlier detection


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    if not PARQUET_IN.exists():
        console.print(f"[red]✗[/red] {PARQUET_IN} not found — run audit.py first")
        sys.exit(1)
    df = pd.read_parquet(PARQUET_IN)
    console.print(f"[green]✓[/green] loaded {len(df):,} tracks from parquet")
    return df


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract and L2-normalise the embedding column → (N, D) float32."""
    raw = np.vstack(df["embedding"].tolist()).astype(np.float32)
    return normalize(raw, norm="l2")


# ── Clustering helpers ────────────────────────────────────────────────────────

def _initial_k(n: int) -> int:
    """Target ~45 tracks per cluster; clamp to [5, 60]."""
    return max(5, min(60, n // 45))


def _ward(X: np.ndarray, k: int) -> np.ndarray:
    return AgglomerativeClustering(
        n_clusters=k, metric="euclidean", linkage="ward"
    ).fit_predict(X)


def _split_large(X: np.ndarray, labels: np.ndarray, max_size: int = _MAX_CLUSTER) -> np.ndarray:
    """Recursively bisect any cluster bigger than max_size."""
    labels = labels.copy()
    next_id = int(labels.max()) + 1

    changed = True
    while changed:
        changed = False
        for cid in np.unique(labels):
            mask = labels == cid
            if mask.sum() <= max_size:
                continue
            sub_X = X[mask]
            # Split into halves
            n_sub = max(2, mask.sum() // (max_size // 2))
            sub_labels = _ward(sub_X, n_sub)
            indices = np.where(mask)[0]
            for j, idx in enumerate(indices):
                labels[idx] = next_id + sub_labels[j]
            next_id += n_sub
            changed = True
        # Re-check after each pass until stable

    return labels


def _absorb_small(X: np.ndarray, labels: np.ndarray, min_size: int = _MIN_CLUSTER) -> np.ndarray:
    """Reassign tracks from tiny clusters to their nearest large cluster."""
    labels = labels.copy()
    unique, counts = np.unique(labels, return_counts=True)
    small_ids = set(unique[counts < min_size].tolist())
    large_ids = unique[counts >= min_size]

    if len(small_ids) == 0 or len(large_ids) == 0:
        return labels

    # Centroid matrix for all large clusters
    centroids = np.vstack([X[labels == cid].mean(axis=0) for cid in large_ids])

    for cid in sorted(small_ids):
        mask = labels == cid
        if mask.sum() == 0:
            continue
        sc = X[mask].mean(axis=0)
        dists = np.linalg.norm(centroids - sc, axis=1)
        nearest = large_ids[int(np.argmin(dists))]
        labels[mask] = nearest

    return labels


def _renumber(labels: np.ndarray) -> np.ndarray:
    """Compact cluster IDs to 0…k-1."""
    mapping = {old: new for new, old in enumerate(sorted(set(labels.tolist())))}
    return np.array([mapping[l] for l in labels], dtype=np.int32)


def _hdbscan_outliers(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Flag semantic outliers within their Ward clusters via per-cluster HDBSCAN.

    Returns boolean mask: True = outlier (poorly fits its cluster).
    """
    outliers = np.zeros(len(X), dtype=bool)

    for cid in np.unique(labels):
        mask = labels == cid
        sub_X = X[mask]
        if sub_X.shape[0] < _HDBSCAN_MIN * 2:
            continue  # cluster too small to run HDBSCAN meaningfully
        try:
            hdb = HDBSCAN(min_cluster_size=_HDBSCAN_MIN, metric="euclidean")
            hdb_labels = hdb.fit_predict(sub_X)
            # Tracks HDBSCAN considers noise (-1) are flagged as outliers
            sub_outliers = hdb_labels == -1
            outliers[np.where(mask)[0]] = sub_outliers
        except Exception:
            pass  # skip if HDBSCAN fails on edge-case clusters

    return outliers


def run_clustering(X: np.ndarray, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Full clustering pipeline. Returns (labels, outlier_mask)."""
    n = len(X)
    k = _initial_k(n)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        t = progress.add_task("Ward agglomerative clustering", total=4)

        labels = _ward(X, k)
        progress.advance(t)

        labels = _split_large(X, labels)
        progress.advance(t)

        labels = _absorb_small(X, labels)
        progress.advance(t)

        labels = _renumber(labels)
        progress.advance(t)

    outliers = _hdbscan_outliers(X, labels)

    n_clusters = len(np.unique(labels))
    n_out = int(outliers.sum())
    console.print(
        f"[green]✓[/green] {n_clusters} clusters · {n_out} outliers flagged "
        f"({n_out/n*100:.1f}%)"
    )
    return labels, outliers


# ── UMAP ──────────────────────────────────────────────────────────────────────

def compute_umap(X: np.ndarray) -> np.ndarray:
    """Project to 2D. Returns (N, 2) array. First run triggers numba JIT (~60s)."""
    try:
        import umap as umap_mod
    except ImportError:
        console.print("[yellow]umap-learn not installed — skipping UMAP projection[/yellow]")
        return np.zeros((len(X), 2), dtype=np.float32)

    console.print("[cyan]computing UMAP projection (first run: ~60s for numba JIT)...[/cyan]")
    reducer = umap_mod.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=2,
        random_state=42,
        metric="cosine",
        low_memory=False,
    )
    coords = reducer.fit_transform(X)
    return coords.astype(np.float32)


# ── Cluster summary ───────────────────────────────────────────────────────────

def _parse_list_col(v) -> list:
    """Coerce a parquet column value (list, pyarrow array, or JSON string) to list."""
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


def build_cluster_summary(
    df: pd.DataFrame,
    labels: np.ndarray,
    outliers: np.ndarray,
    X: np.ndarray,
) -> list[dict]:
    summaries: list[dict] = []

    audio_cols = ["rb_energy", "rb_valence", "rb_danceability", "rb_acousticness", "rb_tempo"]

    for cid in sorted(np.unique(labels)):
        mask = labels == cid
        c_df  = df[mask].reset_index(drop=True)
        c_X   = X[mask]
        centroid = c_X.mean(axis=0)

        # Genres
        genre_ctr: Counter = Counter()
        if "spotify_genres" in c_df.columns:
            for v in c_df["spotify_genres"].dropna():
                genre_ctr.update(_parse_list_col(v))

        # Tags
        tag_ctr: Counter = Counter()
        if "lastfm_track_tags" in c_df.columns:
            for v in c_df["lastfm_track_tags"].dropna():
                tag_ctr.update(_parse_list_col(v))

        # Audio profile
        audio_profile: dict = {}
        for col in audio_cols:
            if col in c_df.columns:
                s = c_df[col].dropna()
                if not s.empty:
                    audio_profile[col.replace("rb_", "")] = round(float(s.mean()), 3)

        # Language breakdown
        lang_breakdown: dict = {}
        if "language" in c_df.columns:
            lang_breakdown = {
                str(k): int(v)
                for k, v in c_df["language"].fillna("en").value_counts().items()
            }

        # 5 sample tracks closest to centroid
        dists   = np.linalg.norm(c_X - centroid, axis=1)
        top5    = np.argsort(dists)[:5]
        samples = [
            f"{c_df.iloc[i].get('artist_names', '')} — {c_df.iloc[i].get('track_name', '')}"
            for i in top5
        ]

        summaries.append({
            "cluster_id":        int(cid),
            "size":              int(mask.sum()),
            "outlier_count":     int(outliers[mask].sum()),
            "top_genres":        [g for g, _ in genre_ctr.most_common(8)],
            "top_tags":          [t for t, _ in tag_ctr.most_common(12)],
            "audio_profile":     audio_profile,
            "language_breakdown": lang_breakdown,
            "sample_tracks":     samples,
        })

    return summaries


# ── Visualisation ─────────────────────────────────────────────────────────────

def write_viz(df_asgn: pd.DataFrame, ts: str) -> Path | None:
    try:
        import plotly.express as px
    except ImportError:
        console.print("[yellow]plotly not installed — skipping HTML visualisation[/yellow]")
        return None

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"clusters_{ts}.html"

    fig = px.scatter(
        df_asgn,
        x="umap_x",
        y="umap_y",
        color=df_asgn["cluster_id"].astype(str),
        symbol=df_asgn["outlier"].map({True: "x", False: "circle"}),
        hover_data=["track_name", "artist_names", "cluster_id", "outlier"],
        title=f"Library Clusters — {ts.replace('_', ' ')}",
        template="plotly_dark",
        labels={"color": "cluster"},
    )
    fig.update_traces(marker=dict(size=5, opacity=0.75))
    fig.update_layout(showlegend=False)
    fig.write_html(str(path))
    return path


# ── Report ────────────────────────────────────────────────────────────────────

def write_report(summary: list[dict], ts: str, df_asgn: pd.DataFrame) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"clusters_{ts}.md"

    n_tracks   = len(df_asgn)
    n_clusters = len(summary)
    n_outliers = int(df_asgn["outlier"].sum())

    lines = [
        f"# Cluster Report — {ts.replace('_', ' ')}",
        "",
        "## Overview",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Tracks | {n_tracks:,} |",
        f"| Clusters | {n_clusters} |",
        f"| Outliers flagged | {n_outliers:,} ({n_outliers/n_tracks*100:.1f}%) |",
        f"| Avg cluster size | {n_tracks/n_clusters:.0f} |",
        "",
        "## Clusters",
        "",
        "| ID | Size | Top Genres | Sample Tracks |",
        "|----|------|------------|---------------|",
    ]

    for c in summary:
        genres  = ", ".join(c["top_genres"][:3]) or "—"
        sample  = c["sample_tracks"][0] if c["sample_tracks"] else "—"
        lines.append(
            f"| {c['cluster_id']} | {c['size']} | {genres} | {sample} |"
        )

    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    console.rule("[bold]Phase 2 · Clustering[/bold]")

    df = load_data()
    X  = build_feature_matrix(df)

    console.rule("[bold]Clustering[/bold]")
    labels, outliers = run_clustering(X, df)

    console.rule("[bold]UMAP projection[/bold]")
    coords = compute_umap(X)

    # ── Build outputs ─────────────────────────────────────────────────────────
    console.rule("[bold]Writing outputs[/bold]")

    df_asgn = pd.DataFrame({
        "track_id":     df["track_id"],
        "track_name":   df["track_name"],
        "artist_names": df["artist_names"],
        "cluster_id":   labels,
        "outlier":      outliers,
        "umap_x":       coords[:, 0].astype(float),
        "umap_y":       coords[:, 1].astype(float),
    })

    CLUSTER_DIR.mkdir(parents=True, exist_ok=True)
    df_asgn.to_parquet(PARQUET_OUT, index=False)
    console.print(f"[green]✓[/green] {PARQUET_OUT}")

    summary = build_cluster_summary(df, labels, outliers, X)
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    console.print(f"[green]✓[/green] {SUMMARY_OUT}")

    report_path = write_report(summary, ts, df_asgn)
    console.print(f"[green]✓[/green] {report_path}")

    viz_path = write_viz(df_asgn, ts)
    if viz_path:
        console.print(f"[green]✓[/green] {viz_path}")

    console.rule("[bold green]Done[/bold green]")
    console.print(f"  Clusters: {len(summary)}")
    console.print(f"  Tracks:   {len(df_asgn):,}")
    console.print(f"  Outliers: {int(outliers.sum()):,}")
    console.print()
    console.print("[dim]Next: python -m propose[/dim]")


if __name__ == "__main__":
    main()
