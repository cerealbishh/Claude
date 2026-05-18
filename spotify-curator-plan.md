# Spotify Library Audit + Curation Pipeline

> **M1 + Homebrew Python 3.12** — adapted for Apple Silicon. See the Local Environment section in Phase 0 for setup.

## Context

You want to fully reorganize your Spotify library so every liked song and saved album lives in a coherent, cinematic, vibe-specific playlist — with no bloated catch-alls, no uncategorized music, and a hierarchical taxonomy (POP > glittery hyperpop / hot girl windows-down pop / etc.).

Bar: "real good" — playlists that feel emotionally specific and cinematic, never generic. The pipeline over-collects signal up front so clustering surfaces *natural* groupings, with you reviewing every proposal before anything touches Spotify.

**Hard constraint:** Spotify deprecated audio-features / audio-analysis / recommendations / related-artists endpoints in Nov 2024 for new apps. The pipeline works without them, using Last.fm, MusicBrainz, Every Noise, ReccoBeats, Genius, and local semantic embeddings (free, on-device).

**Existing playlists are sacred. They are legacies, not archives.** The pipeline NEVER modifies, deletes, deduplicates, archives, or renames any existing playlist. They stay exactly as they are — and the pipeline actively *learns from them* as the highest-quality taste signal available. New curated playlists live alongside them.

**Music is a soul-feeding, feelings-first space — not a robotic algorithm.** A song belongs in every playlist where it feeds the moment. A track might live in a melancholy late-night playlist and a sunny driving playlist and a heartbreak playlist all at once — because it does different work in each universe. Entering a playlist should feel like crossing a threshold into a specific feeling. The pipeline assigns tracks to multiple playlists freely and intentionally. There is no deduplication in the name of tidiness.

**All new playlists are private.** No exceptions, no toggles — `public=False` at creation time, always.

---

## Curator persona (drives every Claude prompt in the pipeline)

Encoded as `src/curator_persona.md` and loaded into every Claude call — naming, lyrical scoring, sequencing, split/merge proposals.

> You are a bisexual 23-year-old witch when it comes to taste — an expert music curator and playlist architect. Playlists must feel intentional and cinematic, with a clear emotional or situational identity. They should sound good shuffled internally. Prioritize vibe consistency over strict genre purity. Never create generic, broad, or catch-all playlists ("Rock", "Pop"). Never dump unrelated songs together. Never force genre purity over vibe coherence. Never leave songs uncategorized without explanation. Never create playlists with nearly identical identities.

**Aesthetic vocabulary (tone reference, not template):**
happy pop · grunge girl rock · stoner music · ovulation week · POV: you're in an 80s movie · sultry dark feminine · rainy indie folk · 2000s Bollywood dance · Bollywood heartbreak · girlboss gatekeep gay villain · driving through the rain · emotionally catastrophic but hot · soft forest lesbian music · late night city pop · existential club music · american essentials · 2000s essentials

**Naming voice** — cool, collected, vibey, pop-culture-literate. The aesthetic vocabulary above is the *outer edge* of how expressive a name can get. Most names should sit closer to the energy of **your existing playlist names** — short, smart, a little understated, often a single phrase or pop-culture reference that just lands. Not maximalist, not emoji-laden, not theatrical for its own sake. The tone reference is your existing Spotify playlist names + the Stardew Valley app tab names: that same energy — collected, a vibe, good reference. If it reads as algorithm-generated quirky, rewrite. **Your existing playlist names in `data/taste_vocabulary.json` are the primary naming reference.**

**Axes to consider on every track and cluster:**
emotional tone · energy level · genre · era · aesthetics · lyrical themes · cultural context · season/weather vibes · time-of-day energy · cinematic feeling · social setting · femininity/masculinity balance · chaos vs calm energy

**Playlist behavior rules:**
- Every liked song + every saved album track belongs to at least one playlist
- A song may belong to multiple playlists when appropriate — this is the default, not the exception
- Uncategorized songs are explicitly listed in every audit, never silently dropped
- Merge redundant playlists; split when coherence weakens
- Subdivide large genres by mood, era, energy, aesthetic, or context — never leave a "Rock" or "Pop" megalist

---

## Architecture overview

```
Phase 0  Setup + sanity check        (one-time, ~10 min)
Phase 1  Read + enrich               (audit.py)
Phase 2  Cluster + taxonomy          (cluster.py)
Phase 3  Name + propose              (propose.py)
Phase 4  Build + execute             (build.py --dry-run | --apply)
Phase 5  Re-audit on demand          (re-run Phase 1 + diff)
```

---

## Phase 0 — Setup & sanity check

### Local environment (M1 / Homebrew Python 3.12)

```bash
# Install Python 3.12 via Homebrew (native arm64)
brew install python@3.12

# Create and activate the project virtualenv
python3.12 -m venv ~/spotify-curator/.venv
source ~/spotify-curator/.venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Download the Every Noise genre coordinate dataset
# From: https://everynoise.com/everynoise1d.cgi?scope=all (or the endsongs.com CSV mirror)
# Save to: data/raw/every_noise_genres.csv

# Pre-warm umap's numba JIT (run once — first-run JIT takes 30–60s)
python -c "import umap; import numpy as np; umap.UMAP().fit_transform(np.random.rand(10, 5))"
```

All libraries have native arm64 wheels on PyPI. No Rosetta, no conda, no special flags needed.

### API credentials

1. **Spotify developer app** at [developer.spotify.com/dashboard](https://developer.spotify.com/dashboard)
   - Redirect URI: `http://127.0.0.1:8888/callback`
   - Scopes: `user-library-read`, `user-library-modify`, `playlist-read-private`, `playlist-modify-private`, `playlist-modify-public`, `user-read-recently-played`, `user-top-read`
2. **Last.fm API key** — [last.fm/api/account/create](https://www.last.fm/api/account/create) — free, instant.
3. **Genius API token** — [genius.com/api-clients](https://genius.com/api-clients) — optional, for lyrical-theme scoring. Free tier only.
4. **Anthropic API key** — naming (Phase 3) + lyrical analysis only. Not for embeddings.
5. **Voyage AI API key** — [dash.voyageai.com](https://dash.voyageai.com) — **optional premium upgrade** for embeddings. Default path uses free local embeddings (see below).

### `.env` template

```bash
# Spotify
SPOTIFY_CLIENT_ID=
SPOTIFY_CLIENT_SECRET=
SPOTIFY_REDIRECT_URI=http://127.0.0.1:8888/callback

# Last.fm
LASTFM_API_KEY=

# Genius (optional)
GENIUS_ACCESS_TOKEN=

# Anthropic (naming + lyrical scoring)
ANTHROPIC_API_KEY=

# Embeddings: "local" (free, on-device MPS) or "voyage" (paid, better quality)
EMBED_BACKEND=local

# Voyage AI (only needed if EMBED_BACKEND=voyage)
VOYAGE_API_KEY=
```

### Sanity-check script (`scripts/sanity.py`)

Runs OAuth flow, prints liked-song count, playlist count, saved-album count. Confirms all credentials before building anything bigger.

---

## Phase 1 — Read + enrich (`audit.py`)

### 1a. Pull from Spotify

- All playlists owned by you + their full track lists
- All Liked Songs (saved tracks)
- All saved albums
- Recently played (last 50, for taste-anchor signal)
- Top tracks/artists (short / medium / long term)

Store as JSON in `data/raw/spotify/`. Cache aggressively — re-runs are cheap.

### 1b. Compute initial audit metrics

**Existing playlists (taste-reference view — never flagged for cleanup):**
- Per-playlist: track count, total duration, oldest/newest added, dominant decade, dominant language, coherence score (mean pairwise cosine similarity between tracks' feature vectors after enrichment)
- Existing playlist names extracted into `data/taste_vocabulary.json` — fed into every Claude naming prompt as primary tone reference
- No "oversize" or "weak identity" flags on existing playlists. They are legacies.

**New-curation pool (what the pipeline acts on):**
- **Uncategorized liked songs**: liked but not in any user-owned playlist — explicit list
- **Uncategorized album tracks**: tracks on saved albums but not in any user-owned playlist
- **Album completion candidates**: for every album touched by ≥1 liked song, compute `liked_count / total_tracks`. Flag albums where ratio ≥ 0.5 and album is not already saved.
- **Cross-playlist overlap**: informational only — tells us which tracks are "polysemous" across vibes.

### 1c. Enrichment

Run all enrichment in parallel per source; cache per `(source, track_id)` so re-runs skip completed work.

| Source | Signal | Rate limit | Module |
|---|---|---|---|
| **Spotify artist tags** | micro-genres per artist (`glitchcore`, `indie sleaze`, `filmi`, `desi hip hop`) | 100 req/s (burst) | `enrich/spotify_artists.py` |
| **Every Noise at Once** | 2D genre coordinates (organic↔mechanical, dense↔spiky) from downloaded CSV | local, no limit | `enrich/every_noise.py` |
| **Last.fm** | community track + artist tags (`melancholy`, `summer`, `driving`, `rainy day`, `breakup`); play counts | 5 req/s | `enrich/lastfm.py` |
| **MusicBrainz** | canonical IDs, original release year, language tag, work metadata | 1 req/s (strictly enforced) | `enrich/musicbrainz.py` |
| **ReccoBeats** | valence, energy, danceability, acousticness, tempo — free replacement for Spotify's deprecated audio features. Methodology undocumented; treat as directional signal. | 1 req/2s (0.5s min gap) | `enrich/reccobeats.py` |
| **Genius** *(optional)* | lyrics text → Claude lyrical scoring | reasonable / free tier | `enrich/genius.py` |
| **Claude lyrical scoring** | 0–1 scores: yearning, rage, defiance, dissociation, hedonism, nostalgia, devotion, despair, eros, alienation | per Anthropic rate limits | `enrich/claude_lyrics.py` |
| **Semantic embedding** | structured description → vector; used for all clustering and similarity (see below) | see embed backend | `enrich/local_embed.py` or `enrich/voyage_embed.py` |
| **Language detection** | `langdetect` on artist name + title; hard-split signal for Bollywood vs. English | local, no limit | `enrich/language.py` |

### Embedding strategy (free default, premium opt-in)

**Default — local MPS (`EMBED_BACKEND=local`):**
- Model: `all-mpnet-base-v2` via `sentence-transformers` (768-dim, strong aesthetic similarity)
- Device: `torch.device("mps")` — M1 GPU acceleration, completely free
- Runs offline. No API keys. Full library in under 5 minutes on M1.

**Premium opt-in — Voyage AI (`EMBED_BACKEND=voyage`):**
- Model: `voyage-3.5` (1024-dim, better music/aesthetic semantic quality)
- Package: `voyageai`; requires `VOYAGE_API_KEY`
- Worth it if local results feel too flat, or library > 10k tracks
- Note: free tier (~500M tokens/month) exhausts in one run for a 5k-track library at ~200 tokens/description

Output: `data/enriched/tracks.parquet` — one row per track, fused feature vector ready for clustering.

---

## Phase 2 — Cluster + taxonomy (`cluster.py`)

### 2a. Hard splits
- **Language**: English / Hindi-Bollywood / Other cluster independently
- **Decade** (optional override): configure per top-level genre. Bollywood yes (90s ≠ 2010s vibe). POP probably no.

### 2b. Legacy co-occurrence signal

Build a **co-occurrence matrix** from existing playlists: for every track pair `(a, b)`, count how many of your playlists contain both. High co-occurrence = implicit taste-affinity the algorithm can't derive from tags alone. This matrix:
- Applies a **soft positive constraint** in clustering (distance discount for high-co-occurrence pairs)
- Seeds candidate playlist groupings before algorithmic clustering runs (connected components in the high-co-occurrence subgraph)

### 2c. Hierarchical clustering

- **Primary metric**: cosine distance over the semantic embedding (768d local or 1024d Voyage), with micro-genre tags + ReccoBeats audio vectors concatenated and weighted, adjusted by co-occurrence bonus
- **Algorithm**: Ward agglomerative → full dendrogram → cut at multiple levels (top-level: 6–12 buckets; leaf playlists: 20–130 tracks)
- **Density check**: `sklearn.cluster.HDBSCAN` (built into scikit-learn ≥1.3 — no separate package, no numba dependency) on the same matrix. Where Ward + HDBSCAN agree: cluster is real. Where they disagree: flag for human review.

**Quality gates (auto-applied):**
- Leaf > 200 tracks or > 4 hr → force sub-split
- Leaf > 4.5 hr → urgent split (hard cap)
- Leaf < 8 tracks → "thin", try merge with nearest neighbor
- High within-cluster cosine variance → "incoherent", re-cluster
- Two leaves with centroid distance < threshold → "redundant", propose merge

### 2d. Outlier detection

Top 10% by distance to cluster centroid → flagged as "stragglers" in proposals for your review.

### 2e. Library map

UMAP projection → `plotly` interactive HTML at `reports/library_map.html`. Hover = track + artist + cluster. Toggle overlay: color by legacy playlist membership to see where old and new taxonomy agree and diverge.

Output: `data/clusters/assignments.parquet`, `data/clusters/hierarchy.json`, `reports/library_map.html`.

---

## Phase 3 — Name + propose (`propose.py`)

No playlists are created yet — only proposals you can review and edit.

### 3a. Cluster fingerprinting

Per leaf cluster:
- Top 10 genre tags (weighted by track count)
- Top 10 Last.fm tags
- Era distribution (decade histogram)
- Energy / valence / danceability mean from ReccoBeats
- Dominant lyrical themes from Claude scoring
- 5 representative tracks (closest to centroid)
- 3 outlier tracks (farthest from centroid)
- Language

### 3b. Name generation via Claude

System prompt: curator persona. User message payload per cluster:
- Cluster fingerprint
- **Primary tone reference**: your existing playlist names from `data/taste_vocabulary.json` — match this voice first
- **Secondary tone reference**: the aesthetic vocabulary above — this is the outer edge of acceptable expressiveness, not the target
- Names of legacy playlists with highest track-overlap — new cluster names should evolve the vibe, never duplicate
- Hard rules: no generic names, no genre-only names, no maximalist quirk, no emoji, no decorative prefixes, no duplicate of any existing playlist name
- Request: 3–5 candidate names per cluster with a one-line vibe description each
- Self-critique: Claude rates each candidate on (a) tone-match to your existing playlist names, (b) emotional specificity, (c) replayability. Only candidates scoring ≥4/5 on all three are surfaced. Names that read as algorithm-generated quirky fail the tone-match check.

### 3c. Proposal artifacts (`reports/proposals/`)

Per cluster, one markdown file:

```
## [Candidate Name 1]
Vibe: [one-line]
Alt names: [2-4 alternatives]
Stats: 47 tracks · 2h 41m · 2018–2024 · English
Dominant tags: indie sleaze, blog rock, dance-punk
Dominant themes: hedonism (0.71), defiance (0.62)

Representative tracks:
- Artist — Track
- ...

Full tracklist: [link to CSV]

Stragglers (review — may belong elsewhere):
- Artist — Track  → suggested re-home: [other cluster]
```

Top-level `reports/proposals/INDEX.md`: full proposed taxonomy as tree, size + duration per node, call-outs for proposed merges/splits, albums to save (≥50% rule), uncategorized track count remaining.

### 3d. Qualitative iteration loop

Via `data/overrides.yaml`:

```yaml
# overrides.yaml schema
splits:
  - cluster_id: c042
    reason: "two distinct energies — needs stricter threshold"

merges:
  - clusters: [c011, c019]
    reason: "nearly identical vibe, centroid distance < 0.1"

deletes:
  - cluster_id: c007
    reason: "incoherent — return tracks to pool"

moves:
  - track_id: "spotify:track:abc123"
    from: c031
    to: c044
    reason: "straggler — fits the other cluster better"

name_overrides:
  - cluster_id: c022
    name: "your chosen name"
```

Re-running `cluster.py` + `propose.py` honors `overrides.yaml` as hard constraints. Enrichment is cached — iteration is fast.

### 3e. Per-playlist sequencing

- **Shuffle-first** (default): minimize feature jumps between adjacent tracks so any shuffle flows
- **Story-first** (narrative playlists): explicit energy arc — soft open, build, peak, denouement

Mark per-playlist in proposals; you can override.

---

## Phase 4 — Build (`build.py`)

Default: `--dry-run`. Prints every operation without touching Spotify.

With `--apply`:
1. Create each approved playlist: **always private**, name from proposal, description = vibe one-liner.
2. Add tracks in computed sequence order.
3. Save album candidates that meet the ≥50% rule (only if not already saved).
4. Write build receipt to `reports/builds/<timestamp>.json` — every playlist created, every track added, every album saved.

**Legacy playlist safety:** the pipeline NEVER modifies, deletes, renames, deduplicates, or unfollows any existing playlist. Write operations are scoped exclusively to playlist IDs tracked in `data/owned_by_pipeline.json`. Attempts to write against any other ID are refused at the code level.

**Safety rails:**
- `--apply` requires `--yes`
- Hard cap: 25 playlists created per run (configurable)
- Rate-limited per Spotify API guidelines
- `data/owned_by_pipeline.json` is the source of truth for write-safe playlist IDs

---

## Phase 5 — Periodic re-audit

Re-run `audit.py` → `cluster.py` → `propose.py`. Diffs against the previous run and reports:
- New uncategorized tracks
- Playlists that drifted past coherence threshold
- New albums hitting ≥50% rule
- Suggested merges (centroids converged)
- Suggested splits (internal variance grew)

Cadence: when you've added significant new music, or monthly.

---

## Tools / libraries

| Layer | Tool |
|---|---|
| Spotify API | `spotipy` |
| Last.fm | `pylast` |
| MusicBrainz | `musicbrainzngs` |
| ReccoBeats | direct HTTP (free, no auth) |
| Genius lyrics | `lyricsgenius` |
| Every Noise data | downloaded CSV (free) |
| Language detection | `langdetect` |
| Claude (naming + lyrical scoring) | `anthropic` |
| Embeddings — default | `sentence-transformers`, `torch` (MPS on M1) |
| Embeddings — premium opt-in | `voyageai` (`voyage-3.5`) |
| Dataframes | `pandas`, `pyarrow` |
| Clustering | `scikit-learn>=1.3` (Ward + built-in HDBSCAN) |
| Viz | `umap-learn`, `plotly` |
| HTTP w/ retries | `httpx`, `tenacity` |
| CLI | `typer` |
| Caching | `diskcache` |
| Config | `pydantic-settings` + `.env` |
| Logging | `rich` |

> **No standalone `hdbscan` package** — has known arm64 build issues. Use `sklearn.cluster.HDBSCAN` (scikit-learn ≥1.3).
> **`umap-learn` pre-warm** — numba JIT compiles on first call. Run the pre-warm command in Phase 0 once after install.

---

## File layout

```
~/spotify-curator/
├── .env                           # all API keys, gitignored
├── requirements.txt
├── pyproject.toml
├── src/
│   ├── curator_persona.md
│   ├── spotify_client.py
│   ├── audit.py                   # Phase 1
│   ├── cluster.py                 # Phase 2
│   ├── propose.py                 # Phase 3
│   ├── build.py                   # Phase 4
│   ├── viz.py
│   └── enrich/
│       ├── spotify_artists.py
│       ├── every_noise.py
│       ├── lastfm.py
│       ├── musicbrainz.py
│       ├── reccobeats.py
│       ├── genius.py
│       ├── claude_lyrics.py
│       ├── local_embed.py         # sentence-transformers + MPS (default)
│       ├── voyage_embed.py        # Voyage AI opt-in premium
│       └── language.py
├── scripts/
│   └── sanity.py
├── data/
│   ├── raw/
│   │   ├── spotify/
│   │   ├── lastfm/
│   │   ├── musicbrainz/
│   │   ├── reccobeats/
│   │   └── every_noise_genres.csv
│   ├── enriched/tracks.parquet
│   ├── clusters/
│   │   ├── assignments.parquet
│   │   └── hierarchy.json
│   ├── taste_vocabulary.json      # extracted from your existing playlist names
│   ├── owned_by_pipeline.json     # playlist IDs safe to write against
│   └── overrides.yaml
└── reports/
    ├── audit_<timestamp>.md
    ├── library_map.html
    ├── proposals/
    │   ├── INDEX.md
    │   └── <cluster_id>.md
    └── builds/
        └── <timestamp>.json
```

---

## Implementation sessions

Each session is a self-contained Claude Code conversation. Data and cached artifacts persist between sessions.

| Session | Scope | Output |
|---|---|---|
| **1** | Project scaffold: directory structure, `requirements.txt` with pinned versions, `.env` template, `pyproject.toml`, `spotify_client.py` (OAuth + read helpers), `scripts/sanity.py` | Sanity check passes — prints library counts |
| **2** | Enrichment layer 1: `spotify_artists.py`, `every_noise.py`, `lastfm.py`, `musicbrainz.py`, `language.py` | Each enricher runs standalone against a sample track, results cached |
| **3** | Enrichment layer 2: `reccobeats.py` (with 0.5s rate limiting), `genius.py`, `claude_lyrics.py`, `local_embed.py` (MPS), `voyage_embed.py` (opt-in) | Full enrichment runs on sample; embedding dim verified |
| **4** | `audit.py` — Phase 1 full: Spotify pull, audit metrics, parallel enrichment dispatch, parquet output | `data/enriched/tracks.parquet` + `reports/audit_<ts>.md` |
| **5** | `cluster.py` — Phase 2: co-occurrence matrix, Ward + HDBSCAN, quality gates, outlier detection, `viz.py` UMAP map | `data/clusters/` artifacts + `reports/library_map.html` |
| **6** | `propose.py` — Phase 3: fingerprinting, Claude naming calls, proposal markdown generation, `overrides.yaml` round-trip | `reports/proposals/INDEX.md` + per-cluster files |
| **7** | `build.py` — Phase 4 (dry-run + apply) + Phase 5 re-audit diff logic | `build.py --dry-run` output verified; `build.py --apply --yes` tested |

---

## Verification plan

| Phase | How we know it worked |
|---|---|
| 0 | `scripts/sanity.py` prints non-zero liked song, playlist, album counts |
| 1 | `reports/audit_<ts>.md` shows totals, uncategorized list, album candidates; parquet row count matches Spotify unique-track count |
| 2 | `reports/library_map.html` renders; clusters visually distinct; sizes within target bands |
| 3 | `reports/proposals/INDEX.md` reads like a usable taxonomy; names feel cinematic and right; overrides round-trip works |
| 4 | `--dry-run` matches approved proposals; `--apply --yes` creates playlists in Spotify; build receipt complete |
| 5 | After adding new music: newly uncategorized tracks correctly identified; drift detected |

---

## What changed from the original spec

| Item | Original | Fixed |
|---|---|---|
| **AcousticBrainz** | "deprecated but archive still queryable" | **Removed** — shut down 2022/2023, not queryable |
| **Embeddings** | "Claude semantic embedding" via `anthropic` | **Local sentence-transformers + MPS** (free default); Voyage AI as opt-in premium |
| **hdbscan package** | standalone `hdbscan` | **`sklearn.cluster.HDBSCAN`** (scikit-learn ≥1.3) — no arm64/numba issues |
| **Privacy** | "default private" | **All private, no exceptions** — `public=False` at creation time |
| **API keys** | 4 required | 4 required + 1 optional (Voyage AI only if premium embed opted in) |
| **Rate limits** | ReccoBeats only | All enrichers have explicit rate limits documented |
| **M1 setup** | not covered | Phase 0 local environment block |
| **Session breakdown** | not covered | 7 sessions mapped to phases |
| **overrides.yaml** | mentioned, no schema | Full schema documented |
| **`.env` template** | not shown | All vars listed with defaults |
