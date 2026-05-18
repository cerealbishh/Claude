"""Map Spotify micro-genres to Every Noise at Once 2D scatter coordinates.

Every Noise at Once (Glenn McDonald) plots every Spotify genre on a scatter:
  X axis:  organic (left)   →  mechanical (right)
  Y axis:  dense  (bottom)  →  atmospheric (top)

The CSV lives at data/raw/every_noise_genres.csv. If the file isn't present,
all lookups return None gracefully — enrichment continues with other sources.

How to get the CSV
──────────────────
The cleanest freely available dataset is from the 'spotify-genres' npm package
or scraped from everynoise.com. A community-maintained CSV is also available at:
  https://github.com/everymetrics/everynoise/blob/main/data/genres.csv

Columns expected (any subset works — parser tries common names):
  genre / name,  x / left,  y / top
Values may be percentages (0–100) or floats; we normalise to 0.0–1.0.
"""

import csv
from functools import lru_cache
from pathlib import Path

_CSV = Path(__file__).parent.parent.parent / "data" / "raw" / "every_noise_genres.csv"


@lru_cache(maxsize=1)
def _load() -> dict[str, tuple[float, float]]:
    """Load and cache the genre coordinate table (one-time I/O)."""
    if not _CSV.exists():
        return {}

    coords: dict[str, tuple[float, float]] = {}
    with open(_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = [h.lower().strip() for h in (reader.fieldnames or [])]

        name_col = next((h for h in headers if h in ("genre", "name")), None)
        x_col    = next((h for h in headers if h in ("x", "left")), None)
        y_col    = next((h for h in headers if h in ("y", "top")), None)

        if not (name_col and x_col and y_col):
            return {}

        for row in reader:
            try:
                name = row[name_col].lower().strip()
                x = float(row[x_col]) / 100.0 if float(row[x_col]) > 1 else float(row[x_col])
                y = float(row[y_col]) / 100.0 if float(row[y_col]) > 1 else float(row[y_col])
                if name:
                    coords[name] = (x, y)
            except (ValueError, KeyError):
                continue

    return coords


def enrich(track: dict, enriched_so_far: dict | None = None) -> dict:
    """Return Every Noise coordinates for the track's genre tags.

    Args:
        track:           Raw Spotify track object (not used directly).
        enriched_so_far: Dict of enrichment accumulated so far — used to read
                         spotify_genres from the spotify_artists enricher.

    Returns dict with keys:
        every_noise_coords    dict[genre → (x, y)]  — coords for matched genres
        every_noise_centroid  (x, y) | None          — mean position across genres
        every_noise_coverage  float                   — fraction of genres matched
        every_noise_available bool                    — False if CSV not found
    """
    coords = _load()
    if not coords:
        return {
            "every_noise_coords": {},
            "every_noise_centroid": None,
            "every_noise_coverage": 0.0,
            "every_noise_available": False,
        }

    genres: list[str] = (enriched_so_far or {}).get("spotify_genres", [])
    matched: dict[str, tuple[float, float]] = {}
    for g in genres:
        key = g.lower().strip()
        if key in coords:
            matched[g] = coords[key]

    centroid = None
    if matched:
        xs = [v[0] for v in matched.values()]
        ys = [v[1] for v in matched.values()]
        centroid = (sum(xs) / len(xs), sum(ys) / len(ys))

    coverage = len(matched) / len(genres) if genres else 0.0

    return {
        "every_noise_coords": matched,
        "every_noise_centroid": centroid,
        "every_noise_coverage": coverage,
        "every_noise_available": True,
    }


def genre_count() -> int:
    """Return total number of genres in the dataset (0 if CSV not found)."""
    return len(_load())


if __name__ == "__main__":
    n = genre_count()
    if n == 0:
        print("every_noise_genres.csv not found — download it to data/raw/")
        print("See module docstring for instructions.")
    else:
        print(f"loaded {n:,} genres from every_noise_genres.csv")
        # Test with a known genre
        coords = _load()
        for g in ("indie pop", "art pop", "hyperpop", "filmi"):
            print(f"  {g!r}: {coords.get(g, 'not found')}")
