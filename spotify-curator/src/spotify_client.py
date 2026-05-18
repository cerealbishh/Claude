"""Spotify OAuth client + all library read/write helpers."""

import json
import os
import time
from pathlib import Path

import spotipy
from spotipy.oauth2 import SpotifyOAuth
from rich.console import Console
from rich.progress import track as rich_track

console = Console()

SCOPES = " ".join([
    "user-library-read",
    "user-library-modify",
    "playlist-read-private",
    "playlist-modify-private",
    "playlist-modify-public",
    "user-read-recently-played",
    "user-top-read",
])

_ROOT = Path(__file__).parent.parent
CACHE_DIR = _ROOT / "data" / "raw" / "spotify"


# ── Auth ──────────────────────────────────────────────────────────────────────

def get_spotify() -> spotipy.Spotify:
    """Return an authenticated Spotify client (opens browser on first run)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return spotipy.Spotify(
        auth_manager=SpotifyOAuth(
            client_id=os.environ["SPOTIFY_CLIENT_ID"],
            client_secret=os.environ["SPOTIFY_CLIENT_SECRET"],
            redirect_uri=os.environ.get(
                "SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8888/callback"
            ),
            scope=SCOPES,
            cache_path=str(CACHE_DIR / ".token_cache"),
            open_browser=True,
        )
    )


# ── Disk cache helpers ────────────────────────────────────────────────────────

def _cache_path(name: str) -> Path:
    return CACHE_DIR / f"{name}.json"


def _load(name: str) -> list | dict | None:
    p = _cache_path(name)
    if p.exists():
        return json.loads(p.read_text())
    return None


def _save(name: str, data: list | dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path(name).write_text(json.dumps(data, ensure_ascii=False, indent=2))


def _paginate(sp: spotipy.Spotify, results: dict) -> list[dict]:
    """Exhaust a paginated Spotify response, returning all items."""
    items = []
    while results:
        items.extend(item for item in results["items"] if item)
        results = sp.next(results) if results.get("next") else None
    return items


# ── Library reads ─────────────────────────────────────────────────────────────

def get_liked_songs(sp: spotipy.Spotify, force: bool = False) -> list[dict]:
    """All saved/liked tracks. Cached to data/raw/spotify/liked_songs.json."""
    if not force and (cached := _load("liked_songs")) is not None:
        console.print(f"[dim]liked songs: {len(cached):,} (cached)[/dim]")
        return cached

    console.print("[cyan]fetching liked songs...[/cyan]")
    items = _paginate(sp, sp.current_user_saved_tracks(limit=50))
    # keep only items with a valid track
    items = [i for i in items if i.get("track")]
    _save("liked_songs", items)
    console.print(f"[green]✓[/green] {len(items):,} liked songs")
    return items


def get_playlists(sp: spotipy.Spotify, force: bool = False) -> list[dict]:
    """All user-owned playlists with full track lists. Cached."""
    if not force and (cached := _load("playlists")) is not None:
        console.print(f"[dim]playlists: {len(cached):,} (cached)[/dim]")
        return cached

    console.print("[cyan]fetching playlists...[/cyan]")
    user_id = sp.current_user()["id"]
    all_playlists = _paginate(sp, sp.current_user_playlists(limit=50))
    owned = [p for p in all_playlists if p and p.get("owner", {}).get("id") == user_id]

    for pl in rich_track(owned, description="fetching playlist tracks"):
        tracks = _paginate(sp, sp.playlist_tracks(pl["id"], limit=100))
        pl["_tracks"] = [t for t in tracks if t and t.get("track")]

    _save("playlists", owned)
    console.print(f"[green]✓[/green] {len(owned):,} owned playlists")
    return owned


def get_saved_albums(sp: spotipy.Spotify, force: bool = False) -> list[dict]:
    """All saved albums. Cached."""
    if not force and (cached := _load("saved_albums")) is not None:
        console.print(f"[dim]saved albums: {len(cached):,} (cached)[/dim]")
        return cached

    console.print("[cyan]fetching saved albums...[/cyan]")
    items = _paginate(sp, sp.current_user_saved_albums(limit=50))
    items = [i for i in items if i.get("album")]
    _save("saved_albums", items)
    console.print(f"[green]✓[/green] {len(items):,} saved albums")
    return items


def get_recently_played(sp: spotipy.Spotify) -> list[dict]:
    """Last 50 recently played tracks. Not cached (changes too often)."""
    return sp.current_user_recently_played(limit=50).get("items", [])


def get_top_tracks(sp: spotipy.Spotify, force: bool = False) -> dict[str, list]:
    """Top tracks for all three time ranges. Cached."""
    if not force and (cached := _load("top_tracks")) is not None:
        return cached
    result = {
        term: sp.current_user_top_tracks(limit=50, time_range=term).get("items", [])
        for term in ("short_term", "medium_term", "long_term")
    }
    _save("top_tracks", result)
    return result


def get_top_artists(sp: spotipy.Spotify, force: bool = False) -> dict[str, list]:
    """Top artists for all three time ranges. Cached."""
    if not force and (cached := _load("top_artists")) is not None:
        return cached
    result = {
        term: sp.current_user_top_artists(limit=50, time_range=term).get("items", [])
        for term in ("short_term", "medium_term", "long_term")
    }
    _save("top_artists", result)
    return result


# ── Write helpers (used only by build.py, only against pipeline-owned IDs) ────

def create_playlist(sp: spotipy.Spotify, name: str, description: str = "") -> str:
    """Create a new private playlist. Returns the playlist ID."""
    user_id = sp.current_user()["id"]
    pl = sp.user_playlist_create(
        user=user_id,
        name=name,
        public=False,  # always private, no exceptions
        description=description,
    )
    return pl["id"]


def add_tracks_to_playlist(
    sp: spotipy.Spotify, playlist_id: str, track_uris: list[str]
) -> None:
    """Add tracks to a playlist in batches of 100 (Spotify API limit)."""
    for i in range(0, len(track_uris), 100):
        sp.playlist_add_items(playlist_id, track_uris[i : i + 100])
        time.sleep(0.1)


def save_albums(sp: spotipy.Spotify, album_ids: list[str]) -> None:
    """Save albums to the library in batches of 20 (Spotify API limit)."""
    for i in range(0, len(album_ids), 20):
        sp.current_user_saved_albums_add(album_ids[i : i + 20])
        time.sleep(0.1)
