#!/usr/bin/env python3
"""Phase 0 sanity check — confirms all credentials and prints library counts."""

import os
import sys
from pathlib import Path

# Load .env from project root before any other imports
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rich.console import Console
from rich.rule import Rule

console = Console()


def check_spotify() -> dict:
    try:
        from spotify_client import get_spotify
        sp = get_spotify()
        me = sp.current_user()
        liked = sp.current_user_saved_tracks(limit=1)
        playlists = sp.current_user_playlists(limit=1)
        albums = sp.current_user_saved_albums(limit=1)
        return {
            "ok": True,
            "user": me.get("display_name") or me["id"],
            "liked_songs": liked["total"],
            "playlists": playlists["total"],
            "saved_albums": albums["total"],
        }
    except KeyError as e:
        return {"ok": False, "error": f"missing env var: {e}"}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def check_lastfm() -> dict:
    key = os.environ.get("LASTFM_API_KEY")
    if not key:
        return {"ok": None, "note": "not configured"}
    try:
        import pylast
        network = pylast.LastFMNetwork(api_key=key)
        # lightweight ping: fetch one tag
        pylast.Tag("pop", network).get_top_artists(limit=1)
        return {"ok": True}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def check_genius() -> dict:
    token = os.environ.get("GENIUS_ACCESS_TOKEN")
    if not token:
        return {"ok": None, "note": "not configured (lyrical scoring will be skipped)"}
    try:
        import lyricsgenius
        genius = lyricsgenius.Genius(token, verbose=False, timeout=8, retries=1)
        genius.search_songs("Radiohead", per_page=1)
        return {"ok": True}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def check_anthropic() -> dict:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return {"ok": None, "note": "not configured (naming + lyrical scoring unavailable)"}
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=5,
            messages=[{"role": "user", "content": "ping"}],
        )
        return {"ok": True}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def check_voyage() -> dict:
    backend = os.environ.get("EMBED_BACKEND", "local")
    if backend != "voyage":
        return {"ok": None, "note": f"EMBED_BACKEND={backend} (voyage not active)"}
    key = os.environ.get("VOYAGE_API_KEY")
    if not key:
        return {"ok": False, "error": "EMBED_BACKEND=voyage but VOYAGE_API_KEY is not set"}
    try:
        import voyageai
        client = voyageai.Client(api_key=key)
        client.embed(["test"], model="voyage-3.5")
        return {"ok": True}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def check_local_embed() -> dict:
    backend = os.environ.get("EMBED_BACKEND", "local")
    if backend != "local":
        return {"ok": None, "note": "not active (EMBED_BACKEND=voyage)"}
    try:
        import torch
        from sentence_transformers import SentenceTransformer
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = SentenceTransformer("all-mpnet-base-v2", device=device)
        model.encode(["test"])
        return {"ok": True, "device": device}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _print(label: str, result: dict, required: bool = True) -> None:
    ok = result.get("ok")
    if ok is True:
        extra = f"  [dim]{result.get('device', '')}[/dim]" if result.get("device") else ""
        console.print(f"  [green]✓[/green]  {label}{extra}")
    elif ok is False:
        tag = "[red]✗[/red]" if required else "[yellow]✗[/yellow]"
        console.print(f"  {tag}  {label}  [red]{result.get('error', '?')}[/red]")
    else:
        console.print(f"  [dim]–  {label}: {result.get('note', 'skipped')}[/dim]")


def main() -> None:
    console.print(Rule("[bold cyan]spotify-curator — sanity check[/bold cyan]"))

    # ── Spotify (required) ───────────────────────────────────────────────────
    console.print()
    result = check_spotify()
    if result["ok"]:
        console.print(f"  [green]✓[/green]  Spotify — [bold]{result['user']}[/bold]")
        console.print(f"       liked songs:  [bold]{result['liked_songs']:,}[/bold]")
        console.print(f"       playlists:    [bold]{result['playlists']:,}[/bold]")
        console.print(f"       saved albums: [bold]{result['saved_albums']:,}[/bold]")
        if result["liked_songs"] == 0:
            console.print("  [yellow]⚠[/yellow]   liked_songs is 0 — double-check scopes or account")
    else:
        console.print(f"  [red]✗[/red]  Spotify  [red]{result.get('error')}[/red]")
        console.print("\n  [red]Spotify auth failed — fix this before running anything else.[/red]")
        sys.exit(1)

    # ── Other services ───────────────────────────────────────────────────────
    console.print()
    _print("Last.fm       (enrichment)", check_lastfm(), required=True)
    _print("Genius        (lyrical scoring, optional)", check_genius(), required=False)
    _print("Anthropic     (naming + scoring)", check_anthropic(), required=True)
    _print("Local embed   (sentence-transformers + MPS)", check_local_embed(), required=False)
    _print("Voyage AI     (premium embeddings, opt-in)", check_voyage(), required=False)

    console.print()
    console.print(Rule())
    console.print("[green]done[/green]")


if __name__ == "__main__":
    main()
