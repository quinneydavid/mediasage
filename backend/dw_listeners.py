"""Discover Weekly for the other people on a Plex server ("listeners").

The server owner's token can read every account's play history, so finding who listened lately and what they played
needs no extra credentials. Only publishing needs the listener's own server token (Plex playlists belong to one
account); it is fetched from plex.tv at run time and never stored.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from backend import library_cache

logger = logging.getLogger(__name__)

OWNER_ACCOUNT_ID = 1        # Plex lists the server owner as account 1, everyone else by their plex.tv id


@dataclass
class Listener:
    account_id: int
    name: str
    last_played: datetime | None


def parse_pairs(text: str) -> dict[str, str]:
    """'anna=annafm, chris=chrisfm' -> {'anna': 'annafm', 'chris': 'chrisfm'} (names lowercased)."""
    out: dict[str, str] = {}
    for part in (text or "").split(","):
        name, sep, value = part.partition("=")
        if sep and name.strip() and value.strip():
            out[name.strip().lower()] = value.strip()
    return out


def _ensure_table(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS listener_plays (
            account_id INTEGER NOT NULL,
            rating_key TEXT NOT NULL,
            view_count INTEGER NOT NULL,
            last_viewed_at TEXT,
            PRIMARY KEY (account_id, rating_key)
        )
    """)


def _server_and_section(client: Any) -> tuple[Any, Any]:
    server = getattr(client, "_server", None)
    section = getattr(client, "_library", None)
    if server is None or section is None:
        raise RuntimeError("Discover Weekly for other listeners needs a connected Plex server")
    return server, section


def _aware(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.astimezone(timezone.utc)


def list_listeners(client: Any, days: int | None, now: datetime | None = None) -> list[Listener]:
    """Accounts other than the owner with music plays in the last `days` days (None = ever), newest first."""
    server, section = _server_and_section(client)
    mindate = (now or datetime.now(timezone.utc)) - timedelta(days=days) if days else None
    out = []
    for account in server.systemAccounts():
        account_id = int(account.id or 0)
        if account_id in (0, OWNER_ACCOUNT_ID) or not account.name:
            continue
        history = server.history(maxresults=1, mindate=mindate, accountID=account_id,
                                 librarySectionID=section.key)
        if history:
            out.append(Listener(account_id, account.name, _aware(history[0].viewedAt)))
    out.sort(key=lambda x: x.last_played or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    return out


def sync_plays(client: Any, account_id: int) -> int:
    """Replace the stored plays of one account with its full music history. Returns the tracks played."""
    server, section = _server_and_section(client)
    counts: dict[str, int] = {}
    last: dict[str, datetime] = {}
    for item in server.history(accountID=account_id, librarySectionID=section.key):
        key = str(item.ratingKey or "")
        if not key:
            continue
        counts[key] = counts.get(key, 0) + 1
        viewed = _aware(item.viewedAt)
        if viewed and (key not in last or viewed > last[key]):
            last[key] = viewed
    conn = library_cache.ensure_db_initialized()
    try:
        _ensure_table(conn)
        conn.execute("DELETE FROM listener_plays WHERE account_id = ?", (account_id,))
        conn.executemany(
            "INSERT INTO listener_plays (account_id, rating_key, view_count, last_viewed_at) VALUES (?, ?, ?, ?)",
            [(account_id, k, n, last[k].isoformat() if k in last else None) for k, n in counts.items()],
        )
        conn.commit()
    finally:
        conn.close()
    return len(counts)


def plays_for(account_id: int) -> dict[str, tuple[int, str | None]]:
    """rating_key -> (plays, last played) for one listener, from the last sync."""
    conn = library_cache.ensure_db_initialized()
    try:
        _ensure_table(conn)
        rows = conn.execute("SELECT rating_key, view_count, last_viewed_at FROM listener_plays WHERE account_id = ?",
                            (account_id,)).fetchall()
        return {r["rating_key"]: (r["view_count"], r["last_viewed_at"]) for r in rows}
    finally:
        conn.close()


def listener_client(client: Any, listener: Listener) -> Any:
    """A Plex client acting as the listener (their own server token from plex.tv), to publish their playlist."""
    from plexapi.myplex import MyPlexAccount

    from backend.plex_client import PlexClient

    server, _ = _server_and_section(client)
    user = next((u for u in MyPlexAccount(token=client.token).users() if int(u.id or 0) == listener.account_id), None)
    if user is None:
        raise RuntimeError(f"{listener.name} is not a user shared with or at home on this server")
    token = user.get_token(server.machineIdentifier)
    if not token:
        raise RuntimeError(f"plex.tv gave no server token for {listener.name}")
    own = PlexClient(client.url, token, client.music_library_name)
    if not own.is_connected():
        raise RuntimeError(f"could not connect as {listener.name}: {own.get_error()}")
    return own
