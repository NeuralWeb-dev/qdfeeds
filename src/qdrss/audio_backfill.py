"""Give stored episodes the audio file (enclosure) their show's feed no longer lists.

Podcast apps require an enclosure on every item. Ingest keeps it for every episode still in its feed, but a feed
that lists only its latest 100 episodes has dropped the older ones we stored. For each episode still without
audio this tries, in order:

1. The Internet Archive's copies of the show's feed (Wayback Machine): an archived copy lists the episode,
   matched by the same id ingest gives it, with its enclosure.
2. The episode's own web page: og:audio, an <audio>/<source> element, or a link to an .mp3/.m4a file.

It only fills in extra on stored rows that have none (fill_extras); it adds no episodes. Safe to run again: a run
starts from whatever is still missing. Run as a one-off execution of the ingest job:

  gcloud run jobs execute qdrss-ingest --args="-c,from qdrss.audio_backfill import main; main()" \
      --update-env-vars QDRSS_BACKFILL_COLLECTIONS=npr
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import re
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from urllib.parse import urljoin

import httpx

from .feeds import parse_feed

logger = logging.getLogger("qdrss.audio_backfill")

CDX = "https://web.archive.org/cdx/search/cdx"
UA = {"User-Agent": "qdrss-audio-backfill/0.1 (+https://rss.neuralweb.dev)"}
MAX_SNAPSHOTS = 150  # archived copies read per show, spread over the time its missing episodes span
AUDIO_TYPES = {"mp3": "audio/mpeg", "m4a": "audio/mp4", "aac": "audio/aac", "ogg": "audio/ogg", "mp4": "video/mp4"}
MEDIA = re.compile(r"""https?://[^\s"'<>]+?\.(mp3|m4a|aac|ogg)(\?[^\s"'<>]*)?""", re.IGNORECASE)
META = re.compile(r"""<meta[^>]+(?:property|name)=["'](?:og:audio(?::secure_url|:url)?|twitter:player:stream)["'][^>]*>""", re.IGNORECASE)
TAG_SRC = re.compile(r"""<(?:audio|source)\b[^>]*\bsrc=["']([^"']+)["']""", re.IGNORECASE)


def enclosure_json(url: str, mime: str = "") -> str:
    ext = re.sub(r"[?#].*", "", url).rsplit(".", 1)[-1].lower()
    return json.dumps({"enclosure": {"url": url, "type": mime or AUDIO_TYPES.get(ext, "audio/mpeg")}},
                      separators=(",", ":"))


def audio_on_page(page: str, base: str) -> str:
    """The episode's audio file as its page gives it, or ""."""
    for tag in META.findall(page):
        m = re.search(r"""content=["']([^"']+)["']""", tag)
        if m and m.group(1).startswith(("http://", "https://", "/")):
            return urljoin(base, html.unescape(m.group(1)))
    for src in TAG_SRC.findall(page):
        if MEDIA.match(urljoin(base, src)):
            return urljoin(base, html.unescape(src))
    m = MEDIA.search(page.replace("\\/", "/"))
    return html.unescape(m.group(0)) if m else ""


async def _get(client: httpx.AsyncClient, url: str, **kw) -> httpx.Response | None:
    for attempt in range(4):
        try:
            r = await client.get(url, **kw)
            if r.status_code in (429, 502, 503, 504):
                await asyncio.sleep(5 * 2 ** attempt)
                continue
            return r
        except httpx.HTTPError:
            await asyncio.sleep(2 * 2 ** attempt)
    return None


def spread(snapshots: list[str], n: int) -> list[str]:
    if len(snapshots) <= n:
        return snapshots
    step = (len(snapshots) - 1) / (n - 1)
    return [snapshots[round(i * step)] for i in range(n)]


async def from_wayback(client: httpx.AsyncClient, source: str, feed_url: str, missing: dict[str, datetime | None],
                       archive: asyncio.Semaphore) -> dict[str, str]:
    """Enclosures for missing ids found in archived copies of the feed."""
    dates = [d for d in missing.values() if d]
    params = {"url": feed_url, "output": "json", "filter": "statuscode:200", "collapse": "digest", "fl": "timestamp"}
    if dates:  # a copy can only list an episode published before it, and a 100-item feed keeps it a while
        params["from"] = (min(dates) - timedelta(days=2)).strftime("%Y%m%d")
        params["to"] = (max(dates) + timedelta(days=400)).strftime("%Y%m%d")
    async with archive:
        r = await _get(client, CDX, params=params)
    if r is None or r.status_code != 200 or not r.text.strip():
        return {}
    stamps = [row[0] for row in r.json()[1:]]
    found: dict[str, str] = {}
    for stamp in spread(stamps, MAX_SNAPSHOTS):
        if len(found) == len(missing):
            break
        async with archive:
            copy = await _get(client, f"https://web.archive.org/web/{stamp}id_/{feed_url}")
        if copy is None or copy.status_code != 200:
            continue
        try:
            items = await asyncio.to_thread(parse_feed, copy.content, source, datetime.now(UTC))
        except Exception as exc:  # noqa: BLE001 - an archived error page or a truncated copy
            logger.debug("%s: archived copy %s unreadable: %s", source, stamp, exc)
            continue
        for item in items:
            if item.id in missing and item.extra and item.id not in found:
                found[item.id] = item.extra
    return found


async def from_pages(client: httpx.AsyncClient, rows: list[tuple[str, str]], pages: asyncio.Semaphore) -> dict[str, str]:
    """Enclosures for (id, episode page url) rows found on the pages themselves."""
    found: dict[str, str] = {}

    async def one(item_id: str, url: str) -> None:
        if not url.startswith(("http://", "https://")):
            return
        if MEDIA.fullmatch(url):  # the stored link is the audio file itself
            found[item_id] = enclosure_json(url)
            return
        async with pages:
            r = await _get(client, url)
        if r is not None and r.status_code == 200 and "html" in r.headers.get("content-type", ""):
            audio = audio_on_page(r.text, str(r.url))
            if audio:
                found[item_id] = enclosure_json(audio)

    await asyncio.gather(*(one(i, u) for i, u in rows))
    return found


async def backfill(store, sources: dict[str, str], collections: list[str], use_pages: bool = True) -> dict[str, int]:
    """Fill in audio for every stored episode of these collections that has none. Returns counts by method."""
    totals = defaultdict(int)
    archive, pages = asyncio.Semaphore(3), asyncio.Semaphore(8)
    async with httpx.AsyncClient(follow_redirects=True, timeout=60, headers=UA) as client:
        for collection in collections:
            missing = await store.items_without_extra(collection)
            by_source: dict[str, list[tuple[str, str, datetime | None]]] = defaultdict(list)
            for row in missing:
                by_source[row[1]].append((row[0], row[2], row[3]))
            logger.info("%s: %d episodes without audio in %d shows", collection, len(missing), len(by_source))
            totals["missing"] += len(missing)

            async def show(source: str, rows: list[tuple[str, str, datetime | None]]) -> None:
                found = {}
                if source in sources:
                    found = await from_wayback(client, source, sources[source], {i: d for i, _, d in rows}, archive)
                    totals["wayback"] += await store.fill_extras(found)
                if use_pages:
                    rest = [(i, u) for i, u, _ in rows if i not in found]
                    page_found = await from_pages(client, rest, pages)
                    totals["page"] += await store.fill_extras(page_found)
                    found.update(page_found)
                logger.info("%s: %d of %d filled", source, len(found), len(rows))

            await asyncio.gather(*(show(s, rows) for s, rows in sorted(by_source.items())))
    totals["still_missing"] = totals["missing"] - totals["wayback"] - totals["page"]
    return dict(totals)


def main() -> None:
    from .app import build_services, configure_logging

    configure_logging()
    collections = [c for c in os.environ.get("QDRSS_BACKFILL_COLLECTIONS", "").split(",") if c.strip()]

    async def run() -> None:
        services = build_services()
        await services.store.setup()
        try:
            wanted = collections or sorted({s.collection for s in services.sources})
            sources = {s.name: s.url for s in services.sources}
            totals = await backfill(services.store, sources, wanted,
                                    use_pages=os.environ.get("QDRSS_BACKFILL_PAGES", "1") != "0")
            print(f"audio backfill {','.join(wanted)}: {json.dumps(totals)}")
        finally:
            await services.store.close()

    asyncio.run(run())
