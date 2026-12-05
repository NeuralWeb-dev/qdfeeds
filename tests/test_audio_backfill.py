"""Stored episodes their feed has dropped get audio from the Wayback Machine's copies of the feed, else their page."""

import json
from dataclasses import replace

import httpx
import pytest

from qdrss import audio_backfill
from qdrss.audio_backfill import audio_on_page, backfill
from qdrss.feeds import parse_feed
from qdrss.store import Store

from .conftest import NOW

ARCHIVED = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>Show</title>
<item><title>Old</title><link>https://show.test/old</link><guid>g-old</guid><pubDate>Mon, 02 Mar 2020 10:00:00 GMT</pubDate>
<enclosure url="https://cdn.test/old.mp3" type="audio/mpeg" length="5"/></item></channel></rss>"""
PAGE_ITEM = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>Show</title>
<item><title>Paged</title><link>https://show.test/paged</link><guid>g-paged</guid></item></channel></rss>"""


def test_audio_on_page():
    assert audio_on_page('<meta property="og:audio" content="https://cdn.test/a.mp3">', "https://p.test/") == "https://cdn.test/a.mp3"
    assert audio_on_page('<audio controls><source src="/x/b.m4a" type="audio/mp4"></audio>', "https://p.test/e/1") == "https://p.test/x/b.m4a"
    assert audio_on_page('{"contentUrl":"https:\\/\\/cdn.test\\/c.mp3?x=1"}', "https://p.test/") == "https://cdn.test/c.mp3?x=1"
    assert audio_on_page("<p>no audio here</p>", "https://p.test/") == ""


@pytest.fixture
def stored(tmp_path):
    store = Store(tmp_path / "items.db")
    items = [replace(i, extra="", collection="npr") for i in parse_feed(ARCHIVED, "show", NOW) + parse_feed(PAGE_ITEM, "show", NOW)]
    return store, items


async def test_wayback_then_page(stored, monkeypatch):
    store, items = stored
    await store.insert_missing(items)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path == "/cdx/search/cdx":
            return httpx.Response(200, json=[["timestamp"], ["20200310000000"]])
        if request.url.path.startswith("/web/20200310000000id_/"):
            return httpx.Response(200, content=ARCHIVED)
        if str(request.url) == "https://show.test/paged":
            return httpx.Response(200, headers={"content-type": "text/html"},
                                  text='<meta property="og:audio" content="https://cdn.test/paged.mp3">')
        return httpx.Response(404)

    real = httpx.AsyncClient
    monkeypatch.setattr(audio_backfill.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    totals = await backfill(store, {"show": "https://show.test/feed"}, ["npr"])
    assert totals == {"missing": 2, "wayback": 1, "page": 1, "still_missing": 0}
    extras = {k: json.loads(v)["enclosure"]["url"] for k, v in (await store.extras([i.id for i in items])).items()}
    assert sorted(extras.values()) == ["https://cdn.test/old.mp3", "https://cdn.test/paged.mp3"]
    assert "https://show.test/old" not in seen  # found in the archive, so its page is not fetched
    assert await backfill(store, {"show": "https://show.test/feed"}, ["npr"]) == {"missing": 0, "wayback": 0, "page": 0, "still_missing": 0}


def test_atom_enclosure_link():
    atom = b"""<feed xmlns="http://www.w3.org/2005/Atom"><title>T</title><entry><id>e1</id><title>E</title>
    <link href="https://b.test/e1"/><link rel="enclosure" href="https://b.test/e1.mp3" type="audio/mpeg"/></entry></feed>"""
    (item,) = parse_feed(atom, "b", NOW)
    assert json.loads(item.extra)["enclosure"]["url"] == "https://b.test/e1.mp3"
