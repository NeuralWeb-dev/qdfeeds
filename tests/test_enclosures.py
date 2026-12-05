"""Podcast apps (Player FM and the like) reject a feed whose items carry no <enclosure>: every episode keeps its media file."""

import asyncio
import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from datetime import UTC, datetime

from qdrss.feed import FeedRequest, render_rss
from qdrss.feeds import parse_feed
from qdrss.models import Item, Match
from qdrss.store import Store

NOW = datetime(2026, 12, 5, tzinfo=UTC)
FEED = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>Show</title>
<item><title>Ep 1</title><link>https://show.test/1</link><guid>g1</guid><pubDate>Fri, 04 Dec 2026 10:00:00 GMT</pubDate>
<enclosure url="https://cdn.test/1.mp3" type="audio/mpeg" length="12345"/></item>
<item><title>Ep 2</title><link>https://show.test/2</link><guid>g2</guid></item>
</channel></rss>"""


def test_ingest_keeps_the_enclosure():
    one, two = parse_feed(FEED, "show", NOW)
    assert json.loads(one.extra) == {"enclosure": {"url": "https://cdn.test/1.mp3", "type": "audio/mpeg", "length": 12345}}
    assert one.url == "https://show.test/1" and two.extra == ""


def test_the_feed_carries_enclosures():
    one, two = parse_feed(FEED, "show", NOW)
    body = render_rss(FeedRequest("q", None, 40, "relevant"), [Match(one, "strong", "why"), Match(two, "relevant", "why")], "https://x.test")
    first, second = ET.fromstring(body).iter("item")
    assert first.find("enclosure").attrib == {"url": "https://cdn.test/1.mp3", "type": "audio/mpeg", "length": "12345"}
    assert second.find("enclosure") is None


def test_a_this_american_life_passage_plays_its_episode():
    item = Item("tal:1", "tal", "TAL", "https://tal.test/1", "Act 1", "", NOW, "", NOW,
                extra=json.dumps({"episode": 1, "audio": "https://tal.test/1.mp3#t=5"}))
    (node,) = ET.fromstring(render_rss(FeedRequest("q", None, 40, "relevant"), [Match(item, "strong", "")], "https://x.test")).iter("item")
    assert node.find("enclosure").get("url") == "https://tal.test/1.mp3"


def test_a_stored_episode_gets_its_enclosure_on_the_next_fetch(tmp_path):
    store = Store(tmp_path / "items.db")
    one, _ = parse_feed(FEED, "show", NOW)

    async def run():
        assert await store.insert_missing([replace(one, extra="")]) == 1
        assert await store.extras([one.id]) == {}
        assert await store.insert_missing([one]) == 0
        assert await store.extras([one.id]) == {one.id: one.extra}
        await store.insert_missing([replace(one, extra='{"enclosure":{"url":"https://other.test/x.mp3"}}')])
        assert await store.extras([one.id]) == {one.id: one.extra}  # set once, never replaced
    asyncio.run(run())
