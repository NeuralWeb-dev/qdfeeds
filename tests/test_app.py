import logging
import xml.etree.ElementTree as ET
from datetime import timedelta

from starlette.testclient import TestClient

from qdrss.app import Services, create_app
from qdrss.config import Config
from qdrss.index import build_index
from qdrss.providers import HashEmbeddings, KeywordRanker

from .conftest import NOW, make_item


def make_services(tmp_path) -> Services:
    (tmp_path / "sources.yaml").write_text("ai:\n- name: s\n  url: https://a.test/f\n")
    config = Config(
        data_dir=tmp_path,
        sources_path=tmp_path / "sources.yaml",
        host="127.0.0.1",
        port=0,
        refresh_minutes=60,
        window_days=7,
        candidate_count=10,
        max_candidates=30,
        default_limit=20,
        max_limit=50,
        batch_size=10,
        fetch_concurrency=2,
        openrouter_key="",
        openrouter_base_url="",
        ranking_model="",
        writing_model="",
        embedding_model="",
        provider_sort="",
        cosmos_endpoint="",
        cosmos_key="",
        cosmos_database="qdrss",
        ingest_in_app=True,
    )
    return Services(config, HashEmbeddings(), KeywordRanker())


async def test_feed_endpoint(tmp_path):
    services = make_services(tmp_path)
    await services.store.insert_missing(
        [
            make_item("1", "rust release", "rust", ingested=NOW - timedelta(days=1)),
            make_item("2", "old rust", "rust", ingested=NOW - timedelta(days=30)),
        ]
    )
    services.index = await build_index(services.store, services.embedder, services.collections)
    services.ready_at = NOW
    app = create_app(services)
    services.start = lambda: None  # no refresh loop in tests

    with TestClient(app) as client:
        assert client.get("/feed.xml").status_code == 400
        assert client.get("/feed.xml?q=rust&since=nope").status_code == 400
        assert client.get("/feed.xml?q=rust&threshold=huge").status_code == 400
        assert client.get("/feed.xml?q=rust&fresh=soon").status_code == 400
        assert client.get("/feed.xml?q=rust&fresh=0.5").status_code == 400
        assert client.get("/feed.xml?q=rust&fresh=99999").status_code == 400

        r = client.get("/feed.xml", params={"q": "rust", "since": (NOW - timedelta(days=7)).isoformat()})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/rss+xml")
        guids = [n.text for n in ET.fromstring(r.content).findall("channel/item/guid")]
        assert guids == ["s:1"]

        r = client.get("/feed.xml", params={"q": "rust", "since": "2020-01-01T00:00:00Z"})
        guids = [n.text for n in ET.fromstring(r.content).findall("channel/item/guid")]
        assert guids == ["s:1", "s:2"]

        assert client.get("/feed.xml?q=rust&collection=nope").status_code == 400
        r = client.get("/feed.xml", params={"q": "rust", "since": "2020-01-01T00:00:00Z", "collection": "ai"})
        assert len(ET.fromstring(r.content).findall("channel/item")) == 2
        assert client.get("/collections").json() == {"ai": {"sources": 1, "items": 2}}

        # default-window fetches are cached and carry an ETag; a matching
        # If-None-Match gets 304 with no body
        calls = []
        real = services.ranker.structured

        async def counting(instruction, payload):
            calls.append(1)
            return await real(instruction, payload)

        services.ranker.structured = counting
        r1 = client.get("/feed.xml?q=rust&collection=ai")
        n = len(calls)
        r2 = client.get("/feed.xml?q=rust&collection=ai")
        assert r1.status_code == 200 and r2.content == r1.content and len(calls) == n
        assert r1.headers["etag"] and r2.headers["etag"] == r1.headers["etag"]
        r3 = client.get("/feed.xml?q=rust&collection=ai", headers={"If-None-Match": r1.headers["etag"]})
        assert r3.status_code == 304 and r3.content == b""

        home = client.get("/")
        assert home.status_code == 200 and b"<form" in home.content

        health = client.get("/health").json()
        assert health["items"] == 2


async def test_503_before_index_and_on_ranker_failure(tmp_path):
    services = make_services(tmp_path)
    services.start = lambda: None
    app = create_app(services)
    with TestClient(app) as client:
        assert client.get("/feed.xml?q=rust").status_code == 503

    # lifespan exit closed that store; the ranker-failure case gets its own services
    (tmp_path / "second").mkdir()
    services = make_services(tmp_path / "second")
    services.start = lambda: None
    app = create_app(services)

    class Broken:
        async def structured(self, instruction, payload):
            raise RuntimeError("provider down")

    await services.store.insert_missing([make_item("1", "rust", "rust", ingested=NOW)])
    services.index = await build_index(services.store, services.embedder, services.collections)
    services.ready_at = NOW
    services.ranker = Broken()
    with TestClient(app) as client:
        r = client.get("/feed.xml?q=rust&since=2020-01-01T00:00:00Z")
        assert r.status_code == 503 and b"ranking unavailable" in r.content


async def test_health_reports_what_the_service_has_been_doing(tmp_path):
    services = make_services(tmp_path)
    await services.store.insert_missing([make_item("1", "rust release", "rust", ingested=NOW - timedelta(days=1))])
    services.index = await build_index(services.store, services.embedder, services.collections)
    services.ready_at = NOW
    app = create_app(services)
    services.start = lambda: None

    with TestClient(app) as client:
        before = client.get("/health").json()
        assert before["service"] == "qdrss"
        assert client.get("/health").headers["access-control-allow-origin"] == "*"
        assert before["status"] == "ok"
        assert before["feed_requests"]["total"] == 0
        assert before["feed_requests"]["last_at"] is None

        assert client.get("/feed.xml", params={"q": "rust", "since": (NOW - timedelta(days=7)).isoformat()}).status_code == 200
        assert client.get("/feed.xml").status_code == 400

        after = client.get("/healthz").json()               # the same document at both paths
        seen = after["feed_requests"]
        assert seen["total"] == 2
        assert seen["by_status"] == {"200": 1, "400": 1}
        assert seen["last_at"] is not None and seen["seconds_since_last"] >= 0
        assert seen["latency_seconds"]["sampled"] == 2
        assert after["sources_summary"]["total"] == len(after["sources"])
        assert "uptime_seconds" in after and "started_at" in after


async def test_health_is_degraded_before_the_index_is_built(tmp_path):
    services = make_services(tmp_path)
    app = create_app(services)
    services.start = lambda: None
    with TestClient(app) as client:
        d = client.get("/health").json()
        assert d["status"] == "degraded"
        assert "index not built" in d["degraded_because"]


async def test_a_failed_ranking_is_counted_as_a_server_error(tmp_path):
    from qdrss.rank import RankingError

    class Broken(KeywordRanker):
        async def classify_batch(self, *a, **k):
            raise RankingError("down")

    services = make_services(tmp_path)
    await services.store.insert_missing([make_item("1", "rust release", "rust", ingested=NOW - timedelta(days=1))])
    services.index = await build_index(services.store, services.embedder, services.collections)
    services.ready_at = NOW
    services.activity.record(503, 0.2, "ranking unavailable: down")
    app = create_app(services)
    services.start = lambda: None
    with TestClient(app) as client:
        seen = client.get("/health").json()["feed_requests"]
        assert seen["server_errors"] == 1
        assert seen["last_error"] == "ranking unavailable: down"


def test_the_azure_sdk_does_not_log_every_request_at_info():
    # In a fresh interpreter, as the service starts: pytest's own log handler would make basicConfig a no-op here.
    import subprocess, sys
    code = ("import logging; from qdrss.app import configure_logging; configure_logging(); "
            "print(logging.getLogger('azure.core.pipeline.policies.http_logging_policy').getEffectiveLevel(), "
            "logging.getLogger('qdrss').getEffectiveLevel())")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**__import__("os").environ, "PYTHONPATH": "src"}).stdout.split()
    assert out == [str(logging.WARNING), str(logging.INFO)]



def test_a_feed_names_only_a_known_ranking_model(tmp_path):
    services = make_services(tmp_path)
    services.start = lambda: None
    with TestClient(create_app(services)) as client:
        assert client.get("/feed.xml?q=rust&ranking_model=nope").status_code == 400
        # no OpenRouter key here: a model other than the default cannot be called, and the feed says so
        assert client.get("/feed.xml?q=rust&ranking_model=typesafe/jev-1.14").status_code == 503


async def test_a_feed_says_what_it_cost(tmp_path):
    services = make_services(tmp_path)
    await services.store.insert_missing([make_item("1", "rust release", "rust", ingested=NOW - timedelta(days=1))])
    services.index = await build_index(services.store, services.embedder, services.collections)
    services.ready_at = NOW
    services.start = lambda: None
    with TestClient(create_app(services)) as client:
        first = client.get("/feed.xml?q=rust")
        assert first.status_code == 200 and "x-cache" not in first.headers
        assert float(first.headers["x-cost-usd"]) >= 0 and int(first.headers["x-model-calls"]) >= 0
        again = client.get("/feed.xml?q=rust")
        assert again.headers["x-cache"] == "hit" and again.headers["x-cost-usd"] == "0.000000"


async def test_the_feeds_of_a_collection(tmp_path):
    services = make_services(tmp_path)
    (tmp_path / "sources.yaml").write_text("ai:\n- name: s\n  url: https://a.test/f\n  # Shop Talk — KQED Studios; latest 2026-01-01\n")
    await services.store.insert_missing([make_item("1", "rust release", "rust", ingested=NOW - timedelta(days=1))])
    services.store.db.execute("INSERT OR IGNORE INTO sources (name, url, last_fetch) VALUES ('s', 'https://a.test/f', ?)",
                              (NOW.isoformat(),))
    services.start = lambda: None
    with TestClient(create_app(services)) as client:
        assert client.get("/api/feeds?collection=nope").status_code == 400
        (feed,) = client.get("/api/feeds?collection=ai").json()["feeds"]
        assert feed["name"] == "s" and feed["station"] == "KQED" and feed["publisher"] == "KQED Studios"
        assert feed["episodes"] == 1 and feed["latest"] and feed["last_fetch"] and feed["last_error"] is None
        assert client.get("/prx/feeds").status_code == 200
        # Served from memory until the next refresh: a fetch that lands meanwhile is not shown yet.
        services.store.db.execute("UPDATE sources SET last_error = 'timeout' WHERE name = 's'")
        assert client.get("/api/feeds?collection=ai").json()["feeds"][0]["last_error"] is None
        services._feed_lists.clear()
        assert client.get("/api/feeds?collection=ai").json()["feeds"][0]["last_error"] == "timeout"


async def test_a_feed_can_be_scoped_to_shows_by_their_feed_urls(tmp_path):
    services = make_services(tmp_path)
    (tmp_path / "sources.yaml").write_text(
        "npr:\n- name: s\n  url: https://a.test/f\n- name: t\n  url: https://www.b.test/feed/\n")
    services = Services(services.config, HashEmbeddings(), KeywordRanker())
    await services.store.insert_missing([make_item("1", "rust in s", "rust"), make_item("2", "rust in t", "rust", source="t")])
    services.index = await build_index(services.store, services.embedder, services.collections)
    services.ready_at = NOW
    services.start = lambda: None
    since = (NOW - timedelta(days=7)).isoformat()

    def titles(response):
        return [i.findtext("title") for i in ET.fromstring(response.content).iter("item")]

    with TestClient(create_app(services)) as client:
        assert sorted(titles(client.get("/feed.xml", params={"q": "rust", "since": since}))) == ["rust in s", "rust in t"]
        # The URL as a publisher gives it: another scheme, "www." dropped, no trailing slash.
        r = client.get("/feed.xml", params={"q": "rust", "since": since, "feed": "http://B.test/feed"})
        assert titles(r) == ["rust in t"] and r.headers["x-feeds-indexed"] == "1/1"
        # Many feeds go in a POST body; unknown ones are counted, not fatal.
        r = client.post("/feed.xml", data={"q": "rust", "since": since,
                                           "feed": ["https://a.test/f", "https://b.test/feed", "https://c.test/x"]})
        assert sorted(titles(r)) == ["rust in s", "rust in t"] and r.headers["x-feeds-indexed"] == "2/3"
        assert client.get("/feed.xml", params={"q": "rust", "feed": "https://c.test/x"}).status_code == 404
