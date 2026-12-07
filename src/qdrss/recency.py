"""How strongly a query should favor recent items: the half-life, in days, of the freshness boost (index.FRESH_BOOST, applied by the vector search).

A question about news or a fast-moving field ("are scaling laws slowing down?") wants last month's episodes ahead
of slightly closer ones from last year; a question about history or a how-to does not. The ranking model reads the
query once and names its pace; each pace has a half-life. The answer is cached per (query, collection), so a feed
that readers poll for months asks once. When the model cannot be asked, the collection's usual pace stands in.
"""

from __future__ import annotations

import logging

from .providers import Ranker

logger = logging.getLogger("qdrss")

# Half-life of the boost for each pace, in days. 0 turns the boost off: age says nothing about a timeless topic.
HALF_LIFE = {"breaking": 14.0, "fast": 60.0, "steady": 365.0, "timeless": 0.0}

# The usual pace of a collection's subjects, used when the model gives no answer.
COLLECTION_PACE = {
    "ai": "fast", "nytnews": "breaking", "war": "breaking", "international": "breaking", "finance": "fast",
    "american_football": "fast", "soccer": "fast", "cricket": "fast", "npr": "steady", "nonprofit": "steady",
    "nytimes": "steady", "history": "timeless", "tal": "timeless",
}

INSTRUCTION = """You decide how quickly search results about a topic go out of date.
The user message is JSON: {"q": the search, "collection": the kind of sources searched}.
Reply with JSON {"pace": one of "breaking", "fast", "steady", "timeless"}:
- breaking: news events and anything still unfolding (elections, court rulings, markets, wars, a company's latest move). What matters is the last few weeks.
- fast: a fast-moving field or live debate (AI progress, new technology, policy fights, a season in sports). The last few months matter most.
- steady: a subject that changes slowly (health advice, careers, culture, a long-running issue). The last year or two are as good as any.
- timeless: history, stories, explanations of how things work, how-tos. Age does not matter."""

_PACES: dict[tuple[str, str], str] = {}
_CACHE_MAX = 5000


async def half_life(q: str, collection: str | None, ranker: Ranker | None) -> float:
    """The boost's half-life in days for this query (0 = no boost)."""
    return HALF_LIFE[await pace(q, collection, ranker)]


async def pace(q: str, collection: str | None, ranker: Ranker | None) -> str:
    key = (q, collection or "")
    if key in _PACES:
        return _PACES[key]
    fallback = COLLECTION_PACE.get(collection or "", "steady")
    if ranker is None:
        return fallback
    try:
        answer = await ranker.structured(INSTRUCTION, {"q": q, "collection": collection or "all sources"})
    except Exception as exc:  # noqa: BLE001 - a failed call must not fail the feed; the collection's pace stands in
        logger.warning("recency: no pace for %r (%s: %s); using %s", q, type(exc).__name__, exc, fallback)
        return fallback
    found = answer.get("pace") if isinstance(answer, dict) else None
    if found not in HALF_LIFE:
        return fallback  # not cached: an offline ranker or a malformed reply should not stick
    if len(_PACES) >= _CACHE_MAX:
        _PACES.pop(next(iter(_PACES)))
    _PACES[key] = found
    return found
