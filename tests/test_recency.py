from qdrss import recency


class Pace:
    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    async def structured(self, instruction, payload):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


async def test_the_model_names_the_pace_once_per_query():
    model = Pace({"pace": "breaking"})
    assert await recency.half_life("who won the senate race in ohio", "nytnews", model) == 14.0
    assert await recency.half_life("who won the senate race in ohio", "nytnews", model) == 14.0
    assert model.calls == 1


async def test_timeless_turns_the_boost_off():
    assert await recency.half_life("the fall of the roman republic", "history", Pace({"pace": "timeless"})) == 0.0


async def test_the_collections_pace_stands_in_when_the_model_fails_and_is_not_kept():
    failing = Pace(RuntimeError("402"))
    assert await recency.half_life("open-weight model releases", "ai", failing) == 60.0
    assert await recency.half_life("open-weight model releases", "ai", Pace({"pace": "nonsense"})) == 60.0
    assert await recency.half_life("open-weight model releases", "ai", Pace({"pace": "steady"})) == 365.0
    assert await recency.half_life("anything", "unknown-collection", None) == 365.0
