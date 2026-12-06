"""Free tiers say 'too many requests' a lot. The client must wait, retry, and when it finally
gives up, leave everything answered so far in the cache so the next run resumes."""
from pathlib import Path

import pytest
from conftest import Http429, RateLimitError, ServiceUnavailableError, answer

from llm_regress import LLMJudge, RateLimited, Rubric, load_rubrics
from llm_regress import calibration as cal
from llm_regress.llm import is_rate_limit

DATA = Path(__file__).parents[1] / "data"
RUBRIC = Rubric("faithful", "match the input", "nothing contradicts the input")
MSG = [{"role": "user", "content": "hi"}]


def test_recognises_rate_limits_and_overload():
    assert is_rate_limit(RateLimitError()) and is_rate_limit(Http429())
    assert is_rate_limit(ServiceUnavailableError())
    assert not is_rate_limit(ValueError())


def test_retries_with_exponential_backoff_then_succeeds(scripted):
    client = scripted(RateLimitError(), Http429(), "ok", backoff=10.0)
    assert client.complete(MSG) == "ok"
    assert client.slept == [10.0, 20.0]
    assert client.stats.live_calls == 1


def test_gives_up_with_a_clear_error_and_records_nothing(scripted, tmp_path):
    client = scripted(*[RateLimitError()] * 3, retries=2)
    with pytest.raises(RateLimited, match="run the same command again"):
        client.complete(MSG)
    assert client.slept == [10.0, 20.0]
    assert not (tmp_path / "cache").exists()


def test_backoff_is_capped(scripted):
    client = scripted(*[RateLimitError()] * 5, "ok", retries=5, backoff=10.0, max_backoff=30.0)
    assert client.complete(MSG) == "ok"
    assert client.slept == [10.0, 20.0, 30.0, 30.0, 30.0]


def test_other_errors_are_not_retried(scripted):
    client = scripted(ValueError("bad request"), "never used")
    with pytest.raises(ValueError):
        client.complete(MSG)
    assert client.slept == []


def test_empty_answers_are_not_recorded(scripted):
    client = scripted("", "real answer")
    assert client.complete(MSG) == ""
    assert client.complete(MSG) == "real answer"  # asked again instead of replaying ""


def test_rpm_spaces_out_live_calls(scripted):
    client = scripted("a", "b", rpm=60)  # one call per second
    client.complete([{"role": "user", "content": "1"}])
    client.complete([{"role": "user", "content": "2"}])
    assert len(client.slept) == 1 and 0 < client.slept[0] <= 1.0


def test_calibration_resumes_from_the_cache_after_a_rate_limit(scripted):
    items = cal.load_items(DATA / "calibration.yaml")[:3]
    rubrics = load_rubrics(DATA / "rubrics.yaml")

    first = scripted(answer("PASS"), RateLimitError(), retries=0)
    with pytest.raises(RateLimited):
        cal.run(items, LLMJudge(first), rubrics)

    second = scripted(answer("FAIL"), answer("PASS"), retries=0)
    rows = cal.run(items, LLMJudge(second), rubrics)
    assert [r.verdict.passed for r in rows] == [True, False, True]
    assert (second.stats.cache_hits, second.stats.live_calls) == (1, 2)
