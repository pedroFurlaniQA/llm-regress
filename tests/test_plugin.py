"""The plugin, end to end, in a throwaway pytest run.

Instead of mocking the model, each test records answers in the cache exactly as a live run
would, then runs the inner suite in replay mode: the real path, with no network.
"""
import json
from pathlib import Path

from llm_regress import Cache, LLMClient, Rubric
from llm_regress.judge import REGRESSION, build_messages

RUBRIC = Rubric("faithful", "match the input", "nothing contradicts the input")
MODEL = "test/judge"


def record(cache_dir: Path, rubric: Rubric, verdict: str, reasoning: str, **kw) -> None:
    client = LLMClient(model=MODEL, cache=Cache(cache_dir))
    key = client.cache_key(build_messages(rubric, **kw))
    client.cache.put(key, {"text": json.dumps({"reasoning": reasoning, "verdict": verdict})})


INNER_TEST = """
from llm_regress import Rubric, assert_judged
RUBRIC = Rubric("faithful", "match the input", "nothing contradicts the input")

def test_summary(llm_judge):
    assert_judged(llm_judge, RUBRIC, input="ticket", output="summary")
"""


def run(pytester, *extra):
    return pytester.runpytest("-p", "no:cacheprovider", "--llm-model", MODEL, "--llm-mode", "replay",
                              "--llm-cache-dir", str(pytester.path / "cache"), *extra)


def test_judge_pass_passes(pytester):
    record(pytester.path / "cache", RUBRIC, "PASS", "fine", input="ticket", output="summary")
    pytester.makepyfile(INNER_TEST)
    result = run(pytester)
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*mode replay, judge test/judge: 0 live calls, 1 from cache*"])


def test_judge_fail_fails_with_its_reasoning(pytester):
    record(pytester.path / "cache", RUBRIC, "FAIL", "says refund, ticket says exchange",
           input="ticket", output="summary")
    pytester.makepyfile(INNER_TEST)
    result = run(pytester)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*judge FAILED rubric 'faithful': says refund, ticket says exchange*"])


def test_replay_miss_skips_instead_of_failing(pytester):
    pytester.makepyfile(INNER_TEST)
    result = run(pytester, "-rs")
    result.assert_outcomes(skipped=1)
    result.stdout.fnmatch_lines(["*replay mode: no recorded answer*"])


def test_replay_miss_in_a_fixture_also_skips(pytester):
    pytester.makepyfile("""
        import pytest
        @pytest.fixture
        def summary(llm_client):
            return llm_client.complete([{"role": "user", "content": "never recorded"}])
        def test_it(summary):
            assert summary
    """)
    run(pytester).assert_outcomes(skipped=1)


SNAPSHOT_TEST = """
import os
def test_snap(llm_snapshot):
    llm_snapshot.assert_match("ticket-1", os.environ["SUMMARY"], input="ticket")
"""


def test_snapshot_records_then_matches_identical_output(pytester, monkeypatch):
    pytester.makepyfile(SNAPSHOT_TEST)
    monkeypatch.setenv("SUMMARY", "ORD-1: wrong size, wants exchange")
    run(pytester).assert_outcomes(passed=1)
    assert (pytester.path / "__llm_snapshots__" / "ticket-1.json").exists()
    run(pytester).assert_outcomes(passed=1)  # identical: no judge call needed


def test_snapshot_uses_the_judge_when_output_changes(pytester, monkeypatch):
    pytester.makepyfile(SNAPSHOT_TEST)
    old, reworded, broken = ("ORD-1: wrong size, wants exchange",
                             "ORD-1 arrived in the wrong size; customer wants an exchange",
                             "ORD-1: wrong size, wants refund")
    monkeypatch.setenv("SUMMARY", old)
    run(pytester).assert_outcomes(passed=1)
    cache = pytester.path / "cache"
    record(cache, REGRESSION, "PASS", "same facts", input="ticket", output=reworded, reference=old)
    record(cache, REGRESSION, "FAIL", "exchange became refund", input="ticket", output=broken,
           reference=old)

    monkeypatch.setenv("SUMMARY", reworded)
    run(pytester).assert_outcomes(passed=1)

    monkeypatch.setenv("SUMMARY", broken)
    result = run(pytester)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*regressed: exchange became refund*", "*+ORD-1: wrong size, wants refund*"])

    run(pytester, "--llm-update-snapshots").assert_outcomes(passed=1)
    run(pytester).assert_outcomes(passed=1)  # the new output is now the reference
