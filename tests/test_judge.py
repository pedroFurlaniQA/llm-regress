import pytest
from conftest import answer

from llm_regress import JudgeError, LLMJudge, OverlapJudge, ReplayMiss, Rubric
from llm_regress.judge import build_messages, parse_verdict, token_f1

RUBRIC = Rubric("faithful", "match the input", "nothing contradicts the input")


def test_parse_verdict_tolerates_prose_and_fences():
    raw = 'Here you go:\n```json\n{"reasoning": "ok", "verdict": "pass"}\n```'
    assert parse_verdict(raw) == (True, "ok")


@pytest.mark.parametrize("raw", ["no json here", '{"verdict": "MAYBE"}', "{broken"])
def test_parse_verdict_rejects_unreadable_answers(raw):
    with pytest.raises(JudgeError):
        parse_verdict(raw)


def test_messages_include_reference_only_when_given():
    without = build_messages(RUBRIC, input="i", output="o")[1]["content"]
    with_ref = build_messages(RUBRIC, input="i", output="o", reference="r")[1]["content"]
    assert "REFERENCE" not in without
    assert "REFERENCE:\n<<<\nr\n>>>" in with_ref


def test_single_sample_is_deterministic_and_cached(scripted):
    client = scripted(answer("FAIL", "wrong order number"))
    judge = LLMJudge(client)
    first = judge.judge(RUBRIC, input="i", output="o")
    second = judge.judge(RUBRIC, input="i", output="o")
    assert (first.passed, first.reasoning) == (False, "wrong order number")
    assert second == first
    assert client.sent[0][1] == 0.0
    assert (client.stats.live_calls, client.stats.cache_hits) == (1, 1)


def test_majority_vote_reports_agreement(scripted):
    client = scripted(answer("PASS", "a"), answer("FAIL", "b"), answer("PASS", "c"))
    verdict = LLMJudge(client, samples=3).judge(RUBRIC, input="i", output="o")
    assert verdict.passed
    assert verdict.votes == (True, False, True)
    assert verdict.agreement == pytest.approx(2 / 3)
    assert verdict.reasoning == "a"
    assert all(temperature == 1.0 for _, temperature in client.sent)


def test_a_tied_vote_fails(scripted):
    client = scripted(answer("PASS"), answer("FAIL", "unsure"))
    verdict = LLMJudge(client, samples=2).judge(RUBRIC, input="i", output="o")
    assert not verdict.passed
    assert verdict.reasoning == "unsure"


def test_replay_mode_never_calls_the_model(scripted):
    client = scripted(answer("PASS"), mode="replay")
    with pytest.raises(ReplayMiss):
        LLMJudge(client).judge(RUBRIC, input="i", output="o")
    assert client.sent == []
    assert client.stats.replay_misses == 1


def test_replay_mode_uses_what_live_mode_recorded(scripted, tmp_path):
    LLMJudge(scripted(answer("PASS", "recorded"))).judge(RUBRIC, input="i", output="o")
    replayed = LLMJudge(scripted(mode="replay")).judge(RUBRIC, input="i", output="o")
    assert replayed.reasoning == "recorded"


def test_token_f1():
    assert token_f1("a b c", "a b c") == 1.0
    assert token_f1("a b", "c d") == 0.0
    assert token_f1("a b c d", "a b") == pytest.approx(2 * 0.5 * 1 / 1.5)


def test_overlap_judge_misses_a_one_word_contradiction():
    """Why the baseline exists: it shows how little string similarity can see."""
    ref = "Customer wants an exchange for size 42, not a refund, before March 14."
    out = "Customer wants a refund for size 42, before March 14."
    assert OverlapJudge(0.5).judge(RUBRIC, input="", output=out, reference=ref).passed


def test_overlap_judge_needs_a_reference():
    with pytest.raises(JudgeError):
        OverlapJudge().judge(RUBRIC, input="i", output="o")
