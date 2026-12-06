"""Regression tests for LLM apps in pytest, with a judge you calibrate against human labels."""
from __future__ import annotations

import pytest

from . import checks
from .judge import (
    REGRESSION,
    Judge,
    JudgeError,
    LLMJudge,
    OverlapJudge,
    Rubric,
    Verdict,
    load_rubrics,
)
from .llm import Cache, LLMClient, RateLimited, ReplayMiss
from .snapshot import SnapshotRegression, SnapshotStore

__all__ = [
    "REGRESSION",
    "Cache",
    "Judge",
    "JudgeError",
    "LLMClient",
    "LLMJudge",
    "OverlapJudge",
    "RateLimited",
    "ReplayMiss",
    "Rubric",
    "SnapshotRegression",
    "SnapshotStore",
    "Verdict",
    "assert_judged",
    "checks",
    "load_rubrics",
]


def assert_judged(
    judge: Judge, rubric: Rubric, *, input: str, output: str, reference: str | None = None
) -> Verdict:
    """Fail the test, with the judge's reasoning, when the judge says FAIL."""
    verdict = judge.judge(rubric, input=input, output=output, reference=reference)
    if not verdict.passed:
        votes = f" ({verdict.agreement:.0%} of {len(verdict.votes)} votes)" if len(verdict.votes) > 1 else ""
        pytest.fail(
            f"judge FAILED rubric '{rubric.name}'{votes}: {verdict.reasoning}\n"
            f"--- output ---\n{output}",
            pytrace=False,
        )
    return verdict
