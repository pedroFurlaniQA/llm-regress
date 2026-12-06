"""An LLM feature tested in three layers, cheapest first.

1. Deterministic checks: order number present, length, no personal data. Free and instant.
2. Rubric judged by a model: faithful and complete, the properties no regex can check.
3. Snapshot regression: today's answer against the one accepted earlier, by meaning.

Run live once with an API key to record answers, then replay them anywhere:
    pytest examples --llm-mode live
    pytest examples --llm-mode replay
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml
from app import summarize

from llm_regress import LLMClient, assert_judged, checks, load_rubrics

HERE = Path(__file__).parent
RUBRICS = load_rubrics(HERE.parents[1] / "data" / "rubrics.yaml")
TICKETS = yaml.safe_load((HERE / "tickets.yaml").read_text(encoding="utf-8"))

by_id = pytest.mark.parametrize("ticket", TICKETS, ids=[t["id"] for t in TICKETS])


@pytest.fixture(scope="session")
def app_client(llm_client: LLMClient) -> LLMClient:
    """The app runs on a cheaper model than the judge, sharing its cache and cost counter."""
    return llm_client.with_model(os.getenv("APP_MODEL", "").strip() or "gemini/gemma-4-26b-a4b-it")


@by_id
def test_deterministic(ticket, app_client):
    summary = summarize(ticket["text"], app_client)
    assert checks.contains_all(summary, ticket["must_mention"])
    assert checks.max_words(summary, 60)
    assert checks.no_pii(summary)


@by_id
@pytest.mark.parametrize("rubric", ["faithful", "complete"])
def test_rubric(ticket, rubric, app_client, llm_judge):
    summary = summarize(ticket["text"], app_client)
    assert_judged(llm_judge, RUBRICS[rubric], input=ticket["text"], output=summary)


@by_id
def test_no_regression(ticket, app_client, llm_snapshot):
    summary = summarize(ticket["text"], app_client)
    llm_snapshot.assert_match(ticket["id"], summary, input=ticket["text"])
