from __future__ import annotations

import json
from dataclasses import dataclass, field

import pytest

from llm_regress import Cache, LLMClient

pytest_plugins = ["pytester"]


def answer(verdict: str, reasoning: str = "because") -> str:
    return json.dumps({"reasoning": reasoning, "verdict": verdict})


@dataclass
class ScriptedClient(LLMClient):
    """An LLMClient whose 'live' calls return scripted answers, in order."""

    script: list = field(default_factory=list)  # answers, or exceptions to raise
    sent: list = field(default_factory=list)
    slept: list = field(default_factory=list)

    def __post_init__(self):
        self.sleep = self.slept.append  # never really wait in tests

    def _call(self, messages, temperature):
        self.sent.append((messages, temperature))
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item, 0.001


@pytest.fixture
def scripted(tmp_path):
    def make(*answers, mode: str = "live", cache: bool = True, **kw) -> ScriptedClient:
        return ScriptedClient(
            model="test/model",
            cache=Cache(tmp_path / "cache") if cache else None,
            mode=mode,
            script=list(answers),
            **kw,
        )

    return make


class RateLimitError(Exception):
    """Same class name as LiteLLM's, which is how the client recognises it."""


class Http429(Exception):
    status_code = 429


class ServiceUnavailableError(Exception):
    """LiteLLM's name for HTTP 503, e.g. Gemini's 'model is experiencing high demand'."""
