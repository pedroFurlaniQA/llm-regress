"""Judges: something that looks at an output and says PASS or FAIL against a rubric.

LLMJudge asks a model, optionally several times with a majority vote so you can see how
stable its verdicts are. OverlapJudge is the cheap baseline: word overlap with a reference
answer. Calibration runs both against human labels, which is how you find out whether the
expensive one is worth it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import yaml

from .llm import LLMClient


class JudgeError(Exception):
    """The judge answered, but not in a form we can read."""


@dataclass(frozen=True)
class Rubric:
    name: str
    criteria: str
    passes_when: str


def load_rubrics(path: Path | str) -> dict[str, Rubric]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {
        name: Rubric(name=name, criteria=spec["criteria"].strip(), passes_when=spec["passes_when"].strip())
        for name, spec in raw["rubrics"].items()
    }


REGRESSION = Rubric(
    name="no_regression",
    criteria=(
        "The OUTPUT is a new answer to the same INPUT as the REFERENCE, which was accepted "
        "earlier. Wording may change freely."
    ),
    passes_when=(
        "The OUTPUT keeps every fact and request the REFERENCE got right, adds nothing the "
        "INPUT does not support, and is not worse for the task in any way that matters."
    ),
)


@dataclass(frozen=True)
class Verdict:
    rubric: str
    passed: bool
    reasoning: str
    votes: tuple[bool, ...] = field(default=())

    @property
    def agreement(self) -> float:
        """Share of votes that agree with the final verdict (1.0 for a single vote)."""
        if not self.votes:
            return 1.0
        return sum(v == self.passed for v in self.votes) / len(self.votes)


class Judge(Protocol):
    name: str

    def judge(
        self, rubric: Rubric, *, input: str, output: str, reference: str | None = None
    ) -> Verdict: ...


SYSTEM_PROMPT = """You are a strict evaluator in a software test suite. You judge one OUTPUT \
against one rubric and nothing else: ignore style and length unless the rubric mentions them.

Think about the specific evidence first, then decide. When the OUTPUT states something the \
INPUT does not support, quote it in your reasoning.

Answer with a single JSON object and nothing else:
{"reasoning": "<two or three sentences citing the evidence>", "verdict": "PASS" or "FAIL"}"""


def build_messages(
    rubric: Rubric, *, input: str, output: str, reference: str | None = None
) -> list[dict[str, str]]:
    parts = [
        f"RUBRIC: {rubric.name}",
        f"CRITERIA: {rubric.criteria}",
        f"PASS ONLY WHEN: {rubric.passes_when}",
        f"INPUT:\n<<<\n{input}\n>>>",
    ]
    if reference is not None:
        parts.append(f"REFERENCE:\n<<<\n{reference}\n>>>")
    parts.append(f"OUTPUT:\n<<<\n{output}\n>>>")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_verdict(raw: str) -> tuple[bool, str]:
    match = _JSON_OBJECT.search(raw)
    if not match:
        raise JudgeError(f"no JSON object in judge answer: {raw[:200]!r}")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise JudgeError(f"judge answer is not valid JSON ({exc.msg}): {raw[:200]!r}") from None
    verdict = str(data.get("verdict", "")).strip().upper()
    if verdict not in ("PASS", "FAIL"):
        raise JudgeError(f"verdict must be PASS or FAIL, got {data.get('verdict')!r}")
    return verdict == "PASS", str(data.get("reasoning", "")).strip()


class LLMJudge:
    def __init__(self, client: LLMClient, samples: int = 1):
        if samples < 1:
            raise ValueError("samples must be at least 1")
        self.client = client
        self.samples = samples
        self.name = f"llm:{client.model}" + (f" x{samples}" if samples > 1 else "")

    def judge(
        self, rubric: Rubric, *, input: str, output: str, reference: str | None = None
    ) -> Verdict:
        messages = build_messages(rubric, input=input, output=output, reference=reference)
        # One sample: deterministic. Several: real samples, so the vote measures stability.
        temperature = 0.0 if self.samples == 1 else 1.0
        results = [
            parse_verdict(self.client.complete(messages, temperature=temperature, sample=i))
            for i in range(self.samples)
        ]
        votes = tuple(passed for passed, _ in results)
        final = sum(votes) * 2 > len(votes)  # ties fail: a judge that cannot decide is not a pass
        reasoning = next(reason for passed, reason in results if passed == final)
        return Verdict(rubric=rubric.name, passed=final, reasoning=reasoning, votes=votes)


_WORD = re.compile(r"\w+")


def token_f1(a: str, b: str) -> float:
    ta, tb = _WORD.findall(a.lower()), _WORD.findall(b.lower())
    if not ta or not tb:
        return 0.0
    remaining = list(tb)
    common = 0
    for tok in ta:
        if tok in remaining:
            remaining.remove(tok)
            common += 1
    if common == 0:
        return 0.0
    precision, recall = common / len(ta), common / len(tb)
    return 2 * precision * recall / (precision + recall)


class OverlapJudge:
    """Baseline: PASS when the output shares enough words with the reference answer."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.name = f"overlap>={threshold}"

    def judge(
        self, rubric: Rubric, *, input: str, output: str, reference: str | None = None
    ) -> Verdict:
        if reference is None:
            raise JudgeError("OverlapJudge needs a reference answer")
        score = token_f1(output, reference)
        passed = score >= self.threshold
        return Verdict(rubric=rubric.name, passed=passed, reasoning=f"token F1 {score:.2f}")
