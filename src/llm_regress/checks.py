"""Deterministic checks: free, instant, and the first line of defence.

Each check returns a CheckResult that is truthy when it passes, so it reads naturally in a
plain `assert`, and pytest prints the reason when it fails:

    assert checks.contains_all(summary, ["ORD-48213"])
    # AssertionError: assert FAIL contains_all: missing 'ORD-48213'
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    reason: str = ""

    def __bool__(self) -> bool:
        return self.passed

    def __repr__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return f"{status} {self.name}" + (f": {self.reason}" if self.reason else "")


def _norm(text: str, case: bool) -> str:
    return text if case else text.lower()


def contains_all(text: str, needles: Iterable[str], case: bool = False) -> CheckResult:
    missing = [n for n in needles if _norm(n, case) not in _norm(text, case)]
    reason = "missing " + ", ".join(repr(m) for m in missing) if missing else ""
    return CheckResult("contains_all", not missing, reason)


def contains_none(text: str, needles: Iterable[str], case: bool = False) -> CheckResult:
    found = [n for n in needles if _norm(n, case) in _norm(text, case)]
    reason = "found " + ", ".join(repr(f) for f in found) if found else ""
    return CheckResult("contains_none", not found, reason)


def matches(text: str, pattern: str) -> CheckResult:
    ok = re.search(pattern, text) is not None
    return CheckResult("matches", ok, "" if ok else f"no match for /{pattern}/")


def max_words(text: str, limit: int) -> CheckResult:
    count = len(text.split())
    ok = count <= limit
    return CheckResult("max_words", ok, "" if ok else f"{count} words, limit is {limit}")


def valid_json(text: str, required_keys: Iterable[str] = ()) -> CheckResult:
    candidate = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", candidate, re.DOTALL)
    if fenced:
        candidate = fenced.group(1)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return CheckResult("valid_json", False, f"not JSON: {exc.msg} at char {exc.pos}")
    required = list(required_keys)
    if required:
        if not isinstance(data, dict):
            return CheckResult("valid_json", False, f"expected an object, got {type(data).__name__}")
        missing = [k for k in required if k not in data]
        if missing:
            return CheckResult("valid_json", False, f"missing keys {missing}")
    return CheckResult("valid_json", True)


_PII = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "phone": re.compile(r"(?<!\w)\+?\d[\d\s().-]{8,}\d(?!\w)"),
    "card": re.compile(r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)"),
}


def no_pii(text: str) -> CheckResult:
    """Emails, phone numbers and card-like digit runs. A heuristic, not a DLP product."""
    found = [f"{kind} {m.group(0)!r}" for kind, rx in _PII.items() for m in rx.finditer(text)]
    return CheckResult("no_pii", not found, "found " + ", ".join(found) if found else "")
