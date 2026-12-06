"""Snapshot regression for text that is never the same twice.

The first run records the output as the reference. Later runs pass straight away when the
output is identical; otherwise a judge decides whether the new output is a regression of the
reference, so a reworded but equivalent answer passes and a lost fact fails.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .judge import REGRESSION, Judge, Rubric, Verdict

Outcome = Literal["recorded", "identical", "equivalent"]


class SnapshotRegression(AssertionError):
    pass


@dataclass(frozen=True)
class SnapshotResult:
    outcome: Outcome
    verdict: Verdict | None = None


def _safe(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name).strip("_") or "snapshot"


class SnapshotStore:
    def __init__(self, directory: Path | str, judge: Judge, update: bool = False):
        self.directory = Path(directory)
        self.judge = judge
        self.update = update

    def path(self, name: str) -> Path:
        return self.directory / f"{_safe(name)}.json"

    def assert_match(
        self, name: str, output: str, *, input: str, rubric: Rubric = REGRESSION
    ) -> SnapshotResult:
        path = self.path(name)
        if self.update or not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {"input": input, "output": output}
            path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return SnapshotResult("recorded")

        reference = json.loads(path.read_text(encoding="utf-8"))["output"]
        if output == reference:
            return SnapshotResult("identical")

        verdict = self.judge.judge(rubric, input=input, output=output, reference=reference)
        if verdict.passed:
            return SnapshotResult("equivalent", verdict)

        diff = "\n".join(
            difflib.unified_diff(
                reference.splitlines(), output.splitlines(), "snapshot", "now", lineterm=""
            )
        )
        raise SnapshotRegression(
            f"snapshot {path.name} regressed: {verdict.reasoning}\n{diff}\n"
            "(if the new output is the one you want, rerun with --llm-update-snapshots)"
        )
