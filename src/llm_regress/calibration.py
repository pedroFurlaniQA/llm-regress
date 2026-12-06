"""Calibration: does the judge agree with people?

A judge is a test oracle, and an oracle you have not checked is a guess. This module runs a
judge over outputs that a person already labelled PASS or FAIL and reports how often they
agree, Cohen's kappa (agreement beyond chance), and the number QA cares about most: of the
outputs a person failed, how many did the judge catch?

FAIL is the positive class throughout: a judge exists to catch bad outputs.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from .judge import Judge, JudgeError, Rubric, Verdict
from .llm import ReplayMiss

Pair = tuple[bool, bool]  # (human_passed, judge_passed)


@dataclass(frozen=True)
class Item:
    id: str
    rubric: str
    input: str
    output: str
    reference: str | None
    human_passed: bool
    note: str = ""


def load_items(path: Path | str) -> list[Item]:
    """Tickets with candidate outputs, each candidate labelled by a person (see data/)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    items = []
    for case in raw["cases"]:
        for cand in case["candidates"]:
            label = str(cand["human"]).strip().lower()
            if label not in ("pass", "fail"):
                raise ValueError(f"{cand['id']}: human label must be pass or fail, got {label!r}")
            items.append(
                Item(
                    id=cand["id"],
                    rubric=cand["rubric"],
                    input=case["input"].strip(),
                    output=cand["output"].strip(),
                    reference=(case.get("reference") or "").strip() or None,
                    human_passed=label == "pass",
                    note=cand.get("note", ""),
                )
            )
    ids = [i.id for i in items]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate item ids: {sorted(dupes)}")
    return items


@dataclass(frozen=True)
class Row:
    item: Item
    verdict: Verdict | None
    error: str | None = None


def run(
    items: list[Item],
    judge: Judge,
    rubrics: dict[str, Rubric],
    progress: Callable[[int, Item], None] | None = None,
) -> list[Row]:
    rows = []
    for n, item in enumerate(items, 1):
        if progress:
            progress(n, item)
        try:
            verdict = judge.judge(
                rubrics[item.rubric], input=item.input, output=item.output, reference=item.reference
            )
            rows.append(Row(item, verdict))
        except (ReplayMiss, JudgeError) as exc:
            rows.append(Row(item, None, str(exc)))
    return rows


def pairs(rows: list[Row]) -> list[Pair]:
    return [(r.item.human_passed, r.verdict.passed) for r in rows if r.verdict is not None]


def kappa(ps: list[Pair]) -> float:
    n = len(ps)
    if n == 0:
        return float("nan")
    observed = sum(h == j for h, j in ps) / n
    human_pass = sum(h for h, _ in ps) / n
    judge_pass = sum(j for _, j in ps) / n
    expected = human_pass * judge_pass + (1 - human_pass) * (1 - judge_pass)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)


def metrics(ps: list[Pair]) -> dict[str, float]:
    n = len(ps)
    tp = sum(not h and not j for h, j in ps)  # both failed it: caught
    fn = sum(not h and j for h, j in ps)      # person failed it, judge passed it: missed
    fp = sum(h and not j for h, j in ps)      # person passed it, judge failed it: false alarm
    tn = sum(h and j for h, j in ps)

    def div(a: float, b: float) -> float:
        return a / b if b else float("nan")

    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {
        "n": n,
        "agreement": div(tp + tn, n),
        "kappa": kappa(ps),
        "fail_recall": recall,
        "fail_precision": precision,
        "fail_f1": div(2 * precision * recall, precision + recall) if tp else 0.0,
        "caught": tp,
        "missed": fn,
        "false_alarms": fp,
        "agreed_pass": tn,
    }


def bootstrap_ci(
    ps: list[Pair], stat: Callable[[list[Pair]], float], n: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile interval. With 40 items the interval is wide, and the report says so."""
    if not ps:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    values = sorted(stat([rng.choice(ps) for _ in ps]) for _ in range(n))
    return values[int(0.025 * n)], values[int(0.975 * n) - 1]


def _fmt(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{x:.2f}"


def report_markdown(results: dict[str, list[Row]], dataset: str) -> str:
    lines = [
        "# Judge calibration report",
        "",
        (
            f"Dataset: `{dataset}`. FAIL is the positive class: *caught* means a person and the "
            "judge both failed the output, *missed* means the judge passed an output a person failed."
        ),
        "",
        (
            "| Judge | Items | Agreement | Cohen's kappa (95% CI) | Caught / failed by person "
            "| False alarms | Errors |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for name, rows in results.items():
        ps = pairs(rows)
        m = metrics(ps)
        lo, hi = bootstrap_ci(ps, kappa)
        errors = sum(r.verdict is None for r in rows)
        lines.append(
            f"| `{name}` | {m['n']} | {_fmt(m['agreement'])} | {_fmt(m['kappa'])} "
            f"({_fmt(lo)} to {_fmt(hi)}) | {m['caught']} / {m['caught'] + m['missed']} "
            f"({_fmt(m['fail_recall'])}) | {m['false_alarms']} | {errors} |"
        )

    for name, rows in results.items():
        lines += ["", f"## `{name}`", "", "| Rubric | Items | Agreement | Kappa | Fail recall |"]
        lines.append("|---|---|---|---|---|")
        by_rubric: dict[str, list[Row]] = defaultdict(list)
        for r in rows:
            by_rubric[r.item.rubric].append(r)
        for rubric, rrows in sorted(by_rubric.items()):
            m = metrics(pairs(rrows))
            lines.append(
                f"| {rubric} | {m['n']} | {_fmt(m['agreement'])} | {_fmt(m['kappa'])} "
                f"| {_fmt(m['fail_recall'])} |"
            )
        disagreements = [r for r in rows if r.verdict and r.verdict.passed != r.item.human_passed]
        lines += ["", f"Disagreements ({len(disagreements)}):", ""]
        for r in disagreements:
            human = "PASS" if r.item.human_passed else "FAIL"
            judge = "PASS" if r.verdict.passed else "FAIL"
            why = f" Label note: {r.item.note}" if r.item.note else ""
            lines.append(f"- **{r.item.id}** ({r.item.rubric}): person {human}, judge {judge}. "
                         f"Judge: {r.verdict.reasoning.rstrip('.')}.{why}")
        errored = [r for r in rows if r.verdict is None]
        if errored:
            lines += ["", f"Not judged ({len(errored)}): " + ", ".join(r.item.id for r in errored)]
    lines += [
        "",
        (
            "Kappa reads roughly as: below 0.4 weak, 0.4 to 0.6 moderate, 0.6 to 0.8 substantial, "
            "above 0.8 near-perfect. The interval is a bootstrap over items, so a small dataset "
            "gives a wide one: add labelled items before trusting a narrow difference between judges."
        ),
    ]
    return "\n".join(lines) + "\n"
