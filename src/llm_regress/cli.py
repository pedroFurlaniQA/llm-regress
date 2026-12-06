"""`llm-regress calibrate`: measure a judge against human labels before trusting it in tests."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from . import calibration
from .judge import Judge, LLMJudge, OverlapJudge, load_rubrics
from .llm import Cache, LLMClient, RateLimited
from .plugin import DEFAULT_MODEL


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm-regress")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("calibrate", help="compare judges with human PASS/FAIL labels")
    c.add_argument("dataset", type=Path, help="labelled cases, e.g. data/calibration.yaml")
    c.add_argument("--rubrics", type=Path, default=Path("data/rubrics.yaml"))
    c.add_argument("--judge", action="append", choices=("llm", "overlap"),
                   help="judge(s) to run; repeat to compare (default: both)")
    c.add_argument("--model", default=None, help="judge model (env LLM_REGRESS_MODEL)")
    c.add_argument("--mode", choices=("live", "replay"), default=None, help="env LLM_REGRESS_MODE")
    c.add_argument("--cache-dir", type=Path, default=Path(".llm_cache"))
    c.add_argument("--rpm", type=float, default=None,
                   help="max live model calls per minute (env LLM_REGRESS_RPM; free tiers need ~10)")
    c.add_argument("--samples", type=int, default=1, help="votes per item for the LLM judge")
    c.add_argument("--threshold", type=float, default=0.5, help="token F1 the overlap judge needs")
    c.add_argument("--out", type=Path, default=Path("reports/calibration.md"))
    c.add_argument("--min-kappa", type=float, default=None,
                   help="exit 1 when any judge's kappa is below this (use it as a CI gate)")
    return p


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = _parser().parse_args(argv)
    items = calibration.load_items(args.dataset)
    rubrics = load_rubrics(args.rubrics)
    unknown = sorted({i.rubric for i in items} - rubrics.keys())
    if unknown:
        print(f"rubrics not defined in {args.rubrics}: {unknown}", file=sys.stderr)
        return 2

    judges: list[Judge] = []
    for kind in args.judge or ["overlap", "llm"]:
        if kind == "overlap":
            judges.append(OverlapJudge(args.threshold))
        else:
            client = LLMClient(
                model=args.model or os.getenv("LLM_REGRESS_MODEL", "").strip() or DEFAULT_MODEL,
                cache=Cache(args.cache_dir),
                mode=args.mode or os.getenv("LLM_REGRESS_MODE", "live").strip() or "live",
                rpm=args.rpm if args.rpm is not None else float(os.getenv("LLM_REGRESS_RPM", "0") or 0),
            )
            judges.append(LLMJudge(client, samples=args.samples))

    results = {}
    for judge in judges:
        print(f"judging {len(items)} items with {judge.name} ...", file=sys.stderr)

        def progress(n: int, item: calibration.Item) -> None:
            print(f"  [{n}/{len(items)}] {item.id}", file=sys.stderr, flush=True)

        try:
            results[judge.name] = calibration.run(
                items, judge, rubrics, progress if isinstance(judge, LLMJudge) else None
            )
        except RateLimited as exc:
            print(f"\nstopped: {exc}", file=sys.stderr)
            return 3

    report = calibration.report_markdown(results, dataset=args.dataset.as_posix())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    print(f"report written to {args.out}", file=sys.stderr)

    for judge in judges:
        if isinstance(judge, LLMJudge):
            s = judge.client.stats
            print(f"{judge.name}: {s.live_calls} live calls, {s.cache_hits} cached, "
                  f"{s.replay_misses} replay misses, cost ${s.cost_usd:.4f}", file=sys.stderr)

    if args.min_kappa is not None:
        failing = []
        for name, rows in results.items():
            ps = calibration.pairs(rows)
            k = calibration.kappa(ps)
            if not ps or not k >= args.min_kappa:
                failing.append(f"{name} (kappa {k:.2f})")
        if failing:
            print(f"below --min-kappa {args.min_kappa}: {', '.join(failing)}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
