from pathlib import Path

import pytest
from conftest import answer

from llm_regress import LLMJudge, OverlapJudge, load_rubrics
from llm_regress import calibration as cal
from llm_regress.cli import main

ROOT = Path(__file__).parents[1]
DATA, RUBRICS = ROOT / "data" / "calibration.yaml", ROOT / "data" / "rubrics.yaml"


def test_dataset_is_balanced_and_uses_defined_rubrics():
    items = cal.load_items(DATA)
    rubrics = load_rubrics(RUBRICS)
    assert len(items) == 40
    for name in rubrics:
        mine = [i for i in items if i.rubric == name]
        assert len(mine) == 20
        assert sum(i.human_passed for i in mine) == 10
    assert {i.rubric for i in items} <= rubrics.keys()
    assert all(i.reference for i in items)


def test_kappa_known_values():
    perfect = [(True, True), (False, False)] * 5
    assert cal.kappa(perfect) == 1.0
    # 8/10 agree, both sides pass half the time: expected 0.5, kappa (0.8 - 0.5) / 0.5
    mixed = [(True, True)] * 4 + [(False, False)] * 4 + [(True, False), (False, True)]
    assert cal.kappa(mixed) == pytest.approx(0.6)
    # A judge that always says PASS agrees often on an easy set and still scores 0.
    lazy = [(True, True)] * 9 + [(False, True)]
    assert cal.kappa(lazy) == pytest.approx(0.0)


def test_metrics_treat_fail_as_the_positive_class():
    ps = [(False, False), (False, True), (True, False), (True, True)]
    m = cal.metrics(ps)
    assert (m["caught"], m["missed"], m["false_alarms"], m["agreed_pass"]) == (1, 1, 1, 1)
    assert m["fail_recall"] == 0.5 and m["fail_precision"] == 0.5


def test_bootstrap_ci_is_reproducible_and_contains_the_estimate():
    ps = [(True, True)] * 12 + [(False, False)] * 12 + [(True, False)] * 3 + [(False, True)] * 3
    lo, hi = cal.bootstrap_ci(ps, cal.kappa)
    assert (lo, hi) == cal.bootstrap_ci(ps, cal.kappa)
    assert lo <= cal.kappa(ps) <= hi


def test_run_records_errors_instead_of_crashing(scripted):
    items = cal.load_items(DATA)[:2]
    judge = LLMJudge(scripted(answer("FAIL", "x"), "not json"))
    rows = cal.run(items, judge, load_rubrics(RUBRICS))
    assert rows[0].verdict is not None and rows[1].verdict is None
    assert "no JSON" in rows[1].error


def test_report_lists_disagreements_with_label_notes():
    items = cal.load_items(DATA)
    rows = cal.run(items, OverlapJudge(0.5), load_rubrics(RUBRICS))
    report = cal.report_markdown({"overlap": rows}, "data/calibration.yaml")
    assert "| `overlap` | 40 |" in report
    assert "Disagreements" in report
    assert "Label note:" in report


def test_cli_offline_baseline_writes_report(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    out = tmp_path / "report.md"
    assert main(["calibrate", str(DATA), "--judge", "overlap", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# Judge calibration report")


def test_cli_gate_fails_a_weak_judge(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    args = ["calibrate", str(DATA), "--judge", "overlap", "--out", str(tmp_path / "r.md")]
    assert main(args + ["--min-kappa", "0.99"]) == 1


def test_cli_replay_without_recordings_reports_every_item_unjudged(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    out = tmp_path / "r.md"
    args = ["calibrate", str(DATA), "--judge", "llm", "--mode", "replay",
            "--cache-dir", str(tmp_path / "empty"), "--out", str(out)]
    assert main(args + ["--min-kappa", "0.6"]) == 1
    assert "Not judged (40)" in out.read_text(encoding="utf-8")
