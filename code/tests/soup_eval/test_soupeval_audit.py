"""`score` rechecks stored records by A0.15: empty or unparseable scores 0, cut or repeated keeps its score."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from soup_eval import audit, config, records, schema, scoring
from soup_eval.items import Item
from soup_eval.sandbox import CodeVerdict

LIMITS = {
    "amendment": "A1",
    "max_new_tokens": {"summary": 40, "math": 30, "code": 50, "short_qa": 12, "classification": 8},
}
NO = {"empty": False, "cut": False, "repeat": False, "unparseable": False}

MATH = Item("math", "design", 10, {"question": "Q", "answer": "#### 7"})
SUMMARY = Item("summary", "design", 3, {"article": "A."})
QA = Item("short_qa", "design", 900, {"context": "c", "question": "q", "answers": ["Denver Broncos"]})
CODE = Item("code", "design", 11, {"text": "t", "code": "c", "test_list": ["assert f() == 1"], "test_setup_code": ""})
ITEMS = {"math": {10: MATH}, "summary": {3: SUMMARY}, "short_qa": {900: QA}, "code": {11: CODE}}


@pytest.fixture
def limits(tmp_path: Path) -> config.Limits:
    path = tmp_path / "limits.json"
    path.write_text(json.dumps(LIMITS))
    return config.load_limits(path)


def rec(
    item: Item,
    output: str,
    score: int | None,
    *,
    arm: str = "Full",
    aux: dict | None = None,
    n_gen: int = 5,
    **flags: bool,
) -> dict:
    return {
        "arm": arm, "rate": 0 if arm == "Full" else 50, "draw": 0 if arm == "Full" else 1, "role": "design",
        "family": item.family, "item_id": item.item_id, "output": output, "score": score, "aux": aux or {},
        "format": {**NO, **flags}, "n_prompt": 10, "n_gen": n_gen,
    }  # fmt: skip


def put(root: Path, *recs: dict) -> None:
    for r in recs:
        folder = schema.run_dir(root, r["role"], r["arm"], r["rate"], r["draw"])
        records.append_record(schema.records_path(folder, r["family"]), r)


def code_eval(code: str, setup: str, tests: Any) -> CodeVerdict:
    raise AssertionError("not rescored")


def audit_it(root: Path, limits: config.Limits, **kw: Any) -> audit.AuditReport:
    return audit.audit_role(root, "design", ITEMS, limits, code_eval, **kw)


def test_a_cut_answer_that_is_correct_keeps_its_score(tmp_path: Path, limits: config.Limits) -> None:
    put(tmp_path, rec(MATH, "The answer is 7.", 1, n_gen=30, cut=True))
    report = audit_it(tmp_path, limits)
    assert report.mismatches == [] and report.checked == 1


def test_a_repeated_answer_that_is_correct_keeps_its_score(tmp_path: Path, limits: config.Limits) -> None:
    put(tmp_path, rec(MATH, "The answer is 7.", 1, repeat=True))
    assert audit_it(tmp_path, limits).mismatches == []


def test_the_old_rule_is_a_mismatch_and_fix_restores_the_metric_score(tmp_path: Path, limits: config.Limits) -> None:
    put(tmp_path, rec(MATH, "The answer is 7.", 0, n_gen=30, cut=True))  # zeroed by the pre-A0.15 rule
    report = audit_it(tmp_path, limits)
    assert len(report.mismatches) == 1 and len(report.unresolved) == 1
    fixed = audit_it(tmp_path, limits, fix=True)
    assert fixed.fixed == 1 and fixed.unresolved == []
    path = schema.records_path(schema.run_dir(tmp_path, "design", "Full", 0, 0), "math")
    assert records.read_records(path)[0]["score"] == 1


def test_an_empty_answer_stored_with_a_score_of_one_is_a_mismatch(tmp_path: Path, limits: config.Limits) -> None:
    put(tmp_path, rec(MATH, "", 1, n_gen=0, empty=True, unparseable=True))
    assert len(audit_it(tmp_path, limits).unresolved) == 1


def test_an_unparseable_answer_stored_with_a_score_of_one_is_a_mismatch(tmp_path: Path, limits: config.Limits) -> None:
    put(tmp_path, rec(MATH, "I do not know.", 1, unparseable=True))
    assert len(audit_it(tmp_path, limits).unresolved) == 1


def test_a_cut_summary_stays_pending_and_gets_the_jury_verdict(tmp_path: Path, limits: config.Limits) -> None:
    put(tmp_path, rec(SUMMARY, "A summary that is cut", None, n_gen=40, cut=True))
    report = audit_it(tmp_path, limits)
    assert report.mismatches == [] and report.filled == 0
    verdicts = schema.verdicts_path(tmp_path, "design")
    verdicts.parent.mkdir(parents=True)
    verdicts.write_text(json.dumps({"key": "Full|0|0|3", "accepted": True, "votes": {}}) + "\n")
    assert audit_it(tmp_path, limits).filled == 1
    path = schema.records_path(schema.run_dir(tmp_path, "design", "Full", 0, 0), "summary")
    assert records.read_records(path)[0]["score"] == 1


def test_an_empty_summary_must_be_zero(tmp_path: Path, limits: config.Limits) -> None:
    put(tmp_path, rec(SUMMARY, "", 0, n_gen=0, empty=True))
    assert audit_it(tmp_path, limits).mismatches == []


def test_short_qa_keeps_em_and_f1_when_cut_and_zeroes_them_when_empty(tmp_path: Path, limits: config.Limits) -> None:
    put(
        tmp_path,
        rec(
            QA,
            "Denver Broncos and more words",
            0,
            aux={"em": 0, "f1": scoring.f1("Denver Broncos and more words", "Denver Broncos")},
            n_gen=12,
            cut=True,
        ),
    )
    assert audit_it(tmp_path, limits).mismatches == []
    other = tmp_path / "other"
    put(other, rec(QA, "", 0, aux={"em": 0, "f1": 0.0}, n_gen=0, empty=True))
    assert audit_it(other, limits).mismatches == []


def test_the_cut_flag_must_agree_with_n_gen_and_the_limit(tmp_path: Path, limits: config.Limits) -> None:
    put(tmp_path, rec(MATH, "The answer is 7.", 1, n_gen=30))  # reached the limit of 30 and is not flagged
    assert len(audit_it(tmp_path, limits).unresolved) == 1


def test_cut_or_repeated_answers_scored_as_correct_are_counted_per_arm(tmp_path: Path, limits: config.Limits) -> None:
    put(
        tmp_path,
        rec(MATH, "The answer is 7.", 1, n_gen=30, cut=True),
        rec(MATH, "The answer is 7.", 1, arm="P-REAP", repeat=True),
        rec(QA, "Denver Broncos", 1, arm="P-REAP", aux={"em": 1, "f1": 1.0}, n_gen=12, cut=True),
        rec(QA, "Denver Broncos", 1, aux={"em": 1, "f1": 1.0}),  # not flagged: not counted
    )
    report = audit_it(tmp_path, limits)
    assert report.mismatches == []
    assert report.flagged == {
        ("Full", 0, 0, "math"): (1, 1),
        ("P-REAP", 50, 1, "math"): (1, 1),
        ("P-REAP", 50, 1, "short_qa"): (1, 1),
    }


def test_a_flagged_answer_scored_wrong_is_counted_as_flagged_not_correct(tmp_path: Path, limits: config.Limits) -> None:
    put(tmp_path, rec(MATH, "The answer is 8.", 0, repeat=True))
    assert audit_it(tmp_path, limits).flagged == {("Full", 0, 0, "math"): (1, 0)}


def test_a_flagged_and_pending_summary_is_counted_after_its_verdict(tmp_path: Path, limits: config.Limits) -> None:
    put(tmp_path, rec(SUMMARY, "cut text", None, n_gen=40, cut=True))
    verdicts = schema.verdicts_path(tmp_path, "design")
    verdicts.parent.mkdir(parents=True)
    verdicts.write_text(json.dumps({"key": "Full|0|0|3", "accepted": True, "votes": {}}) + "\n")
    assert audit_it(tmp_path, limits).flagged == {("Full", 0, 0, "summary"): (1, 1)}
