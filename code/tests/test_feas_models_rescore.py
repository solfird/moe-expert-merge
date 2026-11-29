"""Rescoring the code records of finished runs in the sandbox (A0.32): what it reports, what it refuses."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from expert_soup import feas_models_rescore as rs
from soup_eval import records, schema
from soup_eval.items import Item
from soup_eval.sandbox import CodeVerdict

NO = {"empty": False, "cut": False, "repeat": False, "unparseable": False}
GOOD = "```python\ndef f():\n    return 1\n```"
CODE_ITEMS = {
    i: Item("code", "design", i, {"text": "t", "code": "c", "test_list": ["assert f() == 1"], "test_setup_code": ""})
    for i in (11, 12, 13, 14, 15)
}
LIMIT = 50


def code_record(
    arm: str, item: int, output: str, score: int, *, n_gen: int = 5, rate: int = 50, draw: int = 1, **flags
):
    return {
        "arm": arm, "rate": 0 if arm == "Full" else rate, "draw": 0 if arm == "Full" else draw, "role": "design",
        "family": "code", "item_id": item, "output": output, "score": score, "aux": {}, "format": {**NO, **flags},
        "n_prompt": 10, "n_gen": n_gen,
    }  # fmt: skip


def put(root: Path, rec: dict, repeat: int = 0) -> Path:
    folder = schema.run_dir(root, "design", rec["arm"], rec["rate"], rec["draw"], repeat)
    records.append_record(schema.records_path(folder, "code"), rec)
    meta = folder / "meta.json"
    if not meta.exists():
        meta.write_text(json.dumps({"limits": {"max_new_tokens": {"code": LIMIT}}}))
    return folder


class Sandbox:
    """The sandbox as a function: the verdict is chosen per candidate code."""

    def __init__(self, verdicts: dict[str, CodeVerdict] | None = None) -> None:
        self.verdicts = verdicts or {}
        self.calls: list[str] = []

    def __call__(self, code: str, setup: str, tests: Any) -> CodeVerdict:
        self.calls.append(code)
        return self.verdicts.get(code, CodeVerdict(True, "passed"))


PASSED, FAILED = CodeVerdict(True, "passed"), CodeVerdict(False, "failed", "test 1 is not satisfied")


def test_a_record_that_the_sandbox_agrees_with_is_not_a_mismatch(tmp_path):
    put(tmp_path, code_record("B-zero", 11, GOOD, 1))
    sandbox = Sandbox({"def f():\n    return 1\n": PASSED})
    doc = rs.rescore_roots([tmp_path], CODE_ITEMS, sandbox)
    (run,) = doc["runs"]
    assert (run["code_records"], run["sandbox_calls"], run["mismatches"]) == (1, 1, [])
    assert run["statuses"] == {"passed": 1} and run["stored_correct"] == run["recomputed_correct"] == 1


def test_a_stored_zero_that_the_sandbox_passes_is_a_mismatch(tmp_path):
    put(tmp_path, code_record("B-zero", 11, GOOD, 0))
    (run,) = rs.rescore_roots([tmp_path], CODE_ITEMS, Sandbox())["runs"]
    assert run["mismatches"] == [{"item_id": 11, "kind": "score", "stored": 0, "recomputed": 1, "status": "passed"}]
    assert (run["stored_correct"], run["recomputed_correct"]) == (0, 1)


def test_a_stored_one_that_the_sandbox_fails_is_a_mismatch(tmp_path):
    put(tmp_path, code_record("P-REAP", 11, GOOD, 1))
    sandbox = Sandbox({"def f():\n    return 1\n": FAILED})
    (run,) = rs.rescore_roots([tmp_path], CODE_ITEMS, sandbox)["runs"]
    assert run["mismatches"][0]["kind"] == "score" and run["mismatches"][0]["status"] == "failed"
    assert run["statuses"] == {"failed": 1}


def test_an_empty_or_unparseable_answer_is_not_sent_to_the_sandbox(tmp_path):
    put(tmp_path, code_record("B-zero", 11, "", 0, empty=True, unparseable=True))
    put(tmp_path, code_record("B-zero", 12, "no code here", 0, unparseable=True))
    sandbox = Sandbox()
    (run,) = rs.rescore_roots([tmp_path], CODE_ITEMS, sandbox)["runs"]
    assert sandbox.calls == [] and run["sandbox_calls"] == 0 and run["not_sent"] == 2 and run["mismatches"] == []


def test_a_cut_answer_is_rescored_like_any_other(tmp_path):
    put(tmp_path, code_record("B-zero", 11, GOOD, 1, n_gen=LIMIT, cut=True))
    (run,) = rs.rescore_roots([tmp_path], CODE_ITEMS, Sandbox())["runs"]
    assert run["sandbox_calls"] == 1 and run["mismatches"] == []


def test_a_flag_that_does_not_fit_the_output_is_a_mismatch(tmp_path):
    put(tmp_path, code_record("B-zero", 11, GOOD, 1, n_gen=LIMIT))  # reached the limit, not flagged cut
    (run,) = rs.rescore_roots([tmp_path], CODE_ITEMS, Sandbox())["runs"]
    assert [m["kind"] for m in run["mismatches"]] == ["flags"]


def test_every_run_and_its_repeats_are_found_and_the_other_families_are_not(tmp_path):
    put(tmp_path, code_record("Full", 11, GOOD, 1))
    put(tmp_path, code_record("Full", 11, GOOD, 1), repeat=1)
    put(tmp_path / "limit512", code_record("Full", 12, GOOD, 1))
    other = schema.run_dir(tmp_path, "design", "Full", 0, 0) / "records.math.jsonl"
    other.write_text("")
    names = [r["run"] for r in rs.rescore_roots([tmp_path], CODE_ITEMS, Sandbox())["runs"]]
    root = tmp_path.name
    assert names == [
        f"{root}/design/Full/r0/D0",
        f"{root}/design/Full/r0/D0/repeat1",
        f"{root}/limit512/design/Full/r0/D0",
    ]


def test_the_statuses_of_the_sandbox_are_counted_by_run(tmp_path):
    for item, verdict in (
        (11, PASSED),
        (12, FAILED),
        (13, CodeVerdict(False, "no_result")),
        (14, CodeVerdict(False, "timeout")),
    ):
        put(tmp_path, code_record("B-zero", item, f"```python\ndef f{item}():\n    return 1\n```", int(verdict.passed)))
    sandbox = Sandbox(
        {
            f"def f{i}():\n    return 1\n": v
            for i, v in (
                (11, PASSED),
                (12, FAILED),
                (13, CodeVerdict(False, "no_result")),
                (14, CodeVerdict(False, "timeout")),
            )
        }
    )
    (run,) = rs.rescore_roots([tmp_path], CODE_ITEMS, sandbox)["runs"]
    assert run["statuses"] == {"failed": 1, "no_result": 1, "passed": 1, "timeout": 1}


def test_an_item_that_is_not_in_the_item_file_is_refused_with_its_name(tmp_path):
    put(tmp_path, code_record("B-zero", 99, GOOD, 1))
    with pytest.raises(rs.RescoreError, match="item 99"):
        rs.rescore_roots([tmp_path], CODE_ITEMS, Sandbox())


def test_a_run_without_its_meta_file_is_refused_with_its_folder(tmp_path):
    folder = put(tmp_path, code_record("B-zero", 11, GOOD, 1))
    (folder / "meta.json").unlink()
    with pytest.raises(rs.RescoreError, match=r"meta\.json"):
        rs.rescore_roots([tmp_path], CODE_ITEMS, Sandbox())


def test_a_folder_with_no_run_is_refused(tmp_path):
    with pytest.raises(rs.RescoreError, match="no run"):
        rs.rescore_roots([tmp_path], CODE_ITEMS, Sandbox())


def test_the_report_is_deterministic_and_names_the_mismatches(tmp_path):
    put(tmp_path, code_record("B-zero", 11, GOOD, 0))
    put(tmp_path, code_record("P-REAP", 11, GOOD, 1))
    one = rs.rescore_roots([tmp_path], CODE_ITEMS, Sandbox())
    two = rs.rescore_roots([tmp_path], CODE_ITEMS, Sandbox())
    assert rs.render_json(one) == rs.render_json(two)
    text = rs.render_markdown(one)
    assert "mismatches: 1" in text and "mismatches: 0" in text and "B-zero/r50/D1" in text
    assert one["totals"] == {"runs": 2, "code_records": 2, "sandbox_calls": 2, "mismatches": 1}


def test_the_sandbox_must_be_running(tmp_path, monkeypatch, capsys):
    put(tmp_path, code_record("B-zero", 11, GOOD, 1))
    from soup_eval import sandbox as sandbox_module

    monkeypatch.setattr(sandbox_module, "docker_available", lambda: False)
    code = rs.main(["--runs-root", str(tmp_path), "--out", str(tmp_path / "rescore")])
    assert code == 4 and "Docker" in capsys.readouterr().err


def test_the_two_report_files_are_named_from_the_stem_whatever_its_dots(tmp_path):
    put(tmp_path, code_record("B-zero", 11, GOOD, 1))
    doc = rs.rescore_roots([tmp_path], CODE_ITEMS, Sandbox())
    stem = tmp_path / "tier3.rescore"
    rs.write_reports(doc, stem)
    assert (tmp_path / "tier3.rescore.json").read_text() == rs.render_json(doc)
    assert (tmp_path / "tier3.rescore.md").read_text() == rs.render_markdown(doc)
    assert not (tmp_path / "tier3.json").exists()
    rs.write_reports(doc, stem)  # the same content is left alone
    other = rs.rescore_roots([tmp_path], CODE_ITEMS, Sandbox({"def f():\n    return 1\n": FAILED}))
    with pytest.raises(rs.FeasibilityError, match="differs"):
        rs.write_reports(other, stem)
