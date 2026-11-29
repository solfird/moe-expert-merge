"""The second check of the Tier 3 summary (`feasibility/models/check_tier3.py`), written without the study's code: it
must find nothing in the files of the tool, and it must find each kind of fault put into them."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import pytest
from test_feas_models_tier3_report import IDS, LIMITS, SCORES50, ZERO, sizes, world

from expert_soup import feas_models_tier3_report as rp

SCRIPT = Path(__file__).resolve().parents[2] / "measurements" / "feasibility" / "models" / "check_tier3.py"


def load_script():
    spec = importlib.util.spec_from_file_location("check_tier3", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = load_script()


@pytest.fixture
def made(tmp_path):
    """The summary of a synthetic world with one reuse arm ahead in code, written to disk, and the world."""
    w = world(tmp_path, scores50={**SCORES50, "B-soup1": {**ZERO, "code": [1, 1, 0]}})
    limits = tmp_path / "limits.json"
    limits.write_text(json.dumps({"max_new_tokens": LIMITS}))
    out = tmp_path / "out"
    out.mkdir()
    rp.run_summary(w["runs"], w["items"], w["tier3"], limits, sizes(), out)
    return w, out / "tier3.json"


def run(made, capsys, edit=None):
    w, path = made
    if edit is not None:
        doc = json.loads(path.read_text())
        edit(doc)
        path.write_text(json.dumps(doc))
    code = check.main([str(w["runs"]), str(w["items"]), str(path)])
    return code, capsys.readouterr().out


def test_the_check_finds_nothing_in_the_files_of_the_tool(made, capsys):
    code, out = run(made, capsys)
    assert code == 0 and "0 mismatch(es)" in out and "values checked from the raw records" in out


def test_the_script_imports_nothing_of_the_study():
    tree = ast.parse(SCRIPT.read_text())
    imported = {
        n.names[0].name.split(".")[0] if isinstance(n, ast.Import) else (n.module or "").split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, ast.Import | ast.ImportFrom)
    }
    assert not imported & {"expert_soup", "soup_eval", "soup_analysis"}


def cell(doc, arm="B-zero", family="math", rate="50"):
    return doc["rates"][rate]["scores"][arm][family]


FAULTS = [
    ("score", lambda d: cell(d).__setitem__("score", 99.0)),
    ("correct", lambda d: cell(d).__setitem__("correct", 4)),
    ("kept", lambda d: cell(d).__setitem__("kept", 12.0)),
    ("items", lambda d: cell(d).__setitem__("n", 9)),
    ("format empty", lambda d: cell(d)["format"].__setitem__("empty", 3)),
    ("cut_or_repeat", lambda d: cell(d).__setitem__("cut_or_repeat", 2)),
    ("tokens_p90", lambda d: cell(d).__setitem__("tokens_p90", 77)),
    ("tokens_max", lambda d: cell(d).__setitem__("tokens_max", 77)),
    ("both_right", lambda d: d["rates"]["50"]["pairs"][0].__setitem__("both_right", 9)),
    (
        "pair B-zero / P-REAP r50 math difference",
        lambda d: d["rates"]["50"]["pairs"][0].__setitem__("difference_points", 1.0),
    ),
    ("sign test p", lambda d: d["rates"]["50"]["pooled"][0].__setitem__("sign_test_p", 0.5)),
    ("pooled B-zero / P-REAP r50 items", lambda d: d["rates"]["50"]["pooled"][0].__setitem__("items", 12)),
    ("against Full", lambda d: d["rates"]["50"]["readings"][0].__setitem__("against_full", "holds")),
    (
        "against P-REAP",
        lambda d: d["rates"]["50"]["readings"][1].__setitem__("against_p_reap", "ahead by a wide margin"),
    ),
    ("stop rule lines count", lambda d: d["stop_rule"]["lines"].pop()),
    (
        "stop rule lines B-soup1 r50 code against B-zero ahead",
        lambda d: next(
            x
            for x in d["stop_rule"]["lines"]
            if x["arm"] == "B-soup1" and x["family"] == "code" and x["rate_percent"] == 50
        ).__setitem__("ahead", False),
    ),
    ("difference", lambda d: d["stop_rule"]["lines"][0].__setitem__("difference_points", 3.0)),
    ("stop rule s1 lines", lambda d: d["stop_rule"]["s1_lines"][0].__setitem__("ahead", True)),
    ("stop rule met", lambda d: d["stop_rule"].__setitem__("met", True)),
    ("short_qa f1 mean B-zero r50", lambda d: d["rates"]["50"]["short_qa_f1"]["mean"].__setitem__("B-zero", 0.9)),
    (
        "short_qa f1 paired P-REAP r50",
        lambda d: d["rates"]["50"]["short_qa_f1"]["paired_vs_b_zero"].__setitem__("P-REAP", 0.4),
    ),
    ("short_qa f1 mean Full r75", lambda d: d["rates"]["75"]["short_qa_f1"]["mean"].__setitem__("Full", 0.1)),
    ("a0_33 line math difference", lambda d: d["a0_33"]["lines"][0].__setitem__("difference_points", 3.0)),
    ("a0_33 line code within", lambda d: d["a0_33"]["lines"][1].__setitem__("within", False)),
    ("a0_33 line short_qa ahead", lambda d: d["a0_33"]["lines"][2].__setitem__("ahead", True)),
    ("a0_33 within in every family", lambda d: d["a0_33"].__setitem__("within_in_every_family", False)),
    ("a0_33 credited to the slot", lambda d: d["a0_33"].__setitem__("credited_to_the_slot", False)),
    ("a0_33 rebuild s1 avg", lambda d: d["a0_33"].__setitem__("rebuild_s1_avg", True)),
    ("a0_33 undecided", lambda d: d["a0_33"].__setitem__("undecided", True)),
    ("design items math", lambda d: d["design_items"].__setitem__("math", 5)),
    ("records sha256", lambda d: d["records_sha256"].__setitem__("B-zero.r50/math", "0" * 64)),
]


@pytest.mark.parametrize(("label", "edit"), FAULTS, ids=[f[0] for f in FAULTS])
def test_the_check_finds_each_fault_put_into_the_summary(made, capsys, label, edit):
    code, out = run(made, capsys, edit)
    assert code == 1 and "MISMATCH" in out and label in out


def edit_records(made, arm, rate, family, change):
    w, _ = made
    cell_dir = "r0/D0" if arm == "Full" else f"r{rate}/D1"
    path = w["runs"] / "design" / arm / cell_dir / f"records.{family}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    change(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


RECORD_FAULTS = [
    ("an item is missing", lambda rows: rows.pop(), "item ids"),
    ("score of 2", lambda rows: rows[0].update(score=2), "score is 0 or 1"),
    (
        "an unparseable answer scored 1",
        lambda rows: (rows[0]["format"].update(unparseable=True), rows[0].update(score=1)),
        "scores 0",
    ),
    (
        "an empty answer scored 1",
        lambda rows: (rows[0]["format"].update(empty=True), rows[0].update(score=1)),
        "scores 0",
    ),
    ("cut not flagged", lambda rows: rows[0].update(n_gen=2048), "cut flag"),
    ("flagged cut under the limit", lambda rows: rows[0]["format"].update(cut=True), "cut flag"),
    ("more tokens than the limit", lambda rows: rows[0].update(n_gen=5000), "within the limit"),
    ("another arm", lambda rows: rows[0].update(arm="P-REAP"), "cell"),
    ("another rate", lambda rows: rows[0].update(rate=75), "cell"),
]


@pytest.mark.parametrize(("label", "change", "message"), RECORD_FAULTS, ids=[f[0] for f in RECORD_FAULTS])
def test_the_check_finds_each_fault_in_the_records(made, capsys, label, change, message):
    edit_records(made, "B-zero", 50, "math", change)
    code, out = run(made, capsys)
    assert code == 1 and "MISMATCH" in out and message in out


def test_a_short_qa_record_whose_score_is_not_its_em_is_found(made, capsys):
    edit_records(made, "B-zero", 50, "short_qa", lambda rows: rows[0].update(score=1 - rows[0]["score"]))
    code, out = run(made, capsys)
    assert code == 1 and "its em" in out


def test_the_ids_of_the_item_file_are_the_ids_of_the_records(made, capsys):
    w, _ = made
    path = w["items"] / "math.design.json"
    obj = json.loads(path.read_text())
    obj["ids"][0] = 99
    path.write_text(json.dumps(obj))
    code, out = run(made, capsys)
    assert code == 1 and "item ids" in out and IDS["math"][0] != 99


def test_the_usage_line_when_arguments_are_missing(capsys):
    assert check.main([]) == 2
    assert "check_tier3.py" in capsys.readouterr().out


def test_a_lead_of_exactly_8_points_is_ahead_in_the_summary_and_in_the_check(tmp_path, monkeypatch, capsys):
    """100 math items: B-soup1 has 58 right, B-zero 50. The boundary is `>=` in both."""
    import test_feas_models_tier3_report as w

    monkeypatch.setattr(w, "IDS", {**w.IDS, "math": list(range(100))})

    def math_row(right):
        return [1] * right + [0] * (100 - right)

    base = {k: {**v, "math": math_row(50)} for k, v in SCORES50.items()}
    base["Full"] = {**base["Full"], "math": math_row(75)}
    base["B-soup1"] = {**base["B-soup1"], "math": math_row(58)}
    scores75 = {k: {**v, "math": math_row(50)} for k, v in w.SCORES75.items()}
    made = (w.world(tmp_path, scores50=base, scores75=scores75), None)
    limits = tmp_path / "limits.json"
    limits.write_text(json.dumps({"max_new_tokens": LIMITS}))
    out = tmp_path / "out"
    out.mkdir()
    doc = rp.run_summary(made[0]["runs"], made[0]["items"], made[0]["tier3"], limits, sizes(), out)
    line = next(
        x for x in doc["stop_rule"]["lines"] if (x["arm"], x["rate_percent"], x["family"]) == ("B-soup1", 50, "math")
    )
    assert line["difference_points"] == 8.0 and line["ahead"] is True and doc["stop_rule"]["met"] is False
    code = check.main([str(made[0]["runs"]), str(made[0]["items"]), str(out / "tier3.json")])
    assert code == 0 and "0 mismatch(es)" in capsys.readouterr().out


def test_a_short_qa_record_with_an_exact_match_and_an_f1_below_one_is_found(made, capsys):
    def change(rows):
        rows[0]["aux"] = {"em": 1, "f1": 0.5}
        rows[0]["score"] = 1

    edit_records(made, "B-zero", 50, "short_qa", change)
    code, out = run(made, capsys)
    assert code == 1 and "an exact match has an f1 of 1" in out


def test_a_short_qa_f1_outside_zero_and_one_is_found(made, capsys):
    edit_records(made, "B-zero", 50, "short_qa", lambda rows: rows[0]["aux"].update(f1=1.5))
    code, out = run(made, capsys)
    assert code == 1 and "f1 between 0 and 1" in out


# ---- the second draw ---------------------------------------------------------------------------------------------


@pytest.fixture
def made2(tmp_path):
    """A summary whose first draw has B-soup1 ahead in code and whose second draw (same root) holds the lead."""
    import test_feas_models_tier3_report as w

    first = {**SCORES50, "B-soup1": {**ZERO, "code": [1, 1, 0]}}
    world_ = world(tmp_path, scores50=first)
    for arm, scores in (("B-zero", ZERO), ("B-soup1", {**ZERO, "code": [1, 1, 0]})):
        w.write_run(world_["runs"], tmp_path / "tier3_D2", arm, 50, scores, draw=2)
    limits = tmp_path / "limits.json"
    limits.write_text(json.dumps({"max_new_tokens": LIMITS}))
    out = tmp_path / "out"
    out.mkdir()
    doc = rp.run_summary(world_["runs"], world_["items"], world_["tier3"], limits, sizes(), out,
                         second={"runs_root": world_["runs"], "tier3_dir": tmp_path / "tier3_D2"})  # fmt: skip
    assert doc["second_draw"]["leads_that_hold"]
    return world_, out / "tier3.json"


def test_the_check_finds_nothing_in_a_summary_with_a_second_draw(made2, capsys):
    code, out = run(made2, capsys)
    assert code == 0 and "0 mismatch(es)" in out


def second(d, rate="50"):
    return d["second_draw"]


SECOND_FAULTS = [
    (
        "second draw B-soup1 r50 code score",
        lambda d: second(d)["scores"]["50"]["B-soup1"]["code"].__setitem__("score", 1.0),
    ),
    (
        "second draw B-zero r50 math correct",
        lambda d: second(d)["scores"]["50"]["B-zero"]["math"].__setitem__("correct", 1),
    ),
    (
        "second draw B-soup1 r50 code kept",
        lambda d: second(d)["scores"]["50"]["B-soup1"]["code"].__setitem__("kept", 5.0),
    ),
    (
        "second draw line B-soup1 r50 code difference draw 2",
        lambda d: next(x for x in second(d)["lines"] if x["arm"] == "B-soup1" and x["family"] == "code").__setitem__(
            "difference_draw_2", 1.0
        ),
    ),
    (
        "second draw line B-soup1 r50 code ahead draw 2",
        lambda d: next(x for x in second(d)["lines"] if x["arm"] == "B-soup1" and x["family"] == "code").__setitem__(
            "ahead_draw_2", False
        ),
    ),
    (
        "second draw line B-soup1 r50 code holds on both draws",
        lambda d: next(x for x in second(d)["lines"] if x["arm"] == "B-soup1" and x["family"] == "code").__setitem__(
            "holds_on_both_draws", False
        ),
    ),
    ("second draw leads that hold", lambda d: second(d)["leads_that_hold"].clear()),
    ("second draw lines count", lambda d: second(d)["lines"].pop()),
    ("second draw records sha256", lambda d: second(d)["records_sha256"].__setitem__("B-zero.r50.D2/math", "0" * 64)),
]


@pytest.mark.parametrize(("label", "edit"), SECOND_FAULTS, ids=[f[0] for f in SECOND_FAULTS])
def test_the_check_finds_each_fault_put_into_the_second_draw(made2, capsys, label, edit):
    code, out = run(made2, capsys, edit)
    assert code == 1 and "MISMATCH" in out and label in out


def test_the_check_finds_a_second_draw_record_of_the_wrong_draw(made2, capsys):
    w, _ = made2
    path = w["runs"] / "design" / "B-zero" / "r50" / "D2" / "records.math.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["draw"] = 1
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    code, out = run(made2, capsys)
    assert code == 1 and "cell" in out


def test_the_check_reads_a_second_draw_where_the_lead_does_not_hold(tmp_path, capsys):
    """B-soup1 leads on draw 1 and not on draw 2: the summary says so and the check agrees (a check that counts a lead
    on one draw as a lead on both would disagree)."""
    import test_feas_models_tier3_report as w

    world_ = world(tmp_path, scores50={**SCORES50, "B-soup1": {**ZERO, "code": [1, 1, 0]}})
    for arm in ("B-zero", "B-soup1"):
        w.write_run(world_["runs"], tmp_path / "tier3_D2", arm, 50, ZERO, draw=2)
    limits = tmp_path / "limits.json"
    limits.write_text(json.dumps({"max_new_tokens": LIMITS}))
    out = tmp_path / "out"
    out.mkdir()
    doc = rp.run_summary(
        world_["runs"], world_["items"], world_["tier3"], limits, sizes(), out,
        second={"runs_root": world_["runs"], "tier3_dir": tmp_path / "tier3_D2"},
    )  # fmt: skip
    assert doc["second_draw"]["leads_that_hold"] == []
    code = check.main([str(world_["runs"]), str(world_["items"]), str(out / "tier3.json")])
    assert code == 0 and "0 mismatch(es)" in capsys.readouterr().out


def test_the_check_finds_a_second_draw_that_rebuilds_the_wrong_arms(made2, capsys):
    code, out = run(
        made2, capsys, lambda d: d["second_draw"]["arms"].__setitem__("50", ["B-soup1", "B-zero", "S1-rep"])
    )
    assert code == 1 and "second draw arms r50" in out


def test_the_check_reads_the_a0_33_rule_on_a_world_where_s1_avg_leads_and_is_credited_to_the_slot(tmp_path, capsys):
    """S1-avg and S1-zero lead B-zero alike: S1-avg is not rebuilt, and B-soup1, which leads too, is."""
    import test_feas_models_tier3_report as w

    lead = {**SCORES50["S1-avg"], "code": [1, 1, 1]}
    first = {**SCORES50, "S1-avg": lead, "S1-zero": lead, "B-soup1": {**ZERO, "code": [1, 1, 0]}}
    world_ = world(tmp_path, scores50=first)
    for arm, scores in (("B-zero", ZERO), ("B-soup1", first["B-soup1"])):
        w.write_run(world_["runs"], tmp_path / "tier3_D2", arm, 50, scores, draw=2)
    limits = tmp_path / "limits.json"
    limits.write_text(json.dumps({"max_new_tokens": LIMITS}))
    out = tmp_path / "out"
    out.mkdir()
    doc = rp.run_summary(
        world_["runs"], world_["items"], world_["tier3"], limits, sizes(), out,
        second={"runs_root": world_["runs"], "tier3_dir": tmp_path / "tier3_D2"},
    )  # fmt: skip
    assert doc["second_draw"]["arms"] == {"50": ["B-soup1", "B-zero"]}
    assert check.main([str(world_["runs"]), str(world_["items"]), str(out / "tier3.json")]) == 0
    assert "0 mismatch(es)" in capsys.readouterr().out


def big_math_world(tmp_path, monkeypatch, s1_avg_right: int, s1_zero_right: int):
    """100 math items: the 8-point boundary is reachable. Returns the world and the summary path."""
    import test_feas_models_tier3_report as w

    monkeypatch.setattr(w, "IDS", {**w.IDS, "math": list(range(100))})

    def math_row(right):
        return [1] * right + [0] * (100 - right)

    base = {k: {**v, "math": math_row(50)} for k, v in SCORES50.items()}
    base["Full"] = {**base["Full"], "math": math_row(75)}
    base["S1-avg"] = {**base["S1-avg"], "math": math_row(s1_avg_right)}
    base["S1-zero"] = {**base["S1-zero"], "math": math_row(s1_zero_right)}
    scores75 = {k: {**v, "math": math_row(50)} for k, v in w.SCORES75.items()}
    world_ = w.world(tmp_path, scores50=base, scores75=scores75)
    limits = tmp_path / "limits.json"
    limits.write_text(json.dumps({"max_new_tokens": LIMITS}))
    out = tmp_path / "out"
    out.mkdir()
    doc = rp.run_summary(world_["runs"], world_["items"], world_["tier3"], limits, sizes(), out)
    return world_, out / "tier3.json", doc


def test_a_difference_of_exactly_8_points_to_s1_zero_is_ahead_and_not_within_in_the_summary_and_the_check(
    tmp_path, monkeypatch, capsys
):
    world_, path, doc = big_math_world(tmp_path, monkeypatch, s1_avg_right=58, s1_zero_right=50)
    math = next(x for x in doc["a0_33"]["lines"] if x["family"] == "math")
    assert math["difference_points"] == 8.0 and math["within"] is False and math["ahead"] is True
    assert doc["a0_33"]["rebuild_s1_avg"] is True
    assert check.main([str(world_["runs"]), str(world_["items"]), str(path)]) == 0
    assert "0 mismatch(es)" in capsys.readouterr().out


def test_s1_zero_ahead_of_s1_avg_is_undecided_in_the_summary_and_the_check_agrees(tmp_path, monkeypatch, capsys):
    world_, path, doc = big_math_world(tmp_path, monkeypatch, s1_avg_right=50, s1_zero_right=60)
    a = doc["a0_33"]
    assert a["within_in_every_family"] is False and a["rebuild_s1_avg"] is False and a["undecided"] is True
    assert check.main([str(world_["runs"]), str(world_["items"]), str(path)]) == 0
    assert "0 mismatch(es)" in capsys.readouterr().out


# ---- the rescoring block -----------------------------------------------------------------------------------------


@pytest.fixture
def made3(tmp_path):
    """A summary that carries the rescoring of the code records (two mismatches in P-REAP at 50%)."""
    import test_feas_models_tier3_report as w

    world_ = world(tmp_path)
    path = tmp_path / "rescore.json"
    path.write_text(json.dumps(w.rescore_doc(world_, {"P-REAP.r50": 2})))
    limits = tmp_path / "limits.json"
    limits.write_text(json.dumps({"max_new_tokens": LIMITS}))
    out = tmp_path / "out"
    out.mkdir()
    rp.run_summary(world_["runs"], world_["items"], world_["tier3"], limits, sizes(), out, rescore_path=path)
    return world_, out / "tier3.json"


def test_the_check_finds_nothing_in_a_summary_with_a_rescoring(made3, capsys):
    code, out = run(made3, capsys)
    assert code == 0 and "0 mismatch(es)" in out


def rescored(d, key="P-REAP.r50"):
    return d["rescore"]["runs"][key]


RESCORE_FAULTS = [
    ("rescore P-REAP.r50 stored_correct", lambda d: rescored(d).__setitem__("stored_correct", 3)),
    ("rescore B-zero.r75 code_records", lambda d: rescored(d, "B-zero.r75").__setitem__("code_records", 49)),
    ("rescore Full stored_correct", lambda d: rescored(d, "Full").__setitem__("stored_correct", 0)),
    ("rescore mismatches total", lambda d: d["rescore"].__setitem__("mismatches", 0)),
]


@pytest.mark.parametrize(("label", "edit"), RESCORE_FAULTS, ids=[f[0] for f in RESCORE_FAULTS])
def test_the_check_finds_each_fault_put_into_the_rescoring_block(made3, capsys, label, edit):
    code, out = run(made3, capsys, edit)
    assert code == 1 and "MISMATCH" in out and label in out


def test_the_check_finds_a_rescoring_that_differs_from_the_stored_count_by_more_than_its_mismatches(made3, capsys):
    code, out = run(made3, capsys, lambda d: rescored(d).__setitem__("recomputed_correct", 40))
    assert code == 1 and "at most the mismatches" in out


def test_the_check_reads_the_rescoring_of_second_draw_runs(tmp_path, capsys):
    import test_feas_models_tier3_report as w

    first = {**SCORES50, "B-soup1": {**ZERO, "code": [1, 1, 0]}}
    world_ = world(tmp_path, scores50=first)
    for arm, scores in (("B-zero", ZERO), ("B-soup1", first["B-soup1"])):
        w.write_run(world_["runs"], tmp_path / "tier3_D2", arm, 50, scores, draw=2)
    doc = w.rescore_doc(world_, {"P-REAP.r50": 1})
    for arm, scores in (("B-zero", ZERO), ("B-soup1", first["B-soup1"])):
        stored = sum(scores["code"])
        doc["runs"].append(
            {
                "run": f"gemma4/design/{arm}/r50/D2", "code_records": 3, "stored_correct": stored,
                "recomputed_correct": stored, "sandbox_calls": 3, "not_sent": 0, "statuses": {"passed": stored},
                "mismatches": [],
            }
        )  # fmt: skip
    rescore = tmp_path / "rescore.json"
    rescore.write_text(json.dumps(doc))
    limits = tmp_path / "limits.json"
    limits.write_text(json.dumps({"max_new_tokens": LIMITS}))
    out = tmp_path / "out"
    out.mkdir()
    made = rp.run_summary(
        world_["runs"], world_["items"], world_["tier3"], limits, sizes(), out,
        second={"runs_root": world_["runs"], "tier3_dir": tmp_path / "tier3_D2"}, rescore_path=rescore,
    )  # fmt: skip
    assert "B-soup1.r50.D2" in made["rescore"]["runs"]
    assert check.main([str(world_["runs"]), str(world_["items"]), str(out / "tier3.json")]) == 0
    assert "0 mismatch(es)" in capsys.readouterr().out
    bad = json.loads((out / "tier3.json").read_text())
    bad["rescore"]["runs"]["B-soup1.r50.D2"]["stored_correct"] = 0
    (out / "tier3.json").write_text(json.dumps(bad))
    assert check.main([str(world_["runs"]), str(world_["items"]), str(out / "tier3.json")]) == 1
    assert "rescore B-soup1.r50.D2 stored_correct" in capsys.readouterr().out
