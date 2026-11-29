"""The summary of Tier 3 of A0.32 on synthetic runs: tables, pairs, the stop rule, and what it refuses."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from expert_soup import feas_models_tier3_report as rp
from expert_soup.feas_defs import FeasibilityError
from soup_eval import records

FAMILIES = rp.FAMILIES
IDS = {"math": [3, 5, 8, 9], "code": [1, 2, 4], "short_qa": [7, 11, 12], "classification": [0, 6, 13]}
LIMITS = {"summary": 120, "math": 2048, "code": 2048, "short_qa": 32, "classification": 8}
CONFIG = "c" * 64
NOFLAGS = {"empty": False, "cut": False, "repeat": False, "unparseable": False}

FULL = {"math": [1, 1, 1, 0], "code": [1, 1, 0], "short_qa": [1, 0, 1], "classification": [1, 1, 1]}
ZERO = {"math": [1, 1, 0, 0], "code": [1, 0, 0], "short_qa": [1, 0, 1], "classification": [1, 1, 1]}
PREAP = {"math": [0, 0, 1, 0], "code": [0, 0, 0], "short_qa": [0, 0, 1], "classification": [1, 1, 0]}
SCORES50 = {"Full": FULL, "P-REAP": PREAP, "B-zero": ZERO, "B-soup1": ZERO, "B-soup4-align": ZERO, "S1-avg": PREAP,
            "S1-rep": PREAP, "S1-zero": PREAP}  # fmt: skip
SCORES75 = {"Full": FULL, "P-REAP": PREAP, "B-zero": ZERO, "B-soup1": ZERO, "B-soup4-align": ZERO}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_items(items: Path) -> None:
    items.mkdir(parents=True, exist_ok=True)
    for f in FAMILIES:
        (items / f"{f}.design.json").write_text(
            json.dumps({"role": "design", "family": f, "count": len(IDS[f]), "ids": IDS[f]})
        )


def write_run(runs: Path, tier3: Path, arm: str, rate: int, scores, draw: int = 1, **change) -> None:
    cell = (0, 0) if arm == "Full" else (rate, draw)
    folder = runs / "design" / arm / f"r{cell[0]}" / f"D{cell[1]}"
    folder.mkdir(parents=True, exist_ok=True)
    for f in FAMILIES:
        lines = []
        for item, score in zip(IDS[f], scores[f], strict=True):
            rec = {
                "arm": arm, "rate": cell[0], "draw": cell[1], "role": "design", "family": f, "item_id": item,
                "output": f"out {item}", "score": score,
                "aux": {"em": score, "f1": float(score)} if f == "short_qa" else {},
                "format": dict(NOFLAGS), "n_prompt": 10, "n_gen": 5,
            }  # fmt: skip
            lines.append(records.encode_record(rec).decode())
        (folder / f"records.{f}.jsonl").write_text("".join(lines))
    meta = {
        "arm": arm, "rate": cell[0], "draw": cell[1], "role": "design",
        "limits": {"max_new_tokens": change.get("limits", LIMITS), "sha256": "l" * 64},
        "prompts": {"chat": {"add_generation_prompt": True, "enable_thinking": change.get("thinking", False)}},
        "model": {"config_sha256": change.get("config", CONFIG)},
        "start_time": "2026-11-20T10:00:00+00:00", "end_time": change.get("end", "2026-11-20T10:30:00+00:00"),
        "sessions": [{"start": "2026-11-20T10:00:00+00:00", "end": change.get("end", "2026-11-20T10:30:00+00:00")}],
    }  # fmt: skip
    if arm != "Full":
        spec = tier3 / "specs" / f"{arm}.r{rate}.json"
        plan = tier3 / "plans" / f"{arm}.r{rate}.D{draw}.plan.json"
        for path, text in ((spec, f"spec {arm} {rate}"), (plan, f"plan {arm} {rate}")):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        parity = {"passed": change.get("parity", True), "summary": "ok", "inputs": {"spec_sha256": sha(spec)}}
        if "parity_spec" in change:
            parity["inputs"]["spec_sha256"] = change["parity_spec"]
        (tier3 / "specs" / f"{arm}.r{rate}.parity.json").write_text(json.dumps(parity))
        meta["redirect"] = {"sha256": change.get("redirect", sha(spec))}
        meta["plan"] = {"sha256": change.get("plan", sha(plan))}
    (folder / "meta.json").write_text(json.dumps(meta))


def sizes() -> dict:
    keys = ["Full"] + [f"{a}.r{r}" for r, arms in ((50, rp.ARMS_50), (75, rp.ARMS_75)) for a in arms if a != "Full"]
    return {k: {"bytes": 100 if k == "Full" else 60, "gib": 0.1, "experts_held": 8, "router_rows": 16} for k in keys}


def world(tmp_path: Path, scores50=None, scores75=None, **special) -> dict[str, Path]:
    runs, items, tier3 = tmp_path / "runs", tmp_path / "items", tmp_path / "tier3"
    write_items(items)
    for rate, scores in ((50, scores50 or SCORES50), (75, scores75 or SCORES75)):
        for arm in scores:
            if arm == "Full" and rate == 75:
                continue
            write_run(runs, tier3, arm, rate, scores[arm], **special.get(f"{arm}.r{rate}", {}))
    return {"runs": runs, "items": items, "tier3": tier3}


def build(w: dict[str, Path], **kw) -> dict:
    return rp.build_tier3(w["runs"], w["items"], w["tier3"], LIMITS, kw.get("sizes", sizes()))


@pytest.fixture
def doc(tmp_path):
    return build(world(tmp_path))


def test_the_scores_are_shares_of_correct_items_and_the_kept_score_is_against_full(doc):
    s = doc["rates"]["50"]["scores"]
    assert s["Full"]["math"]["score"] == 75.0 and s["Full"]["code"]["score"] == pytest.approx(200 / 3)
    assert s["P-REAP"]["math"]["score"] == 25.0 and s["P-REAP"]["math"]["kept"] == pytest.approx(100 * 25 / 75)
    assert s["B-zero"]["classification"]["kept"] == 100.0
    assert doc["rates"]["75"]["arms"] == list(rp.ARMS_75) and "S1-avg" not in doc["rates"]["75"]["scores"]
    assert doc["design_items"] == {"math": 4, "code": 3, "short_qa": 3, "classification": 3, "total": 13}


def test_the_paired_counts_and_the_pooled_sign_test_are_those_of_the_level_2_summary(doc):
    pair = next(
        p for p in doc["rates"]["50"]["pairs"] if (p["first"], p["second"], p["family"]) == ("B-zero", "P-REAP", "math")
    )
    assert (pair["both_right"], pair["only_first"], pair["only_second"], pair["both_wrong"]) == (0, 2, 1, 1)
    pooled = next(p for p in doc["rates"]["50"]["pooled"] if (p["first"], p["second"]) == ("B-zero", "P-REAP"))
    assert (
        pooled["items"] == 13
        and pooled["only_first"] + pooled["only_second"] + pooled["both_right"] + pooled["both_wrong"] == 13
    )


def test_no_reuse_arm_ahead_of_b_zero_means_the_stop_rule_is_met(doc):
    rule = doc["stop_rule"]
    assert rule["met"] is True and not any(line["ahead"] for line in rule["lines"])
    arms = {(line["arm"], line["rate_percent"]) for line in rule["lines"]}
    assert arms == {("B-soup1", 50), ("B-soup4-align", 50), ("S1-avg", 50), ("B-soup1", 75), ("B-soup4-align", 75)}
    assert len(rule["lines"]) == 5 * 4
    text = rp.render_markdown(doc)
    assert text.rstrip().splitlines()[-1] == "stop rule: met"
    assert "- stop rule, S1-avg, 50% removed, math: ahead of B-zero by 8 points or more: no (-25.0)" in text


def test_one_reuse_arm_ahead_by_8_points_in_one_family_means_not_met(tmp_path):
    ahead = {**ZERO, "code": [1, 1, 0]}  # B-soup1 gets one more code item of three: +33.3 over B-zero
    d = build(world(tmp_path, scores50={**SCORES50, "B-soup1": ahead}))
    assert d["stop_rule"]["met"] is False
    line = next(
        x for x in d["stop_rule"]["lines"] if (x["arm"], x["rate_percent"], x["family"]) == ("B-soup1", 50, "code")
    )
    assert line["ahead"] is True and line["difference_points"] == pytest.approx(100 / 3)
    text = rp.render_markdown(d)
    assert "- stop rule, B-soup1, 50% removed, code: ahead of B-zero by 8 points or more: yes (+33.3)" in text
    assert text.rstrip().splitlines()[-1] == "stop rule: not met"


def test_a_lead_at_75_percent_counts_too(tmp_path):
    d = build(world(tmp_path, scores75={**SCORES75, "B-soup4-align": {**ZERO, "math": [1, 1, 1, 0]}}))
    assert d["stop_rule"]["met"] is False
    assert any(x["ahead"] and x["rate_percent"] == 75 and x["arm"] == "B-soup4-align" for x in d["stop_rule"]["lines"])


def test_a_difference_of_exactly_the_threshold_is_ahead_and_one_item_less_is_not():
    from expert_soup import feas_level2 as fl

    assert fl.ahead_by_the_stop_rule(58.0, 50.0) and not fl.ahead_by_the_stop_rule(57.9, 50.0)


def test_s1_avg_is_printed_against_p_reap_and_s1_rep_at_50_percent_only(doc):
    lines = doc["stop_rule"]["s1_lines"]
    assert {(x["reference"], x["rate_percent"]) for x in lines} == {("P-REAP", 50), ("S1-rep", 50)} and len(lines) == 8
    text = rp.render_markdown(doc)
    assert "- S1-avg, 50% removed, math: ahead of P-REAP by 8 points or more: no (+0.0)" in text
    assert "- S1-avg, 50% removed, classification: ahead of S1-rep by 8 points or more: no (+0.0)" in text


def test_the_s1_lines_do_not_enter_the_verdict(tmp_path):
    better = {**PREAP, "math": ZERO["math"]}  # S1-avg is 25 points ahead of P-REAP and S1-rep, level with B-zero
    d = build(world(tmp_path, scores50={**SCORES50, "S1-avg": better}))
    assert any(x["ahead"] for x in d["stop_rule"]["s1_lines"])
    assert not any(x["ahead"] for x in d["stop_rule"]["lines"]) and d["stop_rule"]["met"] is True


def test_the_sizes_and_the_parity_lines_are_printed(doc):
    text = rp.render_markdown(doc)
    assert "| Full | 8 | 16 | 0.10 | 100.0% |" in text and "| P-REAP, 50% | 8 | 16 | 0.10 | 60.0% |" in text
    assert "- S1-rep.r50: PASS, ok" in text and "- B-soup1.r75: PASS, ok" in text
    assert text.count("## Scores at") == 2


def test_the_summary_is_deterministic_and_never_overwritten(tmp_path):
    w = world(tmp_path)
    limits = tmp_path / "limits.json"
    limits.write_text(json.dumps({"max_new_tokens": LIMITS}))
    out = tmp_path / "out"
    out.mkdir()
    first = rp.run_summary(w["runs"], w["items"], w["tier3"], limits, sizes(), out)
    text = (out / "tier3.json").read_text(), (out / "tier3.md").read_text()
    again = rp.run_summary(w["runs"], w["items"], w["tier3"], limits, sizes(), out)
    assert first == again and text == ((out / "tier3.json").read_text(), (out / "tier3.md").read_text())
    shutil_target = w["runs"] / "design" / "B-zero" / "r50" / "D1" / "records.math.jsonl"
    shutil_target.write_text(shutil_target.read_text().replace('"score": 1', '"score": 0', 1))
    with pytest.raises(FeasibilityError, match="differs"):
        rp.run_summary(w["runs"], w["items"], w["tier3"], limits, sizes(), out)


@pytest.mark.parametrize(
    ("special", "message"),
    [
        ({"B-zero.r50": {"parity": False}}, "did not pass"),
        ({"B-zero.r50": {"parity_spec": "0" * 64}}, "another spec"),
        ({"B-zero.r50": {"redirect": "0" * 64}}, "another redirect"),
        ({"S1-avg.r50": {"plan": "0" * 64}}, "another plan"),
        ({"P-REAP.r75": {"limits": {**LIMITS, "math": 512}}}, "token limits"),
        ({"B-soup1.r50": {"thinking": True}}, "thinking off"),
        ({"B-soup1.r75": {"config": "d" * 64}}, "model config"),
        ({"B-zero.r75": {"end": None}}, "not finished"),
    ],
)
def test_a_run_that_does_not_fit_its_files_is_refused(tmp_path, special, message):
    with pytest.raises(rp.Tier3ReportError, match=message):
        build(world(tmp_path, **special))


def test_a_missing_run_a_missing_parity_file_and_missing_sizes_are_refused(tmp_path):
    w = world(tmp_path)
    (w["tier3"] / "specs" / "B-zero.r50.parity.json").unlink()
    with pytest.raises(rp.Tier3ReportError, match=r"parity\.json not found"):
        build(w)
    w2 = world(tmp_path / "b")
    import shutil

    shutil.rmtree(w2["runs"] / "design" / "S1-rep")
    with pytest.raises(rp.Tier3ReportError, match="S1-rep"):
        build(w2)
    w3 = world(tmp_path / "c")
    short = sizes()
    short.pop("S1-avg.r50")
    with pytest.raises(rp.Tier3ReportError, match="sizes missing"):
        build(w3, sizes=short)


def test_an_item_that_is_missing_from_a_record_file_is_refused(tmp_path):
    w = world(tmp_path)
    path = w["runs"] / "design" / "B-soup1" / "r50" / "D1" / "records.math.jsonl"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
    with pytest.raises(rp.Tier3ReportError, match="missing"):
        build(w)


def set_f1(w: dict[str, Path], arm: str, rate: int, values: list[float]) -> None:
    cell = "r0/D0" if arm == "Full" else f"r{rate}/D1"
    path = w["runs"] / "design" / arm / cell / "records.short_qa.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row, value in zip(rows, values, strict=True):
        row["aux"]["f1"] = value
    path.write_text("".join(records.encode_record(r).decode() for r in rows))


def test_the_mean_short_qa_f1_and_its_paired_difference_with_b_zero_are_reported(tmp_path):
    w = world(tmp_path)
    set_f1(w, "B-zero", 50, [0.5, 0.25, 1.0])
    set_f1(w, "P-REAP", 50, [0.0, 0.5, 0.5])
    d = build(w)
    f1 = d["rates"]["50"]["short_qa_f1"]
    assert f1["mean"]["B-zero"] == pytest.approx(1.75 / 3) and f1["mean"]["P-REAP"] == pytest.approx(1.0 / 3)
    assert f1["paired_vs_b_zero"]["P-REAP"] == pytest.approx(-0.25)
    assert "B-zero" not in f1["paired_vs_b_zero"]
    assert set(f1["mean"]) == set(rp.ARMS_50) and set(d["rates"]["75"]["short_qa_f1"]["mean"]) == set(rp.ARMS_75)
    text = rp.render_markdown(d)
    assert "descriptive, not part of the stop rule (A0.32 uses the scoring of Qwen)" in text
    assert "| P-REAP | 0.333 | -0.250 |" in text and "| B-zero | 0.583 | n/a |" in text


def test_the_f1_does_not_change_the_stop_rule(tmp_path):
    w = world(tmp_path)
    set_f1(w, "B-soup1", 50, [1.0, 1.0, 1.0])
    set_f1(w, "B-zero", 50, [0.0, 0.0, 0.0])
    assert build(w)["stop_rule"]["met"] is True


# ---- the second draw (A0.32) --------------------------------------------------------------------------------------


def second_world(tmp_path: Path, second_scores: dict[str, dict], **special) -> dict[str, Path]:
    """The first-draw world (B-soup1 ahead of B-zero in code at 50%) and a second draw of the arms in `second_scores`
    at 50% removed."""
    w = world(tmp_path, scores50={**SCORES50, "B-soup1": {**ZERO, "code": [1, 1, 0]}})
    runs2, tier3_2 = tmp_path / "runs2", tmp_path / "tier3_D2"
    for arm, scores in second_scores.items():
        write_run(runs2, tier3_2, arm, 50, scores, draw=2, **special.get(arm, {}))
    return {**w, "runs2": runs2, "tier3_2": tier3_2}


def build2(w: dict[str, Path], **kw) -> dict:
    return rp.build_tier3(
        w["runs"], w["items"], w["tier3"], LIMITS, sizes(), second={"runs_root": w["runs2"], "tier3_dir": w["tier3_2"]}
    )


def test_without_a_lead_there_is_no_second_draw_section(tmp_path):
    d = build(world(tmp_path))
    assert d["second_draw"] is None and "Second draw" not in rp.render_markdown(d)


def test_a_lead_that_holds_on_both_draws_is_read_and_one_that_does_not_is_not(tmp_path):
    held = {**ZERO, "code": [1, 1, 0]}
    w = second_world(tmp_path, {"B-zero": ZERO, "B-soup1": held})
    d = build2(w)
    second = d["second_draw"]
    assert second["arms"] == {"50": ["B-soup1", "B-zero"]}
    line = next(x for x in second["lines"] if (x["arm"], x["rate_percent"], x["family"]) == ("B-soup1", 50, "code"))
    assert line["ahead_draw_1"] is True and line["ahead_draw_2"] is True and line["holds_on_both_draws"] is True
    assert line["difference_draw_1"] == pytest.approx(100 / 3) == pytest.approx(line["difference_draw_2"])
    assert second["leads_that_hold"] == [{"arm": "B-soup1", "rate_percent": 50, "family": "code"}]
    text = rp.render_markdown(d)
    assert (
        "- second draw, B-soup1, 50% removed, code: ahead of B-zero by 8 points or more on draw 1: yes (+33.3), "
        "on draw 2: yes (+33.3); the lead holds on both draws: yes"
    ) in text
    w2 = second_world(tmp_path / "b", {"B-zero": ZERO, "B-soup1": ZERO})
    other = build2(w2)["second_draw"]
    line2 = next(x for x in other["lines"] if (x["arm"], x["family"]) == ("B-soup1", "code"))
    assert line2["ahead_draw_2"] is False and line2["holds_on_both_draws"] is False and other["leads_that_hold"] == []
    assert "leads that hold on both draws: none" in rp.render_markdown(build2(w2))


def test_the_second_draw_scores_the_rebuilt_arms_next_to_each_other(tmp_path):
    d = build2(second_world(tmp_path, {"B-zero": ZERO, "B-soup1": {**ZERO, "math": [1, 1, 1, 0]}}))
    scores = d["second_draw"]["scores"]["50"]
    assert scores["B-soup1"]["math"]["score"] == 75.0 and scores["B-zero"]["math"]["score"] == 50.0
    assert "Scores on draw 2, 50% removed" in rp.render_markdown(d)


def test_s1_avg_joins_the_rebuild_with_s1_rep_and_s1_zero_when_it_is_8_points_ahead_of_s1_zero(tmp_path):
    lead = {**PREAP, "code": [1, 1, 1]}
    w = world(tmp_path, scores50={**SCORES50, "S1-avg": lead, "S1-zero": PREAP})  # code: 100 against 0
    runs2, tier3_2 = tmp_path / "runs2", tmp_path / "tier3_D2"
    for arm, scores in (("B-zero", ZERO), ("S1-avg", lead), ("S1-rep", PREAP), ("S1-zero", PREAP)):
        write_run(runs2, tier3_2, arm, 50, scores, draw=2)
    second = {"runs_root": runs2, "tier3_dir": tier3_2}
    d = rp.build_tier3(w["runs"], w["items"], w["tier3"], LIMITS, sizes(), second=second)
    assert d["a0_33"]["rebuild_s1_avg"] is True and d["a0_33"]["credited_to_the_slot"] is False
    assert d["second_draw"]["arms"] == {"50": ["S1-avg", "B-zero", "S1-rep", "S1-zero"]}
    lines = d["second_draw"]["s1_rep_lines"]
    assert len(lines) == 4 and next(x for x in lines if x["family"] == "code")["difference_draw_2"] == pytest.approx(
        100.0
    )
    zero_lines = d["second_draw"]["s1_zero_lines"]
    assert len(zero_lines) == 4 and next(x for x in zero_lines if x["family"] == "code")["difference_draw_2"] == 100.0


def test_s1_avg_is_not_rebuilt_when_it_is_within_8_points_of_s1_zero_in_every_family(tmp_path):
    lead = {**PREAP, "code": [1, 1, 1]}  # ahead of B-zero in code, and so is S1-zero
    w = world(tmp_path, scores50={**SCORES50, "S1-avg": lead, "S1-zero": lead})
    d = build(w)
    assert d["stop_rule"]["met"] is False  # the stop rule of A0.32 is unchanged: S1-avg is ahead of B-zero
    assert d["a0_33"]["credited_to_the_slot"] is True and d["a0_33"]["rebuild_s1_avg"] is False
    with pytest.raises(rp.Tier3ReportError, match="nothing is rebuilt"):
        rp.build_tier3(
            w["runs"], w["items"], w["tier3"], LIMITS, sizes(), second={"runs_root": tmp_path, "tier3_dir": tmp_path}
        )


def test_the_other_leaders_are_rebuilt_without_s1_avg_when_s1_avg_is_credited_to_the_slot(tmp_path):
    lead = {**PREAP, "code": [1, 1, 1]}
    w = world(tmp_path, scores50={**SCORES50, "S1-avg": lead, "S1-zero": lead, "B-soup1": {**ZERO, "code": [1, 1, 0]}})
    runs2, tier3_2 = tmp_path / "runs2", tmp_path / "tier3_D2"
    for arm, scores in (("B-zero", ZERO), ("B-soup1", {**ZERO, "code": [1, 1, 0]})):
        write_run(runs2, tier3_2, arm, 50, scores, draw=2)
    d = rp.build_tier3(
        w["runs"], w["items"], w["tier3"], LIMITS, sizes(), second={"runs_root": runs2, "tier3_dir": tier3_2}
    )
    assert d["second_draw"]["arms"] == {"50": ["B-soup1", "B-zero"]}


def test_the_reading_line_of_a0_33_gives_the_signed_differences_per_family(tmp_path):
    w = world(tmp_path, scores50={**SCORES50, "S1-avg": {**PREAP, "math": [1, 1, 1, 0]}, "S1-zero": PREAP})
    d = build(w)
    a = d["a0_33"]
    assert a["reference"] == "S1-zero" and a["threshold_points"] == 8.0
    math = next(x for x in a["lines"] if x["family"] == "math")
    assert math["difference_points"] == 50.0 and math["within"] is False and a["within_in_every_family"] is False
    assert a["rebuild_s1_avg"] is True
    text = rp.render_markdown(d)
    assert "- A0.33, S1-avg minus S1-zero, math: +50.0 (within 8 points: no)" in text
    assert "- A0.33, S1-avg minus S1-zero, code: +0.0 (within 8 points: yes)" in text
    assert "S1-avg within 8 points of S1-zero in every family: no" in text


def test_a_difference_of_exactly_8_points_is_not_within_and_7_is(tmp_path):
    from expert_soup import feas_models_tier3_report as module

    assert module.within_a0_33(7.9) and module.within_a0_33(-7.9) and not module.within_a0_33(8.0)
    assert not module.within_a0_33(-8.0)


def test_s1_zero_ahead_of_s1_avg_by_8_points_is_a_case_a0_33_does_not_rule(tmp_path):
    w = world(tmp_path, scores50={**SCORES50, "S1-avg": PREAP, "S1-zero": {**PREAP, "math": [1, 1, 1, 1]}})
    a = build(w)["a0_33"]
    assert a["within_in_every_family"] is False and a["rebuild_s1_avg"] is False and a["undecided"] is True
    assert "A0.33 gives no rule" in rp.render_markdown(build(w))


def test_s1_zero_is_listed_with_its_pairs_and_its_size(doc):
    assert "S1-zero" in doc["rates"]["50"]["scores"] and "S1-zero" not in doc["rates"]["75"]["scores"]
    pairs = {(p["first"], p["second"]) for p in doc["rates"]["50"]["pooled"]}
    assert ("S1-avg", "S1-zero") in pairs and ("S1-zero", "B-zero") in pairs
    assert "S1-zero.r50" in doc["sizes"] and "S1-zero.r50" in doc["parity"]


@pytest.mark.parametrize(
    ("drop", "message"),
    [("B-zero", "B-zero"), ("B-soup1", "B-soup1")],
)
def test_a_missing_second_draw_run_is_refused_with_its_name(tmp_path, drop, message):
    scores = {"B-zero": ZERO, "B-soup1": ZERO}
    scores.pop(drop)
    with pytest.raises(rp.Tier3ReportError, match=message):
        build2(second_world(tmp_path, scores))


def test_a_second_draw_run_that_does_not_fit_its_files_is_refused(tmp_path):
    with pytest.raises(rp.Tier3ReportError, match="another spec"):
        build2(second_world(tmp_path, {"B-zero": ZERO, "B-soup1": ZERO}, **{"B-soup1": {"parity_spec": "0" * 64}}))
    with pytest.raises(rp.Tier3ReportError, match="token limits"):
        build2(
            second_world(
                tmp_path / "b", {"B-zero": ZERO, "B-soup1": ZERO}, **{"B-zero": {"limits": {**LIMITS, "code": 1}}}
            )
        )


def test_a_second_draw_given_without_a_lead_is_refused(tmp_path):
    w = world(tmp_path)
    with pytest.raises(rp.Tier3ReportError, match="nothing is rebuilt"):
        rp.build_tier3(
            w["runs"], w["items"], w["tier3"], LIMITS, sizes(), second={"runs_root": tmp_path, "tier3_dir": tmp_path}
        )


def test_a_second_draw_record_of_another_cell_is_refused(tmp_path):
    w = second_world(tmp_path, {"B-zero": ZERO, "B-soup1": ZERO})
    path = w["runs2"] / "design" / "B-zero" / "r50" / "D2" / "records.math.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["draw"] = 1
    path.write_text("".join(records.encode_record(r).decode() for r in rows))
    with pytest.raises(rp.Tier3ReportError, match="not of the run B-zero r50 D2"):
        build2(w)


def test_a_second_draw_run_that_misses_an_item_or_is_unfinished_is_refused(tmp_path):
    w = second_world(tmp_path, {"B-zero": ZERO, "B-soup1": ZERO})
    path = w["runs2"] / "design" / "B-zero" / "r50" / "D2" / "records.code.jsonl"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
    with pytest.raises(rp.Tier3ReportError, match="do not cover the items"):
        build2(w)
    w2 = second_world(tmp_path / "b", {"B-zero": ZERO, "B-soup1": ZERO})
    meta = w2["runs2"] / "design" / "B-soup1" / "r50" / "D2" / "meta.json"
    doc = json.loads(meta.read_text())
    doc["end_time"] = None
    meta.write_text(json.dumps(doc))
    with pytest.raises(rp.Tier3ReportError, match="not finished"):
        build2(w2)


# ---- the rescoring of the code records (A0.32) -----------------------------------------------------------------------


def rescore_doc(w: dict[str, Path], mismatches: dict[str, int] | None = None, drop: str | None = None) -> dict:
    """What `feas_models_rescore` writes for the runs of the world: stored and recomputed correct code answers."""
    mismatches = mismatches or {}
    runs = []
    for rate, arms in ((50, rp.ARMS_50), (75, rp.ARMS_75)):
        for arm in arms:
            if arm == "Full" and rate == 75:
                continue
            key = rp.key_of(arm, rate)
            if key == drop:
                continue
            cell = "r0/D0" if arm == "Full" else f"r{rate}/D1"
            rows = [
                json.loads(line)
                for line in (w["runs"] / "design" / arm / cell / "records.code.jsonl").read_text().splitlines()
            ]
            stored = sum(1 for r in rows if r["score"] == 1)
            n = mismatches.get(key, 0)
            runs.append(
                {
                    "run": f"gemma4/design/{arm}/{cell}", "code_records": len(rows), "stored_correct": stored,
                    "recomputed_correct": stored + n, "sandbox_calls": len(rows), "not_sent": 0,
                    "statuses": {"passed": stored + n, "failed": len(rows) - stored - n},
                    "mismatches": [
                        {"item_id": i, "kind": "score", "stored": 0, "recomputed": 1, "status": "passed"}
                        for i in range(n)
                    ],
                }
            )  # fmt: skip
    return {"tool": "expert_soup.feas_models_rescore", "runs": runs, "totals": {"runs": len(runs)}}


def test_the_rescoring_is_printed_next_to_the_stored_scores_and_nothing_is_corrected(tmp_path):
    w = world(tmp_path)
    d = rp.build_tier3(
        w["runs"], w["items"], w["tier3"], LIMITS, sizes(), rescore=rescore_doc(w, {"P-REAP.r50": 2, "B-zero.r75": 1})
    )
    r = d["rescore"]["runs"]
    assert (
        r["P-REAP.r50"]["stored_correct"] == 0
        and r["P-REAP.r50"]["recomputed_correct"] == 2
        and r["P-REAP.r50"]["mismatches"] == 2
    )
    assert r["B-zero.r50"]["mismatches"] == 0 and d["rates"]["50"]["scores"]["P-REAP"]["code"]["correct"] == 0
    assert d["rescore"]["mismatches"] == 3
    text = rp.render_markdown(d)
    assert "## Rescoring of the code records in the sandbox" in text
    assert (
        "- P-REAP, 50% removed: 2 of 3 stored code scores differ from the sandbox (stored 0 correct, rescored 2; "
        "sandbox statuses: passed 2, failed 1)"
    ) in text
    assert "- B-zero, 50% removed: no mismatch" in text
    assert "nothing was corrected" in text


def test_a_run_missing_from_the_rescoring_is_refused_with_its_name(tmp_path):
    w = world(tmp_path)
    with pytest.raises(rp.Tier3ReportError, match=r"S1-rep\.r50"):
        rp.build_tier3(w["runs"], w["items"], w["tier3"], LIMITS, sizes(), rescore=rescore_doc(w, drop="S1-rep.r50"))


def test_the_summary_without_a_rescoring_says_so(tmp_path):
    d = build(world(tmp_path))
    assert d["rescore"] is None and "## Rescoring of the code records" not in rp.render_markdown(d)


def test_the_rescoring_of_the_second_draw_runs_is_printed_too(tmp_path):
    w = world(tmp_path)
    doc = rescore_doc(w)
    doc["runs"].append(
        {
            "run": "gemma4/design/B-soup4-align/r50/D2", "code_records": 3, "stored_correct": 1,
            "recomputed_correct": 2, "sandbox_calls": 3, "not_sent": 0, "statuses": {"passed": 2, "failed": 1},
            "mismatches": [{"item_id": 4, "kind": "score", "stored": 0, "recomputed": 1, "status": "passed"}],
        }
    )  # fmt: skip
    d = rp.build_tier3(w["runs"], w["items"], w["tier3"], LIMITS, sizes(), rescore=doc)
    assert d["rescore"]["runs"]["B-soup4-align.r50.D2"]["mismatches"] == 1 and d["rescore"]["mismatches"] == 1
    text = rp.render_markdown(d)
    assert "- B-soup4-align, 50% removed, draw 2: 1 of 3 stored code scores differ from the sandbox" in text
    assert "- B-zero, 50% removed: no mismatch" in text
