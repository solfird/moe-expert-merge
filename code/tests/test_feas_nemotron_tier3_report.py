"""The summary of Tier 3 of A0.36 on synthetic runs: tables, pairs, the stop rule, the rebuild list, the second
draw, and what it refuses."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from expert_soup import feas_nemotron_tier3_report as rp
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
SCORES = {"Full": FULL, "P-REAP": PREAP, "B-zero": ZERO, "B-soup1": ZERO, "B-soup4-align": ZERO}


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
        "start_time": "2026-11-30T10:00:00+00:00", "end_time": change.get("end", "2026-11-30T10:30:00+00:00"),
        "sessions": [{"start": "2026-11-30T10:00:00+00:00", "end": change.get("end", "2026-11-30T10:30:00+00:00")}],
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
    keys = ["Full"] + [f"{a}.r{r}" for r in (50, 75) for a in rp.ARMS if a != "Full"]
    return {k: {"bytes": 100 if k == "Full" else 60, "gib": 0.1, "experts_held": 8, "router_rows": 16} for k in keys}


def world(tmp_path: Path, scores50=None, scores75=None, **special) -> dict[str, Path]:
    runs, items, tier3 = tmp_path / "runs", tmp_path / "items", tmp_path / "tier3"
    write_items(items)
    for rate, scores in ((50, scores50 or SCORES), (75, scores75 or SCORES)):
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


def test_the_arms_and_the_pairs_are_those_of_a0_36():
    assert rp.ARMS == ("Full", "P-REAP", "B-zero", "B-soup1", "B-soup4-align")
    assert rp.REUSE == ("B-soup1", "B-soup4-align") and rp.STOP_REFERENCE == "B-zero" and rp.STOP_POINTS == 8.0
    assert ("B-soup1", "B-zero") in rp.PAIRS and ("B-soup4-align", "B-zero") in rp.PAIRS
    assert all(a in rp.ARMS and b in rp.ARMS for a, b in rp.PAIRS)


def test_the_scores_are_shares_of_correct_items_and_the_kept_score_is_against_full(doc):
    s = doc["rates"]["50"]["scores"]
    assert s["Full"]["math"]["score"] == 75.0 and s["Full"]["code"]["score"] == pytest.approx(200 / 3)
    assert s["P-REAP"]["math"]["score"] == 25.0 and s["P-REAP"]["math"]["kept"] == pytest.approx(100 * 25 / 75)
    assert s["B-zero"]["classification"]["kept"] == 100.0
    assert list(doc["rates"]["75"]["scores"]) == list(rp.ARMS)
    assert doc["design_items"] == {"math": 4, "code": 3, "short_qa": 3, "classification": 3, "total": 13}
    assert doc["amendment"] == "A0.36" and doc["model"].startswith("mlx-community/NVIDIA-Nemotron")


def test_the_paired_counts_and_the_pooled_sign_test_are_those_of_the_level_2_summary(doc):
    pair = next(
        p for p in doc["rates"]["50"]["pairs"] if (p["first"], p["second"], p["family"]) == ("B-zero", "P-REAP", "math")
    )
    assert (pair["both_right"], pair["only_first"], pair["only_second"], pair["both_wrong"]) == (0, 2, 1, 1)
    pooled = next(p for p in doc["rates"]["50"]["pooled"] if (p["first"], p["second"]) == ("B-zero", "P-REAP"))
    assert pooled["items"] == 13


def test_no_reuse_arm_ahead_of_b_zero_means_the_stop_rule_is_met(doc):
    rule = doc["stop_rule"]
    assert rule["met"] is True and not any(line["ahead"] for line in rule["lines"]) and rule["rebuild"] == {}
    assert {(x["arm"], x["rate_percent"]) for x in rule["lines"]} == {
        (a, r) for a in ("B-soup1", "B-soup4-align") for r in (50, 75)
    }
    assert len(rule["lines"]) == 4 * 4
    text = rp.render_markdown(doc)
    assert text.rstrip().splitlines()[-1] == "stop rule: met"
    assert "- stop rule, B-soup1, 50% removed, math: ahead of B-zero by 8 points or more: no (+0.0)" in text
    assert "the look on Nemotron ends" in text


@pytest.mark.parametrize("rate", [50, 75])
@pytest.mark.parametrize("arm", ["B-soup1", "B-soup4-align"])
def test_one_reuse_arm_ahead_by_8_points_in_one_family_at_either_rate_means_not_met(tmp_path, arm, rate):
    ahead = {**ZERO, "code": [1, 1, 0]}  # one more code item of three: +33.3 over B-zero
    kw = {"scores50": {**SCORES, arm: ahead}} if rate == 50 else {"scores75": {**SCORES, arm: ahead}}
    d = build(world(tmp_path, **kw))
    assert d["stop_rule"]["met"] is False
    line = next(x for x in d["stop_rule"]["lines"] if (x["arm"], x["rate_percent"], x["family"]) == (arm, rate, "code"))
    assert line["ahead"] is True and line["difference_points"] == pytest.approx(100 / 3)
    assert d["stop_rule"]["rebuild"] == {str(rate): [arm, "B-zero"]}
    text = rp.render_markdown(d)
    assert f"- stop rule, {arm}, {rate}% removed, code: ahead of B-zero by 8 points or more: yes (+33.3)" in text
    assert f"second-draw rebuild, {rate}% removed: {arm}, B-zero" in text
    assert text.rstrip().splitlines()[-1] == "stop rule: not met"


def blocks_of(arm_score: float, zero_score: float = 50.0) -> dict:
    cell = {f: {"score": zero_score} for f in FAMILIES}
    soup = {f: {"score": arm_score if f == "math" else zero_score} for f in FAMILIES}
    scores = {"B-zero": cell, "B-soup1": soup, "B-soup4-align": cell, "P-REAP": cell}
    return {50: {"scores": scores}, 75: {"scores": scores}}


def test_a_difference_of_exactly_the_threshold_is_ahead_and_a_hair_less_is_not():
    on = rp.stop_rule(blocks_of(58.0))
    off = rp.stop_rule(blocks_of(57.9))
    assert on["met"] is False and off["met"] is True
    assert next(x for x in on["lines"] if (x["arm"], x["family"]) == ("B-soup1", "math"))["difference_points"] == 8.0


def test_the_p_reap_lines_are_printed_and_do_not_enter_the_verdict(tmp_path):
    ahead_of_p_reap = {**PREAP, "math": ZERO["math"]}  # 25 points ahead of P-REAP in math, level with B-zero there
    d = build(world(tmp_path, scores50={**SCORES, "B-soup1": ahead_of_p_reap}))
    line = next(
        x
        for x in d["stop_rule"]["p_reap_lines"]
        if (x["arm"], x["rate_percent"], x["family"]) == ("B-soup1", 50, "math")
    )
    assert line["ahead"] is True and line["difference_points"] == 25.0 and line["reference"] == "P-REAP"
    assert d["stop_rule"]["met"] is True  # the reference of the verdict is B-zero


def test_the_p_reap_comparisons_are_printed_for_the_reuse_arms_and_b_zero(doc):
    lines = doc["stop_rule"]["p_reap_lines"]
    assert {(x["arm"], x["rate_percent"]) for x in lines} == {
        (a, r) for a in ("B-zero", "B-soup1", "B-soup4-align") for r in (50, 75)
    } and len(lines) == 3 * 2 * 4
    text = rp.render_markdown(doc)
    assert "- B-soup1, 50% removed, math: ahead of P-REAP by 8 points or more: yes (+25.0)" in text
    assert "- B-zero, 75% removed, code: ahead of P-REAP by 8 points or more: yes (+33.3)" in text


def test_an_s1_run_in_the_runs_folder_is_not_read(tmp_path):
    w = world(tmp_path)
    write_run(w["runs"], w["tier3"], "S1-avg", 50, {**FULL})  # not an arm of A0.36
    d = build(w)
    assert "S1-avg" not in json.dumps(d["rates"]) and d["stop_rule"]["met"] is True


def test_the_sizes_and_the_parity_lines_are_printed(doc):
    text = rp.render_markdown(doc)
    assert "| Full | 8 | 16 | 0.10 | 100.0% |" in text and "| P-REAP, 50% | 8 | 16 | 0.10 | 60.0% |" in text
    assert "- B-soup1.r75: PASS, ok" in text and "- B-soup4-align.r50: PASS, ok" in text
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
    target = w["runs"] / "design" / "B-zero" / "r50" / "D1" / "records.math.jsonl"
    target.write_text(target.read_text().replace('"score": 1', '"score": 0', 1))
    with pytest.raises(FeasibilityError, match="differs"):
        rp.run_summary(w["runs"], w["items"], w["tier3"], limits, sizes(), out)


@pytest.mark.parametrize(
    ("special", "message"),
    [
        ({"B-zero.r50": {"parity": False}}, "did not pass"),
        ({"B-zero.r50": {"parity_spec": "0" * 64}}, "another spec"),
        ({"B-zero.r50": {"redirect": "0" * 64}}, "another redirect"),
        ({"B-soup4-align.r50": {"plan": "0" * 64}}, "another plan"),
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
    shutil.rmtree(w2["runs"] / "design" / "B-soup1" / "r75")
    with pytest.raises(rp.Tier3ReportError, match="B-soup1"):
        build(w2)
    w3 = world(tmp_path / "c")
    short = sizes()
    short.pop("B-soup4-align.r75")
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


def test_the_mean_short_qa_f1_is_reported_and_does_not_change_the_stop_rule(tmp_path):
    w = world(tmp_path)
    set_f1(w, "B-zero", 50, [0.5, 0.25, 1.0])
    set_f1(w, "B-soup1", 50, [1.0, 1.0, 1.0])
    d = build(w)
    f1 = d["rates"]["50"]["short_qa_f1"]
    assert f1["mean"]["B-zero"] == pytest.approx(1.75 / 3) and f1["paired_vs_b_zero"]["B-soup1"] == pytest.approx(
        1.25 / 3
    )
    assert d["stop_rule"]["met"] is True
    assert "| B-zero | 0.583 | n/a |" in rp.render_markdown(d)


# ---- the second draw (A0.36) ---------------------------------------------------------------------------------------


def second_world(tmp_path: Path, second_scores: dict[str, dict], **special) -> dict[str, Path]:
    """The first-draw world (B-soup1 ahead of B-zero in code at 50%) and a second draw of the arms in `second_scores`
    at 50% removed."""
    w = world(tmp_path, scores50={**SCORES, "B-soup1": {**ZERO, "code": [1, 1, 0]}})
    runs2, tier3_2 = tmp_path / "runs2", tmp_path / "tier3_D2"
    for arm, scores in second_scores.items():
        write_run(runs2, tier3_2, arm, 50, scores, draw=2, **special.get(arm, {}))
    return {**w, "runs2": runs2, "tier3_2": tier3_2}


def build2(w: dict[str, Path]) -> dict:
    return rp.build_tier3(
        w["runs"], w["items"], w["tier3"], LIMITS, sizes(), second={"runs_root": w["runs2"], "tier3_dir": w["tier3_2"]}
    )


def test_without_a_lead_there_is_no_second_draw_section(tmp_path):
    d = build(world(tmp_path))
    assert d["second_draw"] is None and "Second draw" not in rp.render_markdown(d)


def test_a_lead_that_holds_on_both_draws_is_read_and_one_that_does_not_is_not(tmp_path):
    held = {**ZERO, "code": [1, 1, 0]}
    d = build2(second_world(tmp_path, {"B-zero": ZERO, "B-soup1": held}))
    second = d["second_draw"]
    assert second["arms"] == {"50": ["B-soup1", "B-zero"]}
    line = next(x for x in second["lines"] if (x["arm"], x["rate_percent"], x["family"]) == ("B-soup1", 50, "code"))
    assert line["ahead_draw_1"] is True and line["ahead_draw_2"] is True and line["holds_on_both_draws"] is True
    assert second["leads_that_hold"] == [{"arm": "B-soup1", "rate_percent": 50, "family": "code"}]
    text = rp.render_markdown(d)
    assert (
        "- second draw, B-soup1, 50% removed, code: ahead of B-zero by 8 points or more on draw 1: yes (+33.3), "
        "on draw 2: yes (+33.3); the lead holds on both draws: yes"
    ) in text
    other = build2(second_world(tmp_path / "b", {"B-zero": ZERO, "B-soup1": ZERO}))
    line2 = next(x for x in other["second_draw"]["lines"] if (x["arm"], x["family"]) == ("B-soup1", "code"))
    assert line2["ahead_draw_2"] is False and line2["holds_on_both_draws"] is False
    assert other["second_draw"][
        "leads_that_hold"
    ] == [] and "leads that hold on both draws: none" in rp.render_markdown(other)


def test_the_second_draw_scores_the_rebuilt_arms_next_to_each_other(tmp_path):
    d = build2(second_world(tmp_path, {"B-zero": ZERO, "B-soup1": {**ZERO, "math": [1, 1, 1, 0]}}))
    scores = d["second_draw"]["scores"]["50"]
    assert scores["B-soup1"]["math"]["score"] == 75.0 and scores["B-zero"]["math"]["score"] == 50.0
    assert "Scores on draw 2, 50% removed" in rp.render_markdown(d)


@pytest.mark.parametrize("drop", ["B-zero", "B-soup1"])
def test_a_missing_second_draw_run_is_refused_with_its_name(tmp_path, drop):
    scores = {"B-zero": ZERO, "B-soup1": ZERO}
    scores.pop(drop)
    with pytest.raises(rp.Tier3ReportError, match=drop):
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


# ---- the rescoring of the code records (A0.36) ---------------------------------------------------------------------


def rescore_doc(w: dict[str, Path], mismatches: dict[str, int] | None = None, drop: str | None = None) -> dict:
    """What `feas_models_rescore` writes for the runs of the world: stored and recomputed correct code answers."""
    mismatches = mismatches or {}
    runs = []
    for rate in (50, 75):
        for arm in rp.ARMS:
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
                    "run": f"nemotron/design/{arm}/{cell}", "code_records": len(rows), "stored_correct": stored,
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
    assert r["P-REAP.r50"]["recomputed_correct"] == 2 and r["P-REAP.r50"]["mismatches"] == 2
    assert d["rescore"]["mismatches"] == 3 and d["rates"]["50"]["scores"]["P-REAP"]["code"]["correct"] == 0
    text = rp.render_markdown(d)
    assert "- P-REAP, 50% removed: 2 of 3 stored code scores differ from the sandbox" in text
    assert "nothing was corrected" in text


def test_a_run_missing_from_the_rescoring_is_refused_with_its_name(tmp_path):
    w = world(tmp_path)
    with pytest.raises(rp.Tier3ReportError, match=r"B-soup1\.r50"):
        rp.build_tier3(w["runs"], w["items"], w["tier3"], LIMITS, sizes(), rescore=rescore_doc(w, drop="B-soup1.r50"))


def test_the_summary_without_a_rescoring_says_nothing_of_it(tmp_path):
    d = build(world(tmp_path))
    assert d["rescore"] is None and "## Rescoring of the code records" not in rp.render_markdown(d)
