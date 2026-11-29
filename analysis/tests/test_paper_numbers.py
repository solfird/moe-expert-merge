"""Tests of paper_numbers.py on a small synthetic results tree (tests/tree.py): values by hand, one test per guard."""

import json
import shutil
from pathlib import Path

import paper_numbers as pn
import pytest
import tree


@pytest.fixture
def root(tmp_path: Path) -> Path:
    tree.build_tree(tmp_path)
    return tmp_path


def edit_json(root: Path, rel: str, fn) -> None:  # noqa: ANN001
    path = root / rel
    obj = json.loads(path.read_text())
    fn(obj)
    path.write_text(json.dumps(obj))


# ---- names and values ------------------------------------------------------------------------------------------


def test_arm_key_drops_dashes_and_lowercases() -> None:
    assert pn.arm_key("B-soup4-align") == "bsoup4align"
    assert pn.arm_key("P-REAP") == "preap"
    assert pn.arm_key("Full") == "full"


def test_design_family(root: Path) -> None:
    n = pn.design_numbers(root)
    assert n["design.items.total"] == 10
    assert n["design.items.math"] == 4
    assert n["design.calibration_prompts"] == 96
    assert n["design.probe_tokens"] == 2048
    assert n["design.rate.low_share"] == 0.5
    assert n["design.rate.high_share"] == 0.75
    assert n["protocol.resolution_points"] == 8.0
    assert n["protocol.wide_margin_points"] == 16.0


def test_model_family(root: Path) -> None:
    n = pn.model_numbers(root)
    assert (n["model.qwen.moe_layers"], n["model.qwen.experts"], n["model.qwen.top_k"]) == (40, 256, 8)
    assert (n["model.gemma.moe_layers"], n["model.gemma.experts"], n["model.gemma.top_k"]) == (30, 128, 8)
    assert (n["model.nemotron.moe_layers"], n["model.nemotron.total_layers"], n["model.nemotron.top_k"]) == (23, 52, 6)


def test_weights_family(root: Path) -> None:
    n = pn.weight_numbers(root)
    assert n["weights.qwen.cosine"] == pytest.approx(0.0021)
    assert n["weights.gemma.cosine"] == pytest.approx(0.0042)
    assert n["weights.nemotron.mean_expert_ratio"] == pytest.approx(0.0761)
    assert n["weights.qwen4bit.sign_agreement"] == pytest.approx(0.5007)


def test_pairs_family(root: Path) -> None:
    n = pn.pair_numbers(root)
    assert n["pairs.threshold.ge02"] == 0.2
    assert n["pairs.threshold.ge05"] == 0.5
    assert n["pairs.gemma.raw.total"] == 243840
    assert n["pairs.gemma.raw.ge02_count"] == 8
    assert n["pairs.gemma.raw.ge02_share"] == pytest.approx(8 / 243840)
    assert n["pairs.gemma.raw.max"] == pytest.approx(0.3298)
    assert n["pairs.gemma.centered.ge02_count"] == 4
    assert n["pairs.gemma.centered.ge05_layers"] == 2
    assert n["pairs.qwen.centered.ge05_layers"] == 0
    assert n["pairs.nemotron.raw.ge05_count"] == 3


def test_shared_family(root: Path) -> None:
    n = pn.shared_numbers(root)
    assert n["shared.gemma.norm_share"] == pytest.approx(0.0158)
    assert n["shared.qwen.cosine_with_mean"] == pytest.approx(0.0861)


def test_selection_family(root: Path) -> None:
    n = pn.selection_numbers(root)
    assert n["selection.qwen.s1avg.members"] == 129
    assert n["selection.qwen.s1avg.new_row_share_max_layer"] == 0.0
    assert n["selection.qwen.s1avg.members_share"] == pytest.approx(0.8830)
    assert n["selection.qwen.bsoup1.members"] == 128
    assert n["selection.qwen.bsoup1.members_share"] == pytest.approx(0.8806396484375)
    assert n["selection.gemma.s1avg.new_row_share"] == pytest.approx(0.0006)
    assert n["selection.nemotron.s1avg.members_share"] == pytest.approx(0.8830)
    assert not any(k.startswith("selection.qwen4bit") for k in n)  # the 4-bit control has no new rows


def test_removal_family(root: Path) -> None:
    n = pn.removal_numbers(root)
    assert n["removal.gemma.r50.gate_share"] == pytest.approx(0.5862)


def test_layer_error_family(root: Path) -> None:
    n = pn.layer_error_numbers(root)
    assert n["layer_error.qwen.r50.preap"] == pytest.approx(0.4015)
    assert n["layer_error.qwen.r50.bzero"] == pytest.approx(0.2815)
    assert n["layer_error.qwen.r25.bzero"] == pytest.approx(0.1)


def test_layer_error_rates_are_read_from_the_file(root: Path) -> None:
    n = pn.layer_error_numbers(root)
    assert n["layer_error.rate.low_share"] == 0.25
    assert n["layer_error.rate.high_share"] == 0.5


def test_scores_qwen(root: Path) -> None:
    n = pn.score_numbers(root)
    assert n["qwen.r50.preap.math_correct"] == 3
    assert n["qwen.r50.preap.math_points"] == 75.0
    assert n["qwen.full.code_correct"] == 2
    assert n["qwen.r50.bsoup4ties.math_correct"] == 0
    assert "qwen.r75.bsoup1.math_correct" not in n  # the arm was never run at 75%


def test_scores_gemma_both_draws(root: Path) -> None:
    n = pn.score_numbers(root)
    assert n["gemma.r50.d1.bzero.classification_correct"] == 1
    assert n["gemma.r50.d2.bzero.classification_correct"] == 2
    assert n["gemma.r75.d2.bsoup4align.classification_correct"] == 0
    assert n["gemma.full.short_qa_correct"] == 1
    assert "gemma.r50.d2.preap.math_correct" in n  # standard pruning was rebuilt on the second draw (A0.38)


def test_pairs_of_arms_qwen(root: Path) -> None:
    n = pn.score_numbers(root)
    p = "qwen.r75.pair.bzero_vs_preap"
    assert (n[f"{p}.only_first"], n[f"{p}.only_second"], n[f"{p}.differ"], n[f"{p}.items"]) == (1, 2, 3, 10)
    assert n[f"{p}.math_only_second"] == 1
    assert n[f"{p}.classification_only_second"] == 1
    assert n[f"{p}.short_qa_points"] == 50.0
    q = "qwen.r50.pair.bsoup4align_vs_bzero"
    assert (n[f"{q}.only_first"], n[f"{q}.only_second"]) == (1, 0)
    assert n[f"{q}.math_points"] == 25.0


def test_claim_max_abs_difference_excludes_ties(root: Path) -> None:
    n = pn.score_numbers(root)
    # B-soup4-align and S1-avg against B-zero, 50%: the largest family difference is 50 points (S1-avg, classification)
    assert n["qwen.r50.claim.max_abs_points_vs_bzero_excluding_ties"] == 50.0
    # the soups alone (B-soup1, B-soup4, B-soup4-align) against B-zero: only B-soup4-align was run, math 25 points
    assert n["qwen.r50.claim.max_abs_points_soups_vs_bzero"] == 25.0
    # TIES against B-zero: the smallest family difference is 50 points (short_qa and classification)
    assert n["qwen.r50.claim.min_abs_points_vs_bzero_ties"] == 50.0


def test_claim_distance_to_the_full_model_excludes_ties(root: Path) -> None:
    n = pn.score_numbers(root)
    # Full (4, 2, 1, 2) scores 100, 100, 50, 100 points. At 50% the farthest cell is classification, 50 against 100
    # (B-zero, B-soup1, B-soup4, B-soup4-align); the TIES arm, at 0 everywhere, is left out.
    assert n["qwen.r50.claim.max_abs_points_vs_full_excluding_ties"] == 50.0
    assert n["qwen.r75.claim.max_abs_points_vs_full_excluding_ties"] == 100.0  # B-zero, classification 0 against 100


def test_gemma_pairs_and_leads(root: Path) -> None:
    n = pn.score_numbers(root)
    assert n["gemma.r50.d1.pair.bsoup4align_vs_bzero.short_qa_points"] == 50.0
    assert n["gemma.r50.d2.pair.bsoup4align_vs_bzero.short_qa_points"] == 50.0
    assert n["gemma.r50.d1.pair.s1avg_vs_s1zero.short_qa_points"] == -50.0
    assert n["gemma.r50.claim.s1avg_vs_s1zero.max_abs_points"] == 50.0
    assert n["gemma.r50.lead_holds.short_qa"] == 1
    assert n["gemma.r50.lead_holds.code"] == 0
    assert n["gemma.r75.lead_holds.math"] == 1
    assert n["gemma.r75.lead_holds.classification"] == 0


def test_draw_noise(root: Path) -> None:
    n = pn.score_numbers(root)
    assert n["gemma.draw_noise.bzero.r50.classification_items"] == 1
    assert n["gemma.draw_noise.bzero.r50.classification_points"] == 50.0
    assert n["gemma.draw_noise.bsoup4align.r50.code_points"] == 50.0
    assert n["gemma.draw_noise.bzero.max_points"] == 50.0
    assert n["gemma.draw_noise.max_points"] == 100.0


def test_scores_nemotron(root: Path) -> None:
    n = pn.score_numbers(root)
    assert n["nemotron.full.short_qa_correct"] == 2
    assert n["nemotron.r50.bsoup4align.math_correct"] == 4
    assert n["nemotron.r50.bsoup4align.math_points"] == 100.0
    assert n["nemotron.r75.bsoup1.math_correct"] == 0
    assert "nemotron.r50.d1.bzero.math_correct" not in n  # one draw only: no draw in the name
    assert "nemotron.r50.bsoup4ties.math_correct" not in n


def test_pairs_of_arms_nemotron(root: Path) -> None:
    n = pn.score_numbers(root)
    p = "nemotron.r50.pair.bsoup4align_vs_bzero"  # (4, 2, 2, 1) against (3, 2, 1, 1)
    assert (n[f"{p}.only_first"], n[f"{p}.only_second"], n[f"{p}.differ"], n[f"{p}.items"]) == (2, 0, 2, 10)
    assert n[f"{p}.math_points"] == 25.0 and n[f"{p}.code_points"] == 0.0 and n[f"{p}.short_qa_points"] == 50.0
    q = "nemotron.r50.pair.bzero_vs_preap"  # (3, 2, 1, 1) against (3, 1, 1, 2)
    assert (n[f"{q}.only_first"], n[f"{q}.only_second"], n[f"{q}.differ"]) == (1, 1, 2)
    assert n[f"{q}.code_points"] == 50.0 and n[f"{q}.classification_points"] == -50.0
    r = "nemotron.r75.pair.bsoup1_vs_bzero"  # (0, 1, 0, 1) against (2, 1, 0, 1)
    assert (n[f"{r}.only_first"], n[f"{r}.only_second"], n[f"{r}.math_points"]) == (0, 2, -50.0)
    assert "nemotron.r50.pair.preap_vs_bzero.differ" in n


def test_claims_nemotron(root: Path) -> None:
    n = pn.score_numbers(root)
    # B-soup1 and B-soup4-align against B-zero: at 50% the largest gap is math -75 (one soup);
    # at 75% it is math -50 (one soup)
    assert n["nemotron.r50.claim.max_abs_points_soups_vs_bzero"] == 75.0
    assert n["nemotron.r75.claim.max_abs_points_soups_vs_bzero"] == 50.0
    # the stop rule counts leads, not gaps: the one soup is behind by 75 and 50 and counts for nothing
    assert n["nemotron.claim.stop_rule.largest_lead_points"] == 50.0
    assert n["nemotron.claim.stop_rule.leads_count"] == 3  # aligned soups: math and short QA at 50%, math at 75%


def test_nemotron_stop_rule_leads_use_the_threshold_of_the_protocol(root: Path) -> None:
    edit_json(root, "feasibility/models/nemotron/tier3.json", lambda o: o["thresholds"].update(stop_rule_points=30.0))
    edit_json(root, "feasibility/models/gemma4/tier3.json", lambda o: o["thresholds"].update(stop_rule_points=30.0))
    assert pn.score_numbers(root)["nemotron.claim.stop_rule.leads_count"] == 1  # only short QA, +50
    edit_json(root, "feasibility/models/nemotron/tier3.json", lambda o: o["thresholds"].update(stop_rule_points=60.0))
    edit_json(root, "feasibility/models/gemma4/tier3.json", lambda o: o["thresholds"].update(stop_rule_points=60.0))
    assert pn.score_numbers(root)["nemotron.claim.stop_rule.leads_count"] == 0


def test_nemotron_a_lead_exactly_at_the_threshold_counts(root: Path) -> None:
    # leads of the aligned soups: math +25 and short QA +50 at 50%, math +25 at 75%
    for rel in ("nemotron/tier3.json", "gemma4/tier3.json"):
        edit_json(root, f"feasibility/models/{rel}", lambda o: o["thresholds"].update(stop_rule_points=25.0))
    assert pn.score_numbers(root)["nemotron.claim.stop_rule.leads_count"] == 3


def test_parity_family_nemotron(root: Path) -> None:
    n = pn.parity_numbers(root)
    assert n["parity.nemotron.layers_checked"] == 3
    assert n["parity.nemotron.specs_checked"] == 8
    assert n["parity.nemotron.tolerance"] == 1e-5


def test_rescore_family_nemotron(root: Path) -> None:
    n = pn.rescore_numbers(root)
    assert n["rescore.nemotron.runs"] == 9
    assert n["rescore.nemotron.code_records"] == 18
    assert n["rescore.nemotron.mismatches"] == 0
    assert n["rescore.nemotron.audit.records_checked"] == 90
    assert n["rescore.nemotron.audit.mismatches"] == 0
    assert n["rescore.nemotron.runs_with_mismatches"] == 0
    assert n["rescore.sandbox_failures_stored_as_wrong.runs"] == 1  # unchanged: the Nemotron runs have none


def test_parity_family(root: Path) -> None:
    n = pn.parity_numbers(root)
    assert n["parity.gemma.layers_checked"] == 3
    assert n["parity.gemma.specs_checked"] == 17
    assert n["parity.gemma.tolerance"] == 1e-5
    assert n["parity.qwen_full.layers_checked"] == 4


def test_rescore_family(root: Path) -> None:
    n = pn.rescore_numbers(root)
    assert n["rescore.qwen.mismatches"] == 0
    assert n["rescore.qwen.closing_before_fix.mismatches"] == 2
    assert n["rescore.qwen.closing_before_fix.runs"] == 1
    assert n["rescore.gemma.runs_with_mismatches"] == 0
    assert n["rescore.sandbox_failures_stored_as_wrong.runs"] == 1


def test_collect_is_flat_numeric_and_unique(root: Path) -> None:
    n = pn.collect(root)
    assert all(isinstance(k, str) and isinstance(v, int | float) and not isinstance(v, bool) for k, v in n.items())
    assert n["gemma.r50.d1.preap.math_correct"] == 3


def test_write_is_deterministic(root: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    out = tmp_path_factory.mktemp("out")
    a, b = out / "a.json", out / "b.json"
    pn.write(root, a)
    pn.write(root, b)
    assert a.read_bytes() == b.read_bytes()
    assert json.loads(a.read_text())["design.items.total"] == 10


# ---- guards ----------------------------------------------------------------------------------------------------


def test_missing_file_is_refused_with_its_name(root: Path) -> None:
    (root / "feasibility/level1.json").unlink()
    with pytest.raises(pn.NumbersError, match=r"feasibility/level1\.json"):
        pn.layer_error_numbers(root)


def test_invalid_json_is_refused_with_its_name(root: Path) -> None:
    (root / "feasibility/level1.json").write_text("{not json")
    with pytest.raises(pn.NumbersError, match=r"feasibility/level1\.json.*not valid JSON"):
        pn.layer_error_numbers(root)


def test_missing_key_is_refused_with_file_and_path(root: Path) -> None:
    edit_json(root, "feasibility/level2.json", lambda o: o.pop("calibration_prompts"))
    with pytest.raises(pn.NumbersError, match=r"level2\.json.*calibration_prompts"):
        pn.design_numbers(root)


def test_stale_summary_is_refused(root: Path) -> None:
    (root / "feasibility/level0.json").write_text('{"a": 2}')
    with pytest.raises(pn.NumbersError, match=r"summary\.json.*feasibility/level0\.json.*changed"):
        pn.weight_numbers(root)


def test_record_count_must_match_design_items(root: Path) -> None:
    path = root / "runs/design/P-REAP/r50/D1/records.math.jsonl"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:3]))
    with pytest.raises(pn.NumbersError, match=r"P-REAP/r50/D1/records\.math\.jsonl.*3 records.*4"):
        pn.score_numbers(root)


def test_record_of_another_arm_is_refused(root: Path) -> None:
    path = root / "runs/design/P-REAP/r50/D1/records.math.jsonl"
    path.write_text(path.read_text().replace('"arm": "P-REAP"', '"arm": "B-zero"', 1))
    with pytest.raises(pn.NumbersError, match=r"records\.math\.jsonl.*arm"):
        pn.score_numbers(root)


def test_record_of_another_draw_is_refused(root: Path) -> None:
    path = root / "runs/gemma4/design/B-zero/r50/D2/records.code.jsonl"
    path.write_text(path.read_text().replace('"draw": 2', '"draw": 1', 1))
    with pytest.raises(pn.NumbersError, match=r"B-zero/r50/D2/records\.code\.jsonl.*draw"):
        pn.score_numbers(root)


def test_record_of_another_family_is_refused(root: Path) -> None:
    path = root / "runs/design/P-REAP/r50/D1/records.code.jsonl"
    path.write_text(path.read_text().replace('"family": "code"', '"family": "math"', 1))
    with pytest.raises(pn.NumbersError, match=r"records\.code\.jsonl.*family"):
        pn.score_numbers(root)


def test_duplicate_item_is_refused(root: Path) -> None:
    path = root / "runs/design/P-REAP/r50/D1/records.math.jsonl"
    path.write_text(path.read_text().replace('"item_id": 101', '"item_id": 100', 1))
    with pytest.raises(pn.NumbersError, match=r"records\.math\.jsonl.*item 100.*twice"):
        pn.score_numbers(root)


def test_score_other_than_0_or_1_is_refused(root: Path) -> None:
    path = root / "runs/design/P-REAP/r50/D1/records.math.jsonl"
    path.write_text(path.read_text().replace('"score": 1', '"score": 0.5', 1))
    with pytest.raises(pn.NumbersError, match=r"records\.math\.jsonl.*score"):
        pn.score_numbers(root)


def test_meta_of_another_run_is_refused(root: Path) -> None:
    edit_json(root, "runs/design/P-REAP/r50/D1/meta.json", lambda o: o.update(rate=75))
    with pytest.raises(pn.NumbersError, match=r"P-REAP/r50/D1/meta\.json.*rate"):
        pn.score_numbers(root)


def test_meta_role_must_be_design(root: Path) -> None:
    edit_json(root, "runs/design/P-REAP/r50/D1/meta.json", lambda o: o.update(role="validation"))
    with pytest.raises(pn.NumbersError, match=r"meta\.json.*role"):
        pn.score_numbers(root)


def test_records_must_agree_with_level2_json(root: Path) -> None:
    edit_json(root, "feasibility/level2.json", lambda o: o["scores"]["P-REAP"]["math"].update(correct=2))
    with pytest.raises(pn.NumbersError, match=r"level2\.json.*P-REAP.*math.*records"):
        pn.score_numbers(root)


def test_records_must_agree_with_level2_closing_scores(root: Path) -> None:
    edit_json(
        root,
        "feasibility/level2.json",
        lambda o: o["closing"]["rates"]["75"]["scores"]["B-soup4-align"]["code"].update(correct=0),
    )
    with pytest.raises(pn.NumbersError, match=r"level2\.json.*B-soup4-align.*code.*records"):
        pn.score_numbers(root)


def test_records_must_agree_with_tier3_json(root: Path) -> None:
    edit_json(
        root,
        "feasibility/models/gemma4/tier3.json",
        lambda o: o["rates"]["50"]["scores"]["P-REAP"]["code"].update(correct=0),
    )
    with pytest.raises(pn.NumbersError, match=r"tier3\.json.*P-REAP.*code.*records"):
        pn.score_numbers(root)


def test_code_records_must_agree_with_rescore(root: Path) -> None:
    # the uncorrected P-REAP records of the study: stored 4, recomputed 25. A record file that still holds the
    # stored value is refused.
    edit_json(
        root,
        "feasibility/models/gemma4/tier3.rescore.json",
        lambda o: o["runs"][0].update(recomputed_correct=o["runs"][0]["recomputed_correct"] + 1),
    )
    with pytest.raises(pn.NumbersError, match=r"tier3\.rescore\.json.*recomputed.*records"):
        pn.score_numbers(root)


def test_qwen_code_records_must_agree_with_rescore(root: Path) -> None:
    edit_json(root, "feasibility/models/qwen-rescore.json", lambda o: o["runs"][0].update(recomputed_correct=99))
    with pytest.raises(pn.NumbersError, match=r"qwen-rescore\.json.*recomputed.*records"):
        pn.score_numbers(root)


def test_design_items_must_agree_between_level2_and_tier3(root: Path) -> None:
    edit_json(root, "feasibility/models/gemma4/tier3.json", lambda o: o["design_items"].update(math=99, total=105))
    with pytest.raises(pn.NumbersError, match=r"design_items.*tier3\.json.*level2\.json"):
        pn.design_numbers(root)


def test_calibration_prompts_must_agree(root: Path) -> None:
    edit_json(root, "feasibility/models/gemma4/tier3.json", lambda o: o.update(calibration_prompts=95))
    with pytest.raises(pn.NumbersError, match=r"calibration_prompts.*tier3\.json.*level2\.json"):
        pn.design_numbers(root)


def test_thresholds_must_agree_between_level2_and_tier3(root: Path) -> None:
    edit_json(root, "feasibility/models/gemma4/tier3.json", lambda o: o["thresholds"].update(resolution_points=4.0))
    with pytest.raises(pn.NumbersError, match=r"resolution_points.*tier3\.json.*level2\.json"):
        pn.design_numbers(root)


def test_pair_of_runs_must_cover_the_same_items(root: Path) -> None:
    path = root / "runs/design/B-zero/r50/D1/records.math.jsonl"
    path.write_text(path.read_text().replace('"item_id": 103', '"item_id": 999', 1))
    # the level2 cross-check passes (same scores), so only the pairing sees the difference
    with pytest.raises(pn.NumbersError, match=r"math records are not on the same items"):
        pn.score_numbers(root)


def test_parity_must_have_passed(root: Path) -> None:
    edit_json(root, "feasibility/models/gemma4/tier3/specs/B-zero.r50.parity.json", lambda o: o.update(passed=False))
    with pytest.raises(pn.NumbersError, match=r"B-zero\.r50\.parity\.json.*did not pass"):
        pn.parity_numbers(root)


def test_parity_layers_must_be_the_same_for_every_spec(root: Path) -> None:
    edit_json(root, "feasibility/models/gemma4/tier3/specs/B-zero.r50.parity.json", lambda o: o["rows"].pop())
    with pytest.raises(pn.NumbersError, match=r"B-zero\.r50\.parity\.json.*2 layers.*3"):
        pn.parity_numbers(root)


def test_parity_tolerance_must_be_the_same_for_every_spec(root: Path) -> None:
    edit_json(
        root, "feasibility/models/gemma4/tier3.D2/specs/B-zero.r50.parity.json", lambda o: o.update(tolerance=1e-4)
    )
    with pytest.raises(pn.NumbersError, match=r"B-zero\.r50\.parity\.json.*tolerance"):
        pn.parity_numbers(root)


def test_facts_sheet_without_the_layer_line_is_refused(root: Path) -> None:
    (root / "feasibility/models/nemotron/facts.md").write_text("# Facts\n\nnothing here\n")
    with pytest.raises(pn.NumbersError, match=r"nemotron/facts\.md.*MoE layers"):
        pn.model_numbers(root)


def test_facts_sheet_must_agree_with_summary_layers(root: Path) -> None:
    (root / "feasibility/models/nemotron/facts.md").write_text("- 22 of 52 layers (layers [1])\n")
    with pytest.raises(pn.NumbersError, match=r"facts\.md.*22.*summary\.json.*23"):
        pn.model_numbers(root)


def test_rescore_log_without_count_line_is_refused(root: Path) -> None:
    (root / "feasibility/level2/logs/audit.closing.rescore_before_fix.out").write_text("nothing\n")
    with pytest.raises(pn.NumbersError, match=r"audit\.closing\.rescore_before_fix\.out.*mismatches found"):
        pn.rescore_numbers(root)


def test_rescore_log_count_must_match_its_mismatch_lines(root: Path) -> None:
    path = root / "feasibility/level2/logs/audit.closing.rescore_before_fix.out"
    path.write_text(path.read_text().replace("2 mismatches found", "5 mismatches found"))
    with pytest.raises(pn.NumbersError, match=r"audit\.closing\.rescore_before_fix\.out.*5.*2"):
        pn.rescore_numbers(root)


def test_a_run_folder_with_no_meta_is_refused(root: Path) -> None:
    (root / "runs/design/P-REAP/r50/D1/meta.json").unlink()
    with pytest.raises(pn.NumbersError, match=r"P-REAP/r50/D1.*meta\.json"):
        pn.score_numbers(root)


def test_a_run_folder_with_a_missing_family_is_refused(root: Path) -> None:
    (root / "runs/design/P-REAP/r50/D1/records.code.jsonl").unlink()
    with pytest.raises(pn.NumbersError, match=r"P-REAP/r50/D1/records\.code\.jsonl"):
        pn.score_numbers(root)


def test_a_record_line_that_is_not_json_is_refused(root: Path) -> None:
    path = root / "runs/design/P-REAP/r50/D1/records.code.jsonl"
    path.write_text("{oops\n" + path.read_text())
    with pytest.raises(pn.NumbersError, match=r"records\.code\.jsonl line 1"):
        pn.score_numbers(root)


def test_merge_refuses_two_families_with_the_same_name() -> None:
    with pytest.raises(pn.NumbersError, match=r"x\.y.*twice"):
        pn.merge({"x.y": 1}, {"x.y": 2})


def test_write_refuses_non_finite_values(tmp_path: Path) -> None:
    with pytest.raises(pn.NumbersError, match=r"bad.*not a finite number"):
        pn.dump({"bad": float("nan")}, tmp_path / "x.json")


# ---- the per-layer series of the pair figure --------------------------------------------------------------------


def test_pair_distributions_give_raw_and_centered_series_per_model(root: Path) -> None:
    series = pn.pair_distributions(root)
    assert sorted(series) == ["gemma", "nemotron", "qwen"]
    assert (
        len(series["qwen"]["raw"]) == 40
        and len(series["gemma"]["centered"]) == 30
        and len(series["nemotron"]["raw"]) == 23
    )
    first = series["gemma"]["raw"][0]
    assert first["layer"] == 0
    assert first["q50"] == pytest.approx(0.003) and first["q95"] == pytest.approx(0.035)
    assert first["p99_9"] == pytest.approx(0.08) and first["max"] == pytest.approx(0.6)
    assert [row["layer"] for row in series["nemotron"]["raw"]][:3] == [1, 3, 5]


def test_pair_distributions_refuse_a_series_that_is_not_ordered(root: Path) -> None:
    def swap(obj: dict) -> None:
        d = obj["pairs"]["layers"][4]["distribution"]
        d["q25"], d["q75"] = d["q75"], d["q25"]

    edit_json(root, "feasibility/models/qwen-full/shared.json", swap)
    with pytest.raises(pn.NumbersError, match=r"qwen-full/shared\.json.*layer 8.*not ordered"):
        pn.pair_distributions(root)


def test_pair_distributions_refuse_a_wrong_layer_count(root: Path) -> None:
    edit_json(root, "feasibility/level2/pairs.json", lambda o: o["layers"].pop())
    with pytest.raises(pn.NumbersError, match=r"level2/pairs\.json.*39 layers.*40"):
        pn.pair_distributions(root)


def test_pair_distributions_refuse_layers_out_of_order(root: Path) -> None:
    edit_json(root, "feasibility/models/qwen-full/shared.json", lambda o: o["pairs"]["layers"][3].update(layer=0))
    with pytest.raises(pn.NumbersError, match=r"qwen-full/shared\.json.*layer numbers"):
        pn.pair_distributions(root)


def test_pair_distributions_refuse_a_stale_summary(root: Path) -> None:
    edit_json(root, "feasibility/models/nemotron/tier2.json", lambda o: o["pairs"]["layers"][0].update(pairs=1))
    with pytest.raises(pn.NumbersError, match=r"summary\.json.*nemotron/tier2\.json.*changed"):
        pn.pair_distributions(root)


# ---- guards that need their own input ---------------------------------------------------------------------------


def test_a_missing_summary_input_is_refused(root: Path) -> None:
    (root / "feasibility/level0.json").unlink()
    with pytest.raises(pn.NumbersError, match=r"summary\.json.*feasibility/level0\.json.*missing"):
        pn.weight_numbers(root)


def test_three_rates_in_tier3_are_refused(root: Path) -> None:
    edit_json(root, "feasibility/models/gemma4/tier3.json", lambda o: o["rates"].update({"25": {"scores": {}}}))
    with pytest.raises(pn.NumbersError, match=r"tier3\.json.*expected two rates"):
        pn.design_numbers(root)


def test_level1_rates_must_be_25_and_50(root: Path) -> None:
    edit_json(root, "feasibility/level1.json", lambda o: o["layers"]["0"]["rates"].pop("25"))
    with pytest.raises(pn.NumbersError, match=r"level1\.json.*expected the rates 25 and 50"):
        pn.layer_error_numbers(root)


def test_level1_layers_must_be_numbered_from_zero(root: Path) -> None:
    edit_json(root, "feasibility/level1.json", lambda o: o["layers"].pop("1"))
    with pytest.raises(pn.NumbersError, match=r"level1\.json.*not numbered 0 to 2"):
        pn.layer_error_numbers(root)


def test_no_run_folder_is_refused(root: Path) -> None:
    shutil.rmtree(root / "runs/design")
    with pytest.raises(pn.NumbersError, match=r"runs/design.*no run folder"):
        pn.score_numbers(root)


def test_an_arm_listed_by_a_summary_without_a_run_is_refused(root: Path) -> None:
    edit_json(
        root,
        "feasibility/level2.json",
        lambda o: o["scores"].update({"B-const": o["scores"]["B-zero"]}),
    )
    with pytest.raises(pn.NumbersError, match=r"level2\.json.*B-const at 50%.*no run folder"):
        pn.score_numbers(root)


def test_an_empty_parity_folder_is_refused(root: Path) -> None:
    for path in (root / "feasibility/models/gemma4/tier3.D2/specs").glob("*.parity.json"):
        path.unlink()
    with pytest.raises(pn.NumbersError, match=r"tier3\.D2/specs.*no parity file"):
        pn.parity_numbers(root)


def test_the_qwen_parity_must_have_passed(root: Path) -> None:
    edit_json(root, "checks/parity.json", lambda o: o.update(passed=False))
    with pytest.raises(pn.NumbersError, match=r"checks/parity\.json.*did not pass"):
        pn.parity_numbers(root)


def test_a_missing_closing_log_is_refused(root: Path) -> None:
    (root / "feasibility/level2/logs/audit.closing.rescore_before_fix.out").unlink()
    with pytest.raises(pn.NumbersError, match=r"audit\.closing\.rescore_before_fix\.out.*not found"):
        pn.rescore_numbers(root)


def test_a_record_line_that_is_not_json_names_the_line_not_the_file_alone(root: Path) -> None:
    path = root / "runs/design/P-REAP/r50/D1/records.math.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join([lines[0], "{oops\n", *lines[1:]]))
    with pytest.raises(pn.NumbersError, match=r"records\.math\.jsonl line 2: not valid JSON"):
        pn.score_numbers(root)


# ---- the no-model baseline -------------------------------------------------------------------------------------


def test_baseline_numbers_count_the_correct_items_of_the_no_model_records(root: Path) -> None:
    n = pn.baseline_numbers(root)
    assert [n[f"baseline.{f}_correct"] for f in pn.FAMILIES] == list(tree.BASELINE_CORRECT)
    assert n["baseline.classification_points"] == 100.0 * 1 / tree.ITEMS["classification"]
    assert n["baseline.math_points"] == 0.0


def test_baseline_is_part_of_the_collected_numbers(root: Path) -> None:
    assert pn.collect(root)["baseline.classification_correct"] == 1


def test_baseline_refuses_a_missing_file(root: Path) -> None:
    (root / tree.BASELINE_DIR / "records.code.jsonl").unlink()
    with pytest.raises(pn.NumbersError, match=r"records\.code\.jsonl"):
        pn.baseline_numbers(root)


def test_baseline_refuses_a_record_of_another_arm(root: Path) -> None:
    path = root / tree.BASELINE_DIR / "records.math.jsonl"
    path.write_text(path.read_text().replace("No-model", "Full", 1))
    with pytest.raises(pn.NumbersError, match="arm"):
        pn.baseline_numbers(root)


def test_baseline_refuses_a_model_answer_in_a_family_that_should_be_empty(root: Path) -> None:
    path = root / tree.BASELINE_DIR / "records.short_qa.jsonl"
    path.write_text(path.read_text().replace('"output": ""', '"output": "an answer"', 1))
    with pytest.raises(pn.NumbersError, match="empty"):
        pn.baseline_numbers(root)


def test_baseline_refuses_two_different_labels_in_classification(root: Path) -> None:
    path = root / tree.BASELINE_DIR / "records.classification.jsonl"
    path.write_text(path.read_text().replace("World", "Sports", 1))
    with pytest.raises(pn.NumbersError, match="one label"):
        pn.baseline_numbers(root)


# ---- Nemotron guards -------------------------------------------------------------------------------------------


def test_nemotron_records_must_agree_with_tier3_json(root: Path) -> None:
    edit_json(
        root,
        "feasibility/models/nemotron/tier3.json",
        lambda o: o["rates"]["50"]["scores"]["B-soup1"]["math"].update(correct=1),
    )
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3\.json.*B-soup1.*math.*records"):
        pn.score_numbers(root)


def test_nemotron_code_records_must_agree_with_rescore(root: Path) -> None:
    edit_json(
        root,
        "feasibility/models/nemotron/tier3.rescore.json",
        lambda o: o["runs"][0].update(recomputed_correct=o["runs"][0]["recomputed_correct"] + 1),
    )
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3\.rescore\.json.*recomputed.*records"):
        pn.score_numbers(root)


def test_nemotron_record_of_another_arm_is_refused(root: Path) -> None:
    path = root / "runs/nemotron/design/B-zero/r50/D1/records.math.jsonl"
    path.write_text(path.read_text().replace('"arm": "B-zero"', '"arm": "B-soup1"', 1))
    with pytest.raises(pn.NumbersError, match=r"nemotron/design/B-zero/r50/D1/records\.math\.jsonl.*arm"):
        pn.score_numbers(root)


def test_nemotron_record_of_another_rate_is_refused(root: Path) -> None:
    path = root / "runs/nemotron/design/B-zero/r75/D1/records.code.jsonl"
    path.write_text(path.read_text().replace('"rate": 75', '"rate": 50', 1))
    with pytest.raises(pn.NumbersError, match=r"nemotron/design/B-zero/r75/D1/records\.code\.jsonl.*rate"):
        pn.score_numbers(root)


def test_nemotron_meta_of_another_draw_is_refused(root: Path) -> None:
    edit_json(root, "runs/nemotron/design/P-REAP/r50/D1/meta.json", lambda o: o.update(draw=2))
    with pytest.raises(pn.NumbersError, match=r"nemotron/design/P-REAP/r50/D1/meta\.json.*draw"):
        pn.score_numbers(root)


def test_nemotron_item_twice_is_refused(root: Path) -> None:
    path = root / "runs/nemotron/design/B-soup4-align/r50/D1/records.math.jsonl"
    path.write_text(path.read_text().replace('"item_id": 101', '"item_id": 100', 1))
    with pytest.raises(pn.NumbersError, match=r"nemotron/design/B-soup4-align.*item 100.*twice"):
        pn.score_numbers(root)


def test_nemotron_score_other_than_0_or_1_is_refused(root: Path) -> None:
    path = root / "runs/nemotron/design/B-zero/r50/D1/records.short_qa.jsonl"
    path.write_text(path.read_text().replace('"score": 1', '"score": 2', 1))
    with pytest.raises(pn.NumbersError, match=r"nemotron/design/B-zero.*score"):
        pn.score_numbers(root)


def test_nemotron_run_that_tier3_json_does_not_list_is_refused(root: Path) -> None:
    edit_json(root, "feasibility/models/nemotron/tier3.json", lambda o: o["rates"]["75"]["scores"].pop("B-soup1"))
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3\.json.*B-soup1.*75%.*not listed"):
        pn.score_numbers(root)


def test_nemotron_second_draw_folder_is_refused(root: Path) -> None:
    shutil.copytree(root / "runs/nemotron/design/B-zero/r50/D1", root / "runs/nemotron/design/B-zero/r50/D2")
    with pytest.raises(pn.NumbersError, match=r"nemotron/design/B-zero/r50/D2.*draw 1 only"):
        pn.score_numbers(root)


def test_nemotron_design_items_must_agree_with_level2(root: Path) -> None:
    edit_json(root, "feasibility/models/nemotron/tier3.json", lambda o: o["design_items"].update(math=99, total=105))
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3\.json.*design_items.*level2\.json"):
        pn.score_numbers(root)


def test_nemotron_thresholds_must_agree_with_level2(root: Path) -> None:
    edit_json(root, "feasibility/models/nemotron/tier3.json", lambda o: o["thresholds"].update(stop_rule_points=9.0))
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3\.json.*stop_rule_points.*9"):
        pn.score_numbers(root)


def test_nemotron_calibration_draw_must_be_the_first(root: Path) -> None:
    edit_json(root, "feasibility/models/nemotron/tier3.json", lambda o: o.update(calibration_draw=2))
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3\.json.*calibration_draw"):
        pn.score_numbers(root)


def test_nemotron_stop_rule_lines_must_agree_with_the_records(root: Path) -> None:
    def tamper(o: dict) -> None:
        o["stop_rule"]["lines"][0]["difference_points"] += 1.0

    edit_json(root, "feasibility/models/nemotron/tier3.json", tamper)
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3\.json.*stop_rule.*B-soup1.*math.*50%"):
        pn.score_numbers(root)


def test_nemotron_pooled_pairs_must_agree_with_the_records(root: Path) -> None:
    edit_json(
        root,
        "feasibility/models/nemotron/tier3.json",
        lambda o: o["rates"]["50"]["pooled"][0].update(only_first=o["rates"]["50"]["pooled"][0]["only_first"] + 1),
    )
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3\.json.*B-zero.*P-REAP.*50%.*only_first"):
        pn.score_numbers(root)


def test_nemotron_parity_must_have_passed(root: Path) -> None:
    edit_json(root, "feasibility/models/nemotron/tier3/specs/B-soup1.r75.parity.json", lambda o: o.update(passed=False))
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3/specs/B-soup1\.r75\.parity\.json.*did not pass"):
        pn.parity_numbers(root)


def test_nemotron_parity_layers_must_be_the_same_for_every_spec(root: Path) -> None:
    edit_json(root, "feasibility/models/nemotron/tier3/specs/B-zero.r50.parity.json", lambda o: o["rows"].pop())
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3/specs/B-zero\.r50\.parity\.json.*2 layers.*3"):
        pn.parity_numbers(root)


def test_nemotron_parity_tolerance_must_be_the_same_for_every_spec(root: Path) -> None:
    edit_json(
        root, "feasibility/models/nemotron/tier3/specs/P-REAP.r75.parity.json", lambda o: o.update(tolerance=1e-4)
    )
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3/specs/P-REAP\.r75\.parity\.json.*tolerance"):
        pn.parity_numbers(root)


def test_an_empty_nemotron_parity_folder_is_refused(root: Path) -> None:
    for path in (root / "feasibility/models/nemotron/tier3/specs").glob("*.parity.json"):
        path.unlink()
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3/specs.*no parity file"):
        pn.parity_numbers(root)


def test_a_nemotron_rescore_with_a_mismatch_counts_the_run(root: Path) -> None:
    edit_json(
        root,
        "feasibility/models/nemotron/tier3.rescore.json",
        lambda o: (o["runs"][0].update(mismatches=[{"item": 1}]), o["totals"].update(mismatches=1)),
    )
    n = pn.rescore_numbers(root)
    assert n["rescore.nemotron.mismatches"] == 1
    assert n["rescore.nemotron.runs_with_mismatches"] == 1
    assert n["rescore.sandbox_failures_stored_as_wrong.runs"] == 2


def test_nemotron_rescore_totals_must_agree_with_its_runs(root: Path) -> None:
    edit_json(root, "feasibility/models/nemotron/tier3.rescore.json", lambda o: o["totals"].update(runs=8))
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3\.rescore\.json.*totals.*8 runs.*9"):
        pn.rescore_numbers(root)


def test_nemotron_audit_log_without_count_line_is_refused(root: Path) -> None:
    (root / tree.NEMOTRON_AUDIT).write_text("nothing\n")
    with pytest.raises(pn.NumbersError, match=r"rescore\.audit\.out.*records checked"):
        pn.rescore_numbers(root)


def test_nemotron_audit_must_cover_every_record_of_every_run(root: Path) -> None:
    path = root / tree.NEMOTRON_AUDIT
    path.write_text(path.read_text().replace("90 records checked", "80 records checked"))
    with pytest.raises(pn.NumbersError, match=r"rescore\.audit\.out.*80.*90"):
        pn.rescore_numbers(root)


def test_a_missing_nemotron_audit_log_is_refused(root: Path) -> None:
    (root / tree.NEMOTRON_AUDIT).unlink()
    with pytest.raises(pn.NumbersError, match=r"rescore\.audit\.out.*not found"):
        pn.rescore_numbers(root)


def test_nemotron_run_without_a_rescore_entry_is_refused(root: Path) -> None:
    def drop(o: dict) -> None:
        o["runs"] = [r for r in o["runs"] if r["run"] != "nemotron/design/B-zero/r50/D1"]
        o["totals"].update(runs=8, code_records=16)

    edit_json(root, "feasibility/models/nemotron/tier3.rescore.json", drop)
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3\.rescore\.json.*no rescore entry.*B-zero/r50/D1"):
        pn.score_numbers(root)


def test_nemotron_calibration_prompts_must_agree_with_level2(root: Path) -> None:
    edit_json(root, "feasibility/models/nemotron/tier3.json", lambda o: o.update(calibration_prompts=95))
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3\.json.*calibration_prompts.*level2\.json"):
        pn.score_numbers(root)


def test_nemotron_rates_must_be_those_of_the_other_models(root: Path) -> None:
    edit_json(root, "feasibility/models/nemotron/tier3.json", lambda o: o["rates"].pop("75"))
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3\.json.*rates"):
        pn.score_numbers(root)


def test_nemotron_stop_rule_must_list_every_reuse_arm_rate_and_family(root: Path) -> None:
    edit_json(root, "feasibility/models/nemotron/tier3.json", lambda o: o["stop_rule"]["lines"].pop())
    with pytest.raises(pn.NumbersError, match=r"nemotron/tier3\.json.*stop_rule lines.*15 found"):
        pn.score_numbers(root)


def test_nemotron_rescore_totals_must_agree_on_records_and_mismatches(root: Path) -> None:
    edit_json(root, "feasibility/models/nemotron/tier3.rescore.json", lambda o: o["totals"].update(code_records=99))
    with pytest.raises(pn.NumbersError, match=r"tier3\.rescore\.json.*99 code records.*18"):
        pn.rescore_numbers(root)
    edit_json(
        root,
        "feasibility/models/nemotron/tier3.rescore.json",
        lambda o: o["totals"].update(code_records=18, mismatches=3),
    )
    with pytest.raises(pn.NumbersError, match=r"tier3\.rescore\.json.*3 mismatches.*0"):
        pn.rescore_numbers(root)
