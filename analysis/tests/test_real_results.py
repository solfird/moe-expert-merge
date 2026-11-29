"""The numbers of the real result files against the values that the protocol amendments quote (A0.21 to A0.34).

These values are typed here, from `PROTOCOL.md`, as an independent pin: the amendments were written from the study's own
summary files, `paper_numbers.py` reads the record files. A disagreement means one of the two readings is wrong.
Skipped when the result files (the records under `runs/` are not committed) are not on this machine.
"""

import paper_numbers as pn
import pytest

pytestmark = pytest.mark.skipif(
    not (pn.DATA / "runs" / "gemma4").is_dir(), reason="result files are not on this machine"
)

FAM = ("math", "code", "short_qa", "classification")


@pytest.fixture(scope="module")
def n() -> dict[str, float]:
    return pn.collect(pn.DATA)


def cells(n: dict[str, float], prefix: str) -> tuple[int, ...]:
    return tuple(int(n[f"{prefix}.{f}_correct"]) for f in FAM)


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [  # A0.24: Level 2 at 50% removed
        ("qwen.full", (98, 41, 37, 41)),
        ("qwen.r50.preap", (97, 39, 32, 40)),
        ("qwen.r50.bzero", (97, 40, 34, 42)),
        ("qwen.r50.bconst", (94, 39, 34, 43)),
        ("qwen.r50.s1avg", (98, 39, 32, 41)),
        ("qwen.r50.s1rep", (98, 39, 32, 41)),
        # A0.25: the extension
        ("qwen.r50.bsoup1", (96, 39, 35, 43)),
        ("qwen.r50.bsoup4", (95, 40, 32, 41)),
        ("qwen.r75.preap", (94, 30, 28, 40)),
        ("qwen.r75.bzero", (91, 30, 26, 31)),
        ("qwen.r75.bsoup4", (92, 27, 26, 31)),
        # A0.27: the closing round
        ("qwen.r50.bsoup4align", (95, 40, 33, 41)),
        ("qwen.r50.bsoup4ties", (0, 0, 0, 0)),
        ("qwen.r75.bsoup4align", (93, 27, 26, 33)),
        ("qwen.r75.bsoup4ties", (2, 0, 0, 0)),
        # A0.33 and A0.34: Gemma 4, first draw (P-REAP code corrected to 25)
        ("gemma.r50.d1.s1avg", (89, 25, 9, 39)),
        ("gemma.r50.d1.bzero", (88, 23, 4, 31)),
        ("gemma.r50.d1.preap", (87, 25, 15, 39)),
        ("gemma.r50.d1.s1zero", (90, 22, 10, 39)),
        ("gemma.r50.d1.s1rep", (1, 0, 0, 0)),
        # A0.34: aligned soups against answer nothing, two draws
        ("gemma.r50.d1.bsoup4align", (92, 26, 20, 40)),
        ("gemma.r50.d2.bsoup4align", (95, 22, 5, 40)),
        ("gemma.r50.d2.bzero", (92, 24, 1, 38)),
        ("gemma.r75.d1.bsoup4align", (11, 0, 0, 16)),
        ("gemma.r75.d2.bsoup4align", (10, 0, 0, 2)),
        ("gemma.r75.d1.bzero", (1, 0, 0, 2)),
        ("gemma.r75.d2.bzero", (0, 0, 0, 2)),
        # A0.37: Nemotron, one draw, correct items of 100 / 50 / 50 / 50
        ("nemotron.full", (99, 40, 43, 38)),
        ("nemotron.r50.preap", (91, 27, 39, 39)),
        ("nemotron.r50.bzero", (87, 29, 36, 40)),
        ("nemotron.r50.bsoup1", (86, 30, 36, 40)),
        ("nemotron.r50.bsoup4align", (92, 28, 37, 39)),
        ("nemotron.r75.preap", (64, 9, 28, 27)),
        ("nemotron.r75.bzero", (59, 11, 24, 24)),
        ("nemotron.r75.bsoup1", (58, 10, 24, 24)),
        ("nemotron.r75.bsoup4align", (66, 11, 27, 26)),
    ],
)
def test_correct_items_of_each_cell(n: dict[str, float], prefix: str, expected: tuple[int, ...]) -> None:
    assert cells(n, prefix) == expected


@pytest.mark.parametrize(
    ("pair", "differ", "first"),
    [
        ("qwen.r50.pair.bzero_vs_preap", 9, 7),  # A0.24
        ("qwen.r50.pair.bsoup1_vs_bzero", 6, 3),  # A0.25
        ("qwen.r50.pair.bsoup4_vs_bzero", 7, 1),
        ("qwen.r75.pair.bzero_vs_preap", 30, 8),  # 22 for P-REAP
        ("qwen.r75.pair.bsoup4_vs_bzero", 12, 5),
        ("qwen.r50.pair.bsoup4align_vs_bzero", 6, 1),  # A0.27
        ("qwen.r75.pair.bsoup4align_vs_bzero", 11, 6),
    ],
)
def test_paired_counts_of_the_qwen_runs(n: dict[str, float], pair: str, differ: int, first: int) -> None:
    assert (n[f"{pair}.differ"], n[f"{pair}.only_first"]) == (differ, first)


def test_a034_leads_and_noise(n: dict[str, float]) -> None:
    assert n["gemma.r50.d1.pair.bsoup4align_vs_bzero.short_qa_points"] == 32.0
    assert n["gemma.r50.d2.pair.bsoup4align_vs_bzero.short_qa_points"] == 8.0
    assert n["gemma.r75.d1.pair.bsoup4align_vs_bzero.math_points"] == 10.0
    assert n["gemma.r75.d2.pair.bsoup4align_vs_bzero.math_points"] == 10.0
    assert (n["gemma.r50.lead_holds.short_qa"], n["gemma.r75.lead_holds.math"]) == (1, 1)
    assert (n["gemma.r50.lead_holds.classification"], n["gemma.r75.lead_holds.classification"]) == (0, 0)
    # S1-avg against S1-zero: -1, +6, -2, 0 (A0.34)
    assert [n[f"gemma.r50.d1.pair.s1avg_vs_s1zero.{f}_points"] for f in FAM] == [-1.0, 6.0, -2.0, 0.0]
    assert n["gemma.draw_noise.bzero.max_points"] == 14.0  # A0.34: B-zero, classification, 50% removed


def test_summary_values_of_a028_to_a031(n: dict[str, float]) -> None:
    assert n["pairs.qwen.raw.total"] == 1_305_600
    assert (n["pairs.qwen.raw.ge05_count"], n["pairs.qwen.raw.ge02_count"], n["pairs.qwen.raw.ge01_count"]) == (
        1,
        599,
        5547,
    )
    assert (n["pairs.gemma.raw.ge05_count"], n["pairs.gemma.raw.ge02_count"]) == (61, 66_400)
    assert n["pairs.gemma.centered.ge05_count"] == 39 and n["pairs.gemma.centered.ge05_layers"] == 2
    assert n["pairs.nemotron.raw.ge02_count"] == 0 and n["pairs.nemotron.raw.ge01_count"] == 11
    assert n["selection.qwen.s1avg.members"] == 129
    assert round(100 * n["selection.gemma.s1avg.new_row_share"], 2) == 95.87
    assert round(n["layer_error.qwen.r50.bzero"], 3) == 0.285 and round(n["layer_error.qwen.r50.preap"], 3) == 0.427


def test_the_rescores_of_a027_and_a034(n: dict[str, float]) -> None:
    assert n["rescore.qwen.mismatches"] == 0
    assert (n["rescore.gemma.preap.r50.d1.stored_correct"], n["rescore.gemma.preap.r50.d1.recomputed_correct"]) == (
        4,
        25,
    )
    assert n["rescore.gemma.mismatches_found"] == 21
    assert n["rescore.qwen.closing_before_fix.mismatches"] == 27


def test_a037_stop_rule_and_pooled_pairs_of_nemotron(n: dict[str, float]) -> None:
    """A0.37: no reuse arm is 8 points ahead of B-zero; the largest lead is B-soup4-align, math, 75% removed, +7."""
    assert n["nemotron.claim.stop_rule.largest_lead_points"] == 7.0
    assert n["nemotron.claim.stop_rule.leads_count"] == 0
    assert n["nemotron.r75.pair.bsoup4align_vs_bzero.math_points"] == 7.0
    # tier3.json, pooled pairs of 250 items: B-zero against P-REAP 10 and 14, B-soup1 against B-zero 1 and 1
    assert (n["nemotron.r50.pair.bzero_vs_preap.only_first"], n["nemotron.r50.pair.bzero_vs_preap.only_second"]) == (
        10,
        14,
    )
    assert (n["nemotron.r50.pair.bsoup1_vs_bzero.only_first"], n["nemotron.r50.pair.bsoup1_vs_bzero.only_second"]) == (
        1,
        1,
    )
    # A0.37: B-soup1 within 2 points of B-zero in every family, at both rates
    assert max(abs(n[f"nemotron.r{r}.pair.bsoup1_vs_bzero.{f}_points"]) for r in (50, 75) for f in FAM) == 2.0


def test_the_nemotron_rescores_of_a037(n: dict[str, float]) -> None:
    """tier3.rescore.json: 9 runs, 0 mismatches; the second rescore: 2,250 records, 0 mismatches."""
    assert (n["rescore.nemotron.runs"], n["rescore.nemotron.mismatches"]) == (9, 0)
    assert (n["rescore.nemotron.audit.records_checked"], n["rescore.nemotron.audit.mismatches"]) == (2250, 0)
    assert (n["parity.nemotron.specs_checked"], n["parity.nemotron.layers_checked"]) == (8, 3)


def test_the_merged_soup_is_within_six_points_of_the_zero_expert(n: dict[str, float]) -> None:
    """A0.34: (-1, +6, -2, 0) between S1-avg and S1-zero; the draft says within 6 points in every family."""
    assert n["gemma.r50.claim.s1avg_vs_s1zero.max_abs_points"] == 6.0


def test_the_no_model_baseline_of_the_design_items(n: dict[str, float]) -> None:
    """Math 0 of 100, code 0 of 50, short QA 0 of 50, classification 11 of 50 (one label)."""
    assert cells(n, "baseline") == (0, 0, 0, 11)
