"""soup_analysis.measures: family score, kept score, primary measure and its two parts (A0.6), by hand."""

import numpy as np
import pytest
from analysis_support import role_data

from soup_analysis import measures
from soup_analysis.data import FormatCounts


def _data():
    # Full: summary 3 of 4 = 75, math 2 of 4 = 50, code 4 of 4 = 100.
    full = {"summary": [1, 1, 1, 0], "math": [1, 1, 0, 0], "code": [1, 1, 1, 1]}
    # Arm A, two builds. Build 1: summary 1/4 = 25, math 2/4 = 50, code 2/4 = 50.
    # Build 2: summary 3/4 = 75, math 1/4 = 25, code 4/4 = 100.
    arm = {
        "summary": [[1, 0, 0, 0], [1, 1, 1, 0]],
        "math": [[1, 1, 0, 0], [1, 0, 0, 0]],
        "code": [[1, 1, 0, 0], [1, 1, 1, 1]],
    }
    return role_data({("Full", 0): full, ("A", 50): arm})


def test_family_score_is_the_share_of_items_from_0_to_100():
    scores = measures.family_scores(np.array([[1, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=np.uint8))
    assert scores.tolist() == [25.0, 75.0, 0.0]


def test_kept_score_is_100_times_arm_over_full_on_the_same_items():
    data = _data()
    kept = measures.kept_scores(data, "A", 50, "summary")
    assert kept == pytest.approx([100 * 25 / 75, 100 * 75 / 75])
    assert measures.kept_scores(data, "A", 50, "math") == pytest.approx([100.0, 50.0])
    assert measures.kept_scores(data, "A", 50, "code") == pytest.approx([50.0, 100.0])


def test_primary_measure_is_the_mean_of_the_three_kept_scores_for_one_build():
    data = _data()
    per_build = measures.primary_per_build(data, "A", 50)
    assert per_build == pytest.approx([(100 / 3 + 100 + 50) / 3, (100 + 50 + 100) / 3])
    assert measures.primary_measure(data, "A", 50) == pytest.approx(np.mean(per_build))


def test_primary_measure_is_a_mean_of_ratios_not_a_ratio_of_means():
    # Full: summary 100, math 25, code 50. Arm: 50, 25, 0. Kept: 50, 100, 0. Mean of ratios: 50.
    # A ratio of means would give (50 + 25 + 0) / (100 + 25 + 50) = 42.86.
    data = role_data(
        {
            ("Full", 0): {"summary": [1, 1, 1, 1], "math": [1, 0, 0, 0], "code": [1, 1, 0, 0]},
            ("A", 50): {"summary": [[1, 1, 0, 0]], "math": [[1, 0, 0, 0]], "code": [[0, 0, 0, 0]]},
        }
    )
    assert measures.primary_per_build(data, "A", 50) == pytest.approx([50.0])


def test_two_parts_of_the_primary_measure():
    data = _data()
    parts = measures.parts_per_build(data, "A", 50)
    assert parts["not_sampled"] == pytest.approx([100 / 3, 100.0])
    assert parts["sampled"] == pytest.approx([(100 + 50) / 2, (50 + 100) / 2])
    per_build = measures.primary_per_build(data, "A", 50)
    assert (2 * parts["sampled"] + parts["not_sampled"]) / 3 == pytest.approx(per_build)


def test_full_score_of_zero_on_the_items_is_an_error_not_a_division():
    data = role_data(
        {
            ("Full", 0): {"summary": [0, 0], "math": [1, 0], "code": [1, 0]},
            ("A", 50): {"summary": [[1, 0]], "math": [[1, 0]], "code": [[1, 0]]},
        }
    )
    with pytest.raises(ValueError, match="Full score of zero"):
        measures.kept_scores(data, "A", 50, "summary")


def test_baseline_arms_with_one_build_work_and_full_kept_score_is_100():
    data = _data()
    assert measures.primary_per_build(data, "Full", 0) == pytest.approx([100.0])


def test_arm_rows_show_every_family_with_scores_and_kept_scores():
    data = _data()
    rows = measures.arm_rows(data, "A", 50, ("summary", "math", "code"))
    assert [r["family"] for r in rows] == ["summary", "math", "code"]
    summary = rows[0]
    assert summary["score_by_build"] == [25.0, 75.0]
    assert summary["score"] == 50.0
    assert summary["kept_by_build"] == pytest.approx([100 / 3, 100.0])
    assert summary["kept"] == pytest.approx((100 / 3 + 100.0) / 2)
    assert summary["full_score"] == 75.0


def test_format_failure_rows_sum_over_draws_per_arm_rate_and_family():
    counts = {
        ("A", 50, 1, "math"): FormatCounts(4, {"empty": 1, "cut": 0, "repeat": 0, "unparseable": 2}, 3, 0, 1),
        ("A", 50, 2, "math"): FormatCounts(4, {"empty": 0, "cut": 1, "repeat": 0, "unparseable": 0}, 1, 1, 0),
    }
    data = _data()
    data.format_counts = counts
    rows = measures.format_failure_rows(data)
    assert rows == [
        {
            "arm": "A",
            "rate": 50,
            "family": "math",
            "n_builds": 2,
            "n_items": 8,
            "empty": 1,
            "cut": 1,
            "repeat": 0,
            "unparseable": 2,
            "any": 4,
            "cut_or_repeat_scored_correct": 1,
            "empty_or_unparseable_scored_correct": 1,
        }
    ]
