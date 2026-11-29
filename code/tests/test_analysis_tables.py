"""soup_analysis.tables: every table and count of the report, computed from the loaded role, nothing typed."""

import json

import numpy as np
import pytest
from analysis_support import level_data, role_data, study_data

from soup_analysis import inference, measures, selection, tables
from soup_analysis.data import FormatCounts
from soup_analysis.schema import FAMILIES

FAST = {"n_boot": 200}


@pytest.fixture(scope="module")
def data():
    d = study_data(1, boost={"S4-avg": 0.1})
    d.format_counts = {
        ("S4-avg", 50, 1, "math"): FormatCounts(30, {"empty": 1, "cut": 2, "repeat": 0, "unparseable": 0}, 3, 1, 0),
        ("S4-avg", 50, 2, "math"): FormatCounts(30, {"empty": 0, "cut": 0, "repeat": 1, "unparseable": 0}, 1, 0, 0),
    }
    d.identity_differences = dict.fromkeys(FAMILIES, 0)
    return d


@pytest.fixture(scope="module")
def built(data):
    return tables.build_tables(data, **FAST)


def test_the_json_is_plain_json_with_no_nan_and_is_deterministic(data, built):
    text = json.dumps(built, sort_keys=True, allow_nan=False)
    again = json.dumps(tables.build_tables(data, **FAST), sort_keys=True, allow_nan=False)
    assert text == again
    assert tables.render_markdown(built) == tables.render_markdown(tables.build_tables(data, **FAST))


def test_header_records_the_role_settings_and_item_counts(built):
    assert built["role"] == "validation"
    assert built["settings"] == {"n_boot": 200, "seed": 0, "protocol_settings": False}
    assert built["n_items"] == {"summary": 20, "math": 30, "code": 25, "short_qa": 15, "classification": 15}
    assert tables.build_tables(study_data(1), n_boot=10_000)["settings"]["protocol_settings"] is True


def test_baselines_table_has_full_identity_p_random_with_five_seeds_and_no_model(data, built):
    base = built["baselines"]
    assert set(base) == {"Full", "Identity", "P-random", "No-model"}
    for name in ("Full", "Identity", "No-model"):
        assert base[name]["rate"] == 0
    full_math = next(r for r in base["Full"]["families"] if r["family"] == "math")
    assert full_math["score"] == pytest.approx(measures.family_scores(data.arm("Full", 0)["math"])[0])
    assert base["Identity"]["differing_outputs_vs_full"] == dict.fromkeys(FAMILIES, 0)
    assert base["No-model"]["primary"]["value"] == 0.0
    assert set(base["P-random"]) == {"25", "50"}
    for rate in ("25", "50"):
        seeds = base["P-random"][rate]["seeds"]
        assert [s["seed"] for s in seeds] == [1, 2, 3, 4, 5]
        assert [s["primary"] for s in seeds] == pytest.approx(
            measures.primary_per_build(data, "P-random", int(rate)).tolist()
        )
        assert base["P-random"][rate]["primary"]["value"] == pytest.approx(
            measures.primary_measure(data, "P-random", int(rate))
        )


def test_arm_rows_cover_every_family_with_scores_kept_scores_and_intervals(data, built):
    row = next(r for r in built["arms"] if r["arm"] == "S4-avg" and r["rate"] == 50)
    assert [f["family"] for f in row["families"]] == list(FAMILIES)
    math = next(f for f in row["families"] if f["family"] == "math")
    scores = measures.family_scores(data.arm("S4-avg", 50)["math"])
    assert math["score"] == pytest.approx(scores.mean())
    assert math["score_by_build"] == pytest.approx(scores.tolist())
    assert math["kept"] == pytest.approx(measures.kept_scores(data, "S4-avg", 50, "math").mean())
    lo, hi = math["score_ci95"]
    assert lo <= math["score"] <= hi
    assert row["primary"]["value"] == pytest.approx(measures.primary_measure(data, "S4-avg", 50))
    assert len(row["primary"]["by_build"]) == 5
    assert set(row["parts"]) == {"sampled", "not_sampled"}
    assert row["parts"]["not_sampled"] == pytest.approx(
        measures.parts_per_build(data, "S4-avg", 50)["not_sampled"].mean()
    )


def test_arm_rows_exclude_the_baselines_and_list_every_arm_at_every_rate_in_plan_order(built):
    keys = [(r["arm"], r["rate"]) for r in built["arms"]]
    assert ("Full", 0) not in keys and ("P-random", 50) in keys
    assert keys[0] == ("P-random", 25) and keys[1] == ("P-random", 50)
    assert len(keys) == len(set(keys)) == 14 * 2


def test_secondary_families_are_shown_and_flagged_outside_the_primary_measure(built):
    row = next(r for r in built["arms"] if r["arm"] == "S4-avg" and r["rate"] == 50)
    by_family = {f["family"]: f for f in row["families"]}
    assert by_family["short_qa"]["in_primary"] is False and by_family["classification"]["in_primary"] is False
    assert all(by_family[f]["in_primary"] for f in ("summary", "math", "code"))


def test_pairwise_comparisons_are_the_named_pairs_first_minus_second(data, built):
    names = {c["name"] for c in built["comparisons"]}
    expected = {
        "S1-avg against S1-rep",
        "S4-avg against S4-rep",
        "S4-avg against S4-rand",
        "M-fold against P-REAP",
        "B-const against B-zero",
        "B-soup1 against B-const",
        "B-soup4 against B-const",
        "B-soup4 against S4-avg",
        "P-HOPE against P-REAP",
        "S1-avg against P-REAP",
    }
    assert expected <= names
    c = next(x for x in built["comparisons"] if x["name"] == "S4-avg against S4-rep" and x["rate"] == 50)
    direct = inference.compare(data, 50, "S4-avg", "S4-rep", n_boot=200)
    assert c["first"] == "S4-avg" and c["second"] == "S4-rep"
    assert c["delta"] == pytest.approx(direct.delta)
    assert c["ci95"] == pytest.approx(list(direct.ci95))
    assert c["lower_bound_95"] == pytest.approx(direct.lower_bound_95)
    assert c["draws"]["n_ahead"] == direct.n_ahead
    assert len(c["draws"]["values"]) == 5 and "min" in c["draws"] and "max" in c["draws"]
    assert c["permutation"] is None  # no gate outside the test role


def test_builds_ahead_counts_are_listed_as_k_of_five_with_their_own_fields(built):
    row = next(x for x in built["builds_ahead"] if x["name"] == "S4-avg against S4-rep" and x["rate"] == 50)
    comparison = next(x for x in built["comparisons"] if x["name"] == "S4-avg against S4-rep" and x["rate"] == 50)
    assert row["n_ahead"] == comparison["draws"]["n_ahead"] and row["of"] == 5
    assert "of 5" in tables.render_markdown(built)


def test_a_pair_with_an_arm_missing_is_listed_as_skipped_not_dropped_silently():
    d = study_data(2, arms=("P-REAP", "P-HOPE", "S1-avg", "S4-avg"))
    built = tables.build_tables(d, **FAST)
    skipped = {(s["name"], s["rate"]) for s in built["skipped_comparisons"]}
    assert ("S4-avg against S4-rep", 50) in skipped
    reason = next(s for s in built["skipped_comparisons"] if s["name"] == "M-fold against P-REAP")["reason"]
    assert "M-fold" in reason
    assert all(c["name"] != "M-fold against P-REAP" for c in built["comparisons"])


def test_format_failures_are_counted_per_arm_rate_and_family(built):
    rows = [r for r in built["format_failures"] if r["arm"] == "S4-avg" and r["rate"] == 50 and r["family"] == "math"]
    assert rows == [
        {
            "arm": "S4-avg",
            "rate": 50,
            "family": "math",
            "n_builds": 2,
            "n_items": 60,
            "empty": 1,
            "cut": 2,
            "repeat": 1,
            "unparseable": 0,
            "any": 4,
            "cut_or_repeat_scored_correct": 1,
            "empty_or_unparseable_scored_correct": 0,
        }
    ]


def test_full_zero_resamples_are_reported_for_every_interval(built):
    assert all("n_full_zero" in c for c in built["comparisons"])
    assert all("n_full_zero" in r for r in built["arms"])


def test_markdown_is_generated_from_the_json_and_shows_every_section(built):
    md = tables.render_markdown(built)
    for heading in (
        "## Baselines",
        "## Scores by family",
        "## Kept scores by family",
        "## Primary measure",
        "## Pairwise comparisons",
        "## Format failures",
    ):
        assert heading in md, heading
    row = next(r for r in built["arms"] if r["arm"] == "S4-avg" and r["rate"] == 50)
    assert f"{row['primary']['value']:.2f}" in md
    c = next(x for x in built["comparisons"] if x["name"] == "S4-avg against S4-rep" and x["rate"] == 50)
    assert f"{c['delta']:.2f}" in md and f"{c['lower_bound_95']:.2f}" in md


def test_markdown_flags_settings_that_are_not_the_protocol_ones(data):
    md = tables.render_markdown(tables.build_tables(data, **FAST))
    assert "NOT PROTOCOL SETTINGS" in md
    full = tables.build_tables(study_data(1), n_boot=10_000)
    assert "NOT PROTOCOL SETTINGS" not in tables.render_markdown(full)


def test_validation_tables_carry_the_selection_with_its_eligible_list_and_no_gate(data):
    chosen = selection.select_arms(data)
    built = tables.build_tables(data, selection=chosen, **FAST)
    assert built["selection"]["rates"]["50"]["soup_arm"] == chosen.rates[50].soup_arm
    assert built["selection"]["eligible_soup_arms"] == list(chosen.eligible_soup_arms)
    assert "S1-rep" not in built["selection"]["rates"]["50"]["soup_values"]
    assert "gate" not in built


def test_tables_of_the_test_role_include_the_gate_from_the_selection():
    test = study_data(3, role="test", boost={"S4-avg": 0.2})
    from soup_analysis.schema import ELIGIBLE_SOUP_ARMS
    from soup_analysis.selection import RateSelection, Selection

    chosen = Selection(
        "validation",
        {r: RateSelection(r, "S4-avg", "P-REAP", {"S4-avg": 1.0}, {"P-REAP": 1.0}) for r in (50, 25)},
        "0" * 64,
        0,
        ELIGIBLE_SOUP_ARMS,
    )
    built = tables.build_tables(test, selection=chosen, n_perm=499, **FAST)
    gate = built["gate"]
    assert gate["order"] == [50, 25] and gate["rates"][0]["state"] in (
        "at least 2 points",
        "positive",
        "not supported by this design",
    )
    first = gate["rates"][0]
    assert isinstance(first["permutation_passed"], bool) and isinstance(first["ahead_on_all_builds"], bool)
    assert first["passed"] == (first["permutation_passed"] and first["ahead_on_all_builds"])
    assert first["n_builds_ahead"] == first["comparison"]["draws"]["n_ahead"] and first["n_builds"] == 5
    attribution = first["attribution"]
    assert attribution["control"] == "S4-rep" and isinstance(attribution["interval_excludes_zero"], bool)
    assert attribution["comparison"]["first"] == "S4-avg" and attribution["comparison"]["second"] == "S4-rep"
    assert attribution["comparison"]["permutation"] is None
    assert built["comparisons"] and all(c["permutation"] is None for c in built["comparisons"])
    md = tables.render_markdown(built)
    assert "## Gate" in md and "### Attribution" in md and "S4-rep" in md
    assert "Permutation test" in md and "Ahead on all five builds" in md


def test_the_markdown_gate_row_puts_each_condition_in_its_own_column():
    comparison = {"delta": 3.0, "ci95": [1.0, 5.0], "lower_bound_95": 1.5, "permutation": {"p_value": 0.01}}
    gate = {
        "alpha": 0.05,
        "note": "note",
        "rates": [
            {
                "rate": 50,
                "soup_arm": "S4-avg",
                "pruning_arm": "P-REAP",
                "tested": True,
                "permutation_passed": True,
                "ahead_on_all_builds": False,
                "n_builds_ahead": 4,
                "n_builds": 5,
                "passed": False,
                "state": "not supported by this design",
                "comparison": comparison,
                "attribution": None,
            }
        ],
    }
    row = next(line for line in tables._render_gate(gate).splitlines() if line.startswith("| 50 "))
    assert "| 0.0100 | yes | 4 of 5 | no | 1.50 | not supported by this design (gate passed: no) |" in row


def test_the_markdown_gate_table_shows_both_conditions_and_the_attribution_for_a_failed_rate():
    test = study_data(3, role="test")
    from soup_analysis.schema import ELIGIBLE_SOUP_ARMS
    from soup_analysis.selection import RateSelection, Selection

    chosen = Selection(
        "validation",
        {r: RateSelection(r, "S1-avg", "P-HOPE", {"S1-avg": 1.0}, {"P-HOPE": 1.0}) for r in (50, 25)},
        "0" * 64,
        0,
        ELIGIBLE_SOUP_ARMS,
    )
    built = tables.build_tables(test, selection=chosen, n_perm=99, **FAST)
    md = tables.render_markdown(built)
    gate_section = md.split("## Gate")[1]
    assert "not tested" in gate_section or "S1-avg" in gate_section
    assert built["gate"]["rates"][0]["attribution"]["control"] == "S1-rep"


def test_the_test_role_needs_a_selection_and_the_validation_role_does_not_run_a_gate():
    with pytest.raises(ValueError, match="selection"):
        tables.build_tables(study_data(3, role="test"), **FAST)


def test_primary_table_lists_five_builds_and_the_mean_per_arm_and_rate(built):
    md = tables.render_markdown(built)
    section = md.split("## Primary measure")[1].split("## ")[0]
    assert "D1" in section and "D5" in section and "S4-avg" in section
    assert "[" in section  # intervals


def test_tiny_hand_computed_study_tables():
    data = level_data({("S4-avg", 50): [0.8, 0.6, 0.4, 0.6, 0.6], ("P-REAP", 50): 0.5})
    built = tables.build_tables(data, n_boot=50, families=("summary", "math", "code"))
    row = next(r for r in built["arms"] if r["arm"] == "S4-avg")
    assert row["primary"]["by_build"] == pytest.approx([80.0, 60.0, 40.0, 60.0, 60.0])
    assert row["primary"]["value"] == pytest.approx(60.0)
    comparison = built["comparisons"] if built["comparisons"] else []
    assert comparison == []  # no named pair has both arms here
    np.testing.assert_allclose(role_data({("Full", 0): {"math": [1]}}).full("math"), [1])
