"""soup_analysis.simulation: the whole procedure (selection, then the fixed-order gate) on simulated studies."""

import json
from pathlib import Path

import numpy as np
import pytest

from soup_analysis import gate, measures, selection, simulation
from soup_analysis.schema import ELIGIBLE_SOUP_ARMS
from soup_analysis.simulation import SimConfig

MANIFEST = Path(__file__).resolve().parents[2] / "measurements" / "items" / "MANIFEST.json"
SMALL_SIZES = {"validation": {"summary": 30, "math": 50, "code": 40}, "test": {"summary": 40, "math": 80, "code": 60}}


def config(**overrides):
    base = {
        "n_sims": 40,
        "seed": 7,
        "n_perm": 199,
        "n_boot": 100,
        "sizes": SMALL_SIZES,
    }
    base.update(overrides)
    return SimConfig.from_dict(base)


# ---- configuration -----------------------------------------------------------------------------------------------


def test_sizes_come_from_the_manifest_counts_of_the_committed_items():
    sizes = simulation.sizes_from_manifest(MANIFEST)
    assert sizes == {
        "validation": {"summary": 100, "math": 200, "code": 150},
        "test": {"summary": 150, "math": 400, "code": 250},
    }


def test_defaults_are_the_protocol_procedure_and_flagged_as_placeholders():
    c = SimConfig.from_dict({"sizes": SMALL_SIZES})
    assert c.n_perm == 10_000 and c.n_boot == 10_000 and c.effect_points == 2.0 and c.placeholder is True
    assert "S4-avg" in c.soup_arms and set(c.pruning_arms) == {"P-freq", "P-REAP", "P-HOPE"}
    assert c.effect_arm in c.soup_arms and set(c.effect_rates) == {25, 50}


def test_config_round_trips_through_json(tmp_path):
    c = config(item_corr=0.9, build_sd=1.5)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c.to_dict()))
    assert SimConfig.from_json(path) == c


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"effect_arm": "P-REAP"}, "eligible"),
        ({"effect_arm": "S4-rep"}, "eligible"),
        ({"soup_arms": ("S1-avg", "S4-avg", "S4-rep")}, "control S1-rep"),
        ({"effect_arm": "S9-none"}, "effect_arm"),
        ({"item_corr": 1.0}, "item_corr"),
        ({"item_corr": -0.1}, "item_corr"),
        ({"build_corr": 1.5}, "build_corr"),
        ({"build_sd": -1.0}, "build_sd"),
        ({"n_sims": 0}, "n_sims"),
        ({"full_prob": {"summary": 0.0, "math": 0.5, "code": 0.5}}, "full_prob"),
        (
            {
                "base_prob": {
                    "25": {"summary": 0.5, "math": 0.5, "code": 1.2},
                    "50": {"summary": 0.5, "math": 0.5, "code": 0.5},
                }
            },
            "base_prob",
        ),
    ],
)
def test_bad_parameters_are_refused(override, message):
    with pytest.raises(ValueError, match=message):
        config(**override)


# ---- the generated data --------------------------------------------------------------------------


BIG = {
    "validation": {"summary": 4000, "math": 4000, "code": 4000},
    "test": {"summary": 4000, "math": 4000, "code": 4000},
}


def draw(c: SimConfig, effect: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    return simulation.simulate_study_data(c, effect_points=effect, rng=rng)


def test_data_has_validation_and_test_roles_with_every_arm_at_both_rates_and_full():
    c = config()
    validation, test = draw(c, 0.0)
    assert validation.role == "validation" and test.role == "test"
    for data, sizes in ((validation, SMALL_SIZES["validation"]), (test, SMALL_SIZES["test"])):
        assert data.has("Full", 0) and data.n_builds("Full", 0) == 1
        for arm in (*c.soup_arms, *c.pruning_arms):
            for rate in (25, 50):
                assert data.n_builds(arm, rate) == 5
        assert {f: data.n_items(f) for f in ("summary", "math", "code")} == sizes


def test_marginal_success_rates_follow_the_parameters():
    c = config(
        sizes=BIG,
        build_sd=0.0,
        full_prob={"summary": 0.8, "math": 0.7, "code": 0.5},
        base_prob={
            "25": {"summary": 0.7, "math": 0.6, "code": 0.4},
            "50": {"summary": 0.6, "math": 0.5, "code": 0.3},
        },
    )
    validation, _ = draw(c, 0.0)
    for family, want in {"summary": 0.8, "math": 0.7, "code": 0.5}.items():
        assert validation.full(family).mean() == pytest.approx(want, abs=0.03)
    for rate, want in {
        25: {"summary": 0.7, "math": 0.6, "code": 0.4},
        50: {"summary": 0.6, "math": 0.5, "code": 0.3},
    }.items():
        for family, p in want.items():
            assert validation.arm("P-REAP", rate)[family].mean() == pytest.approx(p, abs=0.015)


def test_a_true_difference_of_two_points_of_the_primary_measure_for_the_effect_arm():
    c = config(sizes=BIG, build_sd=0.0, effect_arm="S4-avg")
    validation, _ = draw(c, 2.0)
    gap = np.mean(
        measures.primary_per_build(validation, "S4-avg", 50) - measures.primary_per_build(validation, "P-REAP", 50)
    )
    assert gap == pytest.approx(2.0, abs=0.5)
    other = np.mean(
        measures.primary_per_build(validation, "S4-sal", 50) - measures.primary_per_build(validation, "P-REAP", 50)
    )
    assert other == pytest.approx(0.0, abs=0.5)
    null_validation, _ = draw(c, 0.0)
    null_gap = np.mean(
        measures.primary_per_build(null_validation, "S4-avg", 50)
        - measures.primary_per_build(null_validation, "P-REAP", 50)
    )
    assert null_gap == pytest.approx(0.0, abs=0.5)


def test_the_effect_applies_at_the_listed_rates_only():
    c = config(sizes=BIG, build_sd=0.0, effect_rates=(50,))
    validation, _ = draw(c, 4.0)
    at50 = np.mean(
        measures.primary_per_build(validation, "S4-avg", 50) - measures.primary_per_build(validation, "P-REAP", 50)
    )
    at25 = np.mean(
        measures.primary_per_build(validation, "S4-avg", 25) - measures.primary_per_build(validation, "P-REAP", 25)
    )
    assert at50 == pytest.approx(4.0, abs=0.6) and at25 == pytest.approx(0.0, abs=0.6)


def test_a_higher_item_correlation_makes_paired_outputs_agree_on_more_items():
    def agreement(rho):
        c = config(sizes=BIG, item_corr=rho, build_sd=0.0)
        validation, _ = draw(c, 0.0)
        x, y = validation.arm("S4-avg", 50)["math"][0], validation.arm("P-REAP", 50)["math"][0]
        return float((x == y).mean())

    low, high = agreement(0.1), agreement(0.9)
    assert high > low + 0.15 and high > 0.8


def test_builds_of_one_arm_differ_by_the_between_build_sd_and_not_at_all_when_it_is_zero():
    def spread(sd):
        c = config(sizes=BIG, build_sd=sd, item_corr=0.0)
        variances = []
        for s in range(20):
            validation, _ = draw(c, 0.0, seed=s)
            variances.append(np.var(measures.primary_per_build(validation, "P-REAP", 50), ddof=1))
        return float(np.sqrt(np.mean(variances)))  # pooled over 20 studies

    assert spread(3.0) == pytest.approx(3.06, abs=0.6)  # sqrt(3^2 + 0.6^2): build effect plus item sampling noise
    assert spread(0.0) < 1.0  # only item sampling noise


def test_the_build_effects_of_the_same_calibration_draw_are_shared_by_validation_and_test():
    c = config(sizes=BIG, build_sd=4.0, item_corr=0.0)
    validation, test = draw(c, 0.0, seed=3)
    v = measures.primary_per_build(validation, "P-REAP", 50)
    t = measures.primary_per_build(test, "P-REAP", 50)
    assert np.corrcoef(v, t)[0, 1] > 0.7  # the same five builds are evaluated on both roles


def test_build_corr_makes_arms_share_the_build_effect_of_the_same_draw():
    def corr(rho):
        c = config(sizes=BIG, build_sd=4.0, build_corr=rho, item_corr=0.0)
        diffs = []
        for s in range(8):
            validation, _ = draw(c, 0.0, seed=s)
            a = measures.primary_per_build(validation, "P-REAP", 50)
            b = measures.primary_per_build(validation, "S4-avg", 50)
            diffs.append(np.std(a - b, ddof=1))
        return float(np.mean(diffs))

    assert corr(0.9) < corr(0.0) * 0.6


# ---- the procedure -------------------------------------------------------------------------------


def test_every_study_runs_the_package_selection_and_gate(monkeypatch):
    calls = {"select": [], "gate": []}
    real_select, real_gate = selection.select_arms, gate.run_gate

    def spy_select(data, *a, **k):
        calls["select"].append(data.role)
        return real_select(data, *a, **k)

    def spy_gate(test, chosen, **k):
        calls["gate"].append((test.role, chosen.role, k["n_perm"], k["n_boot"], k["seed"]))
        return real_gate(test, chosen, **k)

    monkeypatch.setattr(selection, "select_arms", spy_select)
    monkeypatch.setattr(gate, "run_gate", spy_gate)
    simulation.run_scenario(config(n_sims=5), effect_points=0.0)
    assert calls["select"] == ["validation"] * 5
    assert calls["gate"] == [("test", "validation", 199, 100, 0)] * 5  # the gate keeps its own seed 0


def test_the_simulation_selects_among_its_own_eligible_arms_and_declares_the_list(monkeypatch):
    seen = []
    real = selection.select_arms

    def spy(data, *a, **k):
        seen.append(k["eligible"])
        return real(data, *a, **k)

    monkeypatch.setattr(selection, "select_arms", spy)
    c = config(n_sims=3, soup_arms=("S1-avg", "S4-avg", "S1-rep", "S4-rep"))
    assert c.eligible_arms == ("S1-avg", "S4-avg")
    result = simulation.run_scenario(c, effect_points=0.0)
    assert seen == [("S1-avg", "S4-avg")] * 3
    assert set(result["selected_soup_arm"]["50"]) <= {"S1-avg", "S4-avg"}


def test_the_summary_reports_rates_with_monte_carlo_standard_errors_and_the_number_of_simulations():
    result = simulation.run_scenario(config(n_sims=30), effect_points=0.0)
    assert result["n_sims"] == 30 and result["scenario"] == "null" and result["effect_points"] == 0.0
    for key in ("claim_at_50", "claim_at_25_by_the_procedure", "any_claim"):
        entry = result[key]
        assert 0.0 <= entry["rate"] <= 1.0
        assert entry["se"] == pytest.approx(np.sqrt(entry["rate"] * (1 - entry["rate"]) / 30))
        assert entry["count"] == round(entry["rate"] * 30)
    assert result["any_claim"]["rate"] == result["claim_at_50"]["rate"]  # 25% is tested only after a pass at 50%
    assert result["claim_at_25_by_the_procedure"]["count"] <= result["claim_at_50"]["count"]
    assert set(result["selected_soup_arm"]["50"]) <= set(ELIGIBLE_SOUP_ARMS)  # a control is never selected
    assert sum(result["selected_soup_arm"]["50"].values()) == 30


def test_a_simulation_is_deterministic_and_the_seed_matters():
    a = simulation.run_scenario(config(n_sims=20), effect_points=2.0)
    b = simulation.run_scenario(config(n_sims=20), effect_points=2.0)
    c = simulation.run_scenario(config(n_sims=20, seed=8), effect_points=2.0)
    assert a == b
    assert a != c


def test_under_no_difference_the_procedure_claims_at_about_the_level():
    result = simulation.run_scenario(config(n_sims=400, n_perm=299, n_boot=50), effect_points=0.0)
    entry = result["claim_at_50"]
    assert entry["rate"] <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 400) + 0.005
    assert result["claim_at_25_by_the_procedure"]["rate"] <= 0.02


def test_a_large_true_difference_is_found_and_by_the_effect_arm():
    c = config(n_sims=20, build_sd=0.0, effect_arm="S4-avg")
    result = simulation.run_scenario(c, effect_points=25.0)
    assert result["power_at_50"]["rate"] == 1.0 and result["power_at_25_by_the_procedure"]["rate"] == 1.0
    assert result["selected_effect_arm"]["50"]["rate"] == 1.0
    assert result["at_least_2_points_at_50"]["rate"] == 1.0


def canned_gate(soup="S1-avg", permutation_passed=True, ahead=True, passed=True, tested_25=True):
    """A GateResult made by hand, with the two conditions chosen freely."""

    def canned(test, chosen, **kwargs):
        rows = []
        for rate in (50, 25):
            if rate == 25 and not tested_25:
                rows.append(
                    gate.RateResult(
                        rate,
                        soup,
                        "P-REAP",
                        False,
                        None,
                        None,
                        None,
                        None,
                        False,
                        gate.STATE_NOT_SUPPORTED,
                        None,
                        None,
                        "x",
                    )
                )
                continue
            rows.append(
                gate.RateResult(
                    rate,
                    soup,
                    "P-REAP",
                    True,
                    permutation_passed,
                    ahead,
                    5 if ahead else 4,
                    5,
                    passed,
                    gate.STATE_POSITIVE,
                    None,
                    None,
                    None,
                )
            )
        return gate.GateResult(rows)

    return canned


def test_power_counts_a_claim_only_when_the_selected_arm_is_the_effect_arm(monkeypatch):
    monkeypatch.setattr(gate, "run_gate", canned_gate())  # passes by S1-avg, which is not the effect arm (S4-avg)
    result = simulation.run_scenario(config(n_sims=6), effect_points=2.0)
    assert result["claim_at_50"]["count"] == 6 and result["claim_at_25_by_the_procedure"]["count"] == 6
    assert result["power_at_50"]["count"] == 0 and result["power_at_25_by_the_procedure"]["count"] == 0
    assert result["selected_effect_arm"]["50"]["count"] == 0


def test_the_claim_is_the_gates_own_combined_pass_not_something_the_simulation_recomputes(monkeypatch):
    # both conditions "pass" in the fields, but the gate's own answer is no: the simulation must follow the gate
    monkeypatch.setattr(gate, "run_gate", canned_gate(passed=False))
    result = simulation.run_scenario(config(n_sims=6), effect_points=0.0)
    assert result["claim_at_50"]["count"] == 0 and result["any_claim"]["count"] == 0


def test_each_condition_is_counted_alone_from_the_gate_result(monkeypatch):
    monkeypatch.setattr(gate, "run_gate", canned_gate(permutation_passed=True, ahead=False, passed=False))
    result = simulation.run_scenario(config(n_sims=6), effect_points=0.0)
    at50 = result["conditions"]["50"]
    assert at50["permutation_alone"]["count"] == 6 and at50["five_of_five_alone"]["count"] == 0
    assert at50["both"]["count"] == 0 and result["claim_at_50"]["count"] == 0
    assert result["conditions"]["25"]["permutation_alone"]["count"] == 6  # the canned gate reports 25% as tested


def test_conditions_of_an_alternative_count_only_studies_where_the_effect_arm_was_selected(monkeypatch):
    monkeypatch.setattr(gate, "run_gate", canned_gate(soup="S1-avg"))
    result = simulation.run_scenario(config(n_sims=6), effect_points=2.0)
    assert result["conditions"]["50"]["permutation_alone"]["count"] == 0  # S1-avg is not the effect arm
    monkeypatch.setattr(gate, "run_gate", canned_gate(soup="S4-avg"))
    result = simulation.run_scenario(config(n_sims=6), effect_points=2.0)
    assert result["conditions"]["50"]["permutation_alone"]["count"] == 6
    assert result["power_at_50"]["count"] == 6


def test_when_25_is_not_tested_its_conditions_are_still_counted_by_the_gates_own_function(monkeypatch):
    monkeypatch.setattr(
        gate, "run_gate", canned_gate(permutation_passed=False, ahead=False, passed=False, tested_25=False)
    )
    asked = []

    def fake_evaluate(test, chosen, rate, **kwargs):
        asked.append((rate, kwargs["n_perm"], kwargs["n_boot"], kwargs["seed"]))
        return gate.RateResult(
            rate, "S1-avg", "P-REAP", True, True, False, 4, 5, False, gate.STATE_NOT_SUPPORTED, None, None, None
        )

    monkeypatch.setattr(gate, "evaluate_rate", fake_evaluate)
    result = simulation.run_scenario(config(n_sims=4), effect_points=0.0)
    assert asked == [(25, 199, 100, 0)] * 4
    at25 = result["conditions"]["25"]
    assert (
        at25["permutation_alone"]["count"] == 4
        and at25["five_of_five_alone"]["count"] == 0
        and at25["both"]["count"] == 0
    )
    assert result["claim_at_25_by_the_procedure"]["count"] == 0  # by the procedure: not tested, no claim


def test_the_report_labels_placeholder_parameters():
    result = simulation.run_scenario(config(n_sims=5), effect_points=0.0)
    assert result["placeholder_parameters"] is True
    c = SimConfig.from_dict({**config().to_dict(), "placeholder": False})
    assert simulation.run_scenario(c, effect_points=0.0)["placeholder_parameters"] is False
    text = simulation.render_markdown({"config": config().to_dict(), "scenarios": [result], "seconds": 1.0})
    assert "PLACEHOLDER" in text


def test_the_markdown_report_lists_both_scenarios_with_their_rates_and_the_two_conditions():
    null = simulation.run_scenario(config(n_sims=6), effect_points=0.0)
    alt = simulation.run_scenario(config(n_sims=6), effect_points=2.0)
    text = simulation.render_markdown({"config": config().to_dict(), "scenarios": [null, alt], "seconds": 2.0})
    assert "false positive" in text.lower() and "power" in text.lower()
    assert "6 simulations" in text
    assert "Permutation test alone" in text and "Five of five alone" in text


def test_the_report_runs_a_null_with_builds_of_equal_quality_beside_the_null_with_build_variance():
    c = config(n_sims=12, build_sd=2.0)
    report = simulation.run_report(c)
    assert [s["scenario"] for s in report["scenarios"]] == ["null", "null_without_build_variance", "alternative"]
    null, flat, alt = report["scenarios"]
    assert null["build_sd"] == 2.0 and flat["build_sd"] == 0.0 and alt["build_sd"] == 2.0
    assert flat["effect_points"] == 0.0 and alt["effect_points"] == 2.0
    assert report["seconds"] > 0
    text = simulation.render_markdown(report)
    assert "builds of equal quality" in text and "between-build" in text.lower()


def test_the_standard_grid_is_the_coordinators_cases():
    cases = simulation.standard_cases()
    nulls = [c for c in cases if c["effect_points"] == 0.0]
    alts = [c for c in cases if c["effect_points"] != 0.0]
    assert [c["build_sd"] for c in nulls] == [0.0, 1.0, 2.0]
    assert [(c["effect_points"], c["build_sd"]) for c in alts] == [
        (2.0, 0.5),
        (2.0, 1.0),
        (2.0, 2.0),
        (5.0, 0.5),
        (5.0, 1.0),
        (5.0, 2.0),
    ]
    assert len({c["label"] for c in cases}) == 9


def test_the_grid_runs_each_case_with_the_package_functions_and_labels_the_placeholders():
    report = simulation.run_grid(config(n_sims=3, n_perm=99, n_boot=30))
    assert len(report["scenarios"]) == 9
    assert [s["build_sd"] for s in report["scenarios"]][:3] == [0.0, 1.0, 2.0]
    assert [s["effect_points"] for s in report["scenarios"]][3:5] == [2.0, 2.0]
    assert all(s["n_sims"] == 3 for s in report["scenarios"])
    text = simulation.render_markdown(report)
    assert "PLACEHOLDER" in text and text.count("3 simulations") >= 1
    assert "alt_5.0pts_build_sd_0.5" in text and "null_build_sd_2.0" in text


def test_without_build_variance_the_gate_keeps_its_level_and_the_permutation_test_alone_claims_more_with_it():
    """The permutation test sees items only: between-build variance is not in its null. Five of five holds the gate."""
    flat = simulation.run_scenario(config(n_sims=600, n_perm=299, n_boot=20, build_sd=0.0), effect_points=0.0)
    noisy = simulation.run_scenario(config(n_sims=600, n_perm=299, n_boot=20, build_sd=6.0), effect_points=0.0)
    for result in (flat, noisy):  # the combined gate stays at or under its level, with and without build variance
        assert result["claim_at_50"]["rate"] <= 0.05 + 3 * result["claim_at_50"]["se"] + 0.01
    flat_alone = flat["conditions"]["50"]["permutation_alone"]["rate"]
    noisy_alone = noisy["conditions"]["50"]["permutation_alone"]["rate"]
    assert flat_alone <= 0.05 + 3 * flat["conditions"]["50"]["permutation_alone"]["se"] + 0.01
    assert noisy_alone > flat_alone + 0.10  # the test alone is fooled by the builds
    assert noisy["conditions"]["50"]["five_of_five_alone"]["rate"] == pytest.approx(1 / 32, abs=0.03)
