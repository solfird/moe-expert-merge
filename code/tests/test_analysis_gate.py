"""soup_analysis.gate: the fixed-order gate on the test role, with the selection read from the committed file."""

import json
from dataclasses import replace

import numpy as np
import pytest
from analysis_support import latent_scores, pair_data, role_data

from soup_analysis import gate, inference, selection
from soup_analysis.gate import GateError
from soup_analysis.schema import ELIGIBLE_SOUP_ARMS
from soup_analysis.selection import RateSelection, Selection


def chosen(soup50="S4-avg", prune50="P-REAP", soup25="S4-avg", prune25="P-REAP") -> Selection:
    return Selection(
        role="validation",
        rates={
            50: RateSelection(50, soup50, prune50, {soup50: 1.0}, {prune50: 1.0}),
            25: RateSelection(25, soup25, prune25, {soup25: 1.0}, {prune25: 1.0}),
        },
        source_digest="0" * 64,
        n_source_files=0,
        eligible_soup_arms=ELIGIBLE_SOUP_ARMS,
    )


def merge(*parts, role="test"):
    """Role data holding the arms of several role data (the first one gives Full and the item ids)."""
    scores = {}
    for part in parts:
        for key, value in part.scores.items():
            if key == ("Full", 0) and key in scores:
                continue
            scores[key] = value
    return role_data(scores, role=role, ids=parts[0].item_ids)


def make_test_data(p50=(0.85, 0.6), p25=(0.85, 0.6), control=(0.6, 0.6), seed=1):
    """Test-role data for the two rates: soup S4-avg and pruning P-REAP with probabilities (soup, pruning) at each rate,
    and the controls S4-rep and S1-rep with the probabilities given in `control` (S4-rep, S1-rep) at both rates."""
    parts = [
        pair_data(seed, prob_first=p50[0], prob_second=p50[1], rate=50, role="test"),
        pair_data(seed + 1, prob_first=p25[0], prob_second=p25[1], rate=25, role="test"),
        pair_data(
            seed + 2,
            prob_first=control[0],
            prob_second=control[1],
            rate=50,
            role="test",
            first="S4-rep",
            second="S1-rep",
        ),
        pair_data(
            seed + 3,
            prob_first=control[0],
            prob_second=control[1],
            rate=25,
            role="test",
            first="S4-rep",
            second="S1-rep",
        ),
    ]
    return merge(*parts)


def with_build(data, arm, rate, build, prob, seed=99):
    """Replace one build of an arm by a build that succeeds with probability `prob` (its own item noise)."""
    rng = np.random.default_rng(seed)
    scores = {k: {f: a.copy() for f, a in v.items()} for k, v in data.scores.items()}
    for array in scores[(arm, rate)].values():
        difficulty = rng.standard_normal(array.shape[1])
        array[build] = latent_scores(rng, difficulty, prob, 1, 0.8)[0]
    return role_data(scores, role=data.role, ids=data.item_ids)


SMALL = {"n_boot": 300, "n_perm": 999}


# ---- decision states ------------------------------------------------------------------------------------------


def test_states_follow_a0_7():
    assert gate.decision_state(passed=True, lower_bound=2.5) == "at least 2 points"
    assert gate.decision_state(passed=True, lower_bound=2.0) == "positive"  # strictly above 2
    assert gate.decision_state(passed=True, lower_bound=0.1) == "positive"
    assert gate.decision_state(passed=True, lower_bound=-1.0) == "positive"
    assert gate.decision_state(passed=False, lower_bound=5.0) == "not supported by this design"
    assert gate.decision_state(passed=False, lower_bound=0.0) == "not supported by this design"


def test_the_gate_constants_are_the_protocol_values():
    assert gate.ALPHA == 0.05 and gate.GATE_RATES == (50, 25) and gate.MEANINGFUL_POINTS == 2.0


# ---- the two conditions of the gate (A0.15) -------------------------------------------------------------------


def calls_spy(monkeypatch, n_boot=50, n_perm=99):
    calls = []
    real = inference.compare

    def spy(data, rate, first, second, **kw):
        calls.append((rate, first, second, kw))
        return real(
            data, rate, first, second, **{**kw, "n_boot": n_boot, **({"n_perm": n_perm} if kw["permutation"] else {})}
        )

    monkeypatch.setattr(inference, "compare", spy)
    return calls


def test_a_strong_soup_passes_both_conditions_at_both_rates_in_the_order_50_then_25():
    result = gate.run_gate(make_test_data(), chosen(), **SMALL)
    assert [r.rate for r in result.rates] == [50, 25]
    for r in result.rates:
        assert r.tested and r.permutation_passed and r.ahead_on_all_builds and r.passed
        assert r.n_builds_ahead == 5 and r.n_builds == 5
        assert r.state == "at least 2 points"
    assert result.rates[0].soup_arm == "S4-avg" and result.rates[0].pruning_arm == "P-REAP"
    assert result.rates[0].comparison.permutation.p_value <= 0.05


def test_a_pass_of_the_permutation_test_without_five_of_five_is_not_a_pass():
    """Soup far ahead on average, but one build is behind the pruning arm: the test passes, the gate does not."""
    data = with_build(make_test_data(), "S4-avg", 50, 2, 0.3)
    result = gate.run_gate(data, chosen(), **SMALL)
    r50, r25 = result.rates
    assert r50.permutation_passed is True and r50.ahead_on_all_builds is False and r50.passed is False
    assert r50.n_builds_ahead == 4 and r50.state == "not supported by this design"
    assert r50.comparison.n_behind == 1
    assert r25.tested is False  # the combined pass is what opens 25%


def test_five_of_five_without_the_permutation_test_is_not_a_pass(monkeypatch):
    real = inference.compare

    def fake(data, rate, first, second, **kw):
        c = real(data, rate, first, second, **{**kw, "n_boot": 20, **({"n_perm": 19} if kw["permutation"] else {})})
        if kw["permutation"]:
            return replace(c, permutation=inference.PermutationResult(c.permutation.statistic, 0.2, 19, 3))
        return c

    monkeypatch.setattr(inference, "compare", fake)
    r50 = gate.run_gate(make_test_data(), chosen()).rates[0]
    assert r50.ahead_on_all_builds is True and r50.permutation_passed is False and r50.passed is False
    assert r50.state == "not supported by this design"


def test_a_tie_with_the_pruning_arm_on_one_build_is_not_ahead():
    data = make_test_data()
    scores = {k: {f: a.copy() for f, a in v.items()} for k, v in data.scores.items()}
    for family in ("summary", "math", "code"):
        scores[("S4-avg", 50)][family][1] = scores[("P-REAP", 50)][family][1]  # build D2 identical: a tie
    result = gate.run_gate(role_data(scores, role="test", ids=data.item_ids), chosen(), **SMALL)
    r50 = result.rates[0]
    assert r50.comparison.n_tied == 1 and r50.n_builds_ahead == 4
    assert r50.ahead_on_all_builds is False and r50.passed is False


def test_the_two_conditions_are_reported_separately_in_the_json():
    data = with_build(make_test_data(), "S4-avg", 50, 2, 0.3)
    payload = gate.run_gate(data, chosen(), **SMALL).to_dict()
    json.dumps(payload)
    r50 = payload["rates"][0]
    assert r50["permutation_passed"] is True and r50["ahead_on_all_builds"] is False and r50["passed"] is False
    assert r50["n_builds_ahead"] == 4 and r50["n_builds"] == 5
    assert r50["comparison"]["draws"]["n_ahead"] == 4 and r50["comparison"]["permutation"]["p_value"] <= 0.05
    assert payload["h1_claimed_at"] == []
    r25 = payload["rates"][1]
    assert r25["tested"] is False and r25["permutation_passed"] is None and r25["ahead_on_all_builds"] is None


def test_the_gate_needs_five_builds_in_both_arms():
    data = make_test_data()
    scores = {
        k: {f: a[:4] for f, a in v.items()} if k[0] in ("S4-avg", "P-REAP") else v for k, v in data.scores.items()
    }
    with pytest.raises(GateError, match="five builds"):
        gate.run_gate(role_data(scores, role="test", ids=data.item_ids), chosen(), **SMALL)


# ---- the fixed order ---------------------------------------------------------------------------------------------


def test_25_is_not_tested_when_50_fails_and_its_comparisons_are_never_computed(monkeypatch):
    calls = calls_spy(monkeypatch)
    result = gate.run_gate(make_test_data(p50=(0.7, 0.7), p25=(0.95, 0.5)), chosen(), **SMALL)
    assert {c[0] for c in calls} == {50}
    r50, r25 = result.rates
    assert not r50.passed and r50.state == "not supported by this design"
    assert r25.tested is False and r25.passed is False and r25.comparison is None and r25.attribution is None
    assert r25.state == "not supported by this design"
    assert "50%" in r25.reason


def test_25_is_tested_after_a_pass_at_50_and_can_fail():
    result = gate.run_gate(make_test_data(p25=(0.7, 0.7)), chosen(), **SMALL)
    r50, r25 = result.rates
    assert r50.passed and r25.tested and not r25.passed
    assert r25.state == "not supported by this design"


def test_the_gate_computes_the_gate_comparison_and_the_attribution_for_each_tested_rate_in_order(monkeypatch):
    calls = calls_spy(monkeypatch)
    gate.run_gate(make_test_data(), chosen())
    assert [c[:3] for c in calls] == [
        (50, "S4-avg", "P-REAP"),
        (50, "S4-avg", "S4-rep"),
        (25, "S4-avg", "P-REAP"),
        (25, "S4-avg", "S4-rep"),
    ]
    gate_kw = {"n_boot": 10_000, "n_perm": 10_000, "seed": 0, "permutation": True}
    attribution_kw = {"n_boot": 10_000, "seed": 0, "permutation": False}
    assert [c[3] for c in calls] == [gate_kw, attribution_kw, gate_kw, attribution_kw]


def test_pass_needs_p_at_or_below_alpha_and_five_of_five(monkeypatch):
    real = inference.compare

    def with_p(p):
        def fake(data, rate, first, second, **kw):
            c = real(data, rate, first, second, **{**kw, "n_boot": 20, **({"n_perm": 19} if kw["permutation"] else {})})
            if kw["permutation"]:
                return replace(c, permutation=inference.PermutationResult(c.permutation.statistic, p, 19, 0))
            return c

        return fake

    for p, expected in [(0.05, True), (0.0500001, False), (0.01, True), (0.5, False)]:
        monkeypatch.setattr(inference, "compare", with_p(p))
        result = gate.run_gate(make_test_data(), chosen())
        assert result.rates[0].passed is expected, p
        assert result.rates[0].permutation_passed is expected, p
        assert result.rates[0].ahead_on_all_builds is True, p


def test_a_pass_with_a_lower_bound_of_two_or_less_is_positive_only(monkeypatch):
    real = inference.compare

    def fake(data, rate, first, second, **kw):
        c = real(data, rate, first, second, **{**kw, "n_boot": 20, **({"n_perm": 19} if kw["permutation"] else {})})
        return replace(c, lower_bound_95=1.9 if rate == 50 else 2.1)

    monkeypatch.setattr(inference, "compare", fake)
    result = gate.run_gate(make_test_data(), chosen())
    assert result.rates[0].state == "positive" and result.rates[1].state == "at least 2 points"


def test_evaluate_rate_gives_the_same_result_as_the_gate_and_works_at_25_without_the_order():
    data = make_test_data(p50=(0.7, 0.7), p25=(0.95, 0.5))
    selected = chosen()
    full = gate.run_gate(data, selected, **SMALL)
    assert full.rates[1].tested is False  # 50% fails, so the gate stops
    alone = gate.evaluate_rate(data, selected, 25, **SMALL)  # a diagnostic: the 25% conditions on their own
    assert alone.tested and alone.permutation_passed and alone.ahead_on_all_builds and alone.passed
    again = gate.evaluate_rate(data, selected, 50, **SMALL)
    assert again == full.rates[0]


def test_evaluate_rate_refuses_what_the_gate_refuses():
    with pytest.raises(GateError, match="test role"):
        gate.evaluate_rate(replace(make_test_data(), role="validation"), chosen(), 50, **SMALL)
    with pytest.raises(GateError, match="rate 10"):
        gate.evaluate_rate(make_test_data(), chosen(), 10, **SMALL)


# ---- the attribution comparison (A0.15): the soup arm against its control, no test ----------------------------------


def test_the_attribution_compares_the_soup_arm_with_its_control_and_has_no_test():
    result = gate.run_gate(make_test_data(), chosen(), **SMALL)
    for r in result.rates:
        a = r.attribution
        assert a.control == "S4-rep"
        assert (a.comparison.first, a.comparison.second, a.comparison.rate) == ("S4-avg", "S4-rep", r.rate)
        assert a.comparison.permutation is None
        assert a.comparison.ci95[0] > 0 and a.interval_excludes_zero is True and a.interval_above_zero is True
        assert a.comparison.n_boot == 300


def test_the_control_of_an_s1_soup_arm_is_s1_rep():
    data = make_test_data(control=(0.6, 0.6))
    scores = dict(data.scores)
    for rate in (50, 25):
        scores[("S1-avg", rate)] = scores[("S4-avg", rate)]
    result = gate.run_gate(
        role_data(scores, role="test", ids=data.item_ids), chosen("S1-avg", "P-REAP", "S1-avg", "P-REAP"), **SMALL
    )
    assert result.rates[0].attribution.control == "S1-rep"
    assert result.rates[0].attribution.comparison.second == "S1-rep"


def test_an_interval_that_includes_zero_is_reported_as_not_excluding_it():
    same = make_test_data(control=(0.85, 0.85))  # the controls are as good as the soup arm
    scores = dict(same.scores)
    scores[("S4-rep", 50)] = scores[("S4-avg", 50)]  # identical outputs: the interval is [0, 0]
    result = gate.run_gate(role_data(scores, role="test", ids=same.item_ids), chosen(), **SMALL)
    a = result.rates[0].attribution
    assert a.comparison.ci95 == (0.0, 0.0)
    assert a.interval_excludes_zero is False and a.interval_above_zero is False
    assert result.rates[0].passed  # the gate itself does not depend on the attribution


def test_a_soup_arm_below_its_control_has_an_interval_that_excludes_zero_but_not_from_above():
    data = make_test_data(control=(0.95, 0.9))  # the control S4-rep is much better than the soup arm
    result = gate.run_gate(data, chosen(), **SMALL)
    a = result.rates[0].attribution
    assert a.comparison.ci95[1] < 0 and a.interval_excludes_zero is True and a.interval_above_zero is False


def test_the_attribution_is_in_the_json_with_interval_excludes_zero():
    payload = gate.run_gate(make_test_data(), chosen(), **SMALL).to_dict()
    for r in payload["rates"]:
        a = r["attribution"]
        assert a["control"] == "S4-rep" and a["interval_excludes_zero"] is True and a["interval_above_zero"] is True
        assert a["comparison"]["first"] == "S4-avg" and a["comparison"]["second"] == "S4-rep"
        assert a["comparison"]["permutation"] is None and len(a["comparison"]["ci95"]) == 2
        assert "delta" in a["comparison"]


# ---- the selection comes from the file, never from the test data ---------------------------------


def test_the_gate_uses_the_selected_arms_even_when_other_arms_do_better_on_test():
    base = make_test_data()
    # S1-avg is the selected soup arm (decent on test); S4-avg and P-freq do far better on test but were not selected
    extra = [
        pair_data(3, prob_first=0.75, prob_second=0.6, rate=50, role="test", first="S1-avg", second="P-HOPE"),
        pair_data(4, prob_first=0.75, prob_second=0.6, rate=25, role="test", first="S1-avg", second="P-HOPE"),
    ]
    merged = merge(base, *extra)
    result = gate.run_gate(merged, chosen("S1-avg", "P-HOPE", "S1-avg", "P-HOPE"), **SMALL)
    assert (result.rates[0].soup_arm, result.rates[0].pruning_arm) == ("S1-avg", "P-HOPE")
    assert result.rates[0].attribution.control == "S1-rep"


def test_the_gate_never_selects(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the gate must not select")

    monkeypatch.setattr(selection, "select_arms", forbidden)
    gate.run_gate(make_test_data(), chosen(), **SMALL)


def test_the_gate_refuses_data_that_is_not_the_test_role():
    from dataclasses import replace

    complete = make_test_data()  # both rates, every selected arm present: only the role is wrong
    for role in ("validation", "design"):
        with pytest.raises(GateError, match="runs on the test role only"):
            gate.run_gate(replace(complete, role=role), chosen(), **SMALL)


def test_the_gate_refuses_a_selection_that_is_not_from_validation():
    bad = replace(chosen(), role="test")
    with pytest.raises(GateError, match="validation"):
        gate.run_gate(make_test_data(), bad, **SMALL)


def test_the_gate_refuses_a_selected_arm_that_is_missing_from_the_test_data():
    with pytest.raises(GateError, match="S4-sal"):
        gate.run_gate(make_test_data(), chosen(soup50="S4-sal"), **SMALL)


def test_the_gate_refuses_a_control_as_the_soup_arm_whatever_the_selection_says():
    cheating = replace(
        chosen("S4-rep", "P-REAP", "S4-rep", "P-REAP"), eligible_soup_arms=(*ELIGIBLE_SOUP_ARMS, "S4-rep")
    )
    with pytest.raises(GateError, match="eligible"):
        gate.run_gate(make_test_data(), cheating, **SMALL)


def test_the_gate_refuses_a_soup_arm_outside_the_eligible_list_of_its_own_selection():
    narrow = replace(chosen("S4-avg"), eligible_soup_arms=("S1-avg",))
    with pytest.raises(GateError, match="eligible"):
        gate.run_gate(make_test_data(), narrow, **SMALL)


def test_the_gate_refuses_test_data_without_the_control_of_the_selected_arm():
    data = make_test_data()
    scores = {k: v for k, v in data.scores.items() if k[0] != "S4-rep"}
    with pytest.raises(GateError, match="control S4-rep"):
        gate.run_gate(role_data(scores, role="test", ids=data.item_ids), chosen(), **SMALL)


def test_run_gate_from_file_reads_the_committed_selection(tmp_path):
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(chosen().to_dict()))
    result = gate.run_gate_from_file(make_test_data(), path, require_committed=False, **SMALL)
    assert result.rates[0].soup_arm == "S4-avg"


def test_run_gate_from_file_needs_the_file_to_be_committed_by_default(tmp_path):
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(chosen().to_dict()))
    with pytest.raises(selection.SelectionError, match="git"):
        gate.run_gate_from_file(make_test_data(), path, **SMALL)


def test_run_gate_from_file_has_no_validation_data_parameter():
    import inspect

    assert list(inspect.signature(gate.run_gate_from_file).parameters)[:2] == ["test", "path"]
    assert "validation" not in " ".join(inspect.signature(gate.run_gate_from_file).parameters)


def test_gate_result_is_json_ready_and_says_what_a_result_at_25_alone_means():
    result = gate.run_gate(make_test_data(p50=(0.7, 0.7), p25=(0.95, 0.5)), chosen(), **SMALL)
    payload = result.to_dict()
    json.dumps(payload)
    assert payload["alpha"] == 0.05 and payload["order"] == [50, 25]
    assert payload["rates"][1]["tested"] is False and payload["rates"][1]["attribution"] is None
    assert "25%" in payload["note"] and "alone" in payload["note"] and "five builds" in payload["note"]
    assert payload["h1_claimed_at"] == []
