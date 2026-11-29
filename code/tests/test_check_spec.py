"""The pre-scoring check of a redirect spec (`feasibility/level2/check_spec.py`, A0.26 step 2).

The script holds two slow references written from the TIES paper and mergekit and from A0.3. They are tested against
the study's recipes on small tensors, and the check is run on the tiny model: it passes on a correct spec and it fails
for each kind of fault it exists to catch."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from expert_soup.build import build_redirect_layer
from expert_soup.recipes import aligned_average, permute_hidden_units, ties_merge
from expert_soup.reference import RedirectSpec, Replacement
from expert_soup.select import plan_layer

SCRIPT = Path(__file__).resolve().parents[2] / "measurements" / "feasibility" / "level2" / "check_spec.py"
TIES = {"trim": 0.2, "scale": 1.0, "sign_rule": "mass"}


def load_script():
    spec = importlib.util.spec_from_file_location("check_spec", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_spec = load_script()


# ---- the slow references ----------------------------------------------------------------------------------------


def test_slow_ties_equals_the_mergekit_recipe_on_random_tensors():
    generator = torch.Generator().manual_seed(3)
    members = torch.randn(4, 24, 20, generator=generator)
    got, open_positions = check_spec.slow_ties(members, 0.2, 1.0)
    expected, _ = ties_merge(members, members, trim=0.2, sign_rule="mass")
    assert float((got.float() - expected).abs().max()) < 1e-6
    assert not open_positions.any()  # no two entries share a magnitude


def test_slow_ties_of_one_member_is_that_member_and_a_scale_moves_the_result_from_the_mean():
    generator = torch.Generator().manual_seed(4)
    one = torch.randn(1, 6, 5, generator=generator)
    assert torch.allclose(check_spec.slow_ties(one, 0.2, 1.0)[0].float(), one[0], atol=1e-6)
    four = torch.randn(4, 6, 5, generator=generator)
    plain, scaled = check_spec.slow_ties(four, 0.5, 1.0)[0], check_spec.slow_ties(four, 0.5, 2.0)[0]
    assert not torch.allclose(plain, scaled)
    assert torch.allclose(scaled - four.mean(0), 2 * (plain - four.mean(0)), atol=1e-6)


def test_slow_ties_leaves_no_position_open_for_a_zero_magnitude_tie():
    same = torch.ones(1, 3, 4)  # one member: every delta from the mean is 0
    merged, open_positions = check_spec.slow_ties(same, 0.2, 1.0)
    assert not open_positions.any() and torch.equal(merged, same[0])


def test_slow_ties_counts_the_positions_where_the_tie_rule_could_change_the_result():
    members = torch.tensor([[[1.0, 1.0, 1.0, 1.0, 1.0]], [[-1.0, -1.0, -1.0, -1.0, -1.0]]])  # all magnitudes equal
    _, open_positions = check_spec.slow_ties(members, 0.4, 1.0)  # keeps 2 of 5 entries, 5 share the magnitude
    assert open_positions.shape == (1, 5) and int(open_positions.sum()) == 5


def test_slow_align_returns_a_group_of_permuted_copies_to_the_original(calibrated):
    cal = calibrated[0]
    gate_up, down = cal.weights.gate_up_proj[:1], cal.weights.down_proj[:1]
    perm = torch.randperm(down.shape[2], generator=torch.Generator().manual_seed(1))
    pg, pd = permute_hidden_units(gate_up[0], down[0], perm)
    stack_gu, stack_dn = torch.stack([gate_up[0], pg]), torch.stack([down[0], pd])
    merged_gu, merged_dn, moved, info = check_spec.slow_align_average(stack_gu, stack_dn, cal.inputs.probe, reference=0)
    assert moved > 0 and info["shortfall"] <= 1e-6 and info["dead_units"] == 0
    assert np.allclose(merged_gu.numpy(), gate_up[0].numpy(), atol=1e-5)
    assert np.allclose(merged_dn.numpy(), down[0].numpy(), atol=1e-5)


def test_slow_align_equals_the_study_recipe_on_a_group_of_different_experts(calibrated):
    cal = calibrated[0]
    index = torch.tensor([1, 2, 5])
    gate_up, down = cal.weights.gate_up_proj[index], cal.weights.down_proj[index]
    merged_gu, merged_dn, _, _ = check_spec.slow_align_average(gate_up, down, cal.inputs.probe, reference=1)
    expected_gu, expected_dn = aligned_average(gate_up, down, cal.inputs.probe, cal.weights.act_fn, reference=1)
    assert np.allclose(merged_gu.numpy(), expected_gu.numpy(), atol=1e-6)
    assert np.allclose(merged_dn.numpy(), expected_dn.numpy(), atol=1e-6)


def test_a_unit_that_underflows_to_zero_in_float32_is_counted_and_its_member_is_not_judged():
    """Probe tokens all positive and a gate row of -4 everywhere: the gate is about -100 or less, silu is 0 in float32
    (exp overflows) and small but not 0 in float64."""
    generator = torch.Generator().manual_seed(5)
    probe = torch.rand(40, 16, generator=generator) + 1.0
    gate_up, down = torch.randn(2, 16, 16, generator=generator), torch.randn(2, 16, 8, generator=generator)
    gate_up[1, 3] = -4.0
    _, _, _, info = check_spec.slow_align_average(gate_up, down, probe, reference=0)
    assert info["dead_units"] == 1 and info["members_with_dead_units"] == 1
    assert info["shortfall"] >= 0.0 and info["unexplained"] == 0.0  # the member with the dead unit is not judged


def test_the_check_reports_a_shortfall_of_a_member_without_dead_units_and_only_that(calibrated, monkeypatch):
    cal, plan, spec = layer_case(calibrated, "B-soup4-align")
    real = check_spec.slow_align_average

    def with_info(**changes):
        def patched(*a, **k):
            merged_gu, merged_dn, moved, info = real(*a, **k)
            return merged_gu, merged_dn, moved, {**info, **changes}

        return patched

    monkeypatch.setattr(check_spec, "slow_align_average", with_info(unexplained=0.01, shortfall=0.01))
    problems, report = run(cal, plan, spec)
    assert any("falls short of the float64 optimum" in p for p in problems)
    assert any("assignment shortfall against the float64 optimum" in line for line in report)
    monkeypatch.setattr(check_spec, "slow_align_average", with_info(unexplained=0.0, shortfall=0.8, dead_units=8))
    problems, report = run(cal, plan, spec)
    assert problems == [] and any("8e-01" in line.replace("8.0e-01", "8e-01") for line in report)


# ---- the check on the tiny model --------------------------------------------------------------------------------


def layer_case(calibrated, arm: str):
    cal = calibrated[0]
    plan = plan_layer(
        arm, 0, 8, 3, counts=cal.inputs.counts, reap=cal.inputs.reap, similarity=cal.similarity, ties=TIES
    )
    spec = build_redirect_layer(plan, cal.weights, cal.inputs).spec
    return cal, plan.to_dict(), spec


def run(cal, plan: dict, spec: RedirectSpec, **kwargs):
    return check_spec.check_objects(cal.weights, cal.inputs, plan, spec, 0, tokens=24, **kwargs)


@pytest.mark.parametrize("arm", ["B-soup4-TIES", "B-soup4-align", "B-soup4"])
def test_the_check_passes_on_a_correct_spec_and_reports_each_group(calibrated, arm):
    cal, plan, spec = layer_case(calibrated, arm)
    problems, report = run(cal, plan, spec)
    assert problems == []
    assert sum("group" in line and "entries beyond bf16" in line for line in report) == 8  # 4 groups, 2 tensors
    assert any("forward on 24 probe tokens" in line for line in report)


def test_the_check_fails_when_a_ties_spec_holds_the_plain_average_of_b_soup4(calibrated):
    cal, plan, spec = layer_case(calibrated, "B-soup4-TIES")
    _, _, mean_spec = layer_case(calibrated, "B-soup4")
    problems, _ = run(cal, plan, replace(spec, extra_gate_up=mean_spec.extra_gate_up, extra_down=mean_spec.extra_down))
    assert any("slow B-soup4-TIES" in p for p in problems)


def test_the_check_fails_when_an_align_spec_holds_the_plain_average(calibrated):
    cal, plan, spec = layer_case(calibrated, "B-soup4-align")
    _, _, mean_spec = layer_case(calibrated, "B-soup4")
    problems, _ = run(cal, plan, replace(spec, extra_gate_up=mean_spec.extra_gate_up, extra_down=mean_spec.extra_down))
    assert any("slow B-soup4-align" in p for p in problems)


def test_the_check_fails_on_one_wrong_entry(calibrated):
    cal, plan, spec = layer_case(calibrated, "B-soup4-TIES")
    broken = spec.extra_down.clone()
    broken[2, 0, 0] += 0.5
    problems, _ = run(cal, plan, replace(spec, extra_down=broken))
    assert any("group 2 down: 1 entries" in p for p in problems)


def test_the_check_fails_when_the_ties_settings_of_the_plan_are_not_those_of_a0_26(calibrated):
    cal, plan, spec = layer_case(calibrated, "B-soup4-TIES")
    plan = {**plan, "settings": {**plan["settings"], "trim": 0.5}}
    problems, _ = run(cal, plan, spec)
    assert any("A0.26 says" in p for p in problems)


def test_the_check_fails_when_a_removed_expert_is_sent_to_the_wrong_group_or_a_kept_expert_is_replaced(calibrated):
    cal, plan, spec = layer_case(calibrated, "B-soup4-align")
    first, second = plan["groups"][0][0], plan["groups"][1][0]
    swapped = {**spec.replacements, first: Replacement("extra", 1), second: Replacement("extra", 0)}
    problems, _ = run(cal, plan, replace(spec, replacements=swapped))
    assert any(f"removed expert {first} of group 0" in p for p in problems)
    kept = plan["kept"][0]
    extra = {**spec.replacements, kept: Replacement("extra", 0)}
    problems, _ = run(cal, plan, replace(spec, replacements=extra))
    assert any("replaces 6 experts, the plan removes 5" in p for p in problems)


def test_the_check_fails_when_the_spec_has_the_wrong_number_of_extra_experts(calibrated):
    cal, plan, spec = layer_case(calibrated, "B-soup4-align")
    problems, report = run(
        cal, plan, replace(spec, extra_gate_up=spec.extra_gate_up[:3], extra_down=spec.extra_down[:3])
    )
    assert any("wrong number of extra experts" in p for p in problems) and len(report) == 1


def test_the_check_fails_when_the_fast_forward_disagrees_with_the_slow_reference(calibrated, monkeypatch):
    cal, plan, spec = layer_case(calibrated, "B-soup4-align")
    import expert_soup.feas_level1 as level1  # the function imports it from there when it runs

    original = level1.fast_redirect_routed
    monkeypatch.setattr(level1, "fast_redirect_routed", lambda *a, **k: original(*a, **k) * 1.01)
    problems, _ = run(cal, plan, spec)
    assert any("fast redirect path differs" in p for p in problems)


def test_the_command_line_names_what_it_wants_and_stops_on_a_bad_layer(capsys):
    assert check_spec.main([]) == 2
    assert check_spec.main(["v", "c", "p", "s", "layer"]) == 2
    assert "check_spec.py" in capsys.readouterr().err
