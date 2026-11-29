"""recipes.py: the merge recipes of the soups, with hand-computed cases and the permutation proofs."""

import pytest
import torch

from expert_soup.recipes import (
    ZeroWeightError,
    align_to_reference,
    aligned_average,
    apply_recipe,
    assign_units,
    best_member,
    match_hidden_units,
    permute_hidden_units,
    representative,
    ties_merge,
    ties_tensor,
    uniform_average,
    unit_correlations,
    weighted_average,
)
from expert_soup.reference import expert_activations, expert_forward
from expert_soup.tiny import layer_tensors, make_tiny_model

H, WIDTH = 16, 8


@pytest.fixture(scope="module")
def experts():
    t = layer_tensors(make_tiny_model(seed=4), 0)
    return t.gate_up_proj, t.down_proj, t.act_fn


# ---- uniform and weighted average --------------------------------------------------------------------------


def test_uniform_average_by_hand():
    gate_up = torch.tensor(
        [[[1.0, 2.0]], [[3.0, 6.0]], [[5.0, 1.0]]]
    )  # three members, (m, 2I, H) the shapes only need to agree
    down = torch.tensor([[[0.0, 3.0]], [[6.0, 3.0]], [[3.0, 0.0]]])
    gu, dn = uniform_average(gate_up, down)
    assert torch.equal(gu, torch.tensor([[3.0, 3.0]]))
    assert torch.equal(dn, torch.tensor([[3.0, 2.0]]))


def test_average_of_one_expert_returns_it_exactly(experts):
    gate_up, down, _ = experts
    gu, dn = uniform_average(gate_up[3:4], down[3:4])
    assert torch.equal(gu, gate_up[3]) and torch.equal(dn, down[3])


def test_averages_accumulate_in_float32_for_bfloat16_members():
    a = torch.tensor([[[1.0]], [[1.0078125]], [[1.0078125]]]).bfloat16()  # 1 + 2^-7 is a bfloat16 step
    gu, _ = uniform_average(a, a)
    assert gu.dtype == torch.float32
    assert torch.equal(gu, a.float().mean(0))
    assert gu.item() == pytest.approx(1.0052083, abs=1e-6)
    assert a.mean(0).float().item() == 1.0078125  # the bfloat16 mean rounds the third decimal away
    wu, _ = weighted_average(a, a, torch.tensor([1.0, 1.0, 1.0]))
    assert wu.dtype == torch.float32


def test_weighted_average_by_hand_and_normalized_weights():
    gate_up = torch.tensor([[[0.0, 4.0]], [[4.0, 0.0]]])
    down = gate_up.clone()
    gu, _ = weighted_average(gate_up, down, torch.tensor([1.0, 3.0]))
    assert torch.allclose(gu, torch.tensor([[3.0, 1.0]]))
    gu2, _ = weighted_average(gate_up, down, torch.tensor([10.0, 30.0]))
    assert torch.allclose(gu, gu2)  # only the ratio matters


def test_weighted_average_with_a_zero_weight_ignores_that_member_and_one_member_is_returned(
    experts,
):
    gate_up, down, _ = experts
    gu, dn = weighted_average(gate_up[:2], down[:2], torch.tensor([0.0, 2.0]))
    assert torch.equal(gu, gate_up[1]) and torch.equal(dn, down[1])
    gu1, _ = weighted_average(gate_up[:1], down[:1], torch.tensor([5.0]))
    assert torch.equal(gu1, gate_up[0])


@pytest.mark.parametrize(
    ("weights", "error"),
    [
        ([0.0, 0.0], ZeroWeightError),
        ([1.0, -1.0], ValueError),
        ([1.0, float("nan")], ValueError),
        ([1.0, float("inf")], ValueError),
        ([1.0], ValueError),
    ],
)
def test_weighted_average_refuses_unusable_weights(experts, weights, error):
    gate_up, down, _ = experts
    with pytest.raises(error):
        weighted_average(gate_up[:2], down[:2], torch.tensor(weights))


def test_weighted_average_refuses_a_negative_weight_even_when_the_sum_is_positive(experts):
    gate_up, down, _ = experts
    with pytest.raises(ValueError, match="non-negative"):
        weighted_average(gate_up[:2], down[:2], torch.tensor([2.0, -1.0]))


def test_zero_weight_error_is_a_value_error():
    assert issubclass(ZeroWeightError, ValueError)


def test_average_refuses_mismatched_stacks(experts):
    gate_up, down, _ = experts
    with pytest.raises(ValueError, match="members"):
        uniform_average(gate_up[:2], down[:3])
    with pytest.raises(ValueError, match="members"):
        uniform_average(gate_up[:0], down[:0])


# ---- representative ----------------------------------------------------------------------------------------


def test_best_member_is_the_highest_score_with_the_lowest_position_on_ties():
    assert best_member(torch.tensor([1.0, 3.0, 3.0, 2.0])) == 1
    assert best_member(torch.tensor([0.0, 0.0])) == 0


def test_representative_returns_the_best_scored_member_unchanged(experts):
    gate_up, down, _ = experts
    gu, dn = representative(gate_up[2:6], down[2:6], torch.tensor([0.1, 0.9, 0.3, 0.9]))
    assert torch.equal(gu, gate_up[3]) and torch.equal(dn, down[3])
    assert gu.dtype == torch.float32


# ---- hidden-unit permutation and alignment -----------------------------------------------------------------


def test_permute_hidden_units_moves_gate_rows_up_rows_and_down_columns_together():
    gate_up = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])  # gate g0 g1, up u0 u1
    down = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    gu, dn = permute_hidden_units(gate_up, down, torch.tensor([1, 0]))
    assert torch.equal(gu, torch.tensor([[3.0, 4.0], [1.0, 2.0], [7.0, 8.0], [5.0, 6.0]]))
    assert torch.equal(dn, torch.tensor([[2.0, 1.0], [4.0, 3.0]]))


def test_permuting_hidden_units_does_not_change_the_function_of_an_expert(experts):
    gate_up, down, act = experts
    torch.manual_seed(0)
    perm = torch.randperm(WIDTH)
    gu, dn = permute_hidden_units(gate_up[1], down[1], perm)
    assert not torch.equal(gu, gate_up[1])
    x = torch.randn(25, H)
    torch.testing.assert_close(
        expert_forward(x, gu, dn, act),
        expert_forward(x, gate_up[1], down[1], act),
        rtol=1e-5,
        atol=1e-6,
    )
    # the two halves must move together: permuting only the gate half changes the function
    broken = gate_up[1].clone()
    broken[:WIDTH] = broken[:WIDTH][perm]
    assert not torch.allclose(
        expert_forward(x, broken, down[1], act),
        expert_forward(x, gate_up[1], down[1], act),
        atol=1e-3,
    )


@pytest.mark.parametrize("perm", [[0, 0, 1, 2, 3, 4, 5, 6], [0, 1, 2], [8, 1, 2, 3, 4, 5, 6, 7]])
def test_permute_refuses_a_vector_that_is_not_a_permutation(experts, perm):
    gate_up, down, _ = experts
    with pytest.raises(ValueError, match="permutation"):
        permute_hidden_units(gate_up[0], down[0], torch.tensor(perm))


def test_match_recovers_a_known_permutation_with_the_hungarian_assignment():
    torch.manual_seed(1)
    ref = torch.randn(200, 6)
    p = torch.tensor([3, 0, 5, 1, 4, 2])
    member = ref[:, p]  # member unit j is reference unit p[j]
    assert torch.equal(match_hidden_units(ref, member), p.argsort())


def test_unit_correlations_are_pearson_between_reference_and_member_units():
    ref = torch.tensor([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])  # unit 0 rises, unit 1 is constant
    member = torch.tensor([[6.0, 3.0], [4.0, 2.0], [2.0, 1.0]])  # unit 0 falls by 2, unit 1 falls by 1
    corr = unit_correlations(ref, member)
    assert corr.dtype == torch.float32
    assert torch.allclose(corr, torch.tensor([[-1.0, -1.0], [0.0, 0.0]]))  # constant unit: 0, not NaN


def test_assignment_is_global_not_greedy():
    # greedy takes 0.9 first and leaves 0.0; the best total is 0.8 + 0.85
    corr = torch.tensor([[0.9, 0.8], [0.85, 0.0]])
    assert assign_units(corr).tolist() == [1, 0]
    assert assign_units(torch.eye(3)).tolist() == [0, 1, 2]


def test_match_does_not_produce_nan_for_a_constant_unit():
    torch.manual_seed(2)
    ref, member = torch.randn(50, 4), torch.randn(50, 4)
    member[:, 2] = 3.0
    perm = match_hidden_units(ref, member)
    assert sorted(perm.tolist()) == [0, 1, 2, 3]


def test_alignment_of_a_permuted_copy_recovers_the_original_exactly(experts):
    gate_up, down, act = experts
    torch.manual_seed(3)
    probe = torch.randn(64, H)
    for e in range(8):
        perm = torch.randperm(WIDTH)
        pgu, pdn = permute_hidden_units(gate_up[e], down[e], perm)
        agu, adn = align_to_reference(gate_up[e], down[e], pgu, pdn, probe, act)
        assert torch.equal(agu, gate_up[e]), e
        assert torch.equal(adn, down[e]), e


def test_aligned_average_of_an_expert_and_its_permuted_copy_is_the_expert(experts):
    gate_up, down, act = experts
    torch.manual_seed(4)
    probe = torch.randn(64, H)
    pgu, pdn = permute_hidden_units(gate_up[0], down[0], torch.randperm(WIDTH))
    stack_gu, stack_dn = torch.stack([gate_up[0], pgu]), torch.stack([down[0], pdn])
    gu, dn = aligned_average(stack_gu, stack_dn, probe, act, reference=0)
    assert torch.equal(gu, gate_up[0]) and torch.equal(dn, down[0])
    plain_gu, _ = uniform_average(stack_gu, stack_dn)
    assert not torch.allclose(plain_gu, gate_up[0])  # without alignment the average is a different expert
    gu1, dn1 = aligned_average(stack_gu, stack_dn, probe, act, reference=1)
    assert torch.equal(gu1, pgu) and torch.equal(dn1, pdn)  # the reference member is never permuted


@pytest.mark.parametrize("reference", [-1, 3])
def test_aligned_average_refuses_a_reference_that_is_not_a_member(experts, reference):
    gate_up, down, act = experts
    with pytest.raises(ValueError, match="reference"):
        aligned_average(gate_up[:3], down[:3], torch.randn(8, H), act, reference=reference)


def test_aligned_average_of_distinct_experts_is_a_permutation_invariant_average(experts):
    gate_up, down, act = experts
    torch.manual_seed(5)
    probe = torch.randn(64, H)
    base = aligned_average(gate_up[:3], down[:3], probe, act, reference=0)
    pgu, pdn = permute_hidden_units(gate_up[2], down[2], torch.randperm(WIDTH))
    shuffled = aligned_average(
        torch.stack([gate_up[0], gate_up[1], pgu]),
        torch.stack([down[0], down[1], pdn]),
        probe,
        act,
        reference=0,
    )
    torch.testing.assert_close(base[0], shuffled[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(base[1], shuffled[1], rtol=1e-5, atol=1e-6)


def test_expert_activations_are_the_hidden_layer_that_down_proj_reads(experts):
    gate_up, down, act = experts
    x = torch.randn(5, H)
    acts = expert_activations(x, gate_up[0], act)
    assert acts.shape == (5, WIDTH)
    torch.testing.assert_close(acts @ down[0].T, expert_forward(x, gate_up[0], down[0], act))


# ---- TIES --------------------------------------------------------------------------------------------------

BASE = torch.tensor([10.0, 20.0, 30.0])
DELTAS = torch.tensor([[-2.0, 2.0, -1.0], [-2.0, 1.0, 4.0], [0.0, 3.0, 3.0], [4.0, -6.0, -6.0]])
MEMBERS = BASE + DELTAS  # the group mean is BASE because the deltas sum to zero in each column


def test_ties_by_hand_with_the_sum_rule_trim_two_thirds_of_each_member():
    # trim 0.7 keeps int(0.7 * 3) = 2 entries per member: m1 [-2, 2, 0], m2 [-2, 0, 4], m3 [0, 3, 3], m4 [0, -6, -6].
    # column 0: sum -4, sign -, agreeing -2 and -2: mean -2. column 1: sum -1, sign -, agreeing -6.
    # column 2: sum 1, sign +, agreeing 4 and 3: mean 3.5. Result is BASE + [-2, -6, 3.5].
    out = ties_tensor(MEMBERS, trim=0.7, sign_rule="mass")
    assert torch.equal(out, torch.tensor([8.0, 14.0, 33.5]))


def test_ties_by_hand_with_the_count_rule_differs_in_the_second_column():
    # column 1 has signs +, +, - among the kept entries (2, 3, -6): count says +, agreeing 2 and 3: mean 2.5.
    out = ties_tensor(MEMBERS, trim=0.7, sign_rule="count")
    assert torch.equal(out, torch.tensor([8.0, 22.5, 33.5]))


def test_ties_with_full_trim_and_scale_one_on_one_expert_returns_it(experts):
    gate_up, down, _ = experts
    for rule in ("mass", "count"):
        gu, dn = ties_merge(gate_up[5:6], down[5:6], trim=1.0, sign_rule=rule)
        assert torch.equal(gu, gate_up[5]) and torch.equal(dn, down[5])
        gu, dn = ties_merge(gate_up[5:6], down[5:6], trim=0.2, sign_rule=rule)
        assert torch.equal(gu, gate_up[5])  # no delta at all: the group mean is the expert


def test_ties_scale_multiplies_the_merged_delta():
    out = ties_tensor(MEMBERS, trim=0.7, sign_rule="mass", scale=2.0)
    assert torch.equal(out, BASE + 2.0 * torch.tensor([-2.0, -6.0, 3.5]))


def test_ties_trims_each_tensor_separately(experts):
    torch.manual_seed(6)
    gate_up = torch.randn(3, 2 * WIDTH, H) * 1e-3
    down = torch.randn(3, H, WIDTH) * 1e3
    gu, _ = ties_merge(gate_up, down, trim=0.5, sign_rule="mass")
    assert not torch.allclose(gu, gate_up.mean(0), rtol=0, atol=1e-9)  # entries of the small tensor were kept


def test_ties_trim_is_the_kept_fraction_by_hand():
    deltas = torch.tensor([[3.0, 1.0, -1.0], [-1.0, 4.0, 2.0], [-2.0, -5.0, -1.0]])  # columns sum to zero
    members = BASE + deltas
    # trim 0.4 keeps int(1.2) = 1 entry per member: [3, 0, 0], [0, 4, 0], [0, -5, 0].
    # column 0: only +3. column 1: 4 - 5 = -1 elects -, agreeing -5. column 2: nothing kept, stays at the base.
    assert torch.equal(ties_tensor(members, trim=0.4, sign_rule="mass"), BASE + torch.tensor([3.0, -5.0, 0.0]))
    # trim 1.0 keeps everything. Every column sums to zero, an exact tie, which elects + (the mergekit rule):
    # column 0 agreeing {3}: 3. column 1 agreeing {1, 4}: 2.5. column 2 agreeing {2}: 2.
    assert torch.equal(ties_tensor(members, trim=1.0, sign_rule="mass"), BASE + torch.tensor([3.0, 2.5, 2.0]))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(trim=0.0, sign_rule="mass"),
        dict(trim=1.2, sign_rule="mass"),
        dict(trim=-0.1, sign_rule="mass"),
        dict(trim=0.2, sign_rule="majority"),
        dict(trim=0.2, sign_rule="mass", scale=0.0),
    ],
)
def test_ties_refuses_bad_settings(experts, kwargs):
    gate_up, down, _ = experts
    with pytest.raises(ValueError):
        ties_merge(gate_up[:3], down[:3], **kwargs)


def test_ties_runs_in_float32_for_bfloat16_members(experts):
    gate_up, down, _ = experts
    low = ties_merge(gate_up[:4].bfloat16(), down[:4].bfloat16(), trim=0.2, sign_rule="mass")
    wide = ties_merge(gate_up[:4].bfloat16().float(), down[:4].bfloat16().float(), trim=0.2, sign_rule="mass")
    assert low[0].dtype == torch.float32
    assert torch.equal(low[0], wide[0]) and torch.equal(low[1], wide[1])


# ---- dispatch ----------------------------------------------------------------------------------------------


def test_apply_recipe_routes_each_recipe_to_its_function(experts):
    gate_up, down, act = experts
    g, d = gate_up[:4], down[:4]
    reap = torch.tensor([0.5, 0.1, 0.3, 0.2])
    probe = torch.randn(32, H)
    for name in ("avg", "fold_avg"):
        assert torch.equal(apply_recipe(name, g, d)[0], uniform_average(g, d)[0])
    assert torch.equal(apply_recipe("avg_reap", g, d, reap=reap)[0], weighted_average(g, d, reap)[0])
    assert torch.equal(apply_recipe("rep", g, d, reap=reap)[0], g[0])
    assert torch.equal(
        apply_recipe("align_avg", g, d, reap=reap, probe=probe, act_fn=act)[0],
        aligned_average(g, d, probe, act, reference=0)[0],
    )
    settings = {"trim": 0.2, "scale": 1.0, "sign_rule": "mass"}
    assert torch.equal(
        apply_recipe("ties", g, d, settings=settings)[0],
        ties_merge(g, d, trim=0.2, sign_rule="mass")[0],
    )


@pytest.mark.parametrize(
    ("recipe", "kwargs"),
    [
        ("none", {}),
        ("const", {}),
        ("median", {}),
        ("avg_reap", {}),
        ("rep", {}),
        ("align_avg", {}),
        ("ties", {}),
    ],
)
def test_apply_recipe_refuses_unknown_recipes_and_missing_inputs(experts, recipe, kwargs):
    gate_up, down, _ = experts
    with pytest.raises(ValueError):
        apply_recipe(recipe, gate_up[:3], down[:3], **kwargs)


def test_the_zero_recipe_gives_an_expert_whose_weights_are_all_zero_in_the_shape_of_a_member(experts):
    gate_up, down, _ = experts
    g, d = apply_recipe("zero", gate_up[:4], down[:4])
    assert g.shape == gate_up[0].shape and d.shape == down[0].shape
    assert g.dtype == d.dtype == torch.float32 and not bool(g.any()) and not bool(d.any())
    with pytest.raises(ValueError, match="same, non-zero number of members"):
        apply_recipe("zero", gate_up[:0], down[:0])
