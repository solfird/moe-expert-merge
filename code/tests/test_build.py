"""build.py: apply a plan to the tensors of one layer, stock format (family A) and redirect description (family B)."""

from dataclasses import replace

import pytest
import torch

from expert_soup.build import (
    LayerInputs,
    RedirectLayer,
    StockLayer,
    build_layer,
    build_redirect_layer,
    build_stock_layer,
    digest,
    soup_router_row,
)
from expert_soup.plan import FAMILY_A_ARMS, FAMILY_B_ARMS, LayerPlan
from expert_soup.recipes import ZeroWeightError, permute_hidden_units, ties_merge
from expert_soup.reference import Replacement
from expert_soup.select import plan_layer
from expert_soup.weights import MoEWeights

TIES = {"trim": 0.2, "scale": 1.0, "sign_rule": "mass"}
N = 6  # 25% removed from 8 experts


def target_of(arm: str) -> int:
    """B-rep4 and B-soup4 need at least four removed experts, so the fixture keeps 3 of 8 for them."""
    return 3 if arm in ("B-rep4", "B-soup4") else N


# ---- the new router row -------------------------------------------------------------------------------------


def test_router_row_is_the_direction_of_the_weighted_mean_with_the_weighted_mean_norm():
    rows = torch.tensor([[3.0, 0.0], [0.0, 4.0], [1.0, 1.0]])
    row = soup_router_row(rows, torch.tensor([1, 1, 0]))  # the third expert was never selected: weight zero
    assert torch.allclose(row, torch.tensor([2.1, 2.8]))  # direction (0.6, 0.8), norm (3 + 4) / 2 = 3.5


def test_router_row_weights_follow_selection_frequency():
    rows = torch.tensor([[3.0, 0.0], [0.0, 4.0]])
    row = soup_router_row(rows, torch.tensor([3, 1]))
    mean = torch.tensor([2.25, 1.0])  # (3 * (3, 0) + 1 * (0, 4)) / 4
    expected = mean / mean.norm() * 3.25  # norm (3 * 3 + 1 * 4) / 4
    assert torch.allclose(row, expected)
    assert row.norm().item() == pytest.approx(3.25, abs=1e-6)


def test_router_row_of_one_member_is_that_row_and_a_zero_count_only_member_is_refused():
    rows = torch.tensor([[3.0, 4.0]])
    assert torch.allclose(soup_router_row(rows, torch.tensor([7])), rows[0])
    with pytest.raises(ZeroWeightError):
        soup_router_row(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 0]))


def test_router_row_refuses_rows_whose_weighted_mean_cancels():
    with pytest.raises(ValueError, match="direction"):
        soup_router_row(torch.tensor([[1.0, 0.0], [-1.0, 0.0]]), torch.tensor([2, 2]))


def test_router_row_is_computed_in_float32_and_returns_the_row_dtype():
    rows = torch.tensor([[3.0, 0.0], [0.0, 4.0]]).bfloat16()
    row = soup_router_row(rows, torch.tensor([1, 1]))
    assert row.dtype == torch.bfloat16
    assert torch.allclose(row.float(), torch.tensor([2.1, 2.8]).bfloat16().float())


# ---- one hand-made layer: E=6, H=2, I=1 --------------------------------------------------------------------


def hand_layer() -> MoEWeights:
    """Expert e has gate_up = (e+1) * identity and down = (e, -e)^T, router row e = (e+1, 0)."""
    e = torch.arange(6.0)
    gate_up = (e + 1).reshape(6, 1, 1) * torch.eye(2)
    down = torch.stack([e, -e], dim=1).reshape(6, 2, 1)
    router = torch.stack([e + 1, torch.zeros(6)], dim=1)
    return MoEWeights(
        router=router,
        gate_up_proj=gate_up,
        down_proj=down,
        shared_gate_proj=torch.zeros(1, 2),
        shared_up_proj=torch.zeros(1, 2),
        shared_down_proj=torch.zeros(2, 1),
        shared_expert_gate=torch.zeros(1, 2),
        top_k=2,
    )


def hand_plan(arm, kept, groups, recipe, *, anchors=(), settings=None, seed=None, target=4) -> LayerPlan:
    removed = tuple(e for e in range(6) if e not in kept)
    return LayerPlan(
        layer=0, arm=arm, num_experts=6, target_experts=target, kept=tuple(kept), removed=removed,
        groups=tuple(groups), anchors=tuple(anchors), recipe=recipe, settings=settings or {}, seed=seed,
    )  # fmt: skip


HAND_INPUTS = LayerInputs(
    counts=torch.tensor([5, 5, 5, 1, 1, 0]),
    reap=torch.tensor([0.4, 0.3, 0.2, 0.2, 0.9, 0.5]),
    probe=None,
    constants=torch.arange(12.0).reshape(6, 2),
)


# counts without a zero, for arms whose groups include single experts
S4_INPUTS = LayerInputs(counts=torch.tensor([5, 5, 5, 1, 1, 2]), reap=HAND_INPUTS.reap, probe=None, constants=None)


def scale_of(layer: StockLayer, slot: int) -> float:
    assert torch.equal(layer.gate_up_proj[slot], layer.gate_up_proj[slot][0, 0] * torch.eye(2))
    return float(layer.gate_up_proj[slot][0, 0])


def test_hand_p_reap_keeps_the_given_experts_and_deletes_their_router_rows():
    w = hand_layer()
    out = build_stock_layer(hand_plan("P-REAP", (0, 1, 2, 5), (), "none"), w, HAND_INPUTS)
    assert out.origins == ((0,), (1,), (2,), (5,))
    assert torch.equal(out.gate_up_proj, w.gate_up_proj[[0, 1, 2, 5]])
    assert torch.equal(out.down_proj, w.down_proj[[0, 1, 2, 5]])
    assert torch.equal(out.router, w.router[[0, 1, 2, 5]])


def test_hand_fold_averages_an_anchor_and_everything_folded_into_it_in_one_step():
    w = hand_layer()
    plan = hand_plan("M-fold", (0, 1, 2, 3), ((4, 5),), "fold_avg", anchors=(2,))
    out = build_stock_layer(plan, w, HAND_INPUTS)
    assert out.origins == ((0,), (1,), (2, 4, 5), (3,))
    # expert 2 with 4 and 5: scale (3 + 5 + 6) / 3, down (2 + 4 + 5) / 3; one step, not (2 + 4) / 2 then + 5
    assert scale_of(out, 2) == pytest.approx(14 / 3)
    assert torch.allclose(out.down_proj[2], torch.tensor([[11 / 3], [-11 / 3]]))
    for slot, e in ((0, 0), (1, 1), (3, 3)):  # kept experts that received nothing are unchanged
        assert torch.equal(out.gate_up_proj[slot], w.gate_up_proj[e])
        assert torch.equal(out.down_proj[slot], w.down_proj[e])
    assert torch.equal(out.router, w.router[[0, 1, 2, 3]])  # no new row, no change


def test_hand_s1_avg_adds_one_soup_after_the_kept_experts_and_one_router_row():
    w = hand_layer()
    out = build_stock_layer(hand_plan("S1-avg", (0, 1, 2), ((3, 4, 5),), "avg", target=4), w, HAND_INPUTS)
    assert out.origins == ((0,), (1,), (2,), (3, 4, 5))
    assert scale_of(out, 3) == pytest.approx(5.0)  # mean of 4, 5, 6
    assert torch.allclose(out.down_proj[3], torch.tensor([[4.0], [-4.0]]))  # mean of 3, 4, 5
    # router rows (4, 0), (5, 0), (6, 0) with counts 1, 1, 0: direction (1, 0), norm (4 + 5) / 2
    assert torch.allclose(out.router[3], torch.tensor([4.5, 0.0]))
    assert out.router.shape[0] == out.gate_up_proj.shape[0] == out.down_proj.shape[0] == 4


def test_hand_s1_rep_keeps_the_best_reap_member_unchanged_with_the_router_row_of_the_soup():
    w = hand_layer()
    avg = build_stock_layer(hand_plan("S1-avg", (0, 1, 2), ((3, 4, 5),), "avg"), w, HAND_INPUTS)
    rep = build_stock_layer(hand_plan("S1-rep", (0, 1, 2), ((3, 4, 5),), "rep"), w, HAND_INPUTS)
    assert torch.equal(rep.gate_up_proj[3], w.gate_up_proj[4])  # REAP scores 0.2, 0.9, 0.5: expert 4
    assert torch.equal(rep.down_proj[3], w.down_proj[4])
    assert torch.equal(rep.router, avg.router)  # exactly the rows of S1-avg


def test_hand_s4_avg_sal_rand_and_rep():
    w = hand_layer()
    groups = ((0, 1), (2, 3), (4,), (5,))
    kw = dict(kept=(), target=4)
    avg = build_stock_layer(hand_plan("S4-avg", groups=groups, recipe="avg", **kw), w, S4_INPUTS)
    assert avg.origins == groups
    assert [scale_of(avg, s) for s in range(4)] == pytest.approx([1.5, 3.5, 5.0, 6.0])
    assert torch.allclose(avg.down_proj[0], torch.tensor([[0.5], [-0.5]]))
    assert torch.equal(avg.gate_up_proj[2], w.gate_up_proj[4])  # a group of one is the expert itself
    sal_inputs = LayerInputs(
        counts=S4_INPUTS.counts,
        reap=torch.tensor([1.0, 3.0, 0.2, 0.6, 0.9, 0.5]),
        probe=None,
        constants=None,
    )
    sal = build_stock_layer(hand_plan("S4-sal", groups=groups, recipe="avg_reap", **kw), w, sal_inputs)
    assert scale_of(sal, 0) == pytest.approx(1.75)  # weights 1/4, 3/4 on scales 1, 2
    assert scale_of(sal, 1) == pytest.approx(3.75)  # weights 0.2/0.8 = 1/4, 3/4 on scales 3, 4
    assert torch.allclose(sal.down_proj[0], torch.tensor([[0.75], [-0.75]]))
    all_zero = LayerInputs(S4_INPUTS.counts, torch.zeros(6), None, None)
    with pytest.raises(ZeroWeightError):  # every REAP score of group (0, 1) is 0: the weighted average is undefined
        build_stock_layer(hand_plan("S4-sal", groups=groups, recipe="avg_reap", **kw), w, all_zero)
    rand = build_stock_layer(hand_plan("S4-rand", groups=groups, recipe="avg", seed=9, **kw), w, S4_INPUTS)
    assert torch.equal(rand.gate_up_proj, avg.gate_up_proj)  # same groups, same recipe: same experts
    rep = build_stock_layer(hand_plan("S4-rep", groups=groups, recipe="rep", **kw), w, S4_INPUTS)
    assert torch.equal(rep.gate_up_proj[0], w.gate_up_proj[0])  # REAP 0.4 against 0.3
    assert torch.equal(rep.gate_up_proj[1], w.gate_up_proj[2])  # REAP 0.2 against 0.2: the lower id
    assert torch.equal(rep.router, avg.router)


def test_s4_ties_on_a_group_of_one_returns_the_expert_and_on_a_pair_calls_ties():
    w = hand_layer()
    groups = ((0, 1), (2, 3), (4,), (5,))
    out = build_stock_layer(hand_plan("S4-TIES", (), groups, "ties", settings=TIES, target=4), w, S4_INPUTS)
    assert torch.equal(out.gate_up_proj[2], w.gate_up_proj[4]) and torch.equal(out.down_proj[3], w.down_proj[5])
    expected_gu, expected_dn = ties_merge(w.gate_up_proj[[0, 1]], w.down_proj[[0, 1]], trim=0.2, sign_rule="mass")
    assert torch.equal(out.gate_up_proj[0], expected_gu) and torch.equal(out.down_proj[0], expected_dn)


def test_s4_align_of_an_expert_and_its_permuted_copy_is_the_expert():
    torch.manual_seed(0)
    gate_up, down = torch.randn(5, 8, 4), torch.randn(5, 4, 4)  # H=4, I=4
    original_gu, original_dn = gate_up[0].clone(), down[0].clone()
    gate_up[1], down[1] = permute_hidden_units(gate_up[0], down[0], torch.tensor([3, 1, 0, 2]))
    w = MoEWeights(
        router=torch.randn(5, 4), gate_up_proj=gate_up, down_proj=down,
        shared_gate_proj=torch.zeros(1, 4), shared_up_proj=torch.zeros(1, 4), shared_down_proj=torch.zeros(4, 1),
        shared_expert_gate=torch.zeros(1, 4), top_k=1,
    )  # fmt: skip
    plan = LayerPlan(
        layer=0, arm="S4-align", num_experts=5, target_experts=4, kept=(), removed=(0, 1, 2, 3, 4),
        groups=((0, 1), (2,), (3,), (4,)), anchors=(), recipe="align_avg", settings={}, seed=None,
    )  # fmt: skip
    inputs = LayerInputs(
        counts=torch.ones(5, dtype=torch.long), reap=torch.tensor([0.9, 0.1, 0.3, 0.3, 0.3]),
        probe=torch.randn(64, 4), constants=None,
    )  # fmt: skip
    out = build_stock_layer(plan, w, inputs)
    assert torch.equal(out.gate_up_proj[0], original_gu) and torch.equal(out.down_proj[0], original_dn)


# ---- bit identity, dtype, determinism ----------------------------------------------------------------------


def to_bfloat16(w: MoEWeights) -> MoEWeights:
    tensors = ("router", "gate_up_proj", "down_proj", "shared_gate_proj", "shared_up_proj", "shared_down_proj")
    return replace(
        w, shared_expert_gate=w.shared_expert_gate.bfloat16(), **{k: getattr(w, k).bfloat16() for k in tensors}
    )


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


@pytest.mark.parametrize("arm", ["P-REAP", "S1-avg", "S1-rep", "S4-avg", "S4-rep", "S4-sal", "S4-align", "S4-TIES"])
def test_kept_experts_and_their_router_rows_are_bit_identical_in_bfloat16(calibrated, arm):
    cal = calibrated[0]
    w = to_bfloat16(cal.weights)
    plan = plan_layer(
        arm,
        0,
        8,
        N,
        counts=cal.inputs.counts,
        reap=cal.inputs.reap,
        similarity=cal.similarity,
        ties=TIES,
    )
    out = build_stock_layer(plan, w, cal.inputs)
    k = len(plan.kept)
    assert out.gate_up_proj.dtype == out.down_proj.dtype == out.router.dtype == torch.bfloat16
    assert torch.equal(bits(out.gate_up_proj[:k]), bits(w.gate_up_proj[list(plan.kept)]))
    assert torch.equal(bits(out.down_proj[:k]), bits(w.down_proj[list(plan.kept)]))
    assert torch.equal(bits(out.router[:k]), bits(w.router[list(plan.kept)]))


@pytest.mark.parametrize("arm", FAMILY_A_ARMS + FAMILY_B_ARMS)
def test_building_twice_gives_identical_bytes(calibrated, arm):
    cal = calibrated[1]
    plan = plan_layer(
        arm, 1, 8, target_of(arm), counts=cal.inputs.counts, reap=cal.inputs.reap, similarity=cal.similarity,
        seed=5, hope_kept=(0, 2, 3, 4, 6, 7), ties=TIES,
    )  # fmt: skip
    a = build_layer(plan, cal.weights, cal.inputs)
    b = build_layer(plan, cal.weights, cal.inputs)
    assert digest(a) == digest(b)
    assert len(digest(a)) == 64


def test_digest_changes_when_a_single_value_changes(calibrated):
    cal = calibrated[0]
    plan = plan_layer("S4-avg", 0, 8, N, counts=cal.inputs.counts, reap=cal.inputs.reap, similarity=cal.similarity)
    a = build_stock_layer(plan, cal.weights, cal.inputs)
    changed = StockLayer(a.router.clone(), a.gate_up_proj.clone(), a.down_proj.clone(), a.origins)
    changed.gate_up_proj[0, 0, 0] += 1e-6
    assert digest(a) != digest(changed)


# ---- family A on the tiny model: counts, router rows, rep against avg ---------------------------------------


@pytest.mark.parametrize("arm", FAMILY_A_ARMS)
def test_stock_layers_have_n_experts_and_n_router_rows(calibrated, arm):
    """Invariant I3 on the fixture."""
    cal = calibrated[0]
    plan = plan_layer(
        arm, 0, 8, N, counts=cal.inputs.counts, reap=cal.inputs.reap, similarity=cal.similarity,
        seed=5, hope_kept=(0, 2, 3, 4, 6, 7), ties=TIES,
    )  # fmt: skip
    out = build_layer(plan, cal.weights, cal.inputs)
    assert isinstance(out, StockLayer)
    assert out.router.shape == (N, 16) and out.gate_up_proj.shape == (N, 16, 16) and out.down_proj.shape == (N, 16, 8)
    assert len(out.origins) == N
    assert out.as_weights(cal.weights).top_k == cal.weights.top_k


@pytest.mark.parametrize(("rep", "avg"), [("S1-rep", "S1-avg"), ("S4-rep", "S4-avg")])
def test_rep_arms_have_exactly_the_router_rows_of_the_avg_arms(calibrated, rep, avg):
    for cal in calibrated:
        kw = dict(counts=cal.inputs.counts, reap=cal.inputs.reap, similarity=cal.similarity)
        a = build_stock_layer(plan_layer(avg, 0, 8, N, **kw), cal.weights, cal.inputs)
        r = build_stock_layer(plan_layer(rep, 0, 8, N, **kw), cal.weights, cal.inputs)
        assert torch.equal(a.router, r.router)
        assert a.origins == r.origins
        slot = next(s for s, members in enumerate(a.origins) if len(members) > 1 and s >= len(a.origins) - 4)
        assert not torch.equal(a.gate_up_proj[slot], r.gate_up_proj[slot])  # a soup differs from its representative


def test_new_router_rows_have_the_weighted_mean_norm_and_the_direction_of_the_weighted_mean(
    calibrated,
):
    cal = calibrated[0]
    plan = plan_layer("S4-avg", 0, 8, N, counts=cal.inputs.counts, reap=cal.inputs.reap, similarity=cal.similarity)
    out = build_stock_layer(plan, cal.weights, cal.inputs)
    for slot, group in enumerate(plan.groups, start=len(plan.kept)):
        rows = cal.weights.router[list(group)]
        c = cal.inputs.counts[list(group)].float()
        mean = (c[:, None] * rows).sum(0) / c.sum()
        assert out.router[slot].norm().item() == pytest.approx(
            ((c * rows.norm(dim=1)).sum() / c.sum()).item(), rel=1e-5
        )
        cos = torch.dot(out.router[slot], mean) / (out.router[slot].norm() * mean.norm())
        assert cos.item() == pytest.approx(1.0, abs=1e-5)


def test_a_never_selected_expert_has_weight_zero_in_the_router_row(calibrated):
    cal = calibrated[0]
    counts = cal.inputs.counts.clone()
    plan = plan_layer("S1-avg", 0, 8, N, counts=counts, reap=cal.inputs.reap, similarity=cal.similarity)
    victim = plan.groups[0][0]
    counts[victim] = 0
    inputs = LayerInputs(counts, cal.inputs.reap, cal.inputs.probe, cal.inputs.constants)
    out = build_stock_layer(plan, cal.weights, inputs)
    rest = list(plan.groups[0][1:])
    expected = soup_router_row(cal.weights.router[rest], counts[rest])
    assert torch.allclose(out.router[-1], expected, atol=1e-6)


def test_building_refuses_mismatched_inputs(calibrated):
    cal = calibrated[0]
    kw = dict(counts=cal.inputs.counts, reap=cal.inputs.reap, similarity=cal.similarity)
    s4 = plan_layer("S4-align", 0, 8, N, **kw)
    with pytest.raises(ValueError, match="probe"):
        build_stock_layer(s4, cal.weights, LayerInputs(cal.inputs.counts, cal.inputs.reap, None, None))
    with pytest.raises(ValueError, match="family"):
        build_stock_layer(plan_layer("B-soup1", 0, 8, N, **kw), cal.weights, cal.inputs)
    with pytest.raises(ValueError, match="family"):
        build_redirect_layer(plan_layer("S4-avg", 0, 8, N, **kw), cal.weights, cal.inputs)
    with pytest.raises(ValueError, match="experts"):
        build_stock_layer(
            plan_layer(
                "S4-avg",
                0,
                16,
                12,
                counts=torch.ones(16),
                reap=torch.rand(16),
                similarity=torch.eye(16),
            ),
            cal.weights,
            cal.inputs,
        )
    with pytest.raises(ValueError, match="top_k"):
        build_stock_layer(plan_layer("P-REAP", 0, 8, 1, **kw), cal.weights, cal.inputs)  # N=1 below top_k=2
    with pytest.raises(ValueError, match="constants"):
        build_redirect_layer(
            plan_layer("B-const", 0, 8, N, **kw),
            cal.weights,
            LayerInputs(cal.inputs.counts, cal.inputs.reap, None, None),
        )
    with pytest.raises(ValueError, match="counts"):
        build_stock_layer(
            plan_layer("S1-avg", 0, 8, N, **kw),
            cal.weights,
            LayerInputs(None, cal.inputs.reap, None, None),
        )
    with pytest.raises(ValueError, match="shape"):
        build_stock_layer(
            plan_layer("S1-avg", 0, 8, N, **kw),
            cal.weights,
            LayerInputs(torch.ones(3), cal.inputs.reap, None, None),
        )


# ---- family B: the redirect description --------------------------------------------------------------------


def test_b_zero_with_no_removed_expert_has_no_replacement(calibrated):
    cal = calibrated[0]
    plan = plan_layer("B-zero", 0, 8, 8, counts=cal.inputs.counts, reap=cal.inputs.reap)
    out = build_redirect_layer(plan, cal.weights, cal.inputs)
    assert out.kept == tuple(range(8)) and dict(out.spec.replacements) == {}


def test_hand_redirect_layers():
    w = hand_layer()
    zero = build_redirect_layer(hand_plan("B-zero", (0, 1, 2, 3), (), "none"), w, HAND_INPUTS)
    assert zero.kept == (0, 1, 2, 3) and zero.removed == (4, 5)
    assert dict(zero.spec.replacements) == {4: Replacement("zero"), 5: Replacement("zero")}
    const = build_redirect_layer(hand_plan("B-const", (0, 1, 2, 3), (), "const"), w, HAND_INPUTS)
    assert dict(const.spec.replacements) == {4: Replacement("const", 0), 5: Replacement("const", 1)}
    assert torch.equal(const.spec.constants, HAND_INPUTS.constants[[4, 5]])
    soup1 = build_redirect_layer(hand_plan("B-soup1", (0, 1, 2), ((3, 4, 5),), "avg", target=3), w, HAND_INPUTS)
    assert dict(soup1.spec.replacements) == {m: Replacement("extra", 0) for m in (3, 4, 5)}
    assert torch.allclose(soup1.spec.extra_gate_up[0], 5.0 * torch.eye(2))
    assert torch.allclose(soup1.spec.extra_down[0], torch.tensor([[4.0], [-4.0]]))
    rep = build_redirect_layer(hand_plan("B-rep4", (0, 1), ((2,), (3,), (4,), (5,)), "rep", target=2), w, HAND_INPUTS)
    assert torch.equal(rep.spec.extra_gate_up, w.gate_up_proj[[2, 3, 4, 5]])  # unchanged copies
    assert rep.extra_origins == ((2,), (3,), (4,), (5,))
    soup4 = build_redirect_layer(
        hand_plan("B-soup4", (0,), ((1, 2), (3,), (4,), (5,)), "avg", target=1), w, HAND_INPUTS
    )
    assert dict(soup4.spec.replacements) == {
        1: Replacement("extra", 0),
        2: Replacement("extra", 0),
        3: Replacement("extra", 1),
        4: Replacement("extra", 2),
        5: Replacement("extra", 3),
    }
    assert torch.allclose(soup4.spec.extra_gate_up[0], 2.5 * torch.eye(2))  # mean of 2 and 3
    assert torch.allclose(soup4.spec.extra_down[0], torch.tensor([[1.5], [-1.5]]))  # mean of 1 and 2


def test_b_cluster_replaces_every_expert_by_its_group_average_and_keeps_none(calibrated):
    cal = calibrated[0]
    plan = plan_layer(
        "B-cluster",
        0,
        8,
        N,
        counts=cal.inputs.counts,
        reap=cal.inputs.reap,
        similarity=cal.similarity,
    )
    out = build_redirect_layer(plan, cal.weights, cal.inputs)
    assert out.kept == () and set(out.spec.replacements) == set(range(8))
    assert out.spec.extra_gate_up.shape[0] == N
    for g, group in enumerate(plan.groups):
        assert all(out.spec.replacements[m] == Replacement("extra", g) for m in group)
        assert torch.allclose(out.spec.extra_gate_up[g], cal.weights.gate_up_proj[list(group)].mean(0), atol=1e-7)


def test_b_cluster_with_one_group_per_expert_is_the_identity(calibrated):
    cal = calibrated[0]
    plan = plan_layer(
        "B-cluster",
        0,
        8,
        8,
        counts=cal.inputs.counts,
        reap=cal.inputs.reap,
        similarity=cal.similarity,
    )
    out = build_redirect_layer(plan, cal.weights, cal.inputs)
    assert torch.equal(out.spec.extra_gate_up, cal.weights.gate_up_proj)
    assert torch.equal(out.spec.extra_down, cal.weights.down_proj)


@pytest.mark.parametrize("arm", FAMILY_B_ARMS)
def test_every_redirect_arm_gives_a_spec_that_the_reference_accepts(calibrated, arm):
    from expert_soup.reference import redirect_reference

    cal = calibrated[0]
    plan = plan_layer(
        arm,
        0,
        8,
        target_of(arm),
        counts=cal.inputs.counts,
        reap=cal.inputs.reap,
        similarity=cal.similarity,
    )
    out = build_layer(plan, cal.weights, cal.inputs)
    assert isinstance(out, RedirectLayer)
    result = redirect_reference(cal.hidden[:30], cal.weights, out.spec)
    assert torch.isfinite(result.output).all()
