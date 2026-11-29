"""select.py: kept sets, groups of removed experts, nearest kept expert, and the plan of every arm."""

import pytest
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from expert_soup.plan import ARMS
from expert_soup.select import (
    cluster_groups,
    fold_groups,
    kept_by_freq,
    kept_by_reap,
    kept_explicit,
    kept_from_pruned,
    kept_random,
    nearest_kept,
    plan_layer,
    random_groups,
)

# ---- kept sets ---------------------------------------------------------------------------------------------


def test_random_kept_set_is_seeded_sorted_distinct_and_sized():
    a = kept_random(256, 192, seed=3)
    assert a == kept_random(256, 192, seed=3)
    assert a != kept_random(256, 192, seed=4)
    assert len(a) == 192 and list(a) == sorted(set(a)) and min(a) >= 0 and max(a) < 256


def test_random_kept_set_edges():
    assert kept_random(5, 5, seed=0) == (0, 1, 2, 3, 4)
    assert kept_random(5, 0, seed=0) == ()
    with pytest.raises(ValueError, match="n_keep"):
        kept_random(5, 6, seed=0)
    with pytest.raises(ValueError, match="n_keep"):
        kept_random(5, -1, seed=0)


def test_kept_by_score_takes_the_best_and_breaks_ties_by_the_lower_expert_index():
    scores = torch.tensor([1.0, 5.0, 1.0, 1.0, 3.0])
    assert kept_by_reap(scores, 2) == (1, 4)
    assert kept_by_reap(scores, 3) == (0, 1, 4)  # three-way tie at 1.0: expert 0 wins
    assert kept_by_reap(scores, 5) == (0, 1, 2, 3, 4)
    assert kept_by_freq(torch.tensor([2, 2, 2, 9]), 2) == (0, 3)


def test_kept_by_score_refuses_nan_and_a_bad_size():
    with pytest.raises(ValueError, match="NaN"):
        kept_by_reap(torch.tensor([1.0, float("nan"), 2.0]), 1)
    with pytest.raises(ValueError, match="n_keep"):
        kept_by_reap(torch.tensor([1.0, 2.0]), 3)


def test_explicit_kept_set_is_checked_and_sorted_and_pruned_ids_are_complemented():
    assert kept_explicit([5, 1, 3], 6, 3) == (1, 3, 5)
    with pytest.raises(ValueError, match="size"):
        kept_explicit([1, 3], 6, 3)
    with pytest.raises(ValueError, match="distinct"):
        kept_explicit([1, 1, 3], 6, 3)
    with pytest.raises(ValueError, match="range"):
        kept_explicit([1, 3, 6], 6, 3)
    assert kept_from_pruned([4, 0], 6) == (1, 2, 3, 5)


# ---- clustering --------------------------------------------------------------------------------------------


def sim_from_blocks(n: int, pairs: dict[tuple[int, int], float], default: float = 0.0) -> torch.Tensor:
    s = torch.full((n, n), default)
    for (i, j), v in pairs.items():
        s[i, j] = s[j, i] = v
    s.fill_diagonal_(1.0)
    return s


def test_average_linkage_not_single_linkage():
    # a=0 b=1 c=2 d=3. a-b 0.9 merge first. c is close to a (0.85) but far from b (0.05): average 0.45.
    s = sim_from_blocks(4, {(0, 1): 0.9, (2, 3): 0.8, (0, 2): 0.85, (1, 2): 0.05})
    assert cluster_groups(s, range(4), 2) == (
        (0, 1),
        (2, 3),
    )  # single linkage would give ((0, 1, 2), (3,))


def test_cluster_cut_at_k_groups_on_a_block_structure():
    s = sim_from_blocks(
        6,
        {(0, 1): 0.9, (2, 3): 0.8, (4, 5): 0.7, **{(i, j): 0.3 for i in (0, 1) for j in (2, 3)}}
        | {(i, j): 0.1 for i in (0, 1) for j in (4, 5)}
        | {(i, j): 0.2 for i in (2, 3) for j in (4, 5)},
    )
    assert cluster_groups(s, range(6), 3) == ((0, 1), (2, 3), (4, 5))
    assert cluster_groups(s, range(6), 2) == ((0, 1, 2, 3), (4, 5))
    assert cluster_groups(s, range(6), 1) == ((0, 1, 2, 3, 4, 5),)
    assert cluster_groups(s, range(6), 6) == tuple((i,) for i in range(6))


def test_cluster_ties_go_to_the_lowest_expert_indices():
    flat = sim_from_blocks(4, {(i, j): 0.5 for i in range(4) for j in range(i + 1, 4)})
    assert cluster_groups(flat, range(4), 2) == ((0, 1, 2), (3,))
    assert cluster_groups(flat, range(4), 3) == ((0, 1), (2,), (3,))
    # the same on members that are not 0..n-1: ids, not positions, decide
    assert cluster_groups(flat, [3, 1, 2], 2) == ((1, 2), (3,))


def test_cluster_works_on_a_subset_and_returns_original_ids_in_canonical_order():
    s = sim_from_blocks(8, {(2, 5): 0.9, (3, 7): 0.8, (2, 3): 0.1, (2, 7): 0.1, (5, 3): 0.1, (5, 7): 0.1})
    assert cluster_groups(s, [7, 5, 3, 2], 2) == ((2, 5), (3, 7))


def test_cluster_agrees_with_scipy_average_linkage_on_random_data():
    torch.manual_seed(0)
    for n, k in [(12, 2), (12, 4), (30, 5), (30, 7)]:
        emb = torch.nn.functional.normalize(torch.randn(n, 6), dim=1)
        s = emb @ emb.T
        mine = {frozenset(g) for g in cluster_groups(s, range(n), k)}
        dist = (1 - s).clamp_min(0).fill_diagonal_(0).double().numpy()
        labels = fcluster(linkage(squareform(dist, checks=False), method="average"), k, criterion="maxclust")
        theirs = {frozenset(i for i in range(n) if labels[i] == lab) for lab in set(labels)}
        assert mine == theirs


@pytest.mark.parametrize(
    ("members", "k", "message"),
    [
        ([0, 1, 2], 0, "k"),
        ([0, 1, 2], 4, "k"),
        ([0, 0, 1], 2, "distinct"),
        ([0, 9], 1, "range"),
        ([], 1, "members"),
    ],
)
def test_cluster_refuses_bad_arguments(members, k, message):
    with pytest.raises(ValueError, match=message):
        cluster_groups(torch.eye(4), members, k)


def test_cluster_refuses_a_similarity_that_is_not_square_symmetric_and_finite():
    with pytest.raises(ValueError, match="symmetric"):
        cluster_groups(torch.tensor([[1.0, 0.2], [0.9, 1.0]]), [0, 1], 1)
    with pytest.raises(ValueError, match="square"):
        cluster_groups(torch.ones(2, 3), [0, 1], 1)
    with pytest.raises(ValueError, match="finite"):
        cluster_groups(torch.tensor([[1.0, float("nan")], [float("nan"), 1.0]]), [0, 1], 1)


# ---- random groups, nearest kept, fold ---------------------------------------------------------------------


def test_random_groups_have_equal_size_when_divisible_and_are_seeded():
    members = list(range(20, 36))
    g = random_groups(members, 4, seed=1)
    assert [len(x) for x in g] == [4, 4, 4, 4]
    assert sorted(m for x in g for m in x) == members
    assert g == random_groups(members, 4, seed=1) and g != random_groups(members, 4, seed=2)
    assert all(list(x) == sorted(x) for x in g)
    assert [x[0] for x in g] == sorted(x[0] for x in g)


def test_random_groups_differ_in_size_by_at_most_one_otherwise():
    g = random_groups(list(range(10)), 4, seed=0)
    assert sorted(len(x) for x in g) == [2, 2, 3, 3]
    assert sorted(m for x in g for m in x) == list(range(10))
    with pytest.raises(ValueError, match="k"):
        random_groups([0, 1], 3, seed=0)


def test_nearest_kept_is_the_most_similar_kept_expert_with_lower_index_on_ties():
    s = sim_from_blocks(6, {(4, 0): 0.2, (4, 1): 0.7, (4, 2): 0.7, (5, 0): 0.9, (5, 1): 0.1, (5, 2): 0.1})
    assert nearest_kept(s, removed=[4, 5], kept=[0, 1, 2]) == {4: 1, 5: 0}


def test_fold_groups_collect_removed_experts_under_their_anchor():
    s = sim_from_blocks(7, {(4, 0): 0.9, (5, 0): 0.8, (6, 2): 0.9, (4, 1): 0.1})
    groups, anchors = fold_groups(s, removed=[4, 5, 6], kept=[0, 1, 2, 3])
    assert (groups, anchors) == (((4, 5), (6,)), (0, 2))


# ---- the plan of every arm ---------------------------------------------------------------------------------

E, N = 16, 12


@pytest.fixture(scope="module")
def inputs():
    torch.manual_seed(0)
    emb = torch.nn.functional.normalize(torch.randn(E, 5), dim=1)
    return dict(
        counts=torch.randint(1, 100, (E,)),
        reap=torch.rand(E) + 0.1,
        similarity=emb @ emb.T,
    )


def make(arm, inputs, **kw):
    defaults = dict(
        seed=2,
        hope_kept=tuple(range(11, -1, -1)),
        ties={"trim": 0.2, "scale": 1.0, "sign_rule": "mass"},
    )
    defaults.update(kw)
    return plan_layer(arm, 0, E, N, **inputs, **defaults)


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_plan_layer_gives_a_valid_deterministic_plan_for_every_arm(arm, inputs):
    plan = make(arm, inputs)
    assert plan.arm == arm
    assert plan == make(arm, inputs)
    assert plan.to_json() == make(arm, inputs).to_json()


def test_plan_layer_kept_sets_follow_the_arm(inputs):
    reap_order = sorted(range(E), key=lambda e: (-float(inputs["reap"][e]), e))
    assert make("P-REAP", inputs).kept == tuple(sorted(reap_order[:N]))
    assert make("B-zero", inputs).kept == make("P-REAP", inputs).kept == make("M-fold", inputs).kept
    freq_order = sorted(range(E), key=lambda e: (-int(inputs["counts"][e]), e))
    assert make("P-freq", inputs).kept == tuple(sorted(freq_order[:N]))
    assert make("P-random", inputs).kept == kept_random(E, N, 2)
    assert make("P-HOPE", inputs).kept == tuple(range(12))
    assert make("S1-avg", inputs).kept == tuple(sorted(reap_order[: N - 1]))
    assert make("S4-avg", inputs).kept == tuple(sorted(reap_order[: N - 4]))
    assert make("B-cluster", inputs).kept == ()


def test_plan_layer_groups_follow_the_arm(inputs):
    s4 = make("S4-avg", inputs)
    assert s4.groups == cluster_groups(inputs["similarity"], s4.removed, 4)
    assert make("S4-rep", inputs).groups == s4.groups == make("S4-TIES", inputs).groups
    assert make("S4-rand", inputs).groups == random_groups(s4.removed, 4, 2)
    assert make("S1-avg", inputs).groups == (make("S1-avg", inputs).removed,)
    b4 = make("B-rep4", inputs)
    assert b4.groups == make("B-soup4", inputs).groups == cluster_groups(inputs["similarity"], b4.removed, 4)
    assert make("B-soup1", inputs).groups == (b4.removed,)
    assert make("B-cluster", inputs).groups == cluster_groups(inputs["similarity"], range(E), N)
    fold = make("M-fold", inputs)
    assert dict(zip(fold.anchors, fold.groups, strict=True))
    for anchor, group in zip(fold.anchors, fold.groups, strict=True):
        for m in group:
            assert nearest_kept(inputs["similarity"], [m], fold.kept)[m] == anchor


def test_plan_layer_of_the_design_only_arms_gives_the_kept_set_and_groups_of_b_soup4(inputs):
    """A0.26: B-soup4-TIES and B-soup4-align differ from B-soup4 in the recipe only."""
    base = make("B-soup4", inputs)
    for arm, recipe in (("B-soup4-TIES", "ties"), ("B-soup4-align", "align_avg")):
        plan = make(arm, inputs)
        assert plan.arm == arm and plan.recipe == recipe and plan.family == "B"
        assert (plan.kept, plan.removed, plan.groups) == (base.kept, base.removed, base.groups)
    assert make("B-soup4-TIES", inputs).settings == {"trim": 0.2, "scale": 1.0, "sign_rule": "mass"}
    assert make("B-soup4-align", inputs).settings == {}
    with pytest.raises(ValueError, match="ties"):
        plan_layer("B-soup4-TIES", 0, E, N, **inputs)
    with pytest.raises(ValueError, match="similarity"):
        plan_layer("B-soup4-align", 0, E, N, counts=inputs["counts"], reap=inputs["reap"])


def test_plan_layer_refuses_missing_inputs(inputs):
    with pytest.raises(ValueError, match="hope_kept"):
        plan_layer("P-HOPE", 0, E, N, **inputs)
    with pytest.raises(ValueError, match="seed"):
        plan_layer("P-random", 0, E, N, **inputs)
    with pytest.raises(ValueError, match="ties"):
        plan_layer("S4-TIES", 0, E, N, **inputs)
    with pytest.raises(ValueError, match="similarity"):
        plan_layer("S4-avg", 0, E, N, counts=inputs["counts"], reap=inputs["reap"])
    with pytest.raises(ValueError, match="reap"):
        plan_layer("P-REAP", 0, E, N, counts=inputs["counts"])
    with pytest.raises(ValueError, match="size"):
        plan_layer("P-HOPE", 0, E, N, **inputs, hope_kept=(0, 1, 2))
