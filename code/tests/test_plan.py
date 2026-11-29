"""plan.py: the serializable per-layer plan and its validation."""

import json

import pytest

from expert_soup.plan import (
    ARMS,
    DESIGN_ONLY_ARMS,
    FAMILY_A_ARMS,
    FAMILY_B_ARMS,
    FIXED_GROUPS,
    LayerPlan,
    PlanError,
    plans_from_json,
    plans_to_json,
    spec_of,
)

E, N = 16, 12  # 16 experts, 12 left in the stock arms


def example(arm: str, layer: int = 0) -> dict:
    """Keyword arguments of a valid plan of each arm for E=16 and N=12."""
    kw: dict = dict(
        layer=layer,
        arm=arm,
        num_experts=E,
        target_experts=N,
        groups=(),
        anchors=(),
        settings={},
        seed=None,
    )
    ties = {"trim": 0.2, "scale": 1.0, "sign_rule": "mass"}
    if arm in ("P-random", "P-freq", "P-REAP", "P-HOPE"):
        kw.update(kept=tuple(range(12)), removed=(12, 13, 14, 15), recipe="none")
        kw["seed"] = 7 if arm == "P-random" else None
    elif arm == "M-fold":
        kw.update(
            kept=tuple(range(12)),
            removed=(12, 13, 14, 15),
            groups=((12, 13), (14,), (15,)),
            anchors=(0, 3, 5),
            recipe="fold_avg",
        )
    elif arm in ("S1-avg", "S1-rep"):
        kw.update(
            kept=tuple(range(11)),
            removed=(11, 12, 13, 14, 15),
            groups=((11, 12, 13, 14, 15),),
            recipe="avg" if arm == "S1-avg" else "rep",
        )
    elif arm.startswith("S4"):
        kw.update(kept=tuple(range(8)), removed=tuple(range(8, 16)))
        kw["groups"] = ((8, 9), (10, 11), (12, 13), (14, 15))
        kw["recipe"] = {
            "S4-avg": "avg",
            "S4-rep": "rep",
            "S4-rand": "avg",
            "S4-sal": "avg_reap",
            "S4-align": "align_avg",
            "S4-TIES": "ties",
        }[arm]
        kw["settings"] = ties if arm == "S4-TIES" else {}
        kw["seed"] = 3 if arm == "S4-rand" else None
    elif arm in ("B-zero", "B-const"):
        kw.update(
            kept=tuple(range(12)),
            removed=(12, 13, 14, 15),
            recipe="none" if arm == "B-zero" else "const",
        )
    elif arm in ("B-rep4", "B-soup4", "B-soup4-TIES", "B-soup4-align"):
        kw.update(
            kept=tuple(range(12)),
            removed=(12, 13, 14, 15),
            groups=((12,), (13,), (14,), (15,)),
            recipe={"B-rep4": "rep", "B-soup4": "avg", "B-soup4-TIES": "ties", "B-soup4-align": "align_avg"}[arm],
        )
        kw["settings"] = ties if arm == "B-soup4-TIES" else {}
    elif arm == "B-soup1":
        kw.update(
            kept=tuple(range(12)),
            removed=(12, 13, 14, 15),
            groups=((12, 13, 14, 15),),
            recipe="avg",
        )
    elif arm == "B-cluster":
        kw.update(
            kept=(),
            removed=tuple(range(16)),
            groups=tuple(tuple(range(i, 16, 12)) if i < 4 else (i,) for i in range(12)),
            recipe="avg",
        )
    else:  # pragma: no cover
        raise AssertionError(arm)
    return kw


def test_every_arm_of_a0_2_is_known():
    assert set(FAMILY_A_ARMS) == {
        "P-random", "P-freq", "P-REAP", "P-HOPE", "M-fold", "S1-avg", "S1-rep",
        "S4-avg", "S4-rep", "S4-rand", "S4-sal", "S4-align", "S4-TIES",
    }  # fmt: skip
    assert set(FAMILY_B_ARMS) == {"B-zero", "B-const", "B-rep4", "B-soup1", "B-soup4", "B-cluster"}
    assert set(ARMS) == set(FAMILY_A_ARMS) | set(FAMILY_B_ARMS)


def test_the_two_design_only_arms_of_a0_26_are_outside_the_arms_of_the_study():
    assert set(DESIGN_ONLY_ARMS) == {"B-soup4-TIES", "B-soup4-align"}
    assert not set(DESIGN_ONLY_ARMS) & set(ARMS)  # "the two new arms do not enter A0.2"
    assert not set(DESIGN_ONLY_ARMS) & set(FAMILY_B_ARMS)
    for arm, recipe in (("B-soup4-TIES", "ties"), ("B-soup4-align", "align_avg")):
        spec = spec_of(arm)
        assert (spec.family, spec.group_mode, spec.n_groups, spec.recipe) == ("B", FIXED_GROUPS, 4, recipe)
        assert spec.new_experts == 0 and not spec.seed_required
    assert spec_of("B-soup4") is not spec_of("B-soup4-TIES")  # the same groups, a different recipe
    assert spec_of("B-soup4").n_groups == spec_of("B-soup4-TIES").n_groups == spec_of("B-soup4-align").n_groups


def test_spec_of_refuses_a_name_that_is_not_an_arm():
    with pytest.raises(PlanError, match="unknown arm"):
        spec_of("B-soup4-DARE")


@pytest.mark.parametrize("arm", [*sorted(ARMS), *DESIGN_ONLY_ARMS])
def test_a_valid_plan_of_every_arm_is_accepted_and_survives_a_json_round_trip(arm):
    plan = LayerPlan(**example(arm))
    again = LayerPlan.from_json(plan.to_json())
    assert again == plan
    assert again.to_json() == plan.to_json()


def test_json_is_plain_data_with_sorted_keys():
    plan = LayerPlan(**example("S4-TIES", layer=5))
    data = json.loads(plan.to_json())
    assert list(data) == sorted(data)
    assert data["groups"] == [[8, 9], [10, 11], [12, 13], [14, 15]]
    assert data["settings"] == {"scale": 1.0, "sign_rule": "mass", "trim": 0.2}
    assert data["layer"] == 5 and data["seed"] is None


def test_plan_helpers_report_family_and_new_expert_count():
    assert LayerPlan(**example("S4-avg")).family == "A"
    assert LayerPlan(**example("B-soup4")).family == "B"
    assert LayerPlan(**example("S4-avg")).new_experts == 4
    assert LayerPlan(**example("S1-rep")).new_experts == 1
    assert LayerPlan(**example("P-REAP")).new_experts == 0
    assert LayerPlan(**example("M-fold")).new_experts == 0


def bad(base_arm: str, **change):
    kw = example(base_arm)
    kw.update(change)
    return kw


@pytest.mark.parametrize(
    ("arm", "change", "message"),
    [
        ("P-REAP", dict(arm="P-Fisher"), "unknown arm"),
        ("P-REAP", dict(kept=(*range(11), 12)), "overlap|partition"),  # 12 in both
        ("P-REAP", dict(removed=(12, 13, 14)), "partition"),  # expert 15 nowhere
        ("P-REAP", dict(kept=(0, 0, *range(2, 12))), "sorted|distinct"),
        ("P-REAP", dict(kept=tuple(reversed(range(12)))), "sorted|distinct"),
        ("P-REAP", dict(removed=(12, 13, 14, 16)), "range"),
        (
            "P-REAP",
            dict(kept=tuple(range(11)), removed=(11, 12, 13, 14, 15)),
            "kept",
        ),  # 11 kept, N is 12
        ("P-REAP", dict(target_experts=0), "target"),
        ("P-REAP", dict(target_experts=17), "target"),
        ("P-REAP", dict(groups=((12, 13, 14, 15),)), "groups"),
        ("P-REAP", dict(recipe="avg"), "recipe"),
        ("P-REAP", dict(settings={"trim": 0.2}), "settings"),
        ("P-random", dict(seed=None), "seed"),
        ("S4-rand", dict(seed=None), "seed"),
        ("S4-avg", dict(groups=((8, 9), (10, 11), (12, 13), (14,))), "every removed"),
        ("S4-avg", dict(groups=((8, 9), (9, 10, 11), (12, 13), (14, 15))), "disjoint"),
        ("S4-avg", dict(groups=((8, 9, 10, 11), (12, 13), (14, 15))), "4 groups"),
        ("S4-avg", dict(groups=((8, 9), (10, 11), (12, 13), (14, 15), ())), "empty|4 groups"),
        ("S4-avg", dict(groups=((8, 9), (10, 11), (12, 13), (14, 7))), "not removed|sorted"),
        ("S4-avg", dict(groups=((9, 8), (10, 11), (12, 13), (14, 15))), "sorted"),
        ("S4-avg", dict(groups=((10, 11), (8, 9), (12, 13), (14, 15))), "order"),
        ("S4-avg", dict(kept=tuple(range(12)), removed=(12, 13, 14, 15)), "kept"),  # S4 keeps N-4
        ("S4-avg", dict(recipe="rep"), "recipe"),
        ("S4-TIES", dict(settings={}), "settings"),
        ("S4-TIES", dict(settings={"trim": 0.0, "scale": 1.0, "sign_rule": "mass"}), "trim"),
        ("S4-TIES", dict(settings={"trim": 1.5, "scale": 1.0, "sign_rule": "mass"}), "trim"),
        (
            "S4-TIES",
            dict(settings={"trim": 0.2, "scale": 1.0, "sign_rule": "majority"}),
            "sign_rule",
        ),
        ("S4-TIES", dict(settings={"trim": 0.2, "scale": 0.0, "sign_rule": "mass"}), "scale"),
        (
            "S4-TIES",
            dict(settings={"trim": 0.2, "scale": 1.0, "sign_rule": "mass", "dare": 1}),
            "settings",
        ),
        ("S1-avg", dict(groups=((11, 12), (13, 14, 15))), "1 group"),
        ("S1-avg", dict(groups=((11, 12, 13, 14),)), "every removed"),
        ("M-fold", dict(anchors=(0, 3)), "anchors"),
        ("M-fold", dict(anchors=(0, 3, 13)), "anchor.*kept"),
        ("M-fold", dict(anchors=(0, 3, 3)), "anchors.*distinct|sorted"),
        ("M-fold", dict(groups=((12, 13), (14,), ())), "empty"),
        ("M-fold", dict(groups=((12, 13), (14,))), "anchors"),
        ("S4-avg", dict(anchors=(1, 2, 3, 4)), "anchors"),
        ("B-zero", dict(kept=tuple(range(11)), removed=(11, 12, 13, 14, 15)), "kept"),
        ("B-soup4", dict(groups=((12, 13), (14, 15))), "4 groups"),
        ("B-soup4-TIES", dict(groups=((12, 13), (14, 15))), "4 groups"),
        ("B-soup4-TIES", dict(settings={}), "settings"),
        ("B-soup4-TIES", dict(settings={"trim": 0.0, "scale": 1.0, "sign_rule": "mass"}), "trim"),
        ("B-soup4-TIES", dict(recipe="avg", settings={}), "recipe"),
        ("B-soup4-TIES", dict(kept=tuple(range(8)), removed=tuple(range(8, 16))), "kept"),
        ("B-soup4-align", dict(settings={"trim": 0.2, "scale": 1.0, "sign_rule": "mass"}), "settings"),
        ("B-soup4-align", dict(recipe="avg"), "recipe"),
        ("B-soup4-align", dict(groups=((12, 13), (14, 15))), "4 groups"),
        ("B-cluster", dict(kept=tuple(range(4)), removed=tuple(range(4, 16))), "kept"),
        ("B-cluster", dict(groups=tuple((i,) for i in range(16))), "12 groups"),
    ],
)
def test_invalid_plans_are_refused(arm, change, message):
    with pytest.raises(PlanError, match=message):
        LayerPlan(**bad(arm, **change))


def test_plan_error_is_a_value_error():
    assert issubclass(PlanError, ValueError)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(layer="a"),
        lambda d: d.pop("kept"),
        lambda d: d.update(extra=1),
        lambda d: d.update(groups=[[8, 8]]),
    ],
)
def test_from_dict_refuses_malformed_or_invalid_data(mutate):
    d = LayerPlan(**example("S4-avg")).to_dict()
    mutate(d)
    with pytest.raises((PlanError, KeyError, TypeError)):
        LayerPlan.from_dict(d)


def test_model_plan_json_round_trip_and_uniformity():
    plans = [LayerPlan(**example("S4-avg", layer=i)) for i in range(3)]
    text = plans_to_json(plans)
    assert plans_from_json(text) == plans
    data = json.loads(text)
    assert data["format"] == 1 and len(data["layers"]) == 3


def test_model_plan_refuses_mixed_arms_sizes_duplicate_layers_and_other_formats():
    with pytest.raises(PlanError, match="arm"):
        plans_to_json([LayerPlan(**example("S4-avg", 0)), LayerPlan(**example("S4-rep", 1))])
    with pytest.raises(PlanError, match="duplicate"):
        plans_to_json([LayerPlan(**example("S4-avg", 0)), LayerPlan(**example("S4-avg", 0))])
    other = LayerPlan(**bad("P-REAP", layer=1, target_experts=15, kept=tuple(range(15)), removed=(15,)))
    with pytest.raises(PlanError, match="target"):
        plans_to_json([LayerPlan(**example("P-REAP", 0)), other])
    text = plans_to_json([LayerPlan(**example("S4-avg", 0))]).replace('"format": 1', '"format": 2')
    with pytest.raises(PlanError, match="format"):
        plans_from_json(text)


def test_s1_zero_of_a0_33_is_a_design_only_arm_of_gemma_outside_the_other_registries():
    from expert_soup.plan import GEMMA_DESIGN_ONLY_ARMS

    assert GEMMA_DESIGN_ONLY_ARMS == ("S1-zero",)
    spec = spec_of("S1-zero")
    assert (spec.family, spec.group_mode, spec.n_groups, spec.recipe) == ("A", FIXED_GROUPS, 1, "zero")
    assert spec.new_experts == 1 and not spec.seed_required
    for registry in (ARMS, DESIGN_ONLY_ARMS, FAMILY_A_ARMS, FAMILY_B_ARMS):
        assert "S1-zero" not in registry  # A0.2 and A0.26 stay as they were
    kw = example("S1-avg")
    kw.update(arm="S1-zero", recipe="zero")
    plan = LayerPlan(**kw)
    assert len(plan.kept) == N - 1 and plan.groups == (plan.removed,)
    assert LayerPlan.from_json(plan.to_json()) == plan


def test_a_zero_expert_takes_no_setting_and_only_its_own_recipe():
    kw = example("S1-avg")
    kw.update(arm="S1-zero", recipe="zero")
    with pytest.raises(PlanError, match="settings"):
        LayerPlan(**{**kw, "settings": {"trim": 0.2}})
    with pytest.raises(PlanError, match="recipe"):
        LayerPlan(**{**kw, "recipe": "avg"})
