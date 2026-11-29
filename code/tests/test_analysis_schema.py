"""soup_analysis.schema: names, the study plan and the soup rules."""

import json

import pytest

from expert_soup.plan import ARMS
from soup_analysis import schema


def test_families_and_primary_split_follow_a0_6():
    assert schema.FAMILIES == ("summary", "math", "code", "short_qa", "classification")
    assert schema.PRIMARY_FAMILIES == ("summary", "math", "code")
    assert schema.SAMPLED_FAMILIES == ("math", "code")
    assert schema.NOT_SAMPLED_FAMILIES == ("summary",)
    assert set(schema.SAMPLED_FAMILIES) | set(schema.NOT_SAMPLED_FAMILIES) == set(schema.PRIMARY_FAMILIES)
    assert schema.FORMAT_FLAGS == ("empty", "cut", "repeat", "unparseable")
    assert schema.ROLES == ("design", "validation", "test")


def test_arm_names_agree_with_the_core_library():
    study_arms = set(schema.FAMILY_A_ARMS) | set(schema.FAMILY_B_ARMS)
    assert study_arms == set(ARMS)
    assert set(schema.PRUNING_ARMS) <= set(schema.FAMILY_A_ARMS)


def test_eligible_soup_arms_are_the_six_of_a0_15_and_the_controls_are_never_eligible():
    assert schema.ELIGIBLE_SOUP_ARMS == ("S1-avg", "S4-avg", "S4-rand", "S4-sal", "S4-align", "S4-TIES")
    assert schema.CONTROL_ARMS == ("S1-rep", "S4-rep")
    assert not set(schema.ELIGIBLE_SOUP_ARMS) & set(schema.CONTROL_ARMS)
    assert set(schema.ELIGIBLE_SOUP_ARMS) | set(schema.CONTROL_ARMS) <= set(schema.FAMILY_A_ARMS)


def test_the_control_of_a_soup_arm_is_the_rep_arm_with_the_same_number_of_soups():
    assert schema.control_of("S1-avg") == "S1-rep"
    for arm in ("S4-avg", "S4-rand", "S4-sal", "S4-align", "S4-TIES"):
        assert schema.control_of(arm) == "S4-rep"
    for arm in ("S4-rep", "S1-rep", "P-REAP", "B-soup4", "S9-avg"):
        with pytest.raises(ValueError, match="eligible"):
            schema.control_of(arm)


def test_soup_count_is_the_number_after_the_s():
    assert schema.soup_count("S1-avg") == 1
    assert schema.soup_count("S4-align") == 4
    assert schema.soup_count("S12-x") == 12
    with pytest.raises(ValueError, match="soup count"):
        schema.soup_count("Sx-avg")
    with pytest.raises(ValueError, match="soup count"):
        schema.soup_count("P-REAP")


def test_default_plan_lists_baselines_at_rate_zero_and_arms_at_both_rates():
    plan = schema.StudyPlan.default()
    assert plan.arms["Full"] == (0,) and plan.arms["Identity"] == (0,) and plan.arms["No-model"] == (0,)
    assert plan.arms["P-random"] == (25, 50)
    for arm in (*schema.FAMILY_A_ARMS, *schema.FAMILY_B_ARMS):
        if arm != "P-random":
            assert plan.arms[arm] == (25, 50), arm
    assert plan.draws == (1, 2, 3, 4, 5)
    assert plan.families == schema.FAMILIES


def test_expected_runs_use_draw_zero_for_baselines_and_one_to_five_otherwise():
    plan = schema.StudyPlan(
        arms={"Full": (0,), "S4-avg": (25, 50)}, draws=(1, 2, 3, 4, 5), families=schema.FAMILIES, eligible_soup_arms=()
    )
    runs = plan.expected_runs()
    assert runs == [
        ("Full", 0, 0),
        *[("S4-avg", rate, draw) for rate in (25, 50) for draw in (1, 2, 3, 4, 5)],
    ]


def test_plan_requires_full():
    with pytest.raises(ValueError, match="Full"):
        schema.StudyPlan(
            arms={"S4-avg": (25, 50)}, draws=(1, 2, 3, 4, 5), families=schema.FAMILIES, eligible_soup_arms=()
        )


def test_plan_rejects_a_rate_zero_arm_that_is_not_a_baseline_and_a_baseline_at_a_real_rate():
    with pytest.raises(ValueError, match="rate"):
        schema.StudyPlan(
            arms={"Full": (0,), "S4-avg": (0,)}, draws=(1, 2, 3, 4, 5), families=schema.FAMILIES, eligible_soup_arms=()
        )
    with pytest.raises(ValueError, match="rate"):
        schema.StudyPlan(arms={"Full": (25,)}, draws=(1, 2, 3, 4, 5), families=schema.FAMILIES, eligible_soup_arms=())


def test_plan_json_round_trip_and_drop_of_arms_is_explicit(tmp_path):
    plan = schema.StudyPlan.default()
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan.to_dict()))
    assert schema.StudyPlan.from_json(path) == plan
    smaller = {
        **plan.to_dict(),
        "arms": {k: v for k, v in plan.to_dict()["arms"].items() if k != "S4-TIES"},
        "eligible_soup_arms": [a for a in schema.ELIGIBLE_SOUP_ARMS if a != "S4-TIES"],
    }
    path.write_text(json.dumps(smaller))
    assert "S4-TIES" not in schema.StudyPlan.from_json(path).arms


def test_arms_at_rate_lists_the_arms_present_at_that_rate():
    plan = schema.StudyPlan(
        arms={"Full": (0,), "S4-avg": (25, 50), "B-const": (50,)},
        draws=(1, 2, 3, 4, 5),
        families=schema.FAMILIES,
        eligible_soup_arms=(),
    )
    assert plan.arms_at(50) == ("S4-avg", "B-const")
    assert plan.arms_at(25) == ("S4-avg",)


def test_the_default_plan_lists_the_eligible_arms_explicitly():
    plan = schema.StudyPlan.default()
    assert plan.eligible_soup_arms == schema.ELIGIBLE_SOUP_ARMS
    assert plan.to_dict()["eligible_soup_arms"] == list(schema.ELIGIBLE_SOUP_ARMS)


def test_a_plan_cannot_make_a_control_or_any_other_arm_eligible():
    base = schema.StudyPlan.default().to_dict()
    for bad in ("S1-rep", "S4-rep", "P-REAP", "B-soup4", "S9-avg"):
        with pytest.raises(ValueError, match="cannot be eligible"):
            schema.StudyPlan(
                arms={k: tuple(v) for k, v in base["arms"].items()},
                draws=schema.DRAWS,
                families=schema.FAMILIES,
                eligible_soup_arms=(*schema.ELIGIBLE_SOUP_ARMS, bad),
            )


def test_an_eligible_arm_needs_to_be_in_the_plan_and_so_does_its_control():
    arms = dict.fromkeys(schema.BASELINE_ARMS, (0,))
    arms.update({"S4-avg": (25, 50), "S4-rep": (25, 50)})
    plan = schema.StudyPlan(arms=arms, draws=schema.DRAWS, families=schema.FAMILIES, eligible_soup_arms=("S4-avg",))
    assert plan.eligible_soup_arms == ("S4-avg",)
    with pytest.raises(ValueError, match="S1-avg"):
        schema.StudyPlan(arms=arms, draws=schema.DRAWS, families=schema.FAMILIES, eligible_soup_arms=("S1-avg",))
    no_control = {k: v for k, v in arms.items() if k != "S4-rep"}
    with pytest.raises(ValueError, match="control S4-rep"):
        schema.StudyPlan(arms=no_control, draws=schema.DRAWS, families=schema.FAMILIES, eligible_soup_arms=("S4-avg",))


def test_a_plan_file_without_the_eligible_list_is_refused(tmp_path):
    raw = schema.StudyPlan.default().to_dict()
    del raw["eligible_soup_arms"]
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="eligible_soup_arms"):
        schema.StudyPlan.from_json(path)
