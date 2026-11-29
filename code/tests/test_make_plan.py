"""The whole-model plan maker (amendment A0.18): the plan of any arm of A0.2 from the statistics and the probe of one
calibration draw and the full-precision vendor weights read one layer at a time.

The expected values are computed here, independently of the module: kept sets by a plain sort, the similarity by a
float64 numpy loop written from the definition of A0.3, the groups by scipy's average linkage."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from assemble_support import raw_files, rounded_to_bf16, write_vendor_folder
from mlx_support import calibrate
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from expert_soup.plan import (
    ARMS,
    DESIGN_ONLY_ARMS,
    FAMILY_A_ARMS,
    FAMILY_B_ARMS,
    plans_from_json,
    plans_to_json,
)
from expert_soup.select import kept_random, random_groups

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from calibrate_support import run_tiny_calibration  # noqa: E402

from expert_soup import make_plan  # noqa: E402
from expert_soup.assemble import VendorFolder  # noqa: E402
from expert_soup.calibrate import CalibrationFolder  # noqa: E402
from expert_soup.make_plan import MakePlanError, make_plans  # noqa: E402
from expert_soup.mlx_side import RECIPE_4BIT, convert_checkpoint  # noqa: E402

E = 8
RATES = {25: 6, 50: 4}  # experts left on the tiny model of 8 experts
BUILDABLE = [a for a in ARMS if a != "B-cluster"]
HOPE_ARMS = ["P-HOPE"]


@pytest.fixture(scope="module")
def world(tmp_path_factory, wide_model, wide_calibrated):
    root = tmp_path_factory.mktemp("make_plan")
    vendor = write_vendor_folder(wide_model, root / "vendor", dtype="float32", layout="vendor")
    return root, vendor, wide_calibrated


def provider(calibrated):
    return lambda layer: calibrated[layer].inputs


def top(scores, n: int) -> tuple[int, ...]:
    """The `n` best by score, a lower expert id winning a tie: written by hand."""
    order = sorted(range(len(scores)), key=lambda e: (-float(scores[e]), e))
    return tuple(sorted(order[:n]))


def hope_kept_for(inputs, kept_count: int, layers=(0, 1)) -> dict[int, tuple[int, ...]]:
    """A kept set as `hope solve` could give it: here the experts with the largest selection counts."""
    return {layer: top(inputs(layer).counts, kept_count) for layer in layers}


def slow_similarity(probe: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor) -> np.ndarray:
    """A0.3 written from the definition, float64: every expert on the probe, cosine of outputs averaged over tokens."""
    x = probe.double().numpy()
    gu, dn = gate_up.double().numpy(), down.double().numpy()
    width = dn.shape[2]
    outs = []
    for e in range(gu.shape[0]):
        gate, up = x @ gu[e, :width].T, x @ gu[e, width:].T
        outs.append(((gate / (1 + np.exp(-gate))) * up) @ dn[e].T)
    unit = []
    for out in outs:
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        unit.append(np.where(norm > 0, out / np.where(norm > 0, norm, 1), 0.0))
    return np.array(
        [[float((unit[a] * unit[b]).sum(axis=1).mean()) for b in range(len(unit))] for a in range(len(unit))]
    )


def scipy_groups(similarity: np.ndarray, members: tuple[int, ...], k: int) -> set[tuple[int, ...]]:
    sub = similarity[np.ix_(members, members)]
    distance = 1.0 - sub
    np.fill_diagonal(distance, 0.0)
    labels = fcluster(linkage(squareform((distance + distance.T) / 2, checks=False), method="average"), k, "maxclust")
    parts: dict[int, list[int]] = {}
    for member, label in zip(members, labels, strict=True):
        parts.setdefault(int(label), []).append(member)
    return {tuple(sorted(p)) for p in parts.values()}


# ---- the rates ------------------------------------------------------------------------------------------------


def test_the_rate_gives_the_number_of_removed_experts_and_refuses_what_is_not_a_whole_number():
    assert make_plan.removed_per_layer(256, 25) == 64 and make_plan.removed_per_layer(256, 50) == 128
    assert make_plan.removed_per_layer(256, 75) == 192  # A0.24: the Level 2 look at 64 experts kept
    assert make_plan.removed_per_layer(8, 25) == 2 and make_plan.removed_per_layer(8, 75) == 6
    with pytest.raises(MakePlanError, match="whole number"):
        make_plan.removed_per_layer(10, 25)
    for bad in (0, 10, 60, 100):
        with pytest.raises(MakePlanError, match="25, 50 or 75"):
            make_plan.removed_per_layer(256, bad)


def test_the_command_line_takes_the_rate_75_and_refuses_the_others():
    args = ["--vendor", "v", "--calibration", "c", "--arm", "P-REAP", "--draw", "1", "--out", "o"]
    assert make_plan.build_parser().parse_args([*args, "--rate", "75"]).rate == 75
    assert make_plan.main([*args, "--rate", "60"]) == 2


# ---- every arm ------------------------------------------------------------------------------------------------


def test_every_arm_of_a02_is_covered_and_b_cluster_is_refused_with_the_amendment_cited(world):
    _, vendor, calibrated = world
    assert set(BUILDABLE) | {"B-cluster"} == set(ARMS) and len(BUILDABLE) == 18
    with pytest.raises(MakePlanError, match=r"A0\.18") as error:
        make_plans(VendorFolder(vendor), provider(calibrated), arm="B-cluster", rate=50, draw=1)
    assert "B-cluster" in str(error.value) and "on hold" in str(error.value)
    with pytest.raises(MakePlanError, match="unknown arm"):
        make_plans(VendorFolder(vendor), provider(calibrated), arm="B-magic", rate=50, draw=1)


def build(world, arm: str, rate: int, draw: int = 1, **kwargs):
    _, vendor, calibrated = world
    if arm == "P-HOPE":
        kwargs.setdefault("hope_kept", hope_kept_for(provider(calibrated), RATES[rate]))
    return make_plans(VendorFolder(vendor), provider(calibrated), arm=arm, rate=rate, draw=draw, **kwargs)


@pytest.mark.parametrize("rate", [25, 50])
@pytest.mark.parametrize("arm", BUILDABLE)
def test_each_arm_gives_a_valid_plan_for_every_layer_with_the_same_arm_count_and_target(world, arm, rate):
    try:
        plans = build(world, arm, rate)
    except MakePlanError as error:
        # the tiny model has 8 experts: 4 groups of removed experts need 4 removed experts, 25% removes 2
        assert arm in ("B-rep4", "B-soup4") and rate == 25 and "layer 0" in str(error)
        return
    assert [p.layer for p in plans] == [0, 1] and {p.arm for p in plans} == {arm}
    assert {p.num_experts for p in plans} == {E} and {p.target_experts for p in plans} == {RATES[rate]}
    assert plans_from_json(plans_to_json(plans)) == plans


def test_the_two_family_b_arms_that_need_four_removed_experts_are_refused_when_there_are_fewer_with_the_layer_named(
    world,
):
    for arm in ("B-rep4", "B-soup4"):
        with pytest.raises(MakePlanError, match=r"layer 0.*number of members 2"):
            build(world, arm, 25)


def test_the_pruning_arms_take_their_kept_set_from_the_statistic_of_their_rule(world):
    _, _, calibrated = world
    n = RATES[50]
    for layer, plan in enumerate(build(world, "P-freq", 50)):
        assert plan.kept == top(calibrated[layer].inputs.counts, n)
    for layer, plan in enumerate(build(world, "P-REAP", 50)):
        assert plan.kept == top(calibrated[layer].inputs.reap, n)
    for plan in build(world, "P-REAP", 25):
        assert len(plan.kept) == 6 and plan.groups == () and plan.recipe == "none"
    kept = hope_kept_for(provider(calibrated), n)
    for layer, plan in enumerate(build(world, "P-HOPE", 50, hope_kept=kept)):
        assert plan.kept == kept[layer]


def test_p_random_and_s4_rand_use_the_draw_number_as_their_seed(world):
    for draw in (1, 4):
        for plan in build(world, "P-random", 50, draw=draw):
            assert plan.seed == draw and plan.kept == kept_random(E, 4, draw)
        for plan in build(world, "S4-rand", 50, draw=draw):
            assert plan.seed == draw and plan.groups == random_groups(plan.removed, 4, draw)
    assert build(world, "P-random", 50, draw=1)[0].kept != build(world, "P-random", 50, draw=2)[0].kept
    assert build(world, "P-REAP", 50, draw=3)[0].seed is None  # the seed is recorded for the random arms only


def test_the_soups_take_the_reap_kept_set_minus_their_slots_and_group_the_rest(world):
    _, _, calibrated = world
    for layer, plan in enumerate(build(world, "S1-avg", 25)):
        assert plan.kept == top(calibrated[layer].inputs.reap, 5) and plan.groups == (plan.removed,)
    for layer, plan in enumerate(build(world, "S1-rep", 50)):
        assert plan.kept == top(calibrated[layer].inputs.reap, 3) and len(plan.groups) == 1
    for layer, plan in enumerate(build(world, "S4-avg", 25)):
        assert plan.kept == top(calibrated[layer].inputs.reap, 2) and len(plan.groups) == 4
        assert sorted(m for g in plan.groups for m in g) == list(plan.removed) and len(plan.removed) == 6


def test_the_groups_of_s4_are_the_average_linkage_clusters_of_the_probe_similarity_computed_in_float64_by_hand(world):
    _, vendor, calibrated = world
    v = VendorFolder(vendor)
    for arm in ("S4-avg", "S4-rep", "S4-sal", "S4-align", "S4-TIES"):
        for layer, plan in enumerate(build(world, arm, 25)):
            w = v.layer(layer)
            similarity = slow_similarity(calibrated[layer].inputs.probe, w.gate_up_proj, w.down_proj)
            assert set(plan.groups) == scipy_groups(similarity, plan.removed, 4), (arm, layer)


def test_m_fold_folds_each_removed_expert_into_the_kept_expert_it_is_most_similar_to(world):
    _, vendor, calibrated = world
    v = VendorFolder(vendor)
    for layer, plan in enumerate(build(world, "M-fold", 50)):
        w = v.layer(layer)
        similarity = slow_similarity(calibrated[layer].inputs.probe, w.gate_up_proj, w.down_proj)
        for anchor, group in zip(plan.anchors, plan.groups, strict=True):
            for member in group:
                best = max(plan.kept, key=lambda k, m=member: (round(float(similarity[m, k]), 9), -k))
                assert best == anchor
        assert plan.kept == top(calibrated[layer].inputs.reap, 4)


def test_s4_ties_records_its_settings_and_a_trim_can_be_given(world):
    default = build(world, "S4-TIES", 25)[0]
    assert default.settings == {"trim": 0.2, "scale": 1.0, "sign_rule": "mass"}  # A0.3, A0.13
    other = build(world, "S4-TIES", 25, ties={"trim": 0.5, "scale": 1.0, "sign_rule": "mass"})[0]
    assert other.settings["trim"] == 0.5 and other.groups == default.groups
    with pytest.raises(MakePlanError, match="TIES"):
        build(world, "S4-avg", 25, ties={"trim": 0.5, "scale": 1.0, "sign_rule": "mass"})
    with pytest.raises(MakePlanError, match="trim"):
        build(world, "S4-TIES", 25, ties={"trim": 0.0, "scale": 1.0, "sign_rule": "mass"})


def test_the_family_b_arms_keep_the_reap_set_and_describe_what_answers_the_removed_experts(world):
    _, _, calibrated = world
    for arm in FAMILY_B_ARMS:
        if arm == "B-cluster":
            continue
        for layer, plan in enumerate(build(world, arm, 50)):
            assert plan.family == "B" and plan.kept == top(calibrated[layer].inputs.reap, 4)
            expected_groups = {"B-zero": 0, "B-const": 0, "B-soup1": 1, "B-rep4": 4, "B-soup4": 4}[arm]
            assert len(plan.groups) == expected_groups
    assert FAMILY_A_ARMS and len(FAMILY_A_ARMS) + len(FAMILY_B_ARMS) == len(ARMS)


# ---- the design-only arms of A0.26 ---------------------------------------------------------------------------


@pytest.mark.parametrize("rate", [50, 75])
@pytest.mark.parametrize("arm", DESIGN_ONLY_ARMS)
def test_a_design_only_arm_has_the_kept_set_and_the_four_groups_of_b_soup4_at_the_same_rate(world, arm, rate):
    """A0.26: "the kept set and the four groups of B-soup4 at the same rate. Only the recipe differs"."""
    reference, plans = build(world, "B-soup4", rate), build(world, arm, rate)
    assert [p.layer for p in plans] == [0, 1] and {p.arm for p in plans} == {arm} and {p.family for p in plans} == {"B"}
    for got, want in zip(plans, reference, strict=True):
        assert got.kept == want.kept and got.removed == want.removed and got.groups == want.groups
        assert (got.num_experts, got.target_experts) == (want.num_experts, want.target_experts)
    assert plans_from_json(plans_to_json(plans)) == plans
    if rate == 75:  # 6 removed experts in 4 groups: the groups are not singletons, so equality says something
        assert sorted(len(g) for g in plans[0].groups) != [1, 1, 1, 1] and len(plans[0].removed) == 6


def test_the_design_only_arms_carry_their_recipe_and_settings(world):
    ties = build(world, "B-soup4-TIES", 75)
    assert {p.recipe for p in ties} == {"ties"}
    assert all(p.settings == {"trim": 0.2, "scale": 1.0, "sign_rule": "mass"} for p in ties)  # A0.3, A0.13, A0.26
    other = build(world, "B-soup4-TIES", 75, ties={"trim": 0.5, "scale": 1.0, "sign_rule": "mass"})
    assert other[0].settings["trim"] == 0.5 and other[0].groups == ties[0].groups
    align = build(world, "B-soup4-align", 75)
    assert {p.recipe for p in align} == {"align_avg"} and all(p.settings == {} and p.seed is None for p in align)
    with pytest.raises(MakePlanError, match="TIES"):
        build(world, "B-soup4-align", 75, ties={"trim": 0.5, "scale": 1.0, "sign_rule": "mass"})


def test_the_command_line_takes_the_design_only_arms_and_not_a_made_up_one():
    args = ["--vendor", "v", "--calibration", "c", "--draw", "1", "--out", "o", "--rate", "75"]
    for arm in DESIGN_ONLY_ARMS:
        assert make_plan.build_parser().parse_args([*args, "--arm", arm]).arm == arm
    assert make_plan.main([*args, "--arm", "B-soup4-DARE"]) == 2


def test_the_design_only_arms_are_not_among_the_arms_of_the_study_but_are_planned_here(world):
    assert not set(DESIGN_ONLY_ARMS) & set(ARMS)
    assert all(make_plan.needs_similarity(arm) for arm in DESIGN_ONLY_ARMS)
    with pytest.raises(MakePlanError, match="unknown arm"):
        make_plans(VendorFolder(world[1]), provider(world[2]), arm="B-soup4-DARE", rate=50, draw=1)


def test_a_stock_soup_whose_group_was_never_selected_is_refused_at_plan_time_with_the_layer_and_group(world):
    """A0.13: no fallback is defined, the build stops. The plan stops first, with the same reason."""
    _, vendor, calibrated = world
    inputs = calibrated[0].inputs
    zeroed = inputs.counts.clone()
    good = build(world, "S1-avg", 25)[0]
    zeroed[list(good.removed)] = 0  # every member of the single group was never selected

    def stats(layer: int):
        from dataclasses import replace

        return replace(calibrated[layer].inputs, counts=zeroed) if layer == 0 else calibrated[layer].inputs

    with pytest.raises(MakePlanError, match=r"layer 0.*group 0.*never selected") as error:
        make_plans(VendorFolder(vendor), stats, arm="S1-avg", rate=25, draw=1)
    assert "A0.13" in str(error.value)
    # the redirect arms have no router row, so the same statistics are fine for them
    assert make_plans(VendorFolder(vendor), stats, arm="B-soup1", rate=50, draw=1)


# ---- what is read -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arm", ["P-freq", "P-REAP", "P-random", "S1-avg", "S1-rep", "S4-rand", "B-zero", "B-const", "B-soup1"]
)
def test_arms_without_clustering_read_no_expert_tensor_from_the_vendor_folder(world, monkeypatch, arm):
    reads = []
    real = VendorFolder.layer
    monkeypatch.setattr(VendorFolder, "layer", lambda self, layer: reads.append(layer) or real(self, layer))
    build(world, arm, 50)
    assert reads == []


@pytest.mark.parametrize(
    "arm", ["M-fold", "S4-avg", "S4-rep", "S4-sal", "S4-align", "S4-TIES", "B-rep4", "B-soup4", *DESIGN_ONLY_ARMS]
)
def test_arms_that_cluster_or_fold_read_one_vendor_layer_at_a_time_in_order(world, monkeypatch, arm):
    reads = []
    real = VendorFolder.layer
    monkeypatch.setattr(VendorFolder, "layer", lambda self, layer: reads.append(layer) or real(self, layer))
    build(world, arm, 50)
    assert reads == [0, 1]


def test_the_similarity_is_computed_on_the_probe_of_the_calibration_run_with_the_vendor_tensors(world, monkeypatch):
    _, _, calibrated = world
    seen = []
    real = make_plan.probe_similarity

    def spy(probe, gate_up, down, act_fn, *args):
        seen.append((probe, gate_up.shape, gate_up.dtype))
        return real(probe, gate_up, down, act_fn, *args)

    monkeypatch.setattr(make_plan, "probe_similarity", spy)
    build(world, "S4-avg", 25)
    assert [s[1] for s in seen] == [(8, 128, 64)] * 2 and all(s[2] == torch.float32 for s in seen)
    for layer, (probe, _, _) in enumerate(seen):
        assert torch.equal(probe, calibrated[layer].inputs.probe)


def test_the_similarity_of_bf16_vendor_weights_is_the_float32_computation_and_equals_the_hand_written_one(
    tmp_path, wide_model
):
    """The real vendor tensors are bf16. They are cast to float32 per expert, so the result is the one of float32."""
    rounded = rounded_to_bf16(wide_model)
    calibrated = calibrate(rounded)
    vendor = VendorFolder(write_vendor_folder(rounded, tmp_path / "v", dtype="bfloat16", layout="vendor"))
    w = vendor.layer(1)
    assert w.gate_up_proj.dtype == torch.bfloat16
    got = make_plan.layer_similarity(w, calibrated[1].inputs.probe)
    assert got.dtype == torch.float32
    expected = slow_similarity(calibrated[1].inputs.probe, w.gate_up_proj, w.down_proj)
    assert float(np.abs(got.numpy() - expected).max()) < 1e-5
    assert float(np.abs(expected - expected.T).max()) < 1e-9 and float(expected.min()) > -1.0001


# ---- P-HOPE's file ----------------------------------------------------------------------------------------


def write_hope(path: Path, inputs, removed: int, edit=None) -> Path:
    kept = hope_kept_for(inputs, E - removed)
    obj = {str(layer): [e for e in range(E) if e not in set(k)] for layer, k in kept.items()}
    if edit is not None:
        edit(obj)
    path.write_text(json.dumps(obj))
    return path


def test_the_hope_file_is_read_in_the_format_hope_solve_writes(tmp_path, world):
    _, vendor, calibrated = world
    path = write_hope(tmp_path / "pruned.json", provider(calibrated), 4)
    kept = make_plan.load_hope_pruned(path, VendorFolder(vendor).layers, E, 4)
    assert kept == hope_kept_for(provider(calibrated), 4)
    assert all(len(k) == 4 and list(k) == sorted(k) for k in kept.values())


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda o: o.pop("1"), "cover all 2 MoE layers"),
        (lambda o: o.update({"2": [0, 1, 2, 3]}), "cover all 2 MoE layers"),
        (lambda o: o.update({"1": o["1"][:3]}), "layer 1 .* 3 experts"),
        (lambda o: o.update({"0": [0, 0, 1, 2]}), "layer 0 .* distinct"),
        (lambda o: o.update({"0": [0, 1, 2, 99]}), "layer 0 .* out of range"),
        (lambda o: o.update({"0": [0, 1, 2, "3"]}), "layer 0 .* integers"),
        (lambda o: o.update({"0": [0, 1, 2, True]}), "layer 0 .* integers"),
        (lambda o: o.update({"0": 3}), "layer 0 .* list"),
        (lambda o: o.update({"x": [1]}), "key"),
    ],
)
def test_a_hope_file_that_hope_prune_would_refuse_or_that_does_not_fit_the_rate_is_refused(
    tmp_path, world, edit, message
):
    _, vendor, calibrated = world
    path = write_hope(tmp_path / "pruned.json", provider(calibrated), 4, edit)
    with pytest.raises(MakePlanError, match=message) as error:
        make_plan.load_hope_pruned(path, VendorFolder(vendor).layers, E, 4)
    assert "pruned.json" in str(error.value)


def test_the_hope_keys_count_the_moe_layers_from_zero_and_are_mapped_to_the_layers_of_the_model(tmp_path):
    """A model whose MoE layers are 3 and 5: the keys of the file are 0 and 1, as `hope prune` reads them."""
    path = tmp_path / "pruned.json"
    path.write_text(json.dumps({"0": [0, 1], "1": [7, 6]}))
    kept = make_plan.load_hope_pruned(path, (3, 5), 8, 2)
    assert kept == {3: (2, 3, 4, 5, 6, 7), 5: (0, 1, 2, 3, 4, 5)}
    path.write_text(json.dumps({"3": [0, 1], "5": [7, 6]}))
    with pytest.raises(MakePlanError, match="cover all 2 MoE layers"):
        make_plan.load_hope_pruned(path, (3, 5), 8, 2)
    path.write_text(json.dumps({"0": [0, 1], "00": [7, 6]}))
    with pytest.raises(MakePlanError, match="cover all 2 MoE layers"):
        make_plan.load_hope_pruned(path, (3, 5), 8, 2)


def test_a_hope_file_that_is_not_json_or_not_an_object_is_refused(tmp_path, world):
    _, vendor, _ = world
    layers = VendorFolder(vendor).layers
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(MakePlanError, match="not JSON"):
        make_plan.load_hope_pruned(tmp_path / "bad.json", layers, E, 4)
    (tmp_path / "list.json").write_text("[[1]]")
    with pytest.raises(MakePlanError, match="object"):
        make_plan.load_hope_pruned(tmp_path / "list.json", layers, E, 4)
    with pytest.raises(MakePlanError, match="not found"):
        make_plan.load_hope_pruned(tmp_path / "none.json", layers, E, 4)


def test_p_hope_needs_a_file_and_no_other_arm_takes_one(world):
    _, vendor, calibrated = world
    with pytest.raises(MakePlanError, match="P-HOPE needs"):
        make_plans(VendorFolder(vendor), provider(calibrated), arm="P-HOPE", rate=50, draw=1)
    with pytest.raises(MakePlanError, match="only P-HOPE"):
        make_plans(
            VendorFolder(vendor), provider(calibrated), arm="P-REAP", rate=50, draw=1,
            hope_kept=hope_kept_for(provider(calibrated), 4),
        )  # fmt: skip


# ---- the plan file ----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cal(tmp_path_factory, world):
    """A calibration folder written by `calibrate.py` on the tiny 4-bit model (probe of 16 positions)."""
    root, vendor, _ = world
    out = tmp_path_factory.mktemp("plan_cal") / "cal"
    run_tiny_calibration(convert_checkpoint(vendor, root / "full", RECIPE_4BIT), out)
    return out


def folder_inputs(cal_dir: Path):
    return CalibrationFolder(cal_dir).layer_inputs


def run_cli(*argv) -> int:
    return make_plan.main([str(a) for a in argv])


def cli_args(world, cal, tmp_path: Path, arm: str = "S4-avg", rate: int = 25, draw: int = 1, out: str = "plan.json"):
    _, vendor, _ = world
    return ["--vendor", vendor, "--calibration", cal, "--arm", arm, "--rate", rate, "--draw", draw,
            "--vendor-revision", "tiny-rev", "--out", tmp_path / out]  # fmt: skip


def expected_plans(world, cal_dir, arm: str, rate: int, draw: int = 1, **kwargs):
    """What the function gives from the same folder: the command line must add nothing and lose nothing."""
    _, vendor, _ = world
    return make_plans(VendorFolder(vendor), folder_inputs(cal_dir), arm=arm, rate=rate, draw=draw, **kwargs)


def test_the_command_line_writes_a_plan_file_that_the_assembler_reads_with_the_provenance_beside_it(
    world, cal, tmp_path
):
    _, vendor, _ = world
    assert run_cli(*cli_args(world, cal, tmp_path)) == 0
    text = (tmp_path / "plan.json").read_text()
    assert plans_from_json(text) == expected_plans(world, cal, "S4-avg", 25)
    obj = json.loads(text)
    assert sorted(obj) == ["format", "layers", "provenance"]
    prov = obj["provenance"]
    meta_hash = hashlib.sha256((cal / "meta.D1.json").read_bytes()).hexdigest()
    assert prov["calibration"] == {"meta_file": "meta.D1.json", "meta_sha256": meta_hash}
    assert prov["vendor"]["revision"] == "tiny-rev"
    assert prov["vendor"]["config_sha256"] == hashlib.sha256((vendor / "config.json").read_bytes()).hexdigest()
    index_hash = hashlib.sha256((vendor / "model.safetensors.index.json").read_bytes()).hexdigest()
    assert prov["vendor"]["index_sha256"] == index_hash
    assert (prov["arm"], prov["family"], prov["rate_percent"], prov["draw"]) == ("S4-avg", "A", 25, 1)
    assert prov["num_experts"] == E and prov["target_experts"] == 6 and prov["removed_per_layer"] == 2
    assert prov["seed"] is None and prov["ties"] is None and prov["hope_pruned"] is None
    assert prov["similarity"]["used"] is True and prov["similarity"]["probe_positions"] == 16
    assert "float32" in prov["similarity"]["definition"] and prov["reap_dtype"] == "float64"
    assert prov["layers"] == [0, 1] and prov["choices"]
    assert plans_to_json(plans_from_json(text)) == json.dumps(
        {"format": obj["format"], "layers": obj["layers"]}, sort_keys=True, indent=2
    )  # the plan part of the file is what `plans_to_json` writes


def test_the_provenance_records_the_seed_the_ties_settings_and_the_hope_file(world, cal, tmp_path):
    run_cli(*cli_args(world, cal, tmp_path, "S4-rand", 50, 1, "rand.json"))
    rand = json.loads((tmp_path / "rand.json").read_text())["provenance"]
    assert rand["seed"] == 1 and rand["similarity"]["used"] is False
    run_cli(*cli_args(world, cal, tmp_path, "S4-TIES", 50, 1, "ties.json"), "--ties-trim", "0.5")
    ties = json.loads((tmp_path / "ties.json").read_text())["provenance"]["ties"]
    assert ties == {"trim": 0.5, "scale": 1.0, "sign_rule": "mass"}
    hope = write_hope(tmp_path / "pruned.json", folder_inputs(cal), 4)
    assert run_cli(*cli_args(world, cal, tmp_path, "P-HOPE", 50, 1, "hope.json"), "--hope-pruned", hope) == 0
    prov = json.loads((tmp_path / "hope.json").read_text())["provenance"]
    assert prov["hope_pruned"] == {"file_name": "pruned.json", "sha256": hashlib.sha256(hope.read_bytes()).hexdigest()}
    assert plans_from_json((tmp_path / "hope.json").read_text())[0].kept == hope_kept_for(folder_inputs(cal), 4)[0]


def test_two_runs_give_the_same_bytes_for_every_arm(world, cal, tmp_path):
    hope = write_hope(tmp_path / "pruned.json", folder_inputs(cal), 4)
    for arm in BUILDABLE:
        extra = ["--hope-pruned", hope] if arm == "P-HOPE" else []
        codes = [run_cli(*cli_args(world, cal, tmp_path, arm, 50, 1, f"{arm}.{i}.json"), *extra) for i in (1, 2)]
        assert codes == [0, 0], arm
        assert (tmp_path / f"{arm}.1.json").read_bytes() == (tmp_path / f"{arm}.2.json").read_bytes(), arm


def test_the_vendor_revision_is_given_or_read_from_a_snapshot_path_and_never_guessed(world, cal, tmp_path, capsys):
    sha = "0123456789abcdef0123456789abcdef01234567"
    assert make_plan.vendor_revision(Path("/x/models--Qwen--Q/snapshots") / sha, None) == sha
    assert make_plan.vendor_revision(Path("/x/snapshots") / sha, "other") == "other"
    with pytest.raises(MakePlanError, match="--vendor-revision"):
        make_plan.vendor_revision(Path("/x/plain-folder"), None)
    with pytest.raises(MakePlanError, match="--vendor-revision"):
        make_plan.vendor_revision(Path("/x/snapshots/main"), None)  # a branch name is not a revision
    args = cli_args(world, cal, tmp_path)
    del args[args.index("--vendor-revision") : args.index("--vendor-revision") + 2]
    assert run_cli(*args) == 2 and "--vendor-revision" in capsys.readouterr().err
    assert not (tmp_path / "plan.json").exists()


def test_a_calibration_run_of_another_draw_is_refused(world, cal, tmp_path, capsys):
    args = cli_args(world, cal, tmp_path, draw=1)
    args[args.index("--draw") + 1] = 2
    assert run_cli(*args) == 2
    assert "D2" in capsys.readouterr().err and not (tmp_path / "plan.json").exists()


def test_the_calibration_must_cover_the_moe_layers_of_the_vendor_folder(world):
    _, vendor, calibrated = world
    folder = SimpleNamespace(layers=(0,), draw=1, layer_inputs=provider(calibrated))
    with pytest.raises(MakePlanError, match=r"layers \(0,\).*MoE layers \(0, 1\)"):
        make_plan.make_plans_from_calibration(VendorFolder(vendor), folder, arm="P-REAP", rate=50, draw=1)
    folder = SimpleNamespace(layers=(0, 1), draw=3, layer_inputs=provider(calibrated))
    with pytest.raises(MakePlanError, match="draw 3"):
        make_plan.make_plans_from_calibration(VendorFolder(vendor), folder, arm="P-REAP", rate=50, draw=1)


def test_an_existing_plan_file_is_never_overwritten_and_nothing_is_computed_first(
    world, cal, tmp_path, capsys, monkeypatch
):
    (tmp_path / "plan.json").write_text("keep")
    reads = []
    real = VendorFolder.layer
    monkeypatch.setattr(VendorFolder, "layer", lambda self, layer: reads.append(layer) or real(self, layer))
    assert run_cli(*cli_args(world, cal, tmp_path)) == 2
    assert "plan.json" in capsys.readouterr().err
    assert (tmp_path / "plan.json").read_text() == "keep" and reads == []


def test_a_plan_file_that_appears_during_the_run_is_not_replaced(world, cal, tmp_path, monkeypatch):
    out = tmp_path / "plan.json"
    real = make_plan.layer_similarity

    def meanwhile(w, probe):
        out.write_text("someone else's plan")
        return real(w, probe)

    monkeypatch.setattr(make_plan, "layer_similarity", meanwhile)
    assert run_cli(*cli_args(world, cal, tmp_path)) == 2
    assert out.read_text() == "someone else's plan"
    assert [p.name for p in tmp_path.iterdir()] == ["plan.json"]


def test_a_failure_leaves_no_file_and_no_temporary_file(world, cal, tmp_path, monkeypatch):
    def boom(w, probe):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(make_plan, "layer_similarity", boom)
    with pytest.raises(RuntimeError):
        run_cli(*cli_args(world, cal, tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_b_cluster_is_refused_from_the_command_line_with_the_amendment_and_exit_code_2(world, cal, tmp_path, capsys):
    assert run_cli(*cli_args(world, cal, tmp_path, "B-cluster", 50)) == 2
    assert "A0.18" in capsys.readouterr().err and not (tmp_path / "plan.json").exists()


def test_a_hope_file_is_required_for_p_hope_on_the_command_line_and_refused_for_the_others(
    world, cal, tmp_path, capsys
):
    assert run_cli(*cli_args(world, cal, tmp_path, "P-HOPE", 50)) == 2
    assert "--hope-pruned" in capsys.readouterr().err
    other = tmp_path / "o.json"
    other.write_text("{}")
    assert run_cli(*cli_args(world, cal, tmp_path, "P-REAP", 50), "--hope-pruned", other) == 2
    assert "only P-HOPE" in capsys.readouterr().err
    assert run_cli(*cli_args(world, cal, tmp_path, "P-REAP", 50), "--ties-trim", "0.3") == 2
    assert "TIES" in capsys.readouterr().err


def test_the_rate_is_25_or_50_on_the_command_line(world, cal, tmp_path, capsys):
    args = cli_args(world, cal, tmp_path)
    args[args.index("--rate") + 1] = 40
    assert run_cli(*args) == 2 and "invalid choice" in capsys.readouterr().err


def test_the_help_states_the_memory_and_the_disk_it_needs_with_the_arithmetic(capsys):
    assert make_plan.main(["--help"]) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "Memory:" in text and "Disk:" in text and "estimate" in text.lower()
    assert " ".join(make_plan.ESTIMATE.split()) in text and "=" in make_plan.ESTIMATE and "GiB" in make_plan.ESTIMATE


def test_the_probe_arms_need_a_probe_in_the_statistics(world):
    _, vendor, calibrated = world

    def no_probe(layer: int):
        from dataclasses import replace

        return replace(calibrated[layer].inputs, probe=None)

    with pytest.raises(MakePlanError, match="probe"):
        make_plans(VendorFolder(vendor), no_probe, arm="S4-avg", rate=25, draw=1)
    assert make_plans(VendorFolder(vendor), no_probe, arm="S4-rand", rate=25, draw=1)  # no similarity, no probe needed


def test_the_calibration_folder_is_only_read(world, cal, tmp_path):
    before = raw_files(cal)
    run_cli(*cli_args(world, cal, tmp_path))
    assert raw_files(cal) == before
