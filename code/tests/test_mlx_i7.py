"""Invariant I7 on the MLX side, and amendment A0.3: the kept experts of a built model are bit-identical, in packed
4-bit form (weights, scales, biases), to the same experts in the conversion of the full model. MLX-LM quantizes each
expert, each row and each group of 64 columns on its own (see `test_mx_quantize_groups_...`), so converting the smaller
checkpoint gives the kept experts the same packed form and no copy from the full conversion is needed. The check
below proves it for every family A arm on the tiny fixture."""

from dataclasses import replace

import pytest
from mlx_support import plan_all, save_checkpoint, stock_model

from expert_soup.plan import FAMILY_A_ARMS
from expert_soup.tiny import layer_tensors, with_layers

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")

from expert_soup.mlx_side import (  # noqa: E402
    RECIPE_4BIT,
    ConvertRecipe,
    PackedMismatch,
    compare_kept_experts,
    convert_checkpoint,
    folder_weights,
    kept_experts_identical,
)

N = 6


@pytest.fixture(scope="module")
def full_q4(tmp_path_factory, wide_model):
    root = tmp_path_factory.mktemp("i7_full")
    save_checkpoint(wide_model, root / "hf")
    return convert_checkpoint(root / "hf", root / "q4", RECIPE_4BIT)


def build_q4(root, base, calibrated, arm, *, perturb: tuple[int, int] | None = None):
    plans = plan_all(calibrated, arm, N)
    model, built = stock_model(base, calibrated, plans)
    if perturb is not None:  # a model whose slot `s` of a layer differs from the original by a small change
        layer, slot = perturb
        weights = {i: b.as_weights(c.weights) for i, (b, c) in enumerate(zip(built, calibrated, strict=True))}
        gate_up = weights[layer].gate_up_proj.clone()
        gate_up[slot, : gate_up.shape[1] // 2] += 0.05  # the gate half only
        weights[layer] = replace(weights[layer], gate_up_proj=gate_up)
        model = with_layers(base, weights)
    save_checkpoint(model, root / "hf")
    return plans, built, convert_checkpoint(root / "hf", root / "q4", RECIPE_4BIT)


@pytest.mark.parametrize("arm", FAMILY_A_ARMS)
def test_kept_experts_are_bit_identical_in_packed_form_after_conversion(
    tmp_path, wide_model, wide_calibrated, full_q4, arm
):
    plans, _, built_dir = build_q4(tmp_path, wide_model, wide_calibrated, arm)
    assert kept_experts_identical(full_q4, built_dir, plans) == []


def test_the_check_compares_something_every_kept_expert_and_every_tensor(
    tmp_path, wide_model, wide_calibrated, full_q4
):
    """Counting guard: a check that loops over nothing passes."""
    plans, _, built_dir = build_q4(tmp_path, wide_model, wide_calibrated, "P-REAP")
    seen = compare_kept_experts(full_q4, built_dir, plans)
    assert seen.mismatches == []
    # 2 layers x 6 kept experts x (3 expert tensors + the router) x (weight, scales, biases)
    assert seen.compared == 2 * N * 4 * 3


def test_new_experts_are_quantized_on_their_own(tmp_path, wide_model, wide_calibrated, full_q4):
    """A soup of several experts differs from every original in packed form (so the equality above is not vacuous);
    a group of one expert is that expert unchanged, so it quantizes to the same packed form as the original."""
    plans, _, built_dir = build_q4(tmp_path, wide_model, wide_calibrated, "S4-avg")
    full, built = folder_weights(full_q4), folder_weights(built_dir)
    key = "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight"
    sizes = [len(g) for g in plans[0].groups]
    assert max(sizes) > 1, "the fixture must make a real soup"
    for g, group in enumerate(plans[0].groups):
        slot = len(plans[0].kept) + g
        same_as = [e for e in range(8) if mx.array_equal(built[key][slot], full[key][e])]
        assert same_as == (list(group) if len(group) == 1 else [])


@pytest.mark.parametrize("slot", [0, 3, 5])
def test_a_changed_kept_expert_is_reported_with_its_layer_expert_and_slot(
    tmp_path, wide_model, wide_calibrated, full_q4, slot
):
    plans, _, built_dir = build_q4(tmp_path, wide_model, wide_calibrated, "P-REAP", perturb=(1, slot))
    found = kept_experts_identical(full_q4, built_dir, plans)
    assert found, "a change in a kept expert went unseen"
    assert {m.layer for m in found} == {1} and {m.slot for m in found} == {slot}
    assert {m.expert for m in found} == {plans[1].kept[slot]}
    assert all(isinstance(m, PackedMismatch) and m.tensor.startswith("switch_mlp.gate_proj") for m in found)


def test_m_fold_anchors_are_excluded_because_they_change_by_design(tmp_path, wide_model, wide_calibrated, full_q4):
    plans, _, built_dir = build_q4(tmp_path, wide_model, wide_calibrated, "M-fold")
    assert plans[0].anchors, "the fixture must fold something into an anchor"
    assert kept_experts_identical(full_q4, built_dir, plans) == []
    full, built = folder_weights(full_q4), folder_weights(built_dir)
    key = "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight"
    anchor = plans[0].anchors[0]
    assert not mx.array_equal(built[key][plans[0].kept.index(anchor)], full[key][anchor])


def test_a_missing_tensor_is_a_mismatch_not_a_skip(tmp_path, wide_model, wide_calibrated, full_q4):
    plans, _, _ = build_q4(tmp_path, wide_model, wide_calibrated, "P-REAP")
    plain = tmp_path / "plain"
    convert_checkpoint(tmp_path / "hf", plain, replace(RECIPE_4BIT, quantize=False))  # no scales or biases at all
    found = kept_experts_identical(full_q4, plain, plans)
    assert {m.tensor.rsplit(".", 1)[-1] for m in found} >= {"scales", "biases"}


def test_the_identity_plan_keeps_every_expert_identical(tmp_path, wide_model, wide_calibrated, full_q4):
    plans = plan_all(wide_calibrated, "P-REAP", 8)
    model, _ = stock_model(wide_model, wide_calibrated, plans)
    save_checkpoint(model, tmp_path / "hf")
    built_dir = convert_checkpoint(tmp_path / "hf", tmp_path / "q4", RECIPE_4BIT)
    assert kept_experts_identical(full_q4, built_dir, plans) == []
    full, built = folder_weights(full_q4), folder_weights(built_dir)
    assert set(full) == set(built)
    assert all(mx.array_equal(full[k], built[k]) for k in full if k.startswith("language_model.model.layers.0.mlp"))
    assert layer_tensors(model, 0).num_experts == 8


def test_family_b_plans_are_refused_because_their_kept_experts_never_move(
    tmp_path, wide_model, wide_calibrated, full_q4
):
    plans = plan_all(wide_calibrated, "B-zero", N)
    with pytest.raises(ValueError, match="stock"):
        kept_experts_identical(full_q4, full_q4, plans)


def test_the_check_also_works_on_unquantized_folders_where_there_are_no_scales_and_biases(
    tmp_path, wide_model, wide_calibrated
):
    fp32 = ConvertRecipe(quantize=False, dtype="float32")
    save_checkpoint(wide_model, tmp_path / "full_hf")
    full = convert_checkpoint(tmp_path / "full_hf", tmp_path / "full", fp32)
    plans = plan_all(wide_calibrated, "S4-avg", N)
    model, _ = stock_model(wide_model, wide_calibrated, plans)
    save_checkpoint(model, tmp_path / "built_hf")
    built = convert_checkpoint(tmp_path / "built_hf", tmp_path / "built", fp32)
    seen = compare_kept_experts(full, built, plans)
    assert seen.mismatches == []
    assert seen.compared == 2 * (N - 4) * 4  # 2 layers x 2 kept experts x (3 expert tensors + router), weights only
