"""The Gemma 4 arms of A0.32 without MLX: the activation of the weights, the spec file, the builder and the slow
reference. The MLX modules and the parity check are in `test_gemma_arms_mlx.py`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from expert_soup import gemma_arms as ga
from expert_soup.build import LayerInputs, soup_router_row
from expert_soup.models.base import gelu_tanh
from expert_soup.plan import LayerPlan
from expert_soup.select import plan_layer
from expert_soup.weights import MoEWeights

E, H, W, TOP_K, TARGET = 16, 8, 4, 3, 8  # a tiny layer: 50% removed leaves 8 experts


def tiny_weights(act: str, experts: int = E, hidden: int = H, width: int = W) -> MoEWeights:
    g = torch.Generator().manual_seed(0)
    return MoEWeights(
        router=torch.randn(experts, hidden, generator=g),
        gate_up_proj=torch.randn(experts, 2 * width, hidden, generator=g),
        down_proj=torch.randn(experts, hidden, width, generator=g),
        shared_gate_proj=torch.zeros(0, hidden),
        shared_up_proj=torch.zeros(0, hidden),
        shared_down_proj=torch.zeros(hidden, 0),
        shared_expert_gate=torch.zeros(1, hidden),
        top_k=TOP_K,
        act=act,
    )


def test_the_weights_of_a_gemma_layer_use_the_gelu_of_the_model():
    x = torch.linspace(-4, 4, 33)
    torch.testing.assert_close(tiny_weights("gelu_tanh").act_fn(x), gelu_tanh(x), rtol=0, atol=1e-6)


# ---- the builder ----------------------------------------------------------------------------------------------------


def tiny_inputs(seed: int = 1) -> tuple[MoEWeights, LayerInputs, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    w = tiny_weights("gelu_tanh")
    counts = torch.randint(1, 50, (E,), generator=g)
    reap = torch.rand(E, generator=g)
    probe = torch.randn(24, H, generator=g)
    scale = torch.rand(E, generator=g) + 0.5
    return w, LayerInputs(counts=counts, reap=reap, probe=probe, constants=None), scale


def tiny_plan(arm: str, target: int = TARGET) -> LayerPlan:
    _, inputs, _ = tiny_inputs()
    similarity = None
    if arm in ("B-soup4-align",):
        g = torch.Generator().manual_seed(5)
        a = torch.randn(E, E, generator=g)
        similarity = (a + a.T) / 2
    return plan_layer(arm, 0, E, target, counts=inputs.counts, reap=inputs.reap, similarity=similarity)


def test_pruning_and_empty_redirect_arms_hold_no_tensor():
    w, inputs, scale = tiny_inputs()
    for arm in ("P-REAP", "B-zero"):
        plan = tiny_plan(arm)
        layer = ga.build_layer_arm(plan, w, inputs, scale)
        assert layer.removed == plan.removed and layer.groups == ()
        assert layer.extra_gate_up is None and layer.new_rows is None and layer.new_scale is None


def test_the_soup_of_a_redirect_arm_is_the_mean_of_the_removed_experts():
    w, inputs, scale = tiny_inputs()
    plan = tiny_plan("B-soup1")
    layer = ga.build_layer_arm(plan, w, inputs, scale)
    assert layer.groups == (plan.removed,) and layer.new_rows is None
    members = list(plan.removed)
    torch.testing.assert_close(layer.extra_gate_up[0], w.gate_up_proj[members].mean(dim=0), rtol=0, atol=1e-6)
    torch.testing.assert_close(layer.extra_down[0], w.down_proj[members].mean(dim=0), rtol=0, atol=1e-6)


def test_the_stock_soup_has_the_row_of_a0_3_and_the_scale_of_its_members():
    w, inputs, scale = tiny_inputs()
    plan = tiny_plan("S1-avg")
    layer = ga.build_layer_arm(plan, w, inputs, scale)
    members = list(plan.removed)
    assert layer.groups == (plan.removed,) and len(plan.kept) == TARGET - 1
    torch.testing.assert_close(
        layer.new_rows[0], soup_router_row(w.router[members], inputs.counts[members]), rtol=0, atol=1e-6
    )
    counts = inputs.counts[members].float()
    expected = (counts * scale[members]).sum() / counts.sum()
    assert float(layer.new_scale[0]) == pytest.approx(float(expected), rel=1e-6)
    torch.testing.assert_close(layer.extra_down[0], w.down_proj[members].mean(dim=0), rtol=0, atol=1e-6)


def test_the_representative_soup_keeps_its_member_unchanged_and_that_members_scale():
    w, inputs, scale = tiny_inputs()
    plan = tiny_plan("S1-rep")
    layer = ga.build_layer_arm(plan, w, inputs, scale)
    members = list(plan.removed)
    best = members[int(torch.argmax(inputs.reap[members]))]
    torch.testing.assert_close(layer.extra_gate_up[0], w.gate_up_proj[best], rtol=0, atol=0)
    assert float(layer.new_scale[0]) == pytest.approx(float(scale[best]), rel=0)
    # the row is the row of S1-avg (A0.2: S1-rep uses the same new router row)
    avg = ga.build_layer_arm(tiny_plan("S1-avg"), w, inputs, scale)
    torch.testing.assert_close(layer.new_rows, avg.new_rows, rtol=0, atol=0)


def test_a_stock_soup_whose_members_were_never_selected_is_refused():
    w, inputs, scale = tiny_inputs()
    plan = tiny_plan("S1-avg")
    never = LayerInputs(counts=torch.zeros(E, dtype=torch.long), reap=inputs.reap, probe=inputs.probe, constants=None)
    with pytest.raises(ValueError, match="never selected"):
        ga.build_layer_arm(plan, w, never, scale)


def test_the_aligned_soup_of_four_groups():
    w, inputs, scale = tiny_inputs()
    plan = tiny_plan("B-soup4-align")
    layer = ga.build_layer_arm(plan, w, inputs, scale)
    assert len(layer.groups) == 4 and layer.extra_gate_up.shape == (4, 2 * W, H) and layer.extra_down.shape == (4, H, W)
    assert sorted(m for g in layer.groups for m in g) == list(plan.removed)


def test_the_builder_refuses_a_plan_for_another_layer_size():
    w, inputs, scale = tiny_inputs()
    with pytest.raises(ValueError, match="experts"):
        ga.build_layer_arm(tiny_plan("B-zero"), w, inputs, scale[:-1])


# ---- the file ----------------------------------------------------------------------------------------------------


def tiny_layers(arm: str, numbers=(0, 1)) -> dict[int, ga.LayerArm]:
    w, inputs, scale = tiny_inputs()
    plan = tiny_plan(arm)
    out = {}
    for n in numbers:
        layer = ga.build_layer_arm(plan, w, inputs, scale)
        out[n] = ga.LayerArm(n, layer.experts, layer.removed, layer.groups, layer.extra_gate_up, layer.extra_down,
                             layer.new_rows, layer.new_scale)  # fmt: skip
    return out


def write(tmp_path: Path, arm: str, rate: int = 50, name: str = "spec", numbers=(0, 1)) -> Path:
    path = tmp_path / f"{name}.json"
    ga.write_arm_spec(path, arm, rate, 1, tiny_layers(arm, numbers), plan_sha256="ab" * 32, provenance={"note": "t"})
    return path


@pytest.mark.parametrize("arm", ["P-REAP", "B-zero", "B-soup1", "B-soup4-align", "S1-avg", "S1-rep", "S1-zero"])
def test_an_arm_written_and_read_back_is_the_same_arm(tmp_path, arm):
    path = write(tmp_path, arm)
    spec = ga.load_arm_spec(path)
    assert (spec.arm, spec.rate, spec.draw, spec.mode) == (arm, 50, 1, ga.mode_of(arm))
    assert sorted(spec.layers) == [0, 1]
    for n, layer in spec.layers.items():
        built = tiny_layers(arm)[n]
        assert layer.removed == built.removed and layer.groups == built.groups
        for name in ("extra_gate_up", "extra_down", "new_rows", "new_scale"):
            want, got = getattr(built, name), getattr(layer, name)
            if want is None:
                assert got is None
            else:  # stored in bf16: the values are the bf16 rounding of the float32 build
                assert got.dtype == torch.bfloat16
                torch.testing.assert_close(got.float(), want.to(torch.bfloat16).float(), rtol=0, atol=0)


def test_the_bytes_of_a_spec_do_not_depend_on_the_run(tmp_path):
    a, b = write(tmp_path / "a" if (tmp_path / "a").mkdir() is None else tmp_path, "S1-avg", name="a"), None
    b = write(tmp_path, "S1-avg", name="b")
    assert a.read_text().replace('"a.safetensors"', "X") == b.read_text().replace('"b.safetensors"', "X")
    assert a.with_suffix(".safetensors").read_bytes() == b.with_suffix(".safetensors").read_bytes()


def test_only_the_layers_asked_for_are_read(tmp_path):
    path = write(tmp_path, "B-soup1", numbers=(0, 1, 2))
    assert sorted(ga.load_arm_spec(path, layers=[2]).layers) == [2]
    with pytest.raises(ga.ArmError, match="layer"):
        ga.load_arm_spec(path, layers=[7])


def test_a_changed_tensor_file_is_refused(tmp_path):
    path = write(tmp_path, "B-soup1")
    tensors = path.with_suffix(".safetensors")
    data = bytearray(tensors.read_bytes())
    data[-1] ^= 1
    tensors.write_bytes(bytes(data))
    with pytest.raises(ga.ArmError, match="hash"):
        ga.load_arm_spec(path)


def test_a_missing_tensor_file_is_refused(tmp_path):
    path = write(tmp_path, "B-soup1")
    path.with_suffix(".safetensors").unlink()
    with pytest.raises(ga.ArmError, match="not found"):
        ga.load_arm_spec(path)


def test_a_file_that_is_not_a_spec_is_refused(tmp_path):
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"version": 1, "layers": {}}))
    with pytest.raises(ga.ArmError, match="not a model arm spec"):
        ga.load_arm_spec(other)
    other.write_text("{")
    with pytest.raises(ga.ArmError, match="not valid JSON"):
        ga.load_arm_spec(other)
    with pytest.raises(ga.ArmError, match="not found"):
        ga.load_arm_spec(tmp_path / "none.json")


def edit_json(path: Path, change) -> None:
    obj = json.loads(path.read_text())
    change(obj)
    path.write_text(json.dumps(obj))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda o: o.update(version=2), "not supported"),
        (lambda o: o.update(model="qwen"), "not supported"),
        (lambda o: o.update(mode="stock"), "mode"),
        (lambda o: o.update(arm="S1-avg", mode="stock", rate=75), "50"),
        (lambda o: o.update(rate=60), "50"),
        (lambda o: o.update(arm="B-const"), "not an arm"),
        (lambda o: o["layers"]["0"].update(groups=[]), "group"),
        (lambda o: o["layers"]["0"].update(removed=[]), "removed"),
    ],
)
def test_a_spec_that_breaks_its_arm_is_refused(tmp_path, change, message):
    path = write(tmp_path, "B-soup1")
    edit_json(path, change)
    with pytest.raises(ga.ArmError, match=message):
        ga.load_arm_spec(path)


def test_the_stock_rate_of_a_soup_is_50_only(tmp_path):
    with pytest.raises(ga.ArmError, match="50"):
        write(tmp_path, "S1-avg", rate=75)
    ga.check_cell("P-REAP", 75)
    ga.check_cell("B-soup4-align", 75)
    with pytest.raises(ga.ArmError, match="not an arm"):
        ga.check_cell("S4-avg", 50)


def test_a_file_is_never_overwritten(tmp_path):
    write(tmp_path, "B-soup1")
    with pytest.raises(FileExistsError):
        write(tmp_path, "B-soup1")


def test_an_arm_that_breaks_its_rule_is_not_written(tmp_path):
    layers = tiny_layers("B-soup1")
    with pytest.raises(ga.ArmError, match="no group"):
        ga.write_arm_spec(tmp_path / "x.json", "B-zero", 50, 1, layers, plan_sha256="0" * 64, provenance={})
    with pytest.raises(ga.ArmError, match="router row"):
        ga.write_arm_spec(tmp_path / "y.json", "S1-avg", 50, 1, layers, plan_sha256="0" * 64, provenance={})
    with pytest.raises(ga.ArmError, match="no layer"):
        ga.write_arm_spec(tmp_path / "z.json", "B-zero", 50, 1, {}, plan_sha256="0" * 64, provenance={})
    wrong = {3: layers[0]}
    with pytest.raises(ga.ArmError, match="layer 3"):
        ga.write_arm_spec(tmp_path / "w.json", "B-soup1", 50, 1, wrong, plan_sha256="0" * 64, provenance={})


def test_a_layer_description_is_checked_on_construction():
    kwargs = {"layer": 0, "experts": 8}
    with pytest.raises(ga.ArmError, match="sorted"):
        ga.LayerArm(**kwargs, removed=(3, 1))
    with pytest.raises(ga.ArmError, match="not removed"):
        ga.LayerArm(
            **kwargs,
            removed=(1, 2),
            groups=((1, 5),),
            extra_gate_up=torch.zeros(1, 2, 2),
            extra_down=torch.zeros(1, 2, 1),
        )
    with pytest.raises(ga.ArmError, match="disjoint"):
        ga.LayerArm(
            **kwargs,
            removed=(1, 2),
            groups=((1, 2), (2,)),
            extra_gate_up=torch.zeros(2, 2, 2),
            extra_down=torch.zeros(2, 2, 1),
        )
    with pytest.raises(ga.ArmError, match="one expert per group"):
        ga.LayerArm(**kwargs, removed=(1, 2), groups=((1, 2),))
    with pytest.raises(ga.ArmError, match="go together"):
        ga.LayerArm(**kwargs, removed=(1,), new_rows=torch.zeros(0, 2))
    with pytest.raises(ga.ArmError, match="one row and one scale"):
        ga.LayerArm(
            **kwargs,
            removed=(1, 2),
            groups=((1, 2),),
            extra_gate_up=torch.zeros(1, 2, 2),
            extra_down=torch.zeros(1, 2, 1),
            new_rows=torch.zeros(2, 2),
            new_scale=torch.zeros(2),
        )


def test_the_scale_of_a_representative_is_the_scale_of_the_member_with_the_best_reap_score():
    """The best member is the last of the group here, so a rule that takes the first member is seen."""
    w, inputs, scale = tiny_inputs()
    plan = tiny_plan("S1-rep")
    members = list(plan.removed)
    reap = torch.zeros(E)
    reap[members[-1]] = 5.0
    reap[members[2]] = 4.0
    layer = ga.build_layer_arm(plan, w, LayerInputs(inputs.counts, reap, inputs.probe, None), scale)
    assert float(layer.new_scale[0]) == float(scale[members[-1]]) != float(scale[members[0]])
    torch.testing.assert_close(layer.extra_down[0], w.down_proj[members[-1]], rtol=0, atol=0)
    assert ga.new_expert_scale(members, inputs.counts, scale, "rep", reap) == float(scale[members[-1]])


def test_a_tie_in_the_reap_score_gives_the_lowest_member():
    scale = torch.arange(1.0, 7.0)
    reap = torch.tensor([0.0, 3.0, 3.0, 1.0, 0.0, 0.0])
    counts = torch.ones(6, dtype=torch.long)
    assert ga.new_expert_scale([1, 2, 3], counts, scale, "rep", reap) == 2.0


def test_a_recipe_with_no_rule_for_the_scale_is_refused():
    with pytest.raises(ga.ArmError, match="no rule"):
        ga.new_expert_scale([1, 2], torch.ones(4), torch.ones(4), "ties", torch.ones(4))


def test_a_soup_arm_whose_groups_do_not_cover_the_removed_experts_is_refused(tmp_path):
    path = write(tmp_path, "B-soup1")
    edit_json(path, lambda o: o["layers"]["0"].update(groups=[o["layers"]["0"]["groups"][0][:-1]]))
    with pytest.raises(ga.ArmError, match="cover"):
        ga.load_arm_spec(path)


def test_an_arm_that_removes_nothing_is_not_written(tmp_path):
    empty = {0: ga.LayerArm(0, E, ())}
    with pytest.raises(ga.ArmError, match="no expert is removed"):
        ga.write_arm_spec(tmp_path / "x.json", "P-REAP", 50, 1, empty, plan_sha256="0" * 64, provenance={})


def test_s1_zero_has_the_kept_set_the_row_and_the_gate_scale_of_s1_avg_and_an_expert_of_exact_zeros():
    """A0.33: only the weights of the new expert differ from S1-avg."""
    w, inputs, scale = tiny_inputs()
    avg_plan, zero_plan = tiny_plan("S1-avg"), tiny_plan("S1-zero")
    avg = ga.build_layer_arm(avg_plan, w, inputs, scale)
    zero = ga.build_layer_arm(zero_plan, w, inputs, scale)
    assert zero_plan.kept == avg_plan.kept and zero.removed == avg.removed and zero.groups == avg.groups
    assert torch.equal(zero.new_rows, avg.new_rows) and torch.equal(zero.new_scale, avg.new_scale)
    assert zero.extra_gate_up.shape == avg.extra_gate_up.shape and zero.extra_down.shape == avg.extra_down.shape
    assert not bool(zero.extra_gate_up.any()) and not bool(zero.extra_down.any())
    assert bool(avg.extra_gate_up.any())  # the soup of S1-avg is not zero: the test can tell the two arms apart


def test_the_stock_rate_of_s1_zero_is_50_only(tmp_path):
    ga.check_cell("S1-zero", 50)
    assert ga.mode_of("S1-zero") == ga.STOCK and "S1-zero" not in ga.REUSE_ARMS
    with pytest.raises(ga.ArmError, match="50"):
        ga.check_cell("S1-zero", 75)
    path = write(tmp_path, "S1-zero")
    spec = ga.load_arm_spec(path)
    for layer in spec.layers.values():
        assert not bool(layer.extra_gate_up.float().any()) and layer.new_rows is not None


def test_the_scale_of_a_zero_expert_follows_the_rule_of_s1_avg():
    scale = torch.arange(1.0, 7.0)
    counts = torch.tensor([0, 1, 3, 0, 0, 0])
    assert ga.new_expert_scale([1, 2], counts, scale, "zero", torch.zeros(6)) == ga.new_expert_scale(
        [1, 2], counts, scale, "avg", torch.zeros(6)
    )
    with pytest.raises(ValueError, match="never selected"):
        ga.new_expert_scale([0, 3], counts, scale, "zero", torch.zeros(6))
