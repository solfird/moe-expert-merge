"""The Nemotron arms of A0.36 without MLX: the two-matrix expert in the study's builders, the builder, the spec file and
the slow reference written from the vendor code. The MLX modules and the parity check are in
`test_nemotron_arms_mlx.py`."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from expert_soup import nemotron_arms as na
from expert_soup.build import LayerInputs
from expert_soup.models.base import LayerWeights, relu2
from expert_soup.recipes import aligned_average, apply_recipe, permute_hidden_units
from expert_soup.reference import expert_activations, expert_forward, redirect_routed
from expert_soup.select import plan_layer
from expert_soup.weights import MoEWeights

E, H, W, S, TOP_K, TARGET = 16, 8, 4, 5, 3, 8  # a tiny layer: 50% removed leaves 8 experts


def tiny_lw(seed: int = 0) -> LayerWeights:
    g = torch.Generator().manual_seed(seed)
    return LayerWeights(
        0,
        torch.randn(E, H, generator=g),
        torch.rand(E, generator=g) * 0.4 - 0.2,
        {"fc1": torch.randn(E, W, H, generator=g), "fc2": torch.randn(E, H, W, generator=g)},
        {"shared_up": torch.randn(S, H, generator=g), "shared_down": torch.randn(H, S, generator=g)},
    )


ADAPTER = SimpleNamespace(top_k=TOP_K, norm_topk_prob=True, routed_scaling_factor=2.5, hidden_size=H, num_experts=E)


def tiny_weights(lw: LayerWeights | None = None) -> MoEWeights:
    lw = lw or tiny_lw()
    return na.nemotron_weights(ADAPTER, lw)


def tiny_inputs(seed: int = 1) -> LayerInputs:
    g = torch.Generator().manual_seed(seed)
    return LayerInputs(
        counts=torch.randint(1, 50, (E,), generator=g),
        reap=torch.rand(E, generator=g),
        probe=torch.randn(32, H, generator=g),
        constants=None,
    )


def tiny_plan(arm: str, target: int = TARGET):
    inputs = tiny_inputs()
    similarity = None
    if arm == "B-soup4-align":
        g = torch.Generator().manual_seed(5)
        a = torch.randn(E, E, generator=g)
        similarity = (a + a.T) / 2
    return plan_layer(arm, 0, E, target, counts=inputs.counts, reap=inputs.reap, similarity=similarity)


def hidden_states(tokens: int = 24, seed: int = 3) -> torch.Tensor:
    return torch.randn(tokens, H, generator=torch.Generator().manual_seed(seed)) * 2


# ---- the two-matrix expert in the builders of the study ------------------------------------------------------------


def test_the_weights_of_a_nemotron_layer_are_two_matrices_with_relu2():
    lw = tiny_lw()
    w = tiny_weights(lw)
    assert not w.gated and w.act == "relu2"
    x = torch.linspace(-4, 4, 33)
    torch.testing.assert_close(w.act_fn(x), relu2(x), rtol=0, atol=0)
    assert w.gate_up_proj is lw.experts["fc1"] and w.down_proj is lw.experts["fc2"] and w.top_k == TOP_K


def test_an_expert_without_a_gate_projection_is_fc2_of_relu2_of_fc1():
    lw = tiny_lw()
    x = hidden_states(5)
    fc1, fc2 = lw.experts["fc1"][3], lw.experts["fc2"][3]
    want = relu2(x @ fc1.T) @ fc2.T
    got = expert_forward(x, fc1, fc2, relu2, gated=False)
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(expert_activations(x, fc1, relu2, gated=False), relu2(x @ fc1.T), rtol=0, atol=0)


def test_the_hidden_units_of_a_two_matrix_expert_move_with_the_columns_of_fc2():
    lw = tiny_lw()
    fc1, fc2 = lw.experts["fc1"][2], lw.experts["fc2"][2]
    perm = torch.tensor([2, 0, 3, 1])
    pfc1, pfc2 = permute_hidden_units(fc1, fc2, perm, gated=False)
    assert torch.equal(pfc1, fc1[perm]) and torch.equal(pfc2, fc2[:, perm])
    x = hidden_states(6)
    torch.testing.assert_close(
        expert_forward(x, pfc1, pfc2, relu2, gated=False), expert_forward(x, fc1, fc2, relu2, gated=False),
        rtol=0, atol=1e-5,
    )  # fmt: skip
    with pytest.raises(ValueError, match="permutation"):
        permute_hidden_units(fc1, fc2, torch.tensor([0, 0, 1, 2]), gated=False)


def test_alignment_of_a_permuted_two_matrix_expert_recovers_it_and_the_average_is_the_expert():
    lw = tiny_lw()
    fc1, fc2 = lw.experts["fc1"][0], lw.experts["fc2"][0]
    probe = torch.randn(64, H, generator=torch.Generator().manual_seed(9))
    pfc1, pfc2 = permute_hidden_units(fc1, fc2, torch.tensor([3, 1, 0, 2]), gated=False)
    a, b = aligned_average(
        torch.stack([fc1, pfc1]), torch.stack([fc2, pfc2]), probe, relu2, reference=0, gated=False
    )  # fmt: skip
    torch.testing.assert_close(a, fc1, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(b, fc2, rtol=1e-6, atol=1e-6)
    plain = torch.stack([fc1, pfc1]).mean(0)
    assert not torch.allclose(plain, fc1)  # without alignment the average is not the expert
    reap = torch.tensor([2.0, 1.0])
    ga, gb = apply_recipe(
        "align_avg", torch.stack([fc1, pfc1]), torch.stack([fc2, pfc2]), reap=reap, probe=probe, act_fn=relu2,
        gated=False,
    )  # fmt: skip
    torch.testing.assert_close(ga, a, rtol=0, atol=0)
    torch.testing.assert_close(gb, b, rtol=0, atol=0)


def test_the_study_reference_of_the_redirect_format_serves_a_two_matrix_layer():
    lw = tiny_lw()
    w = tiny_weights(lw)
    plan = tiny_plan("B-soup1")
    layer = na.build_layer_arm(plan, w, tiny_inputs())
    from expert_soup.reference import RedirectSpec, Replacement

    spec = RedirectSpec({e: Replacement("extra", 0) for e in plan.removed}, None, layer.extra_fc1, layer.extra_fc2)
    h = hidden_states(8)
    routing = original_routing(lw, h)
    got = redirect_routed(h, routing.index, routing.gates, w, spec)
    ref = na.arm_reference(ADAPTER, lw, layer, na.REDIRECT, h)
    torch.testing.assert_close(got, ref.routed, rtol=1e-5, atol=1e-5)


def original_routing(lw: LayerWeights, hidden: torch.Tensor):
    return na.arm_route(ADAPTER, lw, na.LayerArm(0, E, ()), na.REDIRECT, hidden)


# ---- the builder ---------------------------------------------------------------------------------------------------


def test_pruning_and_empty_redirect_arms_hold_no_tensor():
    for arm in ("P-REAP", "B-zero"):
        plan = tiny_plan(arm)
        layer = na.build_layer_arm(plan, tiny_weights(), tiny_inputs())
        assert layer.removed == plan.removed and layer.groups == ()
        assert layer.extra_fc1 is None and layer.extra_fc2 is None


def test_the_soup_of_a_redirect_arm_is_the_mean_of_the_removed_experts():
    w = tiny_weights()
    plan = tiny_plan("B-soup1")
    layer = na.build_layer_arm(plan, w, tiny_inputs())
    members = list(plan.removed)
    assert layer.groups == (plan.removed,) and len(plan.kept) == TARGET
    torch.testing.assert_close(layer.extra_fc1[0], w.gate_up_proj[members].mean(dim=0), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(layer.extra_fc2[0], w.down_proj[members].mean(dim=0), rtol=1e-6, atol=1e-6)


def test_the_aligned_soups_of_four_groups_are_the_aligned_means_of_their_groups():
    w = tiny_weights()
    plan = tiny_plan("B-soup4-align")
    inputs = tiny_inputs()
    layer = na.build_layer_arm(plan, w, inputs)
    assert len(layer.groups) == 4 and layer.extra_fc1.shape == (4, W, H) and layer.extra_fc2.shape == (4, H, W)
    assert sorted(m for g in layer.groups for m in g) == list(plan.removed) and len(plan.kept) == TARGET
    for k, group in enumerate(layer.groups):
        members = list(group)
        best = int(torch.tensor(members)[torch.argmax(inputs.reap[members])])  # the lowest id wins a tie (A0.13)
        want = aligned_average(
            w.gate_up_proj[members], w.down_proj[members], inputs.probe, w.act_fn, members.index(best), gated=False
        )  # fmt: skip
        torch.testing.assert_close(layer.extra_fc1[k], want[0], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(layer.extra_fc2[k], want[1], rtol=1e-6, atol=1e-6)


def test_a_stock_soup_is_not_built():
    """A0.36: S1-avg and S1-rep are not run, so the builder has no stock soup."""
    for arm in ("S1-avg", "S1-rep", "S4-avg", "B-const"):
        with pytest.raises(na.ArmError, match="not an arm"):
            na.mode_of(arm)
    assert na.mode_of("P-REAP") == na.STOCK and na.mode_of("B-soup1") == na.REDIRECT


def test_the_builder_refuses_a_plan_for_another_layer_size():
    w = tiny_weights()
    other = plan_layer("B-zero", 0, E - 2, TARGET - 1, counts=tiny_inputs().counts[:-2], reap=tiny_inputs().reap[:-2])
    with pytest.raises(ValueError, match="experts"):
        na.build_layer_arm(other, w, tiny_inputs())


# ---- the file ------------------------------------------------------------------------------------------------------


def tiny_layers(arm: str, numbers=(0, 1)) -> dict[int, na.LayerArm]:
    w = tiny_weights()
    plan = tiny_plan(arm)
    out = {}
    for n in numbers:
        layer = na.build_layer_arm(plan, w, tiny_inputs())
        out[n] = na.LayerArm(n, layer.experts, layer.removed, layer.groups, layer.extra_fc1, layer.extra_fc2)
    return out


def write(tmp_path: Path, arm: str, rate: int = 50, name: str = "spec", numbers=(0, 1)) -> Path:
    path = tmp_path / f"{name}.json"
    na.write_arm_spec(path, arm, rate, 1, tiny_layers(arm, numbers), plan_sha256="ab" * 32, provenance={"note": "t"})
    return path


ARMS = ("P-REAP", "B-zero", "B-soup1", "B-soup4-align")


@pytest.mark.parametrize("arm", ARMS)
def test_an_arm_written_and_read_back_is_the_same_arm(tmp_path, arm):
    path = write(tmp_path, arm)
    spec = na.load_arm_spec(path)
    assert (spec.arm, spec.rate, spec.draw, spec.mode) == (arm, 50, 1, na.mode_of(arm))
    assert sorted(spec.layers) == [0, 1]
    for n, layer in spec.layers.items():
        built = tiny_layers(arm)[n]
        assert layer.removed == built.removed and layer.groups == built.groups
        for name in ("extra_fc1", "extra_fc2"):
            want, got = getattr(built, name), getattr(layer, name)
            if want is None:
                assert got is None
            else:  # stored in bf16: the values are the bf16 rounding of the float32 build
                assert got.dtype == torch.bfloat16
                torch.testing.assert_close(got.float(), want.to(torch.bfloat16).float(), rtol=0, atol=0)
    assert json.loads(path.read_text())["model"] == "nemotron"


def test_the_bytes_of_a_spec_do_not_depend_on_the_run(tmp_path):
    a, b = write(tmp_path, "B-soup4-align", name="a"), write(tmp_path, "B-soup4-align", name="b")
    assert a.read_text().replace('"a.safetensors"', "X") == b.read_text().replace('"b.safetensors"', "X")
    assert a.with_suffix(".safetensors").read_bytes() == b.with_suffix(".safetensors").read_bytes()


def test_only_the_layers_asked_for_are_read(tmp_path):
    path = write(tmp_path, "B-soup1", numbers=(0, 1, 2))
    assert sorted(na.load_arm_spec(path, layers=[2]).layers) == [2]
    with pytest.raises(na.ArmError, match="layer"):
        na.load_arm_spec(path, layers=[7])


def test_a_changed_tensor_file_is_refused(tmp_path):
    path = write(tmp_path, "B-soup1")
    tensors = path.with_suffix(".safetensors")
    data = bytearray(tensors.read_bytes())
    data[-1] ^= 1
    tensors.write_bytes(bytes(data))
    with pytest.raises(na.ArmError, match="hash"):
        na.load_arm_spec(path)


def test_a_missing_tensor_file_is_refused(tmp_path):
    path = write(tmp_path, "B-soup1")
    path.with_suffix(".safetensors").unlink()
    with pytest.raises(na.ArmError, match="not found"):
        na.load_arm_spec(path)


def test_a_file_that_is_not_a_spec_is_refused(tmp_path):
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"version": 1, "layers": {}}))
    with pytest.raises(na.ArmError, match="not a model arm spec"):
        na.load_arm_spec(other)
    other.write_text("{")
    with pytest.raises(na.ArmError, match="not valid JSON"):
        na.load_arm_spec(other)
    with pytest.raises(na.ArmError, match="not found"):
        na.load_arm_spec(tmp_path / "none.json")


def edit_json(path: Path, change) -> None:
    obj = json.loads(path.read_text())
    change(obj)
    path.write_text(json.dumps(obj))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda o: o.update(version=2), "not supported"),
        (lambda o: o.update(model="gemma4"), "not supported"),
        (lambda o: o.update(mode="stock"), "mode"),
        (lambda o: o.update(rate=60), "50"),
        (lambda o: o.update(arm="S1-avg", mode="stock"), "not an arm"),
        (lambda o: o["layers"]["0"].update(groups=[]), "group"),
        (lambda o: o["layers"]["0"].update(removed=[]), "removed"),
    ],
)
def test_a_spec_that_breaks_its_arm_is_refused(tmp_path, change, message):
    path = write(tmp_path, "B-soup1")
    edit_json(path, change)
    with pytest.raises(na.ArmError, match=message):
        na.load_arm_spec(path)


def test_the_arms_and_rates_of_a0_36():
    assert set(na.ARM_RATES) == {"P-REAP", "B-zero", "B-soup1", "B-soup4-align"}
    assert all(rates == (50, 75) for rates in na.ARM_RATES.values())
    assert na.REUSE_ARMS == ("B-soup1", "B-soup4-align")
    na.check_cell("P-REAP", 75)
    with pytest.raises(na.ArmError, match="not at 25"):
        na.check_cell("B-soup1", 25)
    with pytest.raises(na.ArmError, match="not an arm"):
        na.check_cell("S1-zero", 50)


def test_a_file_is_never_overwritten(tmp_path):
    write(tmp_path, "B-soup1")
    with pytest.raises(FileExistsError):
        write(tmp_path, "B-soup1")


def test_an_arm_that_breaks_its_rule_is_not_written(tmp_path):
    layers = tiny_layers("B-soup1")
    with pytest.raises(na.ArmError, match="no group"):
        na.write_arm_spec(tmp_path / "x.json", "B-zero", 50, 1, layers, plan_sha256="0" * 64, provenance={})
    with pytest.raises(na.ArmError, match="no group"):
        na.write_arm_spec(tmp_path / "y.json", "P-REAP", 50, 1, layers, plan_sha256="0" * 64, provenance={})
    with pytest.raises(na.ArmError, match="no layer"):
        na.write_arm_spec(tmp_path / "z.json", "B-zero", 50, 1, {}, plan_sha256="0" * 64, provenance={})
    with pytest.raises(na.ArmError, match="layer 3"):
        na.write_arm_spec(tmp_path / "w.json", "B-soup1", 50, 1, {3: layers[0]}, plan_sha256="0" * 64, provenance={})
    empty = {0: na.LayerArm(0, E, ())}
    with pytest.raises(na.ArmError, match="no expert is removed"):
        na.write_arm_spec(tmp_path / "v.json", "P-REAP", 50, 1, empty, plan_sha256="0" * 64, provenance={})
    assert not list(tmp_path.glob("[xyzwv].*"))


def test_a_layer_description_is_checked_on_construction():
    kwargs = {"layer": 0, "experts": 8}
    soup = {"extra_fc1": torch.zeros(1, 2, 2), "extra_fc2": torch.zeros(1, 2, 2)}
    with pytest.raises(na.ArmError, match="sorted"):
        na.LayerArm(**kwargs, removed=(3, 1))
    with pytest.raises(na.ArmError, match="not removed"):
        na.LayerArm(**kwargs, removed=(1, 2), groups=((1, 5),), **soup)
    with pytest.raises(na.ArmError, match="disjoint"):
        na.LayerArm(
            **kwargs, removed=(1, 2), groups=((1, 2), (2,)),
            extra_fc1=torch.zeros(2, 2, 2), extra_fc2=torch.zeros(2, 2, 2),
        )  # fmt: skip
    with pytest.raises(na.ArmError, match="one expert per group"):
        na.LayerArm(**kwargs, removed=(1, 2), groups=((1, 2),))
    with pytest.raises(na.ArmError, match="one expert per group"):
        na.LayerArm(**kwargs, removed=(1, 2), groups=((1,), (2,)), **soup)


def test_a_soup_arm_whose_groups_do_not_cover_the_removed_experts_is_refused(tmp_path):
    path = write(tmp_path, "B-soup1")
    edit_json(path, lambda o: o["layers"]["0"].update(groups=[o["layers"]["0"]["groups"][0][:-1]]))
    with pytest.raises(na.ArmError, match="cover"):
        na.load_arm_spec(path)


# ---- the slow reference, from the vendor code ----------------------------------------------------------------------


def hand_layer(lw: LayerWeights, h: torch.Tensor, removed: tuple[int, ...], stock: bool):
    """The vendor rule for one token at a time, written again in the test with vectors (nemotron_h.py 345-364)."""
    out = []
    for x in h:
        original = torch.sigmoid(lw.router @ x)
        ranking = original + lw.bias
        if stock:
            ranking = ranking.clone()
            ranking[list(removed)] = float("-inf")
        index = torch.argsort(ranking, descending=True)[:TOP_K]
        gates = original[index] / (original[index].sum() + 1e-20) * 2.5
        out.append((index, gates))
    return out


def expert(lw: LayerWeights, e: int, x: torch.Tensor) -> torch.Tensor:
    return lw.experts["fc2"][e] @ torch.clamp(lw.experts["fc1"][e] @ x, min=0).square()


def test_a_stock_arm_excludes_the_removed_experts_by_the_ranking_value_and_renormalizes_over_the_six():
    lw = tiny_lw()
    la = na.build_layer_arm(tiny_plan("P-REAP"), tiny_weights(lw), tiny_inputs())
    h = hidden_states(12)
    ref = na.arm_reference(ADAPTER, lw, la, na.STOCK, h)
    assert bool(torch.isinf(ref.scores[:, list(la.removed)]).all()) and bool(
        (ref.scores[:, list(la.removed)] < 0).all()
    )
    for t, (index, _gates) in enumerate(hand_layer(lw, h, la.removed, stock=True)):
        assert sorted(ref.index[t].tolist()) == sorted(index.tolist())
        assert not set(ref.index[t].tolist()) & set(la.removed)
        assert float(ref.gates[t].sum()) == pytest.approx(2.5, rel=1e-5)  # the gates still sum to the 2.5 factor
        routed = sum(float(g) * expert(lw, int(e), h[t]) for e, g in zip(ref.index[t], ref.gates[t], strict=True))
        torch.testing.assert_close(ref.routed[t], routed, rtol=1e-5, atol=1e-5)


def test_a_stock_arm_is_the_layer_of_the_model_without_the_removed_experts():
    """A0.36: the removed experts are excluded as in a model that does not have them, with the rows and the biases of
    the kept experts unchanged."""
    lw = tiny_lw()
    la = na.build_layer_arm(tiny_plan("P-REAP"), tiny_weights(lw), tiny_inputs())
    kept = [e for e in range(E) if e not in set(la.removed)]
    small = LayerWeights(0, lw.router[kept], lw.bias[kept], {k: v[kept] for k, v in lw.experts.items()}, lw.extras)
    h = hidden_states(12)
    got = na.arm_reference(ADAPTER, lw, la, na.STOCK, h)
    want = na.arm_reference(ADAPTER, small, na.LayerArm(0, len(kept), ()), na.REDIRECT, h)
    assert torch.equal(got.index, torch.tensor(kept)[want.index])
    torch.testing.assert_close(got.gates, want.gates, rtol=0, atol=1e-7)
    torch.testing.assert_close(got.routed, want.routed, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(got.output, want.output, rtol=1e-6, atol=1e-6)


def test_b_zero_keeps_the_original_selection_and_gates_and_loses_the_gates_of_removed_experts():
    lw = tiny_lw()
    la = na.build_layer_arm(tiny_plan("B-zero"), tiny_weights(lw), tiny_inputs())
    h = hidden_states(24)
    ref = na.arm_reference(ADAPTER, lw, la, na.REDIRECT, h)
    lost = False
    for t, (index, gates) in enumerate(hand_layer(lw, h, la.removed, stock=False)):
        assert sorted(ref.index[t].tolist()) == sorted(index.tolist())
        assert float(ref.gates[t].sum()) == pytest.approx(2.5, rel=1e-5)  # the original gates, not renormalized
        keep = [(int(e), float(g)) for e, g in zip(index, gates, strict=True) if int(e) not in set(la.removed)]
        lost |= len(keep) < TOP_K
        routed = sum((g * expert(lw, e, h[t]) for e, g in keep), torch.zeros(H))
        torch.testing.assert_close(ref.routed[t], routed, rtol=1e-5, atol=1e-5)
    assert lost, "no removed expert was selected: the test says nothing"


@pytest.mark.parametrize("arm", ["B-soup1", "B-soup4-align"])
def test_a_soup_answers_its_group_with_the_sum_of_the_gates_and_runs_once(arm):
    lw = tiny_lw()
    la = na.build_layer_arm(tiny_plan(arm), tiny_weights(lw), tiny_inputs())
    h = hidden_states(24)
    ref = na.arm_reference(ADAPTER, lw, la, na.REDIRECT, h)
    summed = 0
    for t, (index, gates) in enumerate(hand_layer(lw, h, la.removed, stock=False)):
        want = torch.zeros(H)
        for e, g in zip(index.tolist(), gates, strict=True):
            if e not in set(la.removed):
                want += g * expert(lw, e, h[t])
        for k, group in enumerate(la.groups):
            total = sum(float(g) for e, g in zip(index.tolist(), gates, strict=True) if e in group)
            if total:
                summed += sum(e in group for e in index.tolist()) > 1
                soup = la.extra_fc2[k].float() @ torch.clamp(la.extra_fc1[k].float() @ h[t], min=0).square()
                want += total * soup
        torch.testing.assert_close(ref.routed[t], want, rtol=1e-5, atol=1e-5)
    assert summed, "no token selected two experts of one group: the sum of the gates was not exercised"


def test_the_output_adds_the_shared_expert_to_every_token():
    lw = tiny_lw()
    la = na.build_layer_arm(tiny_plan("B-soup1"), tiny_weights(lw), tiny_inputs())
    h = hidden_states(10)
    ref = na.arm_reference(ADAPTER, lw, la, na.REDIRECT, h)
    for t in range(h.shape[0]):
        shared = lw.extras["shared_down"] @ torch.clamp(lw.extras["shared_up"] @ h[t], min=0).square()
        torch.testing.assert_close(ref.shared[t], shared, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(ref.output, ref.routed + ref.shared, rtol=0, atol=1e-7)


def test_the_reference_refuses_a_mode_that_does_not_fit_the_layer():
    lw = tiny_lw()
    h = hidden_states(2)
    with pytest.raises(na.ArmError, match="mode"):
        na.arm_reference(ADAPTER, lw, na.LayerArm(0, E, ()), "sideways", h)
    soup = na.build_layer_arm(tiny_plan("B-soup1"), tiny_weights(lw), tiny_inputs())
    with pytest.raises(na.ArmError, match="stock arm has no soup"):
        na.arm_reference(ADAPTER, lw, soup, na.STOCK, h)
    with pytest.raises(na.ArmError, match="stock arm has no soup"):
        na.arm_route(ADAPTER, lw, soup, na.STOCK, h)


@pytest.mark.parametrize("arm", ARMS)
def test_the_vectorized_routing_is_the_slow_reference(arm):
    lw = tiny_lw()
    la = na.build_layer_arm(tiny_plan(arm), tiny_weights(lw), tiny_inputs())
    mode = na.mode_of(arm)
    h = hidden_states(32)
    ref = na.arm_reference(ADAPTER, lw, la, mode, h)
    routing = na.arm_route(ADAPTER, lw, la, mode, h)
    assert torch.equal(torch.sort(ref.index, dim=-1).values, torch.sort(routing.index, dim=-1).values)
    ref_g = torch.zeros(32, E).scatter_(1, ref.index, ref.gates)
    got_g = torch.zeros(32, E).scatter_(1, routing.index, routing.gates)
    torch.testing.assert_close(ref_g, got_g, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(ref.scores, routing.scores, rtol=1e-6, atol=1e-6)


def test_the_builder_refuses_weights_with_a_gate_projection_and_an_arm_that_is_not_one():
    import dataclasses

    gated = dataclasses.replace(tiny_weights(), gated=True)
    with pytest.raises(na.ArmError, match="no gate projection"):
        na.build_layer_arm(tiny_plan("B-zero"), gated, tiny_inputs())
    other = plan_layer("S1-avg", 0, E, TARGET - 1, counts=tiny_inputs().counts, reap=tiny_inputs().reap)
    with pytest.raises(na.ArmError, match="not an arm"):
        na.build_layer_arm(other, tiny_weights(), tiny_inputs())
