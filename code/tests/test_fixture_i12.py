"""Invariant I12 on the tiny fixture: every arm type goes through the stock transformers class and the reference."""

import pytest
import torch
from transformers import Qwen3_5MoeForCausalLM

from expert_soup.build import build_layer, build_redirect_layer, build_stock_layer
from expert_soup.plan import FAMILY_A_ARMS
from expert_soup.reference import moe_block_reference, redirect_reference
from expert_soup.select import plan_layer
from expert_soup.tiny import with_layers

TIES = {"trim": 0.2, "scale": 1.0, "sign_rule": "mass"}
N = 6
HOPE_KEPT = (0, 2, 3, 4, 6, 7)


def plans_and_layers(calibrated, arm: str, target: int):
    plans, built = [], []
    for i, cal in enumerate(calibrated):
        plan = plan_layer(
            arm, i, 8, target, counts=cal.inputs.counts, reap=cal.inputs.reap, similarity=cal.similarity,
            seed=7, hope_kept=HOPE_KEPT, ties=TIES,
        )  # fmt: skip
        plans.append(plan)
        built.append(build_stock_layer(plan, cal.weights, cal.inputs))
    return plans, built


def ids(seed: int = 0) -> torch.Tensor:
    return torch.randint(0, 64, (2, 30), generator=torch.Generator().manual_seed(seed))


def test_identity_plan_reproduces_the_logits_exactly(tiny_model, calibrated):
    """(b) every expert kept: the rebuilt model gives bit-identical logits."""
    _, built = plans_and_layers(calibrated, "P-REAP", 8)
    model = with_layers(
        tiny_model,
        {i: b.as_weights(c.weights) for i, (b, c) in enumerate(zip(built, calibrated, strict=True))},
    )
    with torch.no_grad():
        assert torch.equal(model(ids()).logits, tiny_model(ids()).logits)


def test_identity_through_the_soup_tool_with_one_group_per_expert(tiny_model, calibrated):
    """The Identity baseline of section 3: every expert in its own group (B-cluster at N = E) changes nothing."""
    for cal in calibrated:
        plan = plan_layer(
            "B-cluster",
            0,
            8,
            8,
            counts=cal.inputs.counts,
            reap=cal.inputs.reap,
            similarity=cal.similarity,
        )
        assert all(len(g) == 1 for g in plan.groups)
        redirect = build_redirect_layer(plan, cal.weights, cal.inputs)
        hidden = cal.hidden[:25]
        ref = redirect_reference(hidden, cal.weights, redirect.spec)
        torch.testing.assert_close(ref.output, moe_block_reference(hidden, cal.weights).output, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("layer", [0, 1])
def test_b_zero_with_an_empty_removed_set_equals_the_full_block(tiny_model, calibrated, layer):
    """(c) against the vendor block and against the reference."""
    cal = calibrated[layer]
    plan = plan_layer("B-zero", layer, 8, 8, counts=cal.inputs.counts, reap=cal.inputs.reap)
    assert plan.removed == ()
    redirect = build_layer(plan, cal.weights, cal.inputs)
    hidden = torch.randn(31, 16, generator=torch.Generator().manual_seed(layer))
    with torch.no_grad():
        vendor = tiny_model.model.layers[layer].mlp(hidden.view(1, 31, 16)).view(31, 16)
    out = redirect_reference(hidden, cal.weights, redirect.spec).output
    torch.testing.assert_close(out, vendor, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out, moe_block_reference(hidden, cal.weights).output, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("arm", FAMILY_A_ARMS)
def test_built_layers_load_in_the_stock_class_and_match_the_reference(tmp_path, tiny_model, calibrated, arm):
    """(d) smaller expert count, written to disk and reloaded with `from_pretrained`, no custom code."""
    plans, built = plans_and_layers(calibrated, arm, N)
    weights = {i: b.as_weights(c.weights) for i, (b, c) in enumerate(zip(built, calibrated, strict=True))}
    model = with_layers(tiny_model, weights)
    model.save_pretrained(tmp_path)
    reloaded = Qwen3_5MoeForCausalLM.from_pretrained(tmp_path).eval()
    assert type(reloaded) is Qwen3_5MoeForCausalLM
    assert reloaded.config.num_experts == N
    for layer in reloaded.model.layers:  # invariant I3 on the fixture
        assert (
            layer.mlp.gate.weight.shape[0]
            == N
            == layer.mlp.experts.gate_up_proj.shape[0]
            == layer.mlp.experts.down_proj.shape[0]
        )
    with torch.no_grad():
        assert torch.equal(reloaded(ids()).logits, model(ids()).logits)
        for impl in ("eager", "grouped_mm"):
            reloaded.set_experts_implementation(impl)
            for i, w in weights.items():
                hidden = torch.randn(37, 16, generator=torch.Generator().manual_seed(10 + i))
                got = reloaded.model.layers[i].mlp(hidden.view(1, 37, 16)).view(37, 16)
                ref = moe_block_reference(hidden, w)
                torch.testing.assert_close(got, ref.output, rtol=1e-5, atol=1e-6)
                assert int(ref.top_k_index.max()) < N
    assert [p.arm for p in plans] == [arm, arm]


def test_the_smaller_model_differs_from_the_full_model_for_a_real_arm(tiny_model, calibrated):
    """Guard against a test that passes because nothing changed."""
    _, built = plans_and_layers(calibrated, "S4-avg", N)
    model = with_layers(
        tiny_model,
        {i: b.as_weights(c.weights) for i, (b, c) in enumerate(zip(built, calibrated, strict=True))},
    )
    with torch.no_grad():
        assert not torch.allclose(model(ids()).logits, tiny_model(ids()).logits)
