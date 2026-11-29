"""reference.py: the slow explicit forward pass of one MoE block and the redirect-format forward."""

import math

import pytest
import torch

from expert_soup.reference import (
    RedirectSpec,
    Replacement,
    expert_forward,
    moe_block_reference,
    redirect_reference,
    redirect_routed,
    router_probabilities,
    select_top_k,
)
from expert_soup.tiny import layer_tensors, make_tiny_model
from expert_soup.weights import MoEWeights

SILU1 = 1.0 / (1.0 + math.exp(-1.0))  # silu(1) = 1 * sigmoid(1)
SILU2 = 2.0 / (1.0 + math.exp(-2.0))  # silu(2)
S = 2.0 * SILU1  # silu(gate) * up for x = (1, 2) and the identity gate_up of `hand_weights`


# ---- hand-computed pieces -------------------------------------------------------------------------------


def test_router_probabilities_are_a_softmax_over_all_experts():
    router = torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0, 0, 0]])
    x = torch.tensor([[2.0, 1.0, 0.0]])
    probs = router_probabilities(x, router)
    e = torch.tensor([math.exp(2), math.exp(1), 1.0, 1.0])
    assert torch.allclose(probs[0], e / e.sum())
    assert probs.dtype == torch.float32


def test_top_k_gates_are_renormalized_to_sum_one():
    """Vendor rule: softmax over all experts, top-k, divide by the top-k sum (no `norm_topk_prob` switch)."""
    probs = torch.tensor([[math.exp(2), math.exp(1), 1.0, 1.0]])
    probs = probs / probs.sum()
    index, gates = select_top_k(probs, 2)
    assert index.tolist() == [[0, 1]]
    # sigmoid(1) and sigmoid(-1); the plain softmax values would be 0.6439 and 0.2369
    assert torch.allclose(gates[0], torch.tensor([SILU1, 1 - SILU1]))
    assert gates.sum().item() == pytest.approx(1.0, abs=1e-7)


def test_select_top_k_orders_by_probability_and_rejects_k_above_expert_count():
    index, _ = select_top_k(torch.tensor([[0.1, 0.5, 0.4]]), 3)
    assert index.tolist() == [[1, 2, 0]]
    with pytest.raises(ValueError, match="top_k"):
        select_top_k(torch.tensor([[0.1, 0.9]]), 3)


def hand_weights(down_cols: list[tuple[float, float]], top_k: int = 2) -> MoEWeights:
    """Experts with H=2, I=1: gate_up is the identity, so f_e(x=(1,2)) = S * down_e. No shared expert effect."""
    e = len(down_cols)
    gate_up = torch.eye(2).expand(e, 2, 2).clone()
    down = torch.tensor(down_cols).reshape(e, 2, 1)
    return MoEWeights(
        router=torch.zeros(e, 2),
        gate_up_proj=gate_up,
        down_proj=down,
        shared_gate_proj=torch.zeros(1, 2),
        shared_up_proj=torch.zeros(1, 2),
        shared_down_proj=torch.zeros(2, 1),
        shared_expert_gate=torch.zeros(1, 2),
        top_k=top_k,
    )


X = torch.tensor([[1.0, 2.0]])
DOWN = [(1.0, 0.0), (0.0, 1.0), (2.0, -1.0), (-1.0, 3.0)]


def f(e: int) -> torch.Tensor:
    return S * torch.tensor(DOWN[e])


def test_expert_forward_gate_is_the_first_half_of_gate_up():
    w = hand_weights(DOWN)
    out = expert_forward(X, w.gate_up_proj[0], w.down_proj[0], w.act_fn)
    assert torch.allclose(out[0], f(0))
    swapped = w.gate_up_proj[0].flip(0)  # gate and up exchanged: gate = 2, up = 1, so silu(2) * 1
    out2 = expert_forward(X, swapped, w.down_proj[0], w.act_fn)
    assert torch.allclose(out2[0], torch.tensor([SILU2, 0.0]))


def test_expert_forward_accumulates_in_float32_for_bfloat16_inputs():
    w = hand_weights(DOWN)
    out = expert_forward(X.bfloat16(), w.gate_up_proj[0].bfloat16(), w.down_proj[0].bfloat16(), w.act_fn)
    assert out.dtype == torch.float32


def idx(*rows: int) -> torch.Tensor:
    return torch.tensor([list(rows)])


def gates(*g: float) -> torch.Tensor:
    return torch.tensor([list(g)])


def test_redirect_zero_serves_a_removed_expert_with_nothing_and_keeps_the_original_gate():
    w = hand_weights(DOWN)
    spec = RedirectSpec({2: Replacement("zero"), 3: Replacement("zero")})
    out = redirect_routed(X, idx(0, 2), gates(0.75, 0.25), w, spec)
    assert torch.allclose(out[0], 0.75 * f(0))  # no renormalization over the survivors


def test_redirect_const_adds_gate_times_the_constant_of_each_removed_expert():
    w = hand_weights(DOWN)
    constants = torch.tensor([[10.0, 20.0], [5.0, 6.0]])
    spec = RedirectSpec({2: Replacement("const", 0), 3: Replacement("const", 1)}, constants=constants)
    out = redirect_routed(X, idx(0, 2), gates(0.75, 0.25), w, spec)
    assert torch.allclose(out[0], 0.75 * f(0) + 0.25 * constants[0])
    out = redirect_routed(X, idx(2, 3), gates(0.6, 0.4), w, spec)
    assert torch.allclose(out[0], 0.6 * constants[0] + 0.4 * constants[1])


def test_redirect_soup_uses_the_sum_of_the_selected_members_gates_and_runs_the_soup_once():
    w = hand_weights(DOWN)
    soup_gate_up = torch.eye(2).unsqueeze(0)
    soup_down = torch.tensor([[[4.0], [-2.0]]])
    spec = RedirectSpec(
        {2: Replacement("extra", 0), 3: Replacement("extra", 0)},
        extra_gate_up=soup_gate_up,
        extra_down=soup_down,
    )
    f_soup = S * torch.tensor([4.0, -2.0])
    out = redirect_routed(X, idx(0, 2), gates(0.5, 0.3), w, spec)
    assert torch.allclose(out[0], 0.5 * f(0) + 0.3 * f_soup)
    out = redirect_routed(X, idx(2, 3), gates(0.6, 0.4), w, spec)  # both members selected
    assert torch.allclose(out[0], 1.0 * f_soup)


def test_redirect_two_soups_each_get_their_own_gate_sum():
    w = hand_weights(DOWN)
    spec = RedirectSpec(
        {2: Replacement("extra", 0), 3: Replacement("extra", 1)},
        extra_gate_up=torch.eye(2).expand(2, 2, 2).clone(),
        extra_down=torch.tensor([[[4.0], [-2.0]], [[1.0], [1.0]]]),
    )
    out = redirect_routed(X, idx(2, 3), gates(0.7, 0.3), w, spec)
    assert torch.allclose(out[0], S * (0.7 * torch.tensor([4.0, -2.0]) + 0.3 * torch.tensor([1.0, 1.0])))


def test_redirect_to_an_original_kept_expert_merges_with_its_own_selection():
    w = hand_weights(DOWN)
    spec = RedirectSpec({2: Replacement("original", 1), 3: Replacement("zero")})
    out = redirect_routed(X, idx(1, 2), gates(0.5, 0.5), w, spec)
    assert torch.allclose(out[0], 1.0 * f(1))


@pytest.mark.parametrize(
    "spec_args",
    [
        {"replacements": {9: Replacement("zero")}},  # not an expert
        {"replacements": {2: Replacement("original", 3), 3: Replacement("zero")}},  # target is removed
        {"replacements": {2: Replacement("extra", 0)}},  # no extra tensors
        {"replacements": {2: Replacement("const", 0)}},  # no constants
        {
            "replacements": {2: Replacement("const", 3)},
            "constants": torch.zeros(1, 2),
        },  # row out of range
        {"replacements": {2: Replacement("original", 7)}},  # target is not an expert
    ],
)
def test_redirect_spec_is_validated_against_the_weights(spec_args):
    w = hand_weights(DOWN)
    with pytest.raises(ValueError):
        redirect_routed(X, idx(0, 1), gates(0.5, 0.5), w, RedirectSpec(**spec_args))


def test_redirect_spec_rejects_unknown_kind_and_missing_index():
    with pytest.raises(ValueError, match="kind"):
        Replacement("average")
    with pytest.raises(ValueError, match="index"):
        Replacement("extra")
    with pytest.raises(ValueError, match="index"):
        Replacement("zero", 5)


# ---- the whole block against the vendor module on the tiny model (invariant I6 on the fixture) -----------


@pytest.fixture(scope="module")
def model():
    return make_tiny_model(seed=3)


@pytest.fixture(params=["eager", "grouped_mm"])
def vendor(request, model):
    model.set_experts_implementation(request.param)
    return model


@pytest.mark.parametrize("layer", [0, 1])
def test_reference_agrees_with_the_vendor_block(vendor, layer):
    block = vendor.model.layers[layer].mlp
    torch.manual_seed(5 + layer)
    hidden = torch.randn(41, 16)
    with torch.no_grad():
        v_probs, v_gates, v_index = block.gate(hidden)
        v_routed = block.experts(hidden, v_index, v_gates)
        v_shared = torch.sigmoid(block.shared_expert_gate(hidden)) * block.shared_expert(hidden)
        v_out = block(hidden.view(1, 41, 16)).view(41, 16)
    ref = moe_block_reference(hidden, layer_tensors(vendor, layer))
    assert torch.equal(ref.top_k_index, v_index)
    torch.testing.assert_close(ref.top_k_weights, v_gates, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(ref.routed, v_routed, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(ref.shared, v_shared, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(ref.output, v_out, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(ref.router_probabilities, v_probs, rtol=1e-6, atol=1e-7)


def test_reference_gates_sum_to_one_and_selected_experts_are_distinct(model):
    torch.manual_seed(0)
    ref = moe_block_reference(torch.randn(200, 16), layer_tensors(model, 0))
    torch.testing.assert_close(ref.top_k_weights.sum(dim=1), torch.ones(200), rtol=0, atol=1e-6)
    assert all(len(set(row)) == 2 for row in ref.top_k_index.tolist())


def test_reference_exposes_each_selected_experts_output_before_the_gate(model):
    t = layer_tensors(model, 0)
    torch.manual_seed(1)
    hidden = torch.randn(7, 16)
    ref = moe_block_reference(hidden, t)
    assert ref.expert_outputs.shape == (7, 2, 16)
    t0, s0 = 3, 1
    e = int(ref.top_k_index[t0, s0])
    expected = expert_forward(hidden[t0 : t0 + 1], t.gate_up_proj[e], t.down_proj[e], t.act_fn)[0]
    torch.testing.assert_close(ref.expert_outputs[t0, s0], expected)
    recomposed = (ref.expert_outputs * ref.top_k_weights.unsqueeze(-1)).sum(dim=1)
    torch.testing.assert_close(ref.routed, recomposed, rtol=1e-6, atol=1e-6)


def test_reference_runs_on_a_layer_with_fewer_experts_than_the_original(model):
    t = layer_tensors(model, 0)
    small = MoEWeights(
        router=t.router[:5],
        gate_up_proj=t.gate_up_proj[:5],
        down_proj=t.down_proj[:5],
        shared_gate_proj=t.shared_gate_proj,
        shared_up_proj=t.shared_up_proj,
        shared_down_proj=t.shared_down_proj,
        shared_expert_gate=t.shared_expert_gate,
        top_k=2,
    )
    ref = moe_block_reference(torch.randn(9, 16), small)
    assert int(ref.top_k_index.max()) < 5
    torch.testing.assert_close(ref.top_k_weights.sum(dim=1), torch.ones(9), rtol=0, atol=1e-6)


# ---- redirect format on the fixture -----------------------------------------------------------------------


def test_redirect_with_no_removed_expert_equals_the_full_block(model):
    t = layer_tensors(model, 1)
    hidden = torch.randn(23, 16)
    full = moe_block_reference(hidden, t)
    red = redirect_reference(hidden, t, RedirectSpec({}))
    assert torch.equal(red.top_k_index, full.top_k_index)
    torch.testing.assert_close(red.output, full.output, rtol=1e-6, atol=1e-6)


def test_redirect_selection_runs_over_all_original_router_rows(model):
    t = layer_tensors(model, 0)
    hidden = torch.randn(64, 16)
    removed = {e: Replacement("zero") for e in range(4, 8)}
    red = redirect_reference(hidden, t, RedirectSpec(removed))
    full = moe_block_reference(hidden, t)
    assert torch.equal(red.top_k_index, full.top_k_index)
    torch.testing.assert_close(red.top_k_weights, full.top_k_weights)
    assert (red.top_k_index >= 4).any()  # some tokens do select a removed expert
    kept_mask = (full.top_k_index < 4).unsqueeze(-1)
    expected = (full.expert_outputs * full.top_k_weights.unsqueeze(-1) * kept_mask).sum(dim=1)
    torch.testing.assert_close(red.routed, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(red.shared, full.shared)
