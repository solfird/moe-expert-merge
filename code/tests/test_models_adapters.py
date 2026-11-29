"""The adapters of A0.28 (Gemma 4, Nemotron-H) on tiny synthetic models built from the mlx-lm classes.

Three kinds of test. (1) The gate rule and the expert form by hand: numbers worked out from the formulas of the cited
vendor lines with plain Python floats, no tensor library. (2) The slow reference against the model's own mlx-lm modules
carrying the same float32 weights (invariant I6 on the tiny model), and the fast routing against the slow reference.
(3) The taps: a tapped model computes what the untapped model computes, bit for bit, and the tap sees what the
reference says the layer computes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from models_support import EXPERTS, build_tiny, gemma_config, nemotron_config

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup.models import get_adapter  # noqa: E402
from expert_soup.models.base import LayerWeights, ModelError, RoutedParts, sort_by_expert  # noqa: E402
from expert_soup.models.gemma4 import Gemma4Adapter  # noqa: E402
from expert_soup.models.nemotron import NemotronAdapter  # noqa: E402

KINDS = ("gemma4", "nemotron")


@pytest.fixture(scope="module", params=KINDS)
def kind(request):
    return request.param


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    return {
        (k, quantize): build_tiny(
            k, root / f"{k}-{'q' if quantize else 'f'}", quantize=quantize, dtype="bfloat16" if quantize else "float32"
        )
        for k in KINDS
        for quantize in (True, False)
    }


@pytest.fixture(scope="module")
def adapter(kind, folders):
    return get_adapter(kind, folders[(kind, True)])


@pytest.fixture(scope="module")
def exact_adapter(kind, folders):
    """The same model stored in float32 and not quantized: module and reference see the same numbers."""
    return get_adapter(kind, folders[(kind, False)])


def hidden_states(adapter, tokens=24, seed=5, scale=1.0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(tokens, adapter.hidden_size, generator=generator) * scale


# ---- facts read from the folder -----------------------------------------------------------------------------------


def test_the_structure_comes_from_the_config(adapter, kind):
    assert adapter.num_experts == EXPERTS and adapter.top_k == 3 and adapter.hidden_size == 64
    assert adapter.layers == ((0, 1, 2) if kind == "gemma4" else (1, 3, 5))


def test_the_registry_refuses_an_unknown_model(folders):
    with pytest.raises(ModelError, match="no adapter for 'llama'"):
        get_adapter("llama", folders[("gemma4", True)])


def test_the_adapter_reads_only_the_layer_it_is_asked_for(adapter):
    with pytest.raises(ModelError, match="layer 7 is not a MoE layer"):
        adapter.layer(7)


def test_layer_weights_are_float32_with_the_shapes_of_the_model(adapter, kind):
    lw = adapter.layer(adapter.layers[0])
    assert lw.router.dtype == torch.float32 and tuple(lw.router.shape) == (EXPERTS, 64)
    for tensor in lw.experts.values():
        assert tensor.dtype == torch.float32 and tensor.shape[0] == EXPERTS
    if kind == "gemma4":
        assert set(lw.experts) == {"gate_proj", "up_proj", "down_proj"} and lw.bias is None
        assert tuple(lw.experts["gate_proj"].shape) == (EXPERTS, 64, 64)
    else:
        assert set(lw.experts) == {"fc1", "fc2"} and tuple(lw.bias.shape) == (EXPERTS,)


def test_tier_1_columns_name_the_stored_tensors(adapter, kind):
    lw = adapter.layer(adapter.layers[0])
    names = {t for members in adapter.tier1_groups.values() for t in members}
    assert names == set(lw.experts)
    if kind == "gemma4":
        assert adapter.tier1_groups == {"gate_up": ("gate_proj", "up_proj"), "down": ("down_proj",)}
    else:
        assert adapter.tier1_groups == {"fc1": ("fc1",), "fc2": ("fc2",)}


# ---- the gate rule and the expert form by hand --------------------------------------------------------------------


def scalar_gelu(x: float) -> float:
    return 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def hand_gemma_weights() -> LayerWeights:
    """4 experts, hidden size 2, expert width 1. Router rows (1,0) (0,1) (1,1) (-1,0); expert 2 has the up and gate
    rows below, the others are zero so that only the routed experts matter."""
    z = torch.zeros
    gate_proj, up_proj, down_proj = z(4, 1, 2), z(4, 1, 2), z(4, 2, 1)
    for e, (g, u, d) in {
        1: ((1.0, 0.0), (0.0, 1.0), (1.0, 2.0)),
        2: ((0.0, 1.0), (1.0, 0.0), (-1.0, 0.5)),
    }.items():
        gate_proj[e, 0], up_proj[e, 0], down_proj[e, :, 0] = torch.tensor(g), torch.tensor(u), torch.tensor(d)
    extras = {
        "router_scale": torch.ones(2),
        "per_expert_scale": torch.tensor([1.0, 2.0, 0.5, 1.0]),
        "pre_ff": torch.ones(2),
        "post_ff1": torch.ones(2),
        "pre_ff2": torch.ones(2),
        "post_ff2": torch.ones(2),
        "mlp_gate": torch.zeros(1, 2),
        "mlp_up": torch.zeros(1, 2),
        "mlp_down": torch.zeros(2, 1),
    }
    router = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]])
    return LayerWeights(0, router, None, {"gate_proj": gate_proj, "up_proj": up_proj, "down_proj": down_proj}, extras)


class HandGemma(Gemma4Adapter):
    """The Gemma 4 adapter on a hand-made layer: no folder, the structure is set here."""

    def __init__(self) -> None:
        self.num_experts, self.top_k, self.hidden_size, self.eps = 4, 2, 2, 1e-6


def test_gemma_gate_by_hand():
    h = torch.tensor([[3.0, 4.0]])
    lw = hand_gemma_weights()
    # router input: h / ||h|| = (0.6, 0.8) when the scale is 1; scores = rows . (0.6, 0.8) = 0.6 0.8 1.4 -0.6
    routing = HandGemma().route(h, lw)
    np.testing.assert_allclose(routing.scores[0].numpy(), [0.6, 0.8, 1.4, -0.6], atol=1e-5)
    index, gates = sort_by_expert(routing.index, routing.gates)
    assert index[0].tolist() == [1, 2]  # the two best scores, not the two best gates
    # softmax over the two kept scores (0.8, 1.4), then times the per-expert scale (2, 0.5)
    e1, e2 = math.exp(0.8), math.exp(1.4)
    np.testing.assert_allclose(gates[0].numpy(), [2 * e1 / (e1 + e2), 0.5 * e2 / (e1 + e2)], atol=1e-5)


def test_gemma_expert_and_block_by_hand():
    h = torch.tensor([[3.0, 4.0]])
    lw = hand_gemma_weights()
    ref = HandGemma().reference(h, lw)
    # experts see h / rms(h) = (3, 4) / sqrt(12.5); expert 1: gelu(gate.x) * (up.x) times down = (1, 2)
    x = [3 / math.sqrt(12.5), 4 / math.sqrt(12.5)]
    out1 = scalar_gelu(x[0]) * x[1]
    out2 = scalar_gelu(x[1]) * x[0]
    by_expert = {int(e): ref.expert_outputs[0, s] for s, e in enumerate(ref.index[0])}
    np.testing.assert_allclose(by_expert[1].numpy(), [out1 * 1.0, out1 * 2.0], atol=1e-5)
    np.testing.assert_allclose(by_expert[2].numpy(), [-out2, 0.5 * out2], atol=1e-5)
    gate_of = {int(e): float(ref.gates[0, s]) for s, e in enumerate(ref.index[0])}
    routed = gate_of[1] * by_expert[1] + gate_of[2] * by_expert[2]
    np.testing.assert_allclose(ref.routed[0].numpy(), routed.numpy(), atol=1e-5)
    # the dense branch is zero here, so its normalization is the zero vector and the block is the second branch
    assert float(ref.shared.abs().max()) == 0.0
    h2 = routed / math.sqrt(float((routed**2).mean()) + 1e-6)
    np.testing.assert_allclose(ref.output[0].numpy(), h2.numpy(), atol=1e-4)


def hand_nemotron_weights(bias) -> LayerWeights:
    """4 experts, hidden size 2, width 1, top-2. Expert e: fc1 row (1, 0) for 0, (0, 1) for 1, (1, 1) for 2 and 3."""
    router = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [-1.0, 0.0]])
    fc1 = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]], [[1.0, 1.0]]])
    fc2 = torch.tensor([[[1.0], [0.0]], [[0.0], [1.0]], [[1.0], [1.0]], [[2.0], [2.0]]])
    extras = {"shared_up": torch.zeros(1, 2), "shared_down": torch.zeros(2, 1)}
    return LayerWeights(1, router, torch.tensor(bias), {"fc1": fc1, "fc2": fc2}, extras)


class HandNemotron(NemotronAdapter):
    def __init__(self, top_k=2, norm=True, scaling=2.5) -> None:
        self.num_experts, self.top_k, self.hidden_size = 4, top_k, 2
        self.norm_topk_prob, self.routed_scaling_factor = norm, scaling


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def test_nemotron_gate_ranks_the_score_plus_the_bias_and_gates_with_the_score_alone():
    x = torch.tensor([[2.0, 1.0]])
    lw = hand_nemotron_weights([0.0, 0.0, 0.0, 0.0])
    logits = [2.0, 1.0, 1.5, -2.0]
    # no bias: the two best sigmoid scores are experts 0 and 2
    routing = HandNemotron().route(x, lw)
    assert sorted(routing.index[0].tolist()) == [0, 2]
    s = {e: sigmoid(logits[e]) for e in range(4)}
    gates = {int(e): float(g) for e, g in zip(routing.index[0], routing.gates[0], strict=True)}
    total = s[0] + s[2]
    np.testing.assert_allclose(gates[0], 2.5 * s[0] / (total + 1e-20), rtol=1e-5)
    np.testing.assert_allclose(gates[2], 2.5 * s[2] / (total + 1e-20), rtol=1e-5)
    # a bias that lifts expert 1 above expert 2 changes the selection and not the gate formula: the gate of expert 1
    # is its own sigmoid score, normalized over the selected scores without the bias
    lw = hand_nemotron_weights([0.0, 0.6, 0.0, 0.0])
    routing = HandNemotron().route(x, lw)
    assert sorted(routing.index[0].tolist()) == [0, 1]
    gates = {int(e): float(g) for e, g in zip(routing.index[0], routing.gates[0], strict=True)}
    np.testing.assert_allclose(gates[1], 2.5 * s[1] / (s[0] + s[1]), rtol=1e-5)
    np.testing.assert_allclose(routing.scores[0].numpy(), [s[e] + b for e, b in enumerate([0, 0.6, 0, 0])], rtol=1e-5)


def test_nemotron_gates_are_not_normalized_when_the_config_says_so():
    x = torch.tensor([[2.0, 1.0]])
    routing = HandNemotron(norm=False, scaling=2.0).route(x, hand_nemotron_weights([0.0] * 4))
    gates = {int(e): float(g) for e, g in zip(routing.index[0], routing.gates[0], strict=True)}
    np.testing.assert_allclose(gates[0], 2.0 * sigmoid(2.0), rtol=1e-5)


def test_nemotron_expert_is_fc2_of_relu_squared_of_fc1():
    x = torch.tensor([[2.0, -1.0]])
    outputs = HandNemotron().expert_outputs(x, hand_nemotron_weights([0.0] * 4))
    # expert 2: fc1 . x = 1, relu^2 = 1, fc2 = (1, 1); expert 1: fc1 . x = -1, relu^2 = 0
    np.testing.assert_allclose(outputs[2, 0].numpy(), [1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(outputs[3, 0].numpy(), [2.0, 2.0], atol=1e-6)
    np.testing.assert_allclose(outputs[1, 0].numpy(), [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(outputs[0, 0].numpy(), [4.0, 0.0], atol=1e-6)  # fc1 . x = 2, squared 4


# ---- the fast code against the slow reference ---------------------------------------------------------------------


def test_the_fast_routing_selects_what_the_slow_reference_selects(adapter):
    lw = adapter.layer(adapter.layers[1])
    h = hidden_states(adapter)
    routing, ref = adapter.route(h, lw), adapter.reference(h, lw)
    fast_index, fast_gates = sort_by_expert(routing.index, routing.gates)
    ref_index, ref_gates = sort_by_expert(ref.index, ref.gates)
    assert torch.equal(fast_index, ref_index)
    torch.testing.assert_close(fast_gates, ref_gates, rtol=1e-5, atol=1e-6)


def test_scores_for_the_rows_of_the_layer_are_the_scores_of_the_gate(adapter):
    lw = adapter.layer(adapter.layers[0])
    h = hidden_states(adapter)
    torch.testing.assert_close(
        adapter.scores_for_rows(h, lw, lw.router, lw.bias), adapter.route(h, lw).scores, rtol=1e-6, atol=1e-6
    )


def test_scores_of_a_new_row_follow_the_gate_rule(adapter, kind):
    lw = adapter.layer(adapter.layers[0])
    h = hidden_states(adapter)
    rows = torch.stack([lw.router[0], 2 * lw.router[1]])
    bias = None if lw.bias is None else torch.tensor([0.1, -0.1])
    scores = adapter.scores_for_rows(h, lw, rows, bias)
    assert tuple(scores.shape) == (h.shape[0], 2)
    full = adapter.route(h, lw).scores
    if kind == "gemma4":
        torch.testing.assert_close(scores[:, 0], full[:, 0], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(scores[:, 1], 2 * full[:, 1], rtol=1e-5, atol=1e-6)  # the score is linear in the row
    else:
        torch.testing.assert_close(scores[:, 0], full[:, 0] - lw.bias[0] + 0.1, rtol=1e-5, atol=1e-6)


def test_every_expert_output_equals_the_slow_reference_output_of_the_selected_ones(adapter):
    lw = adapter.layer(adapter.layers[1])
    h = hidden_states(adapter, tokens=10)
    ref = adapter.reference(h, lw)
    every = adapter.expert_outputs(adapter.expert_input(h, lw), lw)
    assert tuple(every.shape) == (EXPERTS, 10, 64)
    for t in range(10):
        for s in range(ref.index.shape[1]):
            torch.testing.assert_close(every[int(ref.index[t, s]), t], ref.expert_outputs[t, s], rtol=1e-4, atol=1e-5)


def test_the_selection_mask_marks_k_experts_per_token(adapter):
    lw = adapter.layer(adapter.layers[0])
    mask = adapter.selection_mask(adapter.route(hidden_states(adapter), lw))
    assert mask.dtype == torch.bool and mask.sum(dim=1).tolist() == [3] * 24


# ---- invariant I6 on the tiny model: the model's own modules against the slow reference --------------------------


def test_the_slow_reference_equals_the_models_own_modules(exact_adapter):
    """Selected experts, gates, routed output, always-on branch and block output, all float32."""
    for layer in exact_adapter.layers:
        lw = exact_adapter.layer(layer)
        h = hidden_states(exact_adapter, tokens=32, seed=layer)
        ref = exact_adapter.reference(h, lw)
        own = exact_adapter.mlx_module(lw)(mx.array(h.numpy()))
        index = torch.from_numpy(np.array(own["index"])).long()
        gates = torch.from_numpy(np.array(own["gates"]))
        assert torch.equal(*(sort_by_expert(index, gates)[0], sort_by_expert(ref.index, ref.gates)[0]))
        torch.testing.assert_close(
            sort_by_expert(index, gates)[1], sort_by_expert(ref.index, ref.gates)[1], rtol=1e-5, atol=1e-6
        )
        for key in ("routed", "shared", "output"):
            got = torch.from_numpy(np.array(own[key]))
            torch.testing.assert_close(got, getattr(ref, key), rtol=1e-4, atol=1e-5)


def test_the_reference_would_notice_a_wrong_gate_rule(exact_adapter, kind):
    """The check is not vacuous: change one term of the rule and the comparison with the module fails."""
    lw = exact_adapter.layer(exact_adapter.layers[0])
    h = hidden_states(exact_adapter, tokens=32)
    own = exact_adapter.mlx_module(lw)(mx.array(h.numpy()))
    own_gates = torch.from_numpy(np.array(own["gates"]))
    own_index = torch.from_numpy(np.array(own["index"])).long()
    ref = exact_adapter.reference(h, lw)
    wrong = ref.gates * 1.01
    assert not torch.allclose(sort_by_expert(own_index, own_gates)[1], sort_by_expert(ref.index, wrong)[1], rtol=1e-3)


# ---- the taps -----------------------------------------------------------------------------------------------------


def load_model(folder: Path):
    from mlx_lm.utils import load_model

    model, _ = load_model(folder)
    return model


def test_the_counts_and_the_tie_scores_of_a_loaded_model(exact_adapter, folders, kind):
    model = load_model(folders[(kind, False)])
    assert exact_adapter.expert_counts(model) == dict.fromkeys(exact_adapter.layers, EXPERTS)
    scores = exact_adapter.tie_scores(model)
    assert set(scores) == set(exact_adapter.layers)
    ids = mx.array([[1, 2, 3, 4, 5, 6]])
    seen: dict[int, mx.array] = {}

    def sink(layer, x, parts):
        seen[layer] = x

    with exact_adapter.tapped(model, sink):
        mx.eval(model(ids))
    for layer, x in seen.items():
        assert tuple(scores[layer](x).shape) == (1, 6, EXPERTS)


def test_a_tapped_model_computes_what_the_untapped_model_computes(exact_adapter, folders, kind):
    model = load_model(folders[(kind, False)])
    ids = mx.array([[3, 1, 4, 1, 5, 9, 2, 6]])
    plain = np.array(model(ids))
    calls: list[int] = []
    with exact_adapter.tapped(model, lambda layer, x, parts: calls.append(layer)):
        tapped = np.array(model(ids))
    assert np.array_equal(plain, tapped)
    assert calls == list(exact_adapter.layers)
    assert np.array_equal(plain, np.array(model(ids)))  # the original modules are back


def test_the_taps_are_taken_off_after_an_exception(exact_adapter, folders, kind):
    model = load_model(folders[(kind, False)])
    layer = exact_adapter.layers[0]
    attribute = "experts" if kind == "gemma4" else "mixer"
    before = getattr(model.layers[layer], attribute)

    def boom(layer, x, parts):
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"), exact_adapter.tapped(model, boom):
        model(mx.array([[1, 2, 3]]))
    assert getattr(model.layers[layer], attribute) is before
    if kind == "gemma4":
        assert type(model.layers[layer].router).__name__ == "Router"


def test_the_tap_sees_the_hidden_state_the_routers_and_the_experts_work_on(exact_adapter, folders, kind):
    model = load_model(folders[(kind, False)])
    got: dict[int, tuple[np.ndarray, RoutedParts]] = {}

    def sink(layer, x, parts):
        mx.eval(x, parts.index, parts.gates, parts.expert_outputs, parts.routed)
        got[layer] = (np.array(x), parts)

    with exact_adapter.tapped(model, sink):
        mx.eval(model(mx.array([[7, 3, 5, 1, 2, 8, 4, 6, 9, 0]])))
    for layer, (x, parts) in got.items():
        lw = exact_adapter.layer(layer)
        h = torch.from_numpy(x.reshape(-1, x.shape[-1]))
        ref = exact_adapter.reference(h, lw)
        index = torch.from_numpy(np.array(parts.index).reshape(-1, 3)).long()
        gates = torch.from_numpy(np.array(parts.gates).reshape(-1, 3))
        assert torch.equal(sort_by_expert(index, gates)[0], sort_by_expert(ref.index, ref.gates)[0])
        torch.testing.assert_close(
            sort_by_expert(index, gates)[1], sort_by_expert(ref.index, ref.gates)[1], rtol=1e-4, atol=1e-5
        )
        outputs = torch.from_numpy(np.array(parts.expert_outputs).reshape(-1, 3, 64))
        for t in range(h.shape[0]):
            for s in range(3):
                e = int(index[t, s])
                (s_ref,) = (ref.index[t] == e).nonzero().flatten().tolist()
                torch.testing.assert_close(outputs[t, s], ref.expert_outputs[t, s_ref], rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(
            torch.from_numpy(np.array(parts.routed).reshape(-1, 64)), ref.routed, rtol=1e-4, atol=1e-5
        )


# ---- refusals -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"enable_moe_block": False}, "enable_moe_block is false"),
        ({"hidden_activation": "relu"}, "hidden_activation 'relu'"),
    ],
)
def test_gemma_refuses_a_config_the_reference_does_not_cover(folders, tmp_path, changes, message):
    import json
    import shutil

    shutil.copytree(folders[("gemma4", True)], tmp_path / "m")
    config = json.loads((tmp_path / "m" / "config.json").read_text())
    config["text_config"] = gemma_config(**changes)
    (tmp_path / "m" / "config.json").write_text(json.dumps(config))
    with pytest.raises(ModelError, match=message):
        Gemma4Adapter(tmp_path / "m")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"n_group": 2}, "n_group 2"),
        ({"moe_latent_size": 32}, "moe_latent_size 32"),
        ({"mlp_hidden_act": "silu"}, "mlp_hidden_act 'silu'"),
        ({"n_shared_experts": None}, "n_shared_experts None"),
        ({"layers_block_type": ["attention", "mlp", "attention", "mlp", "attention", "mlp"]}, "no MoE layer"),
    ],
)
def test_nemotron_refuses_a_config_the_reference_does_not_cover(folders, tmp_path, changes, message):
    import json
    import shutil

    shutil.copytree(folders[("nemotron", True)], tmp_path / "m")
    config = json.loads((tmp_path / "m" / "config.json").read_text())
    config.update(nemotron_config(**changes))
    (tmp_path / "m" / "config.json").write_text(json.dumps(config))
    with pytest.raises(ModelError, match=message):
        NemotronAdapter(tmp_path / "m")


def test_the_gemma_router_has_no_selection_bias_and_refuses_one(folders):
    adapter = get_adapter("gemma4", folders[("gemma4", True)])
    lw = adapter.layer(adapter.layers[0])
    with pytest.raises(ModelError, match="the Gemma 4 router has no selection bias"):
        adapter.scores_for_rows(hidden_states(adapter), lw, lw.router, torch.zeros(EXPERTS))
