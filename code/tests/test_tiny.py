"""The tiny fixture of invariant I12: a real Qwen3.5 MoE model of the pinned transformers, randomly initialized."""

import torch

from expert_soup.tiny import layer_tensors, make_tiny_model, tiny_config


def test_tiny_config_has_the_sizes_of_invariant_i12():
    cfg = tiny_config()
    assert cfg.num_hidden_layers == 2
    assert cfg.num_experts == 8
    assert cfg.num_experts_per_tok == 2
    assert cfg.hidden_size == 16
    assert cfg.moe_intermediate_size == 8
    assert cfg.shared_expert_intermediate_size == 8


def test_tiny_model_is_the_vendor_class_with_a_shared_expert():
    model = make_tiny_model()
    block = model.model.layers[0].mlp
    assert type(model).__module__ == "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe"
    assert type(block).__name__ == "Qwen3_5MoeSparseMoeBlock"
    assert hasattr(block, "shared_expert") and hasattr(block, "shared_expert_gate")


def test_tiny_model_is_deterministic_for_a_seed_and_differs_between_seeds():
    a, b, c = make_tiny_model(seed=0), make_tiny_model(seed=0), make_tiny_model(seed=1)
    for (name, pa), pb, _ in zip(a.named_parameters(), b.parameters(), c.parameters(), strict=True):
        assert torch.equal(pa, pb), name
    assert not torch.equal(a.model.layers[0].mlp.experts.gate_up_proj, c.model.layers[0].mlp.experts.gate_up_proj)


def test_layer_tensors_have_the_stacked_layout_of_the_vendor():
    model = make_tiny_model()
    t = layer_tensors(model, 1)
    assert t.router.shape == (8, 16)
    assert t.gate_up_proj.shape == (8, 16, 16)  # (E, 2*I, H)
    assert t.down_proj.shape == (8, 16, 8)  # (E, H, I)
    assert t.top_k == 2
    assert t.shared_gate_proj.shape == (8, 16)
    assert t.shared_expert_gate.shape == (1, 16)


def test_experts_have_distinct_and_nonzero_weights():
    t = layer_tensors(make_tiny_model(), 0)
    flat = t.gate_up_proj.flatten(1)
    assert (flat.norm(dim=1) > 0).all()
    assert torch.cdist(flat, flat).fill_diagonal_(1.0).min() > 0.1


def test_with_layers_rebuilds_a_model_with_the_given_expert_count_and_refuses_inconsistent_input():
    from dataclasses import replace

    import pytest

    from expert_soup.tiny import with_layers

    model = make_tiny_model()
    full = {i: layer_tensors(model, i) for i in range(2)}
    small = {
        i: replace(w, router=w.router[:5], gate_up_proj=w.gate_up_proj[:5], down_proj=w.down_proj[:5])
        for i, w in full.items()
    }
    rebuilt = with_layers(model, small)
    assert rebuilt.config.num_experts == 5 and model.config.num_experts == 8  # the base config is not touched
    assert rebuilt.model.layers[1].mlp.experts.gate_up_proj.shape[0] == 5
    with pytest.raises(ValueError, match="every layer"):
        with_layers(model, {0: small[0]})
    with pytest.raises(ValueError, match="same number"):
        with_layers(model, {0: small[0], 1: full[1]})
    broken = replace(small[1], gate_up_proj=small[1].gate_up_proj[:4])  # 5 router rows, 4 experts
    with pytest.raises(RuntimeError):
        with_layers(model, {0: small[0], 1: broken})
