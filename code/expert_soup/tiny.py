"""Tiny fixture of invariant I12: a real Qwen3.5 MoE model of the pinned transformers, random weights.

Nothing here is a copy of the vendor class. `make_tiny_model` instantiates `Qwen3_5MoeForCausalLM` from a tiny
`Qwen3_5MoeTextConfig`, then overwrites the router, expert and shared-expert weights with seeded normal draws
so that routing is not uniform and every expert is different.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

from expert_soup.weights import MoEWeights

_ROUTER_STD = 1.0
_EXPERT_STD = 0.4
_SHARED_STD = 0.4


def tiny_config(num_experts: int = 8, *, quantizable: bool = False, mrope: bool = False) -> Qwen3_5MoeTextConfig:
    """2 layers (one linear attention, one full attention), `num_experts` experts, top-2.

    Default: hidden 16, expert width 8 (invariant I12). `quantizable=True` widens every matrix so that its input
    size is a multiple of 64, the group size of the MLX recipe (hidden 64, expert width 64, heads of 32): the
    structure (layers, experts, top-k, shared expert) does not change. `mrope=True` (with `quantizable=True`) sets the
    rope parameters the vendor config has: `mrope_interleaved` and a `mrope_section` that adds up to half the rotary
    size.
    """
    if quantizable:
        sizes = {
            "hidden_size": 64,
            "head_dim": 32,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
        }
    else:
        sizes = {
            "hidden_size": 16,
            "head_dim": 8,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "moe_intermediate_size": 8,
            "shared_expert_intermediate_size": 8,
        }
    rope: dict[str, object] = {}
    if mrope:
        if not quantizable:
            raise ValueError("mrope needs the wider fixture: the default head size has a rotary size of 2")
        rope["rope_parameters"] = {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
        }
    return Qwen3_5MoeTextConfig(
        vocab_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        num_experts_per_tok=2,
        num_experts=num_experts,
        layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=64,
        **sizes,
        **rope,
    )


def make_tiny_model(
    seed: int = 0, num_experts: int = 8, *, quantizable: bool = False, mrope: bool = False
) -> Qwen3_5MoeForCausalLM:
    """Randomly initialized tiny model, deterministic for a seed, in float32, in eval mode."""
    torch.manual_seed(seed)
    model = Qwen3_5MoeForCausalLM(tiny_config(num_experts, quantizable=quantizable, mrope=mrope))
    generator = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for layer in model.model.layers:
            block = layer.mlp
            for param, std in (
                (block.gate.weight, _ROUTER_STD),
                (block.experts.gate_up_proj, _EXPERT_STD),
                (block.experts.down_proj, _EXPERT_STD),
                (block.shared_expert.gate_proj.weight, _SHARED_STD),
                (block.shared_expert.up_proj.weight, _SHARED_STD),
                (block.shared_expert.down_proj.weight, _SHARED_STD),
                (block.shared_expert_gate.weight, _SHARED_STD),
            ):
                param.copy_(torch.randn(param.shape, generator=generator) * std)
    return model.eval()


def save_tiny_tokenizer(path: str | os.PathLike[str], vocab_size: int = 64) -> None:
    """Write a word-level tokenizer folder next to a tiny checkpoint: tokens `t0 .. t{n-1}` with ids 0 .. n-1.

    `t0` is the unknown and pad token, `t1` the end-of-sequence token. MLX-LM loads and saves a tokenizer when it
    converts a folder, so a tiny checkpoint needs one to go through the same code path as a real one.
    """
    tokenizer = Tokenizer(models.WordLevel({f"t{i}": i for i in range(vocab_size)}, unk_token="t0"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="t1", pad_token="t0").save_pretrained(path)


def layer_tensors(model: Qwen3_5MoeForCausalLM, layer: int) -> MoEWeights:
    """Detached copies of the tensors of the MoE block of one layer."""
    block = model.model.layers[layer].mlp
    return MoEWeights(
        router=block.gate.weight.detach().clone(),
        gate_up_proj=block.experts.gate_up_proj.detach().clone(),
        down_proj=block.experts.down_proj.detach().clone(),
        shared_gate_proj=block.shared_expert.gate_proj.weight.detach().clone(),
        shared_up_proj=block.shared_expert.up_proj.weight.detach().clone(),
        shared_down_proj=block.shared_expert.down_proj.weight.detach().clone(),
        shared_expert_gate=block.shared_expert_gate.weight.detach().clone(),
        top_k=block.gate.top_k,
    )


def with_layers(base: Qwen3_5MoeForCausalLM, layers: Mapping[int, MoEWeights]) -> Qwen3_5MoeForCausalLM:
    """A model of the stock class whose MoE blocks hold the given tensors; everything else is copied from `base`.

    All layers must have the same number of experts N; the config gets `num_experts = N`. Loading is strict, so a
    tensor of the wrong shape fails here. No custom code: the class is the vendor's.
    """
    counts = {w.num_experts for w in layers.values()}
    if len(counts) != 1 or set(layers) != set(range(base.config.num_hidden_layers)):
        raise ValueError("give the tensors of every layer, all with the same number of experts")
    config = copy.deepcopy(base.config)
    config.num_experts = counts.pop()
    state = {k: v.detach().clone() for k, v in base.state_dict().items()}
    for i, w in layers.items():
        prefix = f"model.layers.{i}.mlp."
        state[prefix + "gate.weight"] = w.router
        state[prefix + "experts.gate_up_proj"] = w.gate_up_proj
        state[prefix + "experts.down_proj"] = w.down_proj
        state[prefix + "shared_expert.gate_proj.weight"] = w.shared_gate_proj
        state[prefix + "shared_expert.up_proj.weight"] = w.shared_up_proj
        state[prefix + "shared_expert.down_proj.weight"] = w.shared_down_proj
        state[prefix + "shared_expert_gate.weight"] = w.shared_expert_gate
    model = Qwen3_5MoeForCausalLM(config)
    model.load_state_dict(state, strict=True)
    return model.eval()
