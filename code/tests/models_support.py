"""Tiny synthetic models for the adapters of A0.28: Gemma 4 and Nemotron-H built from the mlx-lm classes themselves,
random weights, saved as a folder that looks like the local snapshot of the real model (same tensor names, an index,
a config with the `quantization` block and the per-module overrides, bf16 storage).

No `mlx` import at module level: collecting the tests must work off Apple Silicon.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EXPERTS = 16  # experts per layer of the tiny models: 50% removed leaves 8, a 4-soup arm keeps 4 originals

GEMMA_TEXT = {
    "model_type": "gemma4_text",
    "hidden_size": 64,
    "num_hidden_layers": 3,
    "intermediate_size": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "global_head_dim": 32,
    "num_global_key_value_heads": 1,
    "vocab_size": 64,
    "vocab_size_per_layer_input": 64,
    "num_kv_shared_layers": 0,
    "hidden_size_per_layer_input": 0,
    "sliding_window": 16,
    "sliding_window_pattern": 3,
    "use_double_wide_mlp": False,
    "enable_moe_block": True,
    "num_experts": EXPERTS,
    "top_k_experts": 3,
    "moe_intermediate_size": 64,
    "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
    "attention_k_eq_v": False,
    "rms_norm_eps": 1e-6,
    "hidden_activation": "gelu_pytorch_tanh",
}

NEMOTRON = {
    "model_type": "nemotron_h",
    "vocab_size": 64,
    "hidden_size": 64,
    "intermediate_size": 64,
    "max_position_embeddings": 128,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "attention_bias": False,
    "mamba_num_heads": 2,
    "mamba_head_dim": 32,
    "mamba_proj_bias": False,
    "ssm_state_size": 16,
    "conv_kernel": 4,
    "n_groups": 1,
    "mlp_bias": False,
    "layer_norm_epsilon": 1e-5,
    "use_bias": False,
    "use_conv_bias": True,
    "layers_block_type": ["mamba", "moe", "mamba", "moe", "attention", "moe"],
    "num_hidden_layers": 6,
    "head_dim": 32,
    "moe_intermediate_size": 64,
    "moe_shared_expert_intermediate_size": 64,
    "moe_latent_size": None,
    "n_group": 1,
    "n_routed_experts": EXPERTS,
    "n_shared_experts": 1,
    "topk_group": 1,
    "num_experts_per_tok": 3,
    "norm_topk_prob": True,
    "routed_scaling_factor": 2.5,
    "mlp_hidden_act": "relu2",
}


def gemma_config(**changes: Any) -> dict[str, Any]:
    return {**GEMMA_TEXT, **changes}


def nemotron_config(**changes: Any) -> dict[str, Any]:
    return {**NEMOTRON, **changes}


def _randomize(model: Any, seed: int) -> None:
    """Non-trivial values where mlx-lm starts from ones and zeros, so that every term of a gate rule matters."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    mx.random.seed(seed)
    new = []
    for name, value in tree_flatten(model.parameters()):
        if (
            name.endswith(("router.scale", "norm.weight", "layernorm.weight", "per_expert_scale"))
            or "layernorm_" in name
        ):
            value = mx.random.uniform(0.5, 1.5, value.shape)
        elif name.endswith("e_score_correction_bias"):
            value = mx.random.uniform(-0.2, 0.2, value.shape)
        elif name.endswith("gate.weight"):
            value = mx.random.normal(value.shape) * 0.5
        elif name.endswith("router.proj.weight"):
            value = mx.random.normal(value.shape) * 0.3
        elif name.endswith("layer_scalar"):
            value = mx.random.uniform(0.5, 1.5, value.shape)
        new.append((name, value))
    model.update(tree_unflatten(new))


def _predicate(path: str, module: Any) -> bool | dict[str, Any]:
    if path.endswith("router.proj"):
        return {"group_size": 64, "bits": 8}
    return hasattr(module, "to_quantized")


def build_tiny(kind: str, folder: Path, *, seed: int = 0, quantize: bool = True, dtype: str = "bfloat16") -> Path:
    """Write a tiny model of `kind` ("gemma4" or "nemotron") as a local snapshot folder and return the folder.

    `quantize=False` stores plain float tensors (`dtype`), for tests that compare the module with a reference to
    float32 precision."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models import gemma4, nemotron_h

    mx.random.seed(seed)  # the initial weights too: two builds of one seed are the same model
    if kind == "gemma4":
        config: dict[str, Any] = {"model_type": "gemma4", "text_config": dict(GEMMA_TEXT), "vocab_size": 64}
        model = gemma4.Model(gemma4.ModelArgs(text_config=dict(GEMMA_TEXT), vocab_size=64))
    elif kind == "nemotron":
        config = dict(NEMOTRON)
        model = nemotron_h.Model(nemotron_h.ModelArgs.from_dict(dict(NEMOTRON)))
    else:
        raise ValueError(kind)
    _randomize(model, seed)
    target = {"bfloat16": mx.bfloat16, "float32": mx.float32}[dtype]
    if target != mx.float32:
        model.update(_cast(model, target, ("e_score_correction_bias",)))
    if quantize:
        overrides: dict[str, Any] = {}

        def predicate(path: str, module: Any) -> bool | dict[str, Any]:
            found = _predicate(path, module)
            if isinstance(found, dict):
                overrides[path] = found
            return found

        nn.quantize(model, group_size=64, bits=4, mode="affine", class_predicate=predicate)
        config["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine", **overrides}
    mx.eval(model.parameters())
    folder.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(folder / "model.safetensors"), weights, metadata={"format": "mlx"})
    index = {"metadata": {}, "weight_map": dict.fromkeys(weights, "model.safetensors")}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    (folder / "config.json").write_text(json.dumps(config))
    from expert_soup.tiny import save_tiny_tokenizer

    save_tiny_tokenizer(folder, vocab_size=64)  # MLX-LM loads a tokenizer with the model
    return folder


def _cast(model: Any, target: Any, keep: tuple[str, ...]) -> dict[str, Any]:
    from mlx.utils import tree_flatten, tree_unflatten

    out = []
    for name, value in tree_flatten(model.parameters()):
        if value.dtype in (target,) or name.endswith(keep):
            out.append((name, value))
        else:
            out.append((name, value.astype(target)))
    return tree_unflatten(out)
