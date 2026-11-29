"""Helpers of the MLX tests. No `mlx` import at module level: collecting the tests must work off Apple Silicon."""

from __future__ import annotations

import hashlib
import platform
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import Qwen3_5MoeForCausalLM

from expert_soup.build import LayerInputs, StockLayer, build_stock_layer
from expert_soup.plan import LayerPlan
from expert_soup.select import plan_layer
from expert_soup.stats import LayerStats, attach_stats_hook, probe_similarity, sample_probe
from expert_soup.tiny import layer_tensors, save_tiny_tokenizer, with_layers
from expert_soup.weights import MoEWeights

TIES = {"trim": 0.2, "scale": 1.0, "sign_rule": "mass"}


def apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


@dataclass
class Calibrated:
    """The statistics of one layer of a tiny model on random tokens, as `conftest.calibrated` builds them."""

    weights: MoEWeights
    inputs: LayerInputs
    similarity: torch.Tensor
    stats: LayerStats
    hidden: torch.Tensor


def calibrate(model: Qwen3_5MoeForCausalLM, *, seed: int = 123, prompts: int = 8, length: int = 50) -> list[Calibrated]:
    """Statistics of every layer from the PyTorch hook of `stats.py` on random tokens."""
    cfg = model.config
    n_layers, e, h = cfg.num_hidden_layers, cfg.num_experts, cfg.hidden_size
    stats = [LayerStats(e, h) for _ in range(n_layers)]
    captured: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    handles = []
    for i, layer in enumerate(model.model.layers):
        handles.append(attach_stats_hook(layer.mlp.experts, stats[i]))
        handles.append(
            layer.mlp.experts.register_forward_hook(lambda m, args, out, i=i: captured[i].append(args[0].detach()))
        )
    ids = torch.randint(0, cfg.vocab_size, (prompts, length), generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        model(ids)
    for handle in handles:
        handle.remove()
    result = []
    for i in range(n_layers):
        w = layer_tensors(model, i)
        hidden = torch.cat(captured[i])
        probe = sample_probe(hidden, 96, seed=i)
        similarity = probe_similarity(probe, w.gate_up_proj, w.down_proj, w.act_fn)
        inputs = LayerInputs(
            counts=stats[i].counts(), reap=stats[i].reap_scores().float(), probe=probe, constants=stats[i].constants()
        )
        result.append(Calibrated(w, inputs, similarity, stats[i], hidden))
    return result


def plan_all(calibrated: list[Calibrated], arm: str, target: int, *, seed: int = 7) -> list[LayerPlan]:
    num_experts = calibrated[0].weights.num_experts
    hope_kept = tuple(range(0, num_experts, 1))[:target] if arm == "P-HOPE" else None
    return [
        plan_layer(
            arm,
            i,
            num_experts,
            target,
            counts=c.inputs.counts,
            reap=c.inputs.reap,
            similarity=c.similarity,
            seed=seed,
            hope_kept=hope_kept,
            ties=TIES,
        )
        for i, c in enumerate(calibrated)
    ]


def stock_model(
    base: Qwen3_5MoeForCausalLM, calibrated: list[Calibrated], plans: list[LayerPlan]
) -> tuple[Qwen3_5MoeForCausalLM, list[StockLayer]]:
    """The stock-format transformers model of a family A plan, and the built layers behind it."""
    built = [build_stock_layer(p, c.weights, c.inputs) for p, c in zip(plans, calibrated, strict=True)]
    weights = {i: b.as_weights(c.weights) for i, (b, c) in enumerate(zip(built, calibrated, strict=True))}
    return with_layers(base, weights), built


def save_checkpoint(model: Qwen3_5MoeForCausalLM, path: Path, *, original_format: bool = True) -> Path:
    """`save_pretrained` of a tiny model plus its tokenizer folder. `original_format=True` is the default of
    transformers 5.2.0 and writes one tensor per expert; False writes the stacked tensors of the vendor checkpoint."""
    model.save_pretrained(path, save_original_format=original_format)
    save_tiny_tokenizer(path, vocab_size=model.config.vocab_size)
    return path


def tree_hashes(folder: Path) -> dict[str, str]:
    """SHA-256 of every file under `folder`, by relative path."""
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }
