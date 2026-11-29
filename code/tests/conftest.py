"""Shared fixtures: the tiny model and its calibration statistics (stats, hidden states, probe, similarity)."""

from dataclasses import dataclass

import pytest
import torch

from expert_soup.build import LayerInputs
from expert_soup.stats import LayerStats, attach_stats_hook, probe_similarity, sample_probe
from expert_soup.tiny import layer_tensors, make_tiny_model
from expert_soup.weights import MoEWeights


@dataclass
class Calibrated:
    weights: MoEWeights
    inputs: LayerInputs
    similarity: torch.Tensor
    stats: LayerStats
    hidden: torch.Tensor


@pytest.fixture(scope="session")
def tiny_model():
    return make_tiny_model(seed=0)


@pytest.fixture(scope="session")
def calibrated(tiny_model) -> list[Calibrated]:
    """Run 400 random tokens through the tiny model with a stats hook and a hidden-state spy on each layer."""
    stats = [LayerStats(8, 16) for _ in range(2)]
    captured: list[list[torch.Tensor]] = [[], []]
    handles = []
    for i, layer in enumerate(tiny_model.model.layers):
        handles.append(attach_stats_hook(layer.mlp.experts, stats[i]))
        handles.append(
            layer.mlp.experts.register_forward_hook(lambda m, args, out, i=i: captured[i].append(args[0].detach()))
        )
    generator = torch.Generator().manual_seed(123)
    ids = torch.randint(0, 64, (8, 50), generator=generator)
    with torch.no_grad():
        tiny_model(ids)
    for h in handles:
        h.remove()
    result = []
    for i in range(2):
        w = layer_tensors(tiny_model, i)
        hidden = torch.cat(captured[i])
        probe = sample_probe(hidden, 96, seed=i)
        sim = probe_similarity(probe, w.gate_up_proj, w.down_proj, w.act_fn)
        inputs = LayerInputs(
            counts=stats[i].counts(),
            reap=stats[i].reap_scores().float(),
            probe=probe,
            constants=stats[i].constants(),
        )
        result.append(Calibrated(w, inputs, sim, stats[i], hidden))
    return result


def pytest_collection_modifyitems(config, items) -> None:
    """Skip the tests marked `mlx` off Apple Silicon (they also `importorskip` the `mlx` extra)."""
    from mlx_support import apple_silicon

    if apple_silicon():
        return
    skip = pytest.mark.skip(reason="needs Apple Silicon")
    for item in items:
        if "mlx" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def wide_model():
    """The tiny model with dimensions that MLX can quantize (group size 64)."""
    return make_tiny_model(seed=0, quantizable=True)


@pytest.fixture(scope="session")
def wide_calibrated(wide_model):
    from mlx_support import calibrate

    return calibrate(wide_model)


@pytest.fixture(scope="session")
def narrow_calibrated(tiny_model):
    from mlx_support import calibrate

    return calibrate(tiny_model)
