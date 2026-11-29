"""Per-layer statistics from (hidden_states, top_k_index, top_k_weights), the HOPE file, and the shared probe.

Hook contract (note `2609.18916-hope.md`): a forward hook on the `experts` module of a MoE block sees
`(hidden_states[T, H], top_k_index[T, k], top_k_weights[T, k])`. The expert outputs are recomputed here from
`gate_up_proj (E, 2*I, H)` and `down_proj (E, H, I)`, as the released `hope calibrate` does.

Precision (amendment A0.3): every product, norm and sum of a batch is computed in float32, whatever the dtype of the
inputs. The running totals across batches are float64, which is the dtype of the HOPE file and is at least as precise
as float32. Counts are int64.

Statistics per layer, as in the HOPE file: `norm_prod_sums` (E, E) is the sum over tokens where both experts are
selected of g_i g_j ||f_i|| ||f_j||; `coselect_counts` (E, E) counts those tokens (its diagonal is the selection
count); first-order vectors `gate_sums`, `norm_sums`, `norm_square_sums`, `gate_norm_sums` (REAP numerator),
`gate_norm_square_sums`; `total_tokens`. Beyond the file, `output_sums` (E, H) adds up the output of each expert over
the tokens that selected it, for the constant of B-const.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence

import h5py
import numpy as np
import torch

from expert_soup.reference import expert_forward

_MAX_BATCH = 1 << 24  # float32 counts every integer below this exactly


def selected_expert_outputs(
    hidden: torch.Tensor,
    top_k_index: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Output before the gate of every selected (token, slot) pair, float32, shape (T, k, H)."""
    x = hidden.float()
    out = torch.zeros(top_k_index.shape[0], top_k_index.shape[1], x.shape[1])
    for expert in top_k_index.unique().tolist():
        tokens, slots = (top_k_index == expert).nonzero(as_tuple=True)
        out[tokens, slots] = expert_forward(x[tokens], gate_up[expert], down[expert], act_fn)
    return out


class LayerStats:
    """Accumulator of the statistics of one MoE layer."""

    def __init__(self, num_experts: int, hidden_size: int) -> None:
        e = num_experts
        self.num_experts = e
        self.hidden_size = hidden_size
        self.total_tokens = 0
        self.coselect_counts = torch.zeros(e, e, dtype=torch.int64)
        self.norm_prod_sums = torch.zeros(e, e, dtype=torch.float64)
        self.gate_sums = torch.zeros(e, dtype=torch.float64)
        self.norm_sums = torch.zeros(e, dtype=torch.float64)
        self.norm_square_sums = torch.zeros(e, dtype=torch.float64)
        self.gate_norm_sums = torch.zeros(e, dtype=torch.float64)
        self.gate_norm_square_sums = torch.zeros(e, dtype=torch.float64)
        self.output_sums = torch.zeros(e, hidden_size, dtype=torch.float64)

    def update(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        """Add one batch of tokens; the expert outputs are recomputed from the stacked weights."""
        tokens = hidden_states.shape[0]
        if hidden_states.ndim != 2 or hidden_states.shape[1] != self.hidden_size:
            raise ValueError(f"hidden_states must have shape (T, {self.hidden_size}), got {tuple(hidden_states.shape)}")
        if top_k_index.ndim != 2 or top_k_index.shape[0] != tokens or top_k_weights.shape != top_k_index.shape:
            raise ValueError("top_k_index and top_k_weights must have the same shape (T, k)")
        index = top_k_index.long()
        if int(index.min()) < 0 or int(index.max()) >= self.num_experts:
            raise ValueError(f"top_k_index out of range 0..{self.num_experts - 1}")
        outputs = selected_expert_outputs(hidden_states, index, gate_up_proj, down_proj, act_fn)
        self.update_from_outputs(index, top_k_weights, outputs)

    def update_from_outputs(
        self, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, outputs: torch.Tensor
    ) -> None:
        """Add one batch whose expert outputs are known: `outputs` (T, k, H), the output of each selected expert
        before the gate, as `update` computes them. The MLX taps use this with the outputs the model itself produced.
        """
        tokens, e = top_k_index.shape[0], self.num_experts
        if top_k_index.ndim != 2 or top_k_weights.shape != top_k_index.shape:
            raise ValueError("top_k_index and top_k_weights must have the same shape (T, k)")
        if outputs.ndim != 3 or outputs.shape[:2] != top_k_index.shape:
            raise ValueError(f"outputs must have shape (T, k, H) like top_k_index, got {tuple(outputs.shape)}")
        if outputs.shape[2] != self.hidden_size:
            raise ValueError(f"outputs must have hidden size {self.hidden_size}, got {outputs.shape[2]}")
        if tokens >= _MAX_BATCH:
            raise ValueError(f"batch of {tokens} tokens is too large, split it below {_MAX_BATCH}")
        index = top_k_index.long()
        if int(index.min()) < 0 or int(index.max()) >= e:
            raise ValueError(f"top_k_index out of range 0..{e - 1}")
        outputs = outputs.float()
        gates = top_k_weights.float()
        norms = outputs.norm(dim=-1)
        gate_norm = gates * norms
        selected = torch.zeros(tokens, e).scatter_(1, index, 1.0)
        weighted = torch.zeros(tokens, e).scatter_(1, index, gate_norm)
        flat = index.flatten()

        def per_expert(values: torch.Tensor) -> torch.Tensor:
            return torch.zeros(e).scatter_add_(0, flat, values.flatten()).double()

        self.total_tokens += tokens
        self.coselect_counts += (selected.T @ selected).round().long()
        self.norm_prod_sums += (weighted.T @ weighted).double()
        self.gate_sums += per_expert(gates)
        self.norm_sums += per_expert(norms)
        self.norm_square_sums += per_expert(norms**2)
        self.gate_norm_sums += per_expert(gate_norm)
        self.gate_norm_square_sums += per_expert(gate_norm**2)
        self.output_sums += (
            torch.zeros(e, self.hidden_size).index_add_(0, flat, outputs.reshape(-1, self.hidden_size)).double()
        )

    def counts(self) -> torch.Tensor:
        """Selection count of each expert (the diagonal of `coselect_counts`)."""
        return torch.diagonal(self.coselect_counts).clone()

    def reap_scores(self) -> torch.Tensor:
        """REAP: mean over the tokens that selected the expert of gate times output norm; 0 when never selected."""
        return _safe_divide(self.gate_norm_sums, self.counts().double())

    def constants(self) -> torch.Tensor:
        """Mean output of each expert over the tokens that selected it, float32; zero vector when never selected."""
        counts = self.counts().double().unsqueeze(1)
        return _safe_divide(self.output_sums, counts).float()

    def pair_matrix(self) -> torch.Tensor:
        """HOPE's F: `norm_prod_sums / coselect_counts`, 0 where the count is 0 (float64)."""
        return _safe_divide(self.norm_prod_sums, self.coselect_counts.double())


def _safe_divide(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    positive = denominator > 0
    return torch.where(positive, numerator / torch.where(positive, denominator, torch.ones_like(denominator)), 0.0)


def attach_stats_hook(experts: torch.nn.Module, stats: LayerStats) -> torch.utils.hooks.RemovableHandle:
    """Forward hook on a stacked-experts module that feeds `stats` with the hook contract of HOPE."""

    def hook(module: torch.nn.Module, args: tuple, output: object) -> None:
        hidden, index, weights = args
        with torch.no_grad():
            stats.update(hidden, index, weights, module.gate_up_proj, module.down_proj, module.act_fn)

    return experts.register_forward_hook(hook)


_FILE_DATASETS = (
    ("norm_prod_sums", np.float64),
    ("coselect_counts", np.int64),
    ("gate_sums", np.float64),
    ("norm_sums", np.float64),
    ("norm_square_sums", np.float64),
    ("gate_norm_sums", np.float64),
    ("gate_norm_square_sums", np.float64),
)


def write_hope_file(path: str | os.PathLike[str], layers: Sequence[LayerStats]) -> None:
    """Write the HDF5 observation file of `hope calibrate`: groups `layer_0 .. layer_{L-1}`, nothing else.

    Eight datasets per group with the dtypes and shapes of the HOPE note, no attributes, no compression, no chunks.
    Refuses to overwrite an existing file.
    """
    if not layers:
        raise ValueError("at least one layer is required")
    if os.path.exists(path):
        raise FileExistsError(path)
    with h5py.File(path, "w") as f:
        for i, stats in enumerate(layers):
            group = f.create_group(f"layer_{i}")
            for name, dtype in _FILE_DATASETS:
                group.create_dataset(name, data=getattr(stats, name).numpy().astype(dtype, copy=False))
            group.create_dataset("total_tokens", data=np.int64(stats.total_tokens))


def sample_probe(hidden: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    """`n` rows of `hidden` drawn without replacement with a seeded generator (A0.3: 2,048 per layer)."""
    if not 0 < n <= hidden.shape[0]:
        raise ValueError(f"probe of {n} rows asked from {hidden.shape[0]} hidden states")
    generator = torch.Generator().manual_seed(seed)
    rows = torch.randperm(hidden.shape[0], generator=generator)[:n].sort().values
    return hidden[rows]


def probe_similarity_from_outputs(
    outputs_of: Callable[[torch.Tensor], torch.Tensor], probe: torch.Tensor, num_experts: int, chunk_tokens: int = 256
) -> torch.Tensor:
    """Similarity of experts, A0.3, for any expert form: `outputs_of(x)` gives the outputs of every expert on the
    chunk `x` (C, H), shape (E, C, H'), float32. Returns (E, E) float32.

    An expert whose output is the zero vector has cosine 0 with every expert."""
    total = torch.zeros(num_experts, num_experts)
    tiny = torch.finfo(torch.float32).tiny
    for start in range(0, probe.shape[0], chunk_tokens):
        outs = outputs_of(probe[start : start + chunk_tokens])
        if outs.shape[0] != num_experts:
            raise ValueError(f"outputs_of gave {outs.shape[0]} experts, expected {num_experts}")
        norms = outs.norm(dim=-1, keepdim=True)
        unit = torch.where(norms > 0, outs / norms.clamp_min(tiny), torch.zeros_like(outs))
        total += torch.einsum("ech,fch->ef", unit, unit)
    return total / probe.shape[0]


def probe_similarity(
    probe: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
    chunk_tokens: int = 256,
) -> torch.Tensor:
    """Similarity of experts, A0.3: every expert runs on the same probe, cosine of outputs averaged over tokens.

    Returns (E, E) float32. An expert whose output is the zero vector has cosine 0 with every expert.
    """
    e = gate_up.shape[0]
    return probe_similarity_from_outputs(
        lambda x: torch.stack([expert_forward(x, gate_up[i], down[i], act_fn) for i in range(e)]),
        probe,
        e,
        chunk_tokens,
    )
