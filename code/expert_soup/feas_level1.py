"""Level 1 of the feasibility look (A0.17), the analysis of one MoE layer on the shared probe.

Inputs of one layer: its full-precision tensors (`MoEWeights`, float32), the calibration statistics of the layer
(`LayerStats`), the probe hidden states of the layer and the constants of B-const. For each rate (25% and 50% removed)
and each arm of A0.17 the layer is built by `plan.py`, `select.py` and `build.py`, the same code as the study's builds,
and its routed output on the probe is compared with the full layer's. The statistics are defined in `feas_defs.py`.

Fast paths, tested against the slow references. `reference.py` loops over tokens and slots and is the check of the fast
code, not fast code: 2,048 probe tokens x 8 slots x 11 arms x 2 rates x 40 layers would take hours there. Here the
experts run once per expert on the tokens that selected it (`stats.selected_expert_outputs`):
- the stock-format layer (family A) is the vendor block on its N router rows: `full_pass` on the built tensors;
- the redirect-format layer (family B) reuses the full layer's selections and expert outputs: a kept expert's slot keeps
  its output, `zero` drops the slot, `const` adds gate x constant, and a soup or representative runs once per token with
  the sum of the gates that point to it (A0.13: original router, no renormalization). `fast_redirect_routed` equals
  `reference.redirect_reference` on every arm, and the tests compare the errors with the whole-model paths (the stock
  transformers class for family A, `mlx_redirect` for family B).

Caveat, as in the summary: the probe hidden states are those of the full model, so each layer is measured with correct
inputs; the accumulation of error across layers is not measured.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy import stats as scipy_stats

from expert_soup.build import LayerInputs, RedirectLayer, StockLayer, build_layer
from expert_soup.feas_defs import ARMS_LEVEL1, FeasibilityError
from expert_soup.feas_level0 import distribution
from expert_soup.plan import LayerPlan
from expert_soup.reference import RedirectSpec, expert_forward, router_probabilities, select_top_k, validate_redirect
from expert_soup.select import plan_layer
from expert_soup.stats import LayerStats, probe_similarity, selected_expert_outputs
from expert_soup.weights import MoEWeights

RATES = (25, 50)  # percent of the experts removed, A0.17


# ---- the full layer and the fast routed outputs -------------------------------------------------------------------


@dataclass(frozen=True)
class FullPass:
    """The routed part of one MoE block on T tokens: probabilities (T, E), selections (T, k), gates, outputs, sum."""

    probs: torch.Tensor
    index: torch.Tensor
    gates: torch.Tensor
    outputs: torch.Tensor  # (T, k, H) output of each selected expert before the gate
    routed: torch.Tensor  # (T, H)


def full_pass(x: torch.Tensor, w: MoEWeights) -> FullPass:
    """Vendor gate rule (softmax, top-k, gates divided by their sum) and the routed output, float32."""
    probs = router_probabilities(x, w.router)
    index, gates = select_top_k(probs, w.top_k)
    outputs = selected_expert_outputs(x, index, w.gate_up_proj, w.down_proj, w.act_fn)
    return FullPass(probs, index, gates, outputs, (gates.unsqueeze(-1) * outputs).sum(dim=1))


def stock_routed(x: torch.Tensor, w: MoEWeights) -> torch.Tensor:
    """Routed output of a stock-format block (N experts, N router rows) on `x`."""
    return full_pass(x, w).routed


def fast_redirect_routed(x: torch.Tensor, full: FullPass, w: MoEWeights, spec: RedirectSpec) -> torch.Tensor:
    """Routed output of the redirect format, from the full layer's selections and expert outputs on the same tokens."""
    validate_redirect(spec, w)
    for expert, rep in spec.replacements.items():
        if rep.kind == "original":
            raise FeasibilityError(f"replacement kind 'original' (expert {expert}) is not made by any arm of A0.2")
    experts, hidden = w.num_experts, x.shape[1]
    replaced = torch.zeros(experts, dtype=torch.bool)
    constants = torch.zeros(experts, hidden)
    extra_of = torch.full((experts,), -1, dtype=torch.long)
    for expert, rep in spec.replacements.items():
        replaced[expert] = True
        if rep.kind == "const":
            constants[expert] = spec.constants[rep.index].float()  # type: ignore[index]
        elif rep.kind == "extra":
            extra_of[expert] = rep.index  # type: ignore[assignment]
    kept_slot = ~replaced[full.index]
    routed = ((full.gates * kept_slot).unsqueeze(-1) * full.outputs).sum(dim=1)
    routed = routed + (full.gates.unsqueeze(-1) * constants[full.index]).sum(dim=1)
    target = extra_of[full.index]
    for g in sorted(set(target[target >= 0].tolist())):
        hit = target == g
        tokens = hit.any(dim=1).nonzero().flatten()
        gate_sum = (full.gates[tokens] * hit[tokens]).sum(dim=1)
        out = expert_forward(x[tokens], spec.extra_gate_up[g], spec.extra_down[g], w.act_fn)  # type: ignore[index]
        routed[tokens] += gate_sum.unsqueeze(1) * out
    return routed


# ---- error and cosine ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OutputComparison:
    error: float  # layer error: mean over tokens of ||arm - full|| / ||full||
    cosine: float  # layer cosine: mean over tokens, 0 where the arm's output is the zero vector
    zero_tokens: int  # tokens on which the arm's routed output is the zero vector


def compare_routed(arm: torch.Tensor, full: torch.Tensor, *, where: str) -> OutputComparison:
    if arm.shape != full.shape:
        raise FeasibilityError(
            f"{where}: arm output {tuple(arm.shape)} and full output {tuple(full.shape)} must have the same shape"
        )
    full_norm, arm_norm = full.norm(dim=1), arm.norm(dim=1)
    empty = (full_norm == 0).nonzero().flatten().tolist()
    if empty:
        raise FeasibilityError(
            f"{where}: probe token {empty[0]} has a routed output of norm 0 in the full layer, "
            "so the relative error is undefined"
        )
    error = (arm - full).norm(dim=1) / full_norm
    dot = (arm * full).sum(dim=1)
    tiny = torch.finfo(torch.float32).tiny
    cosine = torch.where(arm_norm > 0, dot / (arm_norm * full_norm).clamp_min(tiny), torch.zeros_like(dot))
    return OutputComparison(float(error.double().mean()), float(cosine.double().mean()), int((arm_norm == 0).sum()))


# ---- shares, R1, entropy, pairs -----------------------------------------------------------------------------------


def _mask(experts: int, ids: Iterable[int]) -> torch.Tensor:
    mask = torch.zeros(experts, dtype=torch.bool)
    ids = list(ids)
    if ids:
        mask[torch.tensor(ids, dtype=torch.long)] = True
    return mask


def removed_shares_of_selection(
    index: torch.Tensor, gates: torch.Tensor, removed: Iterable[int], experts: int
) -> dict[str, float]:
    """Share of the top-k gate mass and of the top-k selections of tokens (`index`, `gates` of shape (T, k)) that go
    to the removed experts."""
    hit = _mask(experts, removed)[index]
    return {
        "gate": float((gates * hit).sum() / gates.sum()),
        "selection": float(hit.float().mean()),
    }


def removed_shares(full: FullPass, removed: Iterable[int], experts: int) -> dict[str, float]:
    """Share of the top-k gate mass and of the top-k selections of the probe tokens that go to the removed experts."""
    return removed_shares_of_selection(full.index, full.gates, removed, experts)


def removed_shares_from_stats(stats: LayerStats, removed: Iterable[int]) -> dict[str, float]:
    """The same two shares over all calibration tokens, from the statistics collected by the 4-bit run."""
    mask = _mask(stats.num_experts, removed)
    counts = stats.counts().double()
    return {
        "gate": float(stats.gate_sums[mask].sum() / stats.gate_sums.sum()),
        "selection": float(counts[mask].sum() / counts.sum()),
    }


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    """Spearman rank correlation with average ranks for ties; None when either vector is constant (undefined)."""
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(scipy_stats.spearmanr(a, b).statistic)


def r1_layer(stats: LayerStats) -> dict[str, Any]:
    """R1 (a) of one layer: REAP score against the diagonal of HOPE's F, with the vectors kept for pooling."""
    f_diag = torch.diagonal(stats.pair_matrix()).numpy()
    reap = stats.reap_scores().numpy()
    return {
        "spearman": spearman(reap, f_diag),
        "n_selected": int((stats.counts() > 0).sum()),
        "n_experts": stats.num_experts,
        "f_diag": f_diag.tolist(),
        "reap": reap.tolist(),
    }


def pooled_spearman(layers: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Spearman over the experts of all layers together (Amazon's Figure S4 pools them the same way)."""
    f_diag = np.concatenate([np.asarray(layer["f_diag"]) for layer in layers])
    reap = np.concatenate([np.asarray(layer["reap"]) for layer in layers])
    return {"spearman": spearman(reap, f_diag), "n_points": int(f_diag.size)}


def entropy_bits(probs: torch.Tensor) -> torch.Tensor:
    """Shannon entropy in bits of each row of `probs` (T, E), float32; a zero probability adds nothing."""
    tiny = torch.finfo(torch.float32).tiny
    p = probs.float()
    return -torch.where(p > 0, p * torch.log2(p.clamp_min(tiny)), torch.zeros_like(p)).sum(dim=-1)


def routing_entropy(probs: torch.Tensor) -> dict[str, float]:
    mean = float(entropy_bits(probs).double().mean())
    return {"bits_mean": mean, "ratio": mean / math.log2(probs.shape[-1])}


def pair_values_by_group(similarity: torch.Tensor, groups: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Similarities of the pairs inside a group (within) and of the pairs in two different groups (across)."""
    sim = similarity.double().numpy()
    within = [sim[i, j] for g in groups for a, i in enumerate(g) for j in g[a + 1 :]]
    across = [sim[i, j] for a, g in enumerate(groups) for h in groups[a + 1 :] for i in g for j in h]
    return np.asarray(within, dtype=np.float64), np.asarray(across, dtype=np.float64)


# ---- one layer ----------------------------------------------------------------------------------------------------


def _plan_and_build(
    arm: str, layer: int, pct: int, n_keep: int, w: MoEWeights, inputs: LayerInputs, similarity: torch.Tensor
) -> tuple[LayerPlan, StockLayer | RedirectLayer]:
    """Plan and build one arm; any refusal of the library is raised again with layer, rate and arm in its message."""
    try:
        plan = plan_layer(
            arm, layer, w.num_experts, n_keep, counts=inputs.counts, reap=inputs.reap, similarity=similarity
        )
        return plan, build_layer(plan, w, inputs)
    except ValueError as error:
        raise FeasibilityError(f"layer {layer}, {pct}% removed, arm {arm}: {error}") from error


def analyze_layer1(
    w: MoEWeights,
    stats: LayerStats,
    probe: torch.Tensor,
    constants: torch.Tensor,
    *,
    layer: int,
    rates: Sequence[int] = RATES,
    similarity: torch.Tensor | None = None,
) -> dict[str, Any]:
    """The record of one layer for every rate in `rates` (percent removed): shares, arm errors, pairs, R1, entropy."""
    experts, hidden = w.num_experts, w.router.shape[1]
    if probe.shape[1] != hidden:
        raise FeasibilityError(f"layer {layer}: the probe has hidden size {probe.shape[1]}, the layer has {hidden}")
    if stats.num_experts != experts:
        raise FeasibilityError(
            f"layer {layer}: the statistics are for {stats.num_experts} experts, the layer has {experts}"
        )
    if tuple(constants.shape) != (experts, hidden):
        raise FeasibilityError(
            f"layer {layer}: the constants have shape {tuple(constants.shape)}, expected {(experts, hidden)}"
        )
    for pct in rates:
        if experts * pct % 100:
            raise FeasibilityError(f"{pct}% of {experts} experts is not a whole number of experts")
    x = probe.float()
    full = full_pass(x, w)
    sim = similarity if similarity is not None else probe_similarity(x, w.gate_up_proj, w.down_proj, w.act_fn)
    inputs = LayerInputs(counts=stats.counts(), reap=stats.reap_scores(), probe=x, constants=constants)
    rate_records: dict[str, Any] = {}
    for pct in rates:
        n_keep = experts - experts * pct // 100
        arms: dict[str, Any] = {}
        plans: dict[str, LayerPlan] = {}
        for arm in ARMS_LEVEL1:
            plans[arm], built = _plan_and_build(arm, layer, pct, n_keep, w, inputs, sim)
            if isinstance(built, StockLayer):
                routed = stock_routed(x, built.as_weights(w))
            else:
                routed = fast_redirect_routed(x, full, w, built.spec)
            cmp = compare_routed(routed, full.routed, where=f"layer {layer}")
            arms[arm] = {"error": cmp.error, "cosine": cmp.cosine, "zero_tokens": cmp.zero_tokens}
            del built, routed
        removed = plans["P-REAP"].removed
        probe_shares = removed_shares(full, removed, experts)
        calibration_shares = removed_shares_from_stats(stats, removed)
        s4, b4 = plans["S4-avg"].groups, plans["B-soup4"].groups
        s4_within, s4_across = pair_values_by_group(sim, s4)
        b4_within, b4_across = pair_values_by_group(sim, b4)
        rate_records[str(pct)] = {
            "experts_kept": n_keep,
            "experts_removed": experts - n_keep,
            "shares": {
                "gate_probe": probe_shares["gate"],
                "selection_probe": probe_shares["selection"],
                "gate_calibration": calibration_shares["gate"],
                "selection_calibration": calibration_shares["selection"],
            },
            "arms": arms,
            "pairs": {
                "removed": distribution(pair_values_by_group(sim, [removed])[0]),
                "s4_within": distribution(s4_within),
                "s4_across": distribution(s4_across),
                "s4_group_sizes": [len(g) for g in s4],
                "b4_within": distribution(b4_within),
                "b4_across": distribution(b4_across),
                "b4_group_sizes": [len(g) for g in b4],
            },
        }
    entropy = routing_entropy(full.probs)
    return {
        "layer": layer,
        "experts": experts,
        "top_k": w.top_k,
        "tokens": {"probe": int(x.shape[0]), "calibration": int(stats.total_tokens)},
        "routing": {"entropy_bits_mean": entropy["bits_mean"], "entropy_ratio": entropy["ratio"]},
        "r1": r1_layer(stats),
        "pairs": {"all": distribution(sim.double().numpy()[np.triu_indices(experts, 1)])},
        "rates": rate_records,
    }
