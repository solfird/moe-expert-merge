"""Level 0 of the feasibility look (A0.17): the H3 diagnostic of A0.9 (a), (b) and (c) on the weights of one layer.

The statistics are defined in `expert_soup/feas_defs.py` and in the docstring of `expert_soup/feasibility.py`.

Method. All pairs of experts are used, not a sample: the share of entries where two differences from the layer mean have
the same sign is a count that comes out of two matrix products of the (experts x entries) matrices of signs and of
non-zero flags, so every pair costs the same as the first one and A0.9 (b) ("over all pairs") is met exactly. With S the
matrix of signs (-1, 0, 1) of the differences, A its absolute value and n the number of entries, the number of entries
where experts i and j both differ from the mean with the same sign is `(S S^T + A A^T) / 2`, and the number where both
differences are zero is `n - A_i - A_j + (A A^T)_ij`, with A_i the number of non-zero entries of expert i. The counts
are exact integers in float32 (a chunk holds fewer than 2^24 entries) and are added across chunks in float64. Norms and
products are computed in float32 per chunk of entries and added in float64 (A0.3, A0.13). The chunk size changes the
order of the float additions only.

Alignment (c). A0.9 aligns hidden units on a probe, which Level 0 does not have. Level 0 uses the weight-matched
alignment defined in `feas_defs`: Hungarian assignment (`recipes.assign_units`) on the Pearson correlation
(`recipes.unit_correlations`) of the units' input weights, and `recipes.permute_hidden_units` to apply the
permutation to the gate rows, the up rows and the columns of `down_proj` together. This is a deviation from
A0.9 and A0.3.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from expert_soup.feas_defs import QUANTILES, FeasibilityError
from expert_soup.recipes import assign_units, permute_hidden_units, unit_correlations

CHUNK_ENTRIES = 1 << 18  # columns of the (experts x entries) matrix handled at once; 2^18 < 2^24, so counts stay exact
KEYS = ("gate_up", "down", "both")


def distribution(values: np.ndarray) -> dict[str, float | int] | None:
    """The 5th, 25th, 50th, 75th and 95th percentile (linear interpolation), the mean and the count; None if empty."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    if flat.size == 0:
        return None
    quantiles = np.percentile(flat, QUANTILES, method="linear")
    out: dict[str, float | int] = {f"q{q:02d}": float(v) for q, v in zip(QUANTILES, quantiles, strict=True)}
    out["mean"] = float(flat.mean())
    out["n"] = int(flat.size)
    return out


def pair_values(matrix: np.ndarray) -> np.ndarray:
    """The values of a symmetric (E, E) matrix over the E(E-1)/2 pairs i < j."""
    return matrix[np.triu_indices(matrix.shape[0], 1)]


@dataclass(frozen=True)
class H3Stats:
    """Per-expert and per-pair values of one layer, float64. Keys: `gate_up`, `down`, `both`."""

    ratio: dict[str, np.ndarray]  # (E,) difference ratio
    agreement: dict[str, np.ndarray]  # (E, E) share of entries with the same sign of the differences
    cosine: dict[str, np.ndarray]  # (E, E) cosine of the flattened weights
    norm_of_mean: dict[str, float]
    mean_of_norms: dict[str, float]


def _check_layer(gate_up: torch.Tensor, down: torch.Tensor, where: str) -> None:
    if gate_up.shape[0] != down.shape[0]:
        raise FeasibilityError(
            f"{where}: gate_up_proj holds {gate_up.shape[0]} experts and down_proj {down.shape[0]} experts"
        )
    if gate_up.shape[0] < 2:
        raise FeasibilityError(f"{where}: a layer needs at least two experts, found {gate_up.shape[0]}")
    if gate_up.shape[1] != 2 * down.shape[2]:
        raise FeasibilityError(
            f"{where}: gate_up_proj has {gate_up.shape[1]} rows and down_proj width {down.shape[2]}: "
            "gate_up_proj must have 2 x width rows"
        )


def _accumulate(tensor: torch.Tensor, chunk_entries: int) -> dict[str, Any]:
    """The sums of one stacked tensor (experts x entries) that the statistics are made of, over chunks of entries.

    Everything here adds up across tensors, so the sums of a group of tensors are the sums of its members."""
    experts = tensor.shape[0]
    flat = tensor.reshape(experts, -1).float()
    n = flat.shape[1]
    mean = flat.mean(dim=0)
    sq_weight, sq_diff, nonzero = (torch.zeros(experts, dtype=torch.float64) for _ in range(3))
    gram, same, both_nonzero = (torch.zeros(experts, experts, dtype=torch.float64) for _ in range(3))
    sq_mean = 0.0
    for start in range(0, n, chunk_entries):
        w = flat[:, start : start + chunk_entries]
        m = mean[start : start + chunk_entries]
        d = w - m
        sign = torch.sign(d)
        flag = sign.abs()
        sq_weight += (w * w).sum(dim=1).double()
        sq_diff += (d * d).sum(dim=1).double()
        sq_mean += float((m * m).sum())
        gram += (w @ w.T).double()
        same += (sign @ sign.T).double()
        both_nonzero += (flag @ flag.T).double()
        nonzero += flag.sum(dim=1).double()
    both_zero = n - nonzero[:, None] - nonzero[None, :] + both_nonzero
    return {
        "sq_weight": sq_weight,
        "sq_diff": sq_diff,
        "sq_mean": sq_mean,
        "gram": gram,
        "counts": (same + both_nonzero) / 2 + both_zero,
        "entries": n,
    }


_FIELDS = ("sq_weight", "sq_diff", "sq_mean", "gram", "counts", "entries")


def _add(parts: Sequence[Any]) -> Any:
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    return total


def h3_from_tensors(
    tensors: Mapping[str, torch.Tensor],
    groups: Mapping[str, Sequence[str]],
    *,
    chunk_entries: int = CHUNK_ENTRIES,
    where: str = "layer",
    label: Callable[[str], str] = lambda name: name,
) -> H3Stats:
    """(a), (b) and the weight cosine of one layer from named stacked tensors (experts first).

    `groups` names the columns of the result and the tensors each one adds up (`{"gate_up": ("gate_up",), "down":
    ("down",)}` for Qwen, `{"gate_up": ("gate_proj", "up_proj"), "down": ("down_proj",)}` for a model that stores
    the gate and the up projection apart); `both` is every tensor of every group. The statistics of a group are those
    of its tensors read as one long vector per expert, so a pair of tensors is the tensor that holds them side by
    side."""
    for name in {t for members in groups.values() for t in members}:
        if name not in tensors:
            raise FeasibilityError(f"{where}: the group names a tensor {name!r} that is not in the layer")
    if "both" in groups:
        raise FeasibilityError(f"{where}: `both` is a column of the result, not a name for a group")
    acc = {name: _accumulate(tensor, chunk_entries) for name, tensor in tensors.items()}
    for name, a in acc.items():
        empty = torch.nonzero(a["sq_weight"] == 0).flatten().tolist()
        if empty:
            raise FeasibilityError(
                f"{where}: expert {empty[0]} has all-zero weights in {label(name)}, so its difference ratio is "
                "undefined"
            )
    table = {g: {f: _add([acc[t][f] for t in members]) for f in _FIELDS} for g, members in groups.items()}
    table["both"] = {f: _add([table[g][f] for g in groups]) for f in _FIELDS}
    ratio, agreement, cosine, norm_of_mean, mean_of_norms = {}, {}, {}, {}, {}
    for key, t in table.items():
        norms = t["sq_weight"].sqrt()
        ratio[key] = (t["sq_diff"].sqrt() / norms).numpy()
        agreement[key] = (t["counts"] / t["entries"]).numpy()
        cosine[key] = (t["gram"] / (norms[:, None] * norms[None, :])).numpy()
        np.fill_diagonal(agreement[key], 1.0)
        np.fill_diagonal(cosine[key], 1.0)
        norm_of_mean[key] = float(np.sqrt(t["sq_mean"]))
        mean_of_norms[key] = float(norms.mean())
    return H3Stats(ratio, agreement, cosine, norm_of_mean, mean_of_norms)


def h3_statistics(
    gate_up: torch.Tensor, down: torch.Tensor, *, chunk_entries: int = CHUNK_ENTRIES, where: str = "layer"
) -> H3Stats:
    """(a), (b) and the weight cosine of one layer; `gate_up` (E, 2*I, H) and `down` (E, H, I), any float dtype."""
    _check_layer(gate_up, down, where)
    return h3_from_tensors(
        {"gate_up": gate_up, "down": down},
        {"gate_up": ("gate_up",), "down": ("down",)},
        chunk_entries=chunk_entries,
        where=where,
        label=lambda name: f"{name}_proj",
    )


@dataclass(frozen=True)
class AlignmentReport:
    """Matched correlation of each expert with the reference expert, (E,): mean over hidden units, float64."""

    before: np.ndarray  # unit u of the expert with unit u of the reference
    after: np.ndarray  # unit u of the expert with the unit assigned to it


def _unit_inputs(gate_up_expert: torch.Tensor) -> torch.Tensor:
    """(2*H, I): column u is the gate row of unit u followed by its up row."""
    width = gate_up_expert.shape[0] // 2
    return torch.cat([gate_up_expert[:width], gate_up_expert[width:]], dim=1).T


def align_in_place(gate_up: torch.Tensor, down: torch.Tensor, *, reference: int) -> AlignmentReport:
    """Permute the hidden units of every expert but `reference` to match it, in place in the given tensors."""
    experts, width = gate_up.shape[0], down.shape[2]
    if not 0 <= reference < experts:
        raise FeasibilityError(f"reference expert {reference} is not an expert of a layer of {experts} experts")
    anchor = _unit_inputs(gate_up[reference]).clone()
    before = np.zeros(experts)
    after = np.zeros(experts)
    for e in range(experts):
        corr = unit_correlations(anchor, _unit_inputs(gate_up[e]))
        perm = assign_units(corr)
        before[e] = float(torch.diagonal(corr).double().mean())
        after[e] = float(corr[torch.arange(width), perm].double().mean())
        gate_up[e], down[e] = permute_hidden_units(
            gate_up[e], down[e], perm
        )  # the reference's own perm is the identity
    return AlignmentReport(before, after)


def _block(stats: H3Stats) -> dict[str, Any]:
    keys = tuple(stats.ratio)
    return {
        "ratio": {k: distribution(stats.ratio[k]) for k in keys},
        "agreement": {k: distribution(pair_values(stats.agreement[k])) for k in keys},
        "cosine": {k: distribution(pair_values(stats.cosine[k])) for k in keys},
        "mean_expert": {
            k: {
                "norm_of_mean": stats.norm_of_mean[k],
                "mean_of_norms": stats.mean_of_norms[k],
                "ratio": stats.norm_of_mean[k] / stats.mean_of_norms[k],
            }
            for k in keys
        },
    }


def analyze_layer0(
    gate_up: torch.Tensor, down: torch.Tensor, *, layer: int, reference: int, chunk_entries: int = CHUNK_ENTRIES
) -> dict[str, Any]:
    """The record of one layer: raw and weight-matched statistics as distributions. Inputs are left unchanged."""
    where = f"layer {layer}"
    raw = h3_statistics(gate_up, down, chunk_entries=chunk_entries, where=where)
    aligned_gate_up, aligned_down = gate_up.clone(), down.clone()
    report = align_in_place(aligned_gate_up, aligned_down, reference=reference)
    aligned = h3_statistics(aligned_gate_up, aligned_down, chunk_entries=chunk_entries, where=where)
    experts = gate_up.shape[0]
    return {
        "layer": layer,
        "experts": experts,
        "pairs": experts * (experts - 1) // 2,
        "reference_expert": reference,
        "raw": _block(raw),
        "aligned": {
            **_block(aligned),
            "matched_correlation": {"before": distribution(report.before), "after": distribution(report.after)},
        },
    }
