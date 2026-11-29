"""Merge recipes for the soups of amendment A0.2 / A0.3, on stacks of experts.

A group is a pair of stacks: `gate_up` (m, 2*I, H) and `down` (m, H, I), members in ascending expert id.
Every recipe computes in float32 and returns float32 (storage dtype is restored by `build.py`).

TIES uses the `mergekit` package (0.1.5, LGPL-3.0). Its tensor-level entry point is
`mergekit.merge_methods.api.merge_tensors(tensors, method, parameters=..., base_index=...)`, which calls the method
object registered as "ties", `GeneralizedTaskArithmeticMerge.merge_group` in
`mergekit/merge_methods/generalized_task_arithmetic.py` (lines 91-145), with `sparsify.magnitude` (top-k by
magnitude per tensor, `k = max(1, int(density * numel))`) and `get_mask` (sign election, lines 148-172). Called here
with base = group mean, density = `trim` (the fraction KEPT), weight 1, `normalize=True` (mean of the agreeing
entries) and `lambda` = scale. The registered "ties" elects the sign by the sum of the trimmed deltas (the TIES paper);
`sign_rule="count"` uses mergekit's other consensus (`ConsensusMethod.count`, a vote of signs) through a second
`GeneralizedTaskArithmeticMerge` object. An exact tie elects "+" in both (`>= 0` in `get_mask`). Trimming is per
tensor and per member, so `gate_up_proj` and `down_proj` are trimmed separately.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
from mergekit.merge_methods.api import merge_tensors
from mergekit.merge_methods.generalized_task_arithmetic import (
    ConsensusMethod,
    GeneralizedTaskArithmeticMerge,
)
from mergekit.sparsify import SparsificationMethod
from scipy.optimize import linear_sum_assignment

from expert_soup.plan import SIGN_RULES
from expert_soup.reference import expert_activations

ActFn = Callable[[torch.Tensor], torch.Tensor]


class ZeroWeightError(ValueError):
    """All weights of a group are zero: the weighted average is undefined and the protocol does not say what to do."""


def _check_stack(gate_up: torch.Tensor, down: torch.Tensor) -> int:
    if gate_up.shape[0] == 0 or gate_up.shape[0] != down.shape[0]:
        raise ValueError(
            f"gate_up and down need the same, non-zero number of members, got {gate_up.shape[0]} and {down.shape[0]}"
        )
    return gate_up.shape[0]


def uniform_average(gate_up: torch.Tensor, down: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean of the members, accumulated in float32."""
    _check_stack(gate_up, down)
    return gate_up.float().mean(dim=0), down.float().mean(dim=0)


def _normalized_weights(weights: torch.Tensor, members: int) -> torch.Tensor:
    w = weights.float()
    if w.ndim != 1 or w.shape[0] != members:
        raise ValueError(f"need one weight per member, got shape {tuple(w.shape)} for {members} members")
    if not torch.isfinite(w).all() or (w < 0).any():
        raise ValueError("weights must be finite and non-negative")
    total = w.sum()
    if total <= 0:
        raise ZeroWeightError("all weights of the group are zero")
    return w / total


def weighted_average(
    gate_up: torch.Tensor, down: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Average with weights normalized to sum 1 (S4-sal: REAP scores). Raises ZeroWeightError if all are 0."""
    w = _normalized_weights(weights, _check_stack(gate_up, down))
    return torch.einsum("m,m...->...", w, gate_up.float()), torch.einsum("m,m...->...", w, down.float())


def best_member(scores: torch.Tensor) -> int:
    """Position of the best score, the lowest position on ties."""
    values = scores.double().tolist()
    if any(v != v for v in values):
        raise ValueError("scores contain NaN")
    return min(range(len(values)), key=lambda i: (-values[i], i))


def representative(
    gate_up: torch.Tensor, down: torch.Tensor, scores: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The member with the best score, unchanged (S1-rep, S4-rep, B-rep4)."""
    members = _check_stack(gate_up, down)
    if scores.shape != (members,):
        raise ValueError(f"need one score per member, got shape {tuple(scores.shape)} for {members} members")
    i = best_member(scores)
    return gate_up[i].float(), down[i].float()


def zero_expert(gate_up: torch.Tensor, down: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """An expert whose weights are all zero, in the shape of the members (S1-zero, A0.33): its output is zero."""
    _check_stack(gate_up, down)
    return torch.zeros(gate_up.shape[1:], dtype=torch.float32), torch.zeros(down.shape[1:], dtype=torch.float32)


# ---- alignment of hidden units ------------------------------------------------------------------------------


def permute_hidden_units(
    gate_up: torch.Tensor, down: torch.Tensor, perm: torch.Tensor, gated: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reorder the hidden units of one expert: new unit u is old unit `perm[u]`.

    The gate rows (first half of `gate_up`), the up rows (second half) and the columns of `down` move together,
    so the function of the expert is unchanged. dtype is preserved. An expert with no gate projection (`gated` False,
    Nemotron, A0.36) has I rows in its first matrix: those rows and the columns of `down` move together.
    """
    width = down.shape[1]
    if gate_up.shape[0] != (2 if gated else 1) * width:
        raise ValueError(f"gate_up must have {'2*I' if gated else 'I'} rows for a down_proj with I columns")
    if sorted(perm.tolist()) != list(range(width)):
        raise ValueError(f"perm is not a permutation of 0..{width - 1}")
    if not gated:
        return gate_up[perm], down[:, perm]
    return torch.cat([gate_up[:width][perm], gate_up[width:][perm]]), down[:, perm]


def unit_correlations(reference_acts: torch.Tensor, member_acts: torch.Tensor) -> torch.Tensor:
    """Pearson correlation over probe tokens between each reference unit (rows) and each member unit (columns).

    Inputs (P, I). float32. A unit with zero variance has correlation 0 with every unit.
    """
    a = reference_acts.float() - reference_acts.float().mean(dim=0)
    b = member_acts.float() - member_acts.float().mean(dim=0)
    denominator = a.norm(dim=0).unsqueeze(1) * b.norm(dim=0).unsqueeze(0)
    covariance = a.T @ b
    return torch.where(denominator > 0, covariance / denominator.clamp_min(torch.finfo(torch.float32).tiny), 0.0)


def assign_units(correlations: torch.Tensor) -> torch.Tensor:
    """Hungarian assignment maximizing total correlation: `perm[u]` is the member unit matched to reference unit u."""
    _, columns = linear_sum_assignment(correlations.double().numpy(), maximize=True)
    return torch.as_tensor(columns, dtype=torch.long)


def match_hidden_units(reference_acts: torch.Tensor, member_acts: torch.Tensor) -> torch.Tensor:
    return assign_units(unit_correlations(reference_acts, member_acts))


def align_to_reference(
    reference_gate_up: torch.Tensor,
    reference_down: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    probe: torch.Tensor,
    act_fn: ActFn,
    gated: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Permute the hidden units of a member to match those of the reference expert on the probe."""
    del reference_down  # the activations of the reference come from its gate_up alone
    perm = match_hidden_units(
        expert_activations(probe, reference_gate_up, act_fn, gated),
        expert_activations(probe, gate_up, act_fn, gated),
    )
    return permute_hidden_units(gate_up, down, perm, gated)


def aligned_average(
    gate_up: torch.Tensor, down: torch.Tensor, probe: torch.Tensor, act_fn: ActFn, reference: int, gated: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """S4-align: every member is aligned to member `reference` (the group's best), then the mean is taken."""
    members = _check_stack(gate_up, down)
    if not 0 <= reference < members:
        raise ValueError(f"reference {reference} is not a member of a group of {members}")
    gu, dn = gate_up.float(), down.float()
    aligned = [
        (gu[j], dn[j])
        if j == reference
        else align_to_reference(gu[reference], dn[reference], gu[j], dn[j], probe, act_fn, gated)
        for j in range(members)
    ]
    return uniform_average(torch.stack([a for a, _ in aligned]), torch.stack([b for _, b in aligned]))


# ---- TIES ---------------------------------------------------------------------------------------------------

_TIES_COUNT = GeneralizedTaskArithmeticMerge(
    consensus_method=ConsensusMethod.count,
    sparsification_method=SparsificationMethod.magnitude,
    default_normalize=True,
    default_rescale=False,
    method_name="ties_count",
    method_pretty_name=None,
    method_reference_url=None,
)


def ties_tensor(members: torch.Tensor, *, trim: float, sign_rule: str, scale: float = 1.0) -> torch.Tensor:
    """TIES of A0.3 on one tensor (members stacked on dim 0) through mergekit: base = mean of the members."""
    if not 0 < trim <= 1:
        raise ValueError("trim is the kept fraction and must be in (0, 1]")
    if sign_rule not in SIGN_RULES:
        raise ValueError(f"sign_rule must be one of {SIGN_RULES}")
    if not scale > 0:
        raise ValueError("scale must be positive")
    if members.shape[0] == 0:
        raise ValueError("need at least one member")
    stack = members.float()
    base = stack.mean(dim=0)
    return merge_tensors(
        [base, *stack],
        "ties" if sign_rule == "mass" else _TIES_COUNT,
        parameters={"weight": 1.0, "density": trim, "normalize": True, "lambda": scale},
        base_index=0,
        dtype=torch.float32,
    )


def ties_merge(
    gate_up: torch.Tensor, down: torch.Tensor, *, trim: float, sign_rule: str, scale: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """S4-TIES on a group: `gate_up` and `down` are each merged as one tensor."""
    _check_stack(gate_up, down)
    return (
        ties_tensor(gate_up, trim=trim, sign_rule=sign_rule, scale=scale),
        ties_tensor(down, trim=trim, sign_rule=sign_rule, scale=scale),
    )


# ---- dispatch -----------------------------------------------------------------------------------------------

_MERGING_RECIPES = ("avg", "fold_avg", "avg_reap", "rep", "align_avg", "ties", "zero")


def apply_recipe(
    recipe: str,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    *,
    settings: Mapping[str, Any] | None = None,
    reap: torch.Tensor | None = None,
    probe: torch.Tensor | None = None,
    act_fn: ActFn | None = None,
    gated: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge a group with the named recipe of the plan. `reap` holds the REAP score of each member. `gated` is False
    for an expert with two matrices (Nemotron): it matters for the alignment of the hidden units only."""
    if recipe not in _MERGING_RECIPES:
        raise ValueError(f"recipe {recipe!r} does not merge a group; known: {_MERGING_RECIPES}")
    if recipe in ("avg", "fold_avg"):
        return uniform_average(gate_up, down)
    if recipe == "zero":
        return zero_expert(gate_up, down)
    if recipe in ("avg_reap", "rep", "align_avg") and reap is None:
        raise ValueError(f"recipe {recipe} needs `reap`")
    if recipe == "avg_reap":
        return weighted_average(gate_up, down, reap)  # type: ignore[arg-type]
    if recipe == "rep":
        return representative(gate_up, down, reap)  # type: ignore[arg-type]
    if recipe == "align_avg":
        if probe is None or act_fn is None:
            raise ValueError("recipe align_avg needs `probe` and `act_fn`")
        return aligned_average(gate_up, down, probe, act_fn, best_member(reap), gated)  # type: ignore[arg-type]
    if not settings:
        raise ValueError("recipe ties needs `settings`")
    return ties_merge(
        gate_up,
        down,
        trim=settings["trim"],
        sign_rule=settings["sign_rule"],
        scale=settings.get("scale", 1.0),
    )
