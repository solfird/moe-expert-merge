"""Kept sets and groups of removed experts, and the plan of each arm.

Tie rules, because amendment A0.3 says only "ties broken by the lower expert index":
- kept set by score: equal scores go to the lower expert index;
- average-linkage clustering: when several pairs of clusters have exactly the same average similarity, the pair with
  the lexicographically smallest (smallest member of the first cluster, smallest member of the second) merges;
- nearest kept expert: equal similarity goes to the lower kept index.
Random groups of "equal size" differ in size by at most one when the count does not divide (A0.2 does not cover it).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import torch

from expert_soup.plan import ALL_GROUPS, ANCHORED_GROUPS, FIXED_GROUPS, LayerPlan, spec_of


def _check_n_keep(num_experts: int, n_keep: int) -> None:
    if not 0 <= n_keep <= num_experts:
        raise ValueError(f"n_keep={n_keep} must be between 0 and {num_experts}")


def kept_random(num_experts: int, n_keep: int, seed: int) -> tuple[int, ...]:
    """P-random: `n_keep` experts drawn without replacement with a seeded generator, ascending."""
    _check_n_keep(num_experts, n_keep)
    generator = torch.Generator().manual_seed(seed)
    return tuple(sorted(torch.randperm(num_experts, generator=generator)[:n_keep].tolist()))


def _kept_by_score(scores: torch.Tensor, n_keep: int) -> tuple[int, ...]:
    values = scores.double().tolist()
    _check_n_keep(len(values), n_keep)
    if any(v != v for v in values):
        raise ValueError("scores contain NaN")
    order = sorted(range(len(values)), key=lambda e: (-values[e], e))
    return tuple(sorted(order[:n_keep]))


def kept_by_freq(counts: torch.Tensor, n_keep: int) -> tuple[int, ...]:
    """P-freq: the `n_keep` most selected experts."""
    return _kept_by_score(counts, n_keep)


def kept_by_reap(scores: torch.Tensor, n_keep: int) -> tuple[int, ...]:
    """P-REAP: the `n_keep` experts with the best REAP score."""
    return _kept_by_score(scores, n_keep)


def kept_explicit(kept: Iterable[int], num_experts: int, n_keep: int) -> tuple[int, ...]:
    """A kept set given from outside (P-HOPE: Amazon's solver). Checked and sorted."""
    ids = list(kept)
    if len(ids) != n_keep:
        raise ValueError(f"explicit kept set has size {len(ids)}, expected {n_keep}")
    if len(set(ids)) != len(ids):
        raise ValueError("explicit kept set must have distinct ids")
    if ids and (min(ids) < 0 or max(ids) >= num_experts):
        raise ValueError(f"explicit kept set has an id out of range 0..{num_experts - 1}")
    return tuple(sorted(ids))


def kept_from_pruned(pruned: Iterable[int], num_experts: int) -> tuple[int, ...]:
    """Kept set from a list of pruned ids, the output format of `hope solve`."""
    gone = set(pruned)
    return tuple(e for e in range(num_experts) if e not in gone)


def _check_members(similarity: torch.Tensor, members: Iterable[int]) -> list[int]:
    ids = list(members)
    if not ids:
        raise ValueError("members must not be empty")
    if len(set(ids)) != len(ids):
        raise ValueError("members must be distinct")
    if similarity.ndim != 2 or similarity.shape[0] != similarity.shape[1]:
        raise ValueError("similarity must be square")
    if min(ids) < 0 or max(ids) >= similarity.shape[0]:
        raise ValueError("a member is out of range of the similarity matrix")
    return sorted(ids)


def cluster_groups(similarity: torch.Tensor, members: Iterable[int], k: int) -> tuple[tuple[int, ...], ...]:
    """Average-linkage clustering of `members` on `similarity`, cut at `k` groups (A0.3).

    Returns the groups as sorted tuples ordered by their smallest member. Own implementation of the
    merge loop because the tie rule above is part of the protocol; tests check it against scipy.
    """
    ids = _check_members(similarity, members)
    n = len(ids)
    if not 1 <= k <= n:
        raise ValueError(f"k={k} must be between 1 and the number of members {n}")
    sub = similarity[ids][:, ids].double().numpy()
    if not np.isfinite(sub).all():
        raise ValueError("similarity must be finite")
    if not np.allclose(sub, sub.T, atol=1e-5, rtol=0):
        raise ValueError("similarity must be symmetric")
    s = sub.copy()
    np.fill_diagonal(s, -np.inf)
    size = np.ones(n)
    parts: dict[int, list[int]] = {i: [ids[i]] for i in range(n)}
    upper = np.triu(np.ones((n, n), dtype=bool), 1)
    while len(parts) > k:
        best = s[upper].max()
        p, q = np.argwhere(upper & (s >= best))[0]
        merged = (size[p] * s[p] + size[q] * s[q]) / (size[p] + size[q])
        s[p, :] = s[:, p] = merged
        s[q, :] = s[:, q] = -np.inf
        s[p, p] = -np.inf
        upper = np.triu(np.ones((n, n), dtype=bool), 1)
        upper[q, :] = upper[:, q] = False
        size[p] += size[q]
        parts[int(p)] += parts.pop(int(q))
    return tuple(sorted(tuple(sorted(g)) for g in parts.values()))


def random_groups(members: Iterable[int], k: int, seed: int) -> tuple[tuple[int, ...], ...]:
    """`k` random groups of equal size (sizes differ by at most one), seeded; canonical order."""
    ids = sorted(members)
    if not 1 <= k <= len(ids):
        raise ValueError(f"k={k} must be between 1 and the number of members {len(ids)}")
    generator = torch.Generator().manual_seed(seed)
    order = [ids[i] for i in torch.randperm(len(ids), generator=generator).tolist()]
    base, extra = divmod(len(ids), k)
    groups, start = [], 0
    for g in range(k):
        size = base + (1 if g < extra else 0)
        groups.append(tuple(sorted(order[start : start + size])))
        start += size
    return tuple(sorted(groups))


def nearest_kept(similarity: torch.Tensor, removed: Iterable[int], kept: Iterable[int]) -> dict[int, int]:
    """For each removed expert the kept expert with the highest similarity; the lower index wins a tie."""
    kept_ids = sorted(kept)
    if not kept_ids:
        raise ValueError("kept must not be empty")
    result = {}
    for m in removed:
        best = kept_ids[0]
        for c in kept_ids[1:]:
            if similarity[m, c] > similarity[m, best]:
                best = c
        result[m] = best
    return result


def fold_groups(
    similarity: torch.Tensor, removed: Iterable[int], kept: Iterable[int]
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Groups of removed experts per anchor (their nearest kept expert), ordered by smallest member."""
    by_anchor: dict[int, list[int]] = {}
    for m, anchor in nearest_kept(similarity, removed, kept).items():
        by_anchor.setdefault(anchor, []).append(m)
    pairs = sorted((tuple(sorted(g)), a) for a, g in by_anchor.items())
    return tuple(g for g, _ in pairs), tuple(a for _, a in pairs)


def _need(value: object, name: str, arm: str) -> None:
    if value is None:
        raise ValueError(f"arm {arm} needs `{name}`")


def plan_layer(
    arm: str,
    layer: int,
    num_experts: int,
    target_experts: int,
    *,
    counts: torch.Tensor | None = None,
    reap: torch.Tensor | None = None,
    similarity: torch.Tensor | None = None,
    seed: int | None = None,
    hope_kept: Sequence[int] | None = None,
    ties: dict[str, float | str] | None = None,
) -> LayerPlan:
    """The plan of one layer for one arm of A0.2, from the statistics of that layer.

    P-HOPE takes its kept set from outside (`hope_kept`). The seed is stored for P-random and S4-rand only.
    """
    spec = spec_of(arm)
    n_keep = 0 if spec.group_mode == ALL_GROUPS else target_experts - spec.new_experts
    if arm == "P-random":
        _need(seed, "seed", arm)
        kept = kept_random(num_experts, n_keep, seed)  # type: ignore[arg-type]
    elif arm == "P-freq":
        _need(counts, "counts", arm)
        kept = kept_by_freq(counts, n_keep)  # type: ignore[arg-type]
    elif arm == "P-HOPE":
        _need(hope_kept, "hope_kept", arm)
        kept = kept_explicit(hope_kept, num_experts, n_keep)  # type: ignore[arg-type]
    elif spec.group_mode == ALL_GROUPS:
        kept = ()
    else:
        _need(reap, "reap", arm)
        kept = kept_by_reap(reap, n_keep)  # type: ignore[arg-type]
    removed = tuple(e for e in range(num_experts) if e not in set(kept))
    groups: tuple[tuple[int, ...], ...] = ()
    anchors: tuple[int, ...] = ()
    if spec.group_mode == ANCHORED_GROUPS:
        _need(similarity, "similarity", arm)
        groups, anchors = fold_groups(similarity, removed, kept)  # type: ignore[arg-type]
    elif spec.group_mode in (FIXED_GROUPS, ALL_GROUPS):
        n_groups = target_experts if spec.group_mode == ALL_GROUPS else spec.n_groups
        if arm == "S4-rand":
            _need(seed, "seed", arm)
            groups = random_groups(removed, n_groups, seed)  # type: ignore[arg-type]
        elif n_groups == 1:
            groups = (removed,)
        else:
            _need(similarity, "similarity", arm)
            groups = cluster_groups(similarity, removed, n_groups)  # type: ignore[arg-type]
    if spec.recipe == "ties":
        _need(ties, "ties", arm)
    return LayerPlan(
        layer=layer,
        arm=arm,
        num_experts=num_experts,
        target_experts=target_experts,
        kept=kept,
        removed=removed,
        groups=groups,
        anchors=anchors,
        recipe=spec.recipe,
        settings=dict(ties) if spec.recipe == "ties" else {},  # type: ignore[arg-type]
        seed=seed if spec.seed_required else None,
    )
