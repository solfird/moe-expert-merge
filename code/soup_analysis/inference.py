"""The inference of PROTOCOL A0.7.

**Statistic.** For two arms X (first) and Y (second) at one rate: the difference of the primary measure, averaged over
the five builds D1..D5, with build d of X paired to build d of Y. The primary measure of a build is the mean over
Summary, Math and Code of 100 x arm score / Full score (see `measures`).

**Interval (bootstrap over items, within each family).** 10,000 resamples, seed 0. A resample draws, in each family,
n items with replacement (n = the family's number of items), and the same indices serve the first arm, the second arm,
all five builds and Full. Full is recomputed on the resampled items: the primary measure is a ratio whose denominator is
measured on the same items, so a resample that keeps Full fixed would understate the spread. The families are drawn
in the order summary, math, code, short_qa, classification, each as one (n_boot, n) matrix from one generator
`numpy.random.default_rng(seed)`, so the resamples of the first three families do not depend on the later ones.
The two-sided 95% interval is the 2.5th and 97.5th percentile of the resampled statistic, and the one-sided 95% lower
bound (used for the state "at least 2 points") is its 5th percentile (percentile method, numpy linear interpolation).

*A Full score of zero in a resample.* The kept score of a family is undefined when Full scores zero on the resampled
items. Such a resample is excluded from every interval of the primary measure and counted (`n_full_zero`; `n_boot_used`
is what remains). The count is reported with every comparison. Nothing is substituted. If a family's Full score is zero
on the original items, or if no resample is usable, the call raises ValueError. The protocol does not settle this case;
with the smallest committed family (100 validation summaries) and a Full score of 30% or more the
chance that a resample holds no Full success is at most 0.7^100, about 3e-16.

**Gate test (permutation over items).** For each item, the outputs of the two arms are swapped or not, with the same
choice in all five builds and Full left untouched. 10,000 permutations, seed 0, one-sided: the p-value is the share of
permutations whose statistic is at least the observed one, counting the observed arrangement itself,
p = (1 + k) / (1 + n_perm) (a statistic within 1e-9 of the observed one counts as equal). Because Full is constant under
a swap, the statistic is linear in the per-item sums of the arm differences, which makes the test a matrix product;
the tests check this shortcut against a slow reference that swaps the outputs and recomputes the primary measure.

**Draws** are described (five values, range, number ahead), not tested.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from . import measures
from .data import RoleData
from .schema import FAMILIES, NOT_SAMPLED_FAMILIES, PRIMARY_FAMILIES, SAMPLED_FAMILIES

N_BOOT = 10_000
N_PERM = 10_000
SEED = 0
ALPHA = 0.05
MEANINGFUL_POINTS = 2.0  # A0.7: the meaningful difference, in points of the primary measure
_TOLERANCE = 1e-9  # float noise on a difference in points; a tie below it


# ---- the random draws ------------------------------------------------------------------------------------------


def resample_indices(sizes: Sequence[int], n_boot: int, seed: int) -> list[np.ndarray]:
    """One (n_boot, n) matrix of item indices per family, drawn in order from one generator."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, size=(n_boot, n)) for n in sizes]


@lru_cache(maxsize=8)
def _counts(sizes: tuple[int, ...], n_boot: int, seed: int) -> tuple[np.ndarray, ...]:
    counts = []
    for n, indices in zip(sizes, resample_indices(sizes, n_boot, seed), strict=True):
        flat = (indices + np.arange(n_boot)[:, None] * n).ravel()
        matrix = np.bincount(flat, minlength=n_boot * n).reshape(n_boot, n).astype(np.float32)
        matrix.setflags(write=False)
        counts.append(matrix)
    return tuple(counts)


def resample_counts(sizes: Sequence[int], n_boot: int, seed: int) -> list[np.ndarray]:
    """How many times each item is drawn in each resample (the same draws as `resample_indices`), float32, cached."""
    return list(_counts(tuple(sizes), n_boot, seed))


@lru_cache(maxsize=4)
def _signs(sizes: tuple[int, ...], n_perm: int, seed: int) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    matrices = []
    for n in sizes:
        bits = rng.integers(0, 2, size=(n_perm, n), dtype=np.int8)
        matrix = (2 * bits - 1).astype(np.float32)
        matrix.setflags(write=False)
        matrices.append(matrix)
    return tuple(matrices)


def sign_matrices(sizes: Sequence[int], n_perm: int, seed: int) -> list[np.ndarray]:
    """One (n_perm, n) matrix of +1 (keep) and -1 (swap the two arms' outputs of this item) per family, cached."""
    return list(_signs(tuple(sizes), n_perm, seed))


# ---- checks -------------------------------------------------------------------------------------------------------


def _check_pair(data: RoleData, rate: int, first: str, second: str) -> list[str]:
    """Families both arms and Full have, in canonical order. Raises when the pair cannot be compared."""
    x, y = data.arm(first, rate), data.arm(second, rate)
    if data.n_builds(first, rate) != data.n_builds(second, rate):
        raise ValueError(
            f"{first} has {data.n_builds(first, rate)} builds and {second} has {data.n_builds(second, rate)} at rate "
            f"{rate}: draws are paired, the numbers of builds must be equal"
        )
    families = [f for f in FAMILIES if f in x and f in y and f in data.scores[("Full", 0)] and f in data.item_ids]
    if not all(f in families for f in PRIMARY_FAMILIES):
        raise ValueError(f"the primary measure needs summary, math and code; found {families}")
    for family in families:
        measures.full_score(data, family)  # raises on a Full score of zero on the original items
    return families


# ---- bootstrap ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapSample:
    """The resampled statistic. Arrays have one entry per resample; `valid` is False where a Full score of a primary
    family is zero on the resampled items (the primary measure is then undefined and the entry is NaN)."""

    delta: np.ndarray  # primary measure difference, mean over builds
    valid: np.ndarray
    kept_delta: dict[str, np.ndarray]  # per family: kept-score difference (NaN where that family's Full is zero)
    score_delta: dict[str, np.ndarray]  # per family: raw score difference, in points


def _resampled_means(
    data: RoleData, arms: Sequence[tuple[str, int]], families: Sequence[str], n_boot: int, seed: int
) -> dict[str, tuple[list[np.ndarray], np.ndarray]]:
    """Per family: for each arm the resampled mean score over builds (share, 0 to 1), and the resampled Full mean."""
    sizes = tuple(data.n_items(f) for f in families)
    counts = resample_counts(sizes, n_boot, seed)
    result: dict[str, tuple[list[np.ndarray], np.ndarray]] = {}
    for k, family in enumerate(families):
        matrices = [data.arm(arm, rate)[family] for arm, rate in arms]
        stacked = np.concatenate([*matrices, data.full(family)[None, :]], axis=0).T.astype(np.float32)
        sums = (counts[k] @ stacked).astype(np.float64) / sizes[k]
        means, start = [], 0
        for matrix in matrices:
            means.append(sums[:, start : start + matrix.shape[0]].mean(axis=1))
            start += matrix.shape[0]
        result[family] = (means, sums[:, -1])
    return result


def bootstrap_differences(
    data: RoleData, rate: int, first: str, second: str, *, n_boot: int = N_BOOT, seed: int = SEED
) -> BootstrapSample:
    families = _check_pair(data, rate, first, second)
    resampled = _resampled_means(data, [(first, rate), (second, rate)], families, n_boot, seed)
    kept_delta: dict[str, np.ndarray] = {}
    score_delta: dict[str, np.ndarray] = {}
    for family, ((x_mean, y_mean), full_mean) in resampled.items():
        gap = 100.0 * (x_mean - y_mean)
        score_delta[family] = gap
        usable = full_mean > 0
        kept = np.full(n_boot, np.nan)
        kept[usable] = gap[usable] / full_mean[usable]
        kept_delta[family] = kept
    valid = np.all([~np.isnan(kept_delta[f]) for f in PRIMARY_FAMILIES], axis=0)
    delta = np.full(n_boot, np.nan)
    delta[valid] = np.mean([kept_delta[f][valid] for f in PRIMARY_FAMILIES], axis=0)
    return BootstrapSample(delta=delta, valid=valid, kept_delta=kept_delta, score_delta=score_delta)


def _percentiles(values: np.ndarray, usable: np.ndarray, qs: Sequence[float]) -> tuple[float, ...]:
    kept = values[usable]
    if kept.size == 0:
        raise ValueError("no usable resample: Full scored zero in every resample")
    return tuple(float(v) for v in np.percentile(kept, list(qs)))


# ---- draws --------------------------------------------------------------------------------------------------------


def describe_draws(values: Sequence[float]) -> dict[str, Any]:
    """The per-build differences, their range, and in how many builds the first arm is ahead, tied, behind."""
    array = np.asarray(values, dtype=np.float64)
    return {
        "values": [float(v) for v in array],
        "min": float(array.min()),
        "max": float(array.max()),
        "n_ahead": int((array > _TOLERANCE).sum()),
        "n_tied": int((np.abs(array) <= _TOLERANCE).sum()),
        "n_behind": int((array < -_TOLERANCE).sum()),
    }


# ---- permutation test ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PermutationResult:
    statistic: float  # observed primary measure difference, mean over builds
    p_value: float  # (1 + n_at_least) / (1 + n_perm), one-sided
    n_perm: int
    n_at_least: int  # permutations whose statistic is at least the observed one


def permutation_test(
    data: RoleData, rate: int, first: str, second: str, *, n_perm: int = N_PERM, seed: int = SEED
) -> PermutationResult:
    """One-sided paired permutation test over items, same swap in all builds, Full never swapped (module docstring)."""
    _check_pair(data, rate, first, second)
    builds = data.n_builds(first, rate)
    sizes = tuple(data.n_items(f) for f in PRIMARY_FAMILIES)
    signs = sign_matrices(sizes, n_perm, seed)
    observed = 0.0
    permuted = np.zeros(n_perm)
    for k, family in enumerate(PRIMARY_FAMILIES):
        x, y = data.arm(first, rate)[family], data.arm(second, rate)[family]
        per_item = (x.astype(np.int32) - y.astype(np.int32)).sum(axis=0)  # sum over builds, exact integers
        weight = 100.0 / (3.0 * builds * sizes[k] * float(data.full(family).astype(np.float64).mean()))
        observed = observed + weight * float(per_item.sum())
        permuted = permuted + weight * (signs[k] @ per_item.astype(np.float32)).astype(np.float64)
    n_at_least = int((permuted >= observed - _TOLERANCE).sum())
    return PermutationResult(
        statistic=float(observed), p_value=(1 + n_at_least) / (1 + n_perm), n_perm=n_perm, n_at_least=n_at_least
    )


# ---- comparison of two arms ----------------------------------------------------------------------


@dataclass(frozen=True)
class Comparison:
    """Two arms at one rate on one role. `delta` is first minus second."""

    role: str
    rate: int
    first: str
    second: str
    delta: float
    by_build: list[float]
    range: tuple[float, float]
    n_ahead: int
    n_tied: int
    n_behind: int
    ci95: tuple[float, float]  # two-sided
    lower_bound_95: float  # one-sided
    n_boot: int
    n_boot_used: int
    n_full_zero: int
    parts: dict[str, dict[str, Any]]
    families: dict[str, dict[str, Any]]
    permutation: PermutationResult | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "rate": self.rate,
            "first": self.first,
            "second": self.second,
            "delta": self.delta,
            "draws": describe_draws(self.by_build),
            "ci95": list(self.ci95),
            "lower_bound_95": self.lower_bound_95,
            "n_boot": self.n_boot,
            "n_boot_used": self.n_boot_used,
            "n_full_zero": self.n_full_zero,
            "parts": {k: {"delta": v["delta"], "ci95": list(v["ci95"])} for k, v in self.parts.items()},
            "families": {
                f: {
                    "kept_delta": v["kept_delta"],
                    "kept_ci95": list(v["kept_ci95"]),
                    "score_delta": v["score_delta"],
                    "score_ci95": list(v["score_ci95"]),
                }
                for f, v in self.families.items()
            },
            "permutation": None
            if self.permutation is None
            else {
                "p_value": self.permutation.p_value,
                "n_perm": self.permutation.n_perm,
                "n_at_least": self.permutation.n_at_least,
            },
        }


def compare(
    data: RoleData,
    rate: int,
    first: str,
    second: str,
    *,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
    seed: int = SEED,
    permutation: bool = False,
) -> Comparison:
    """First arm minus second arm at one rate: the statistic, its bootstrap intervals, the draws, optionally the test.

    A resample in which Full scores zero on a primary family has no primary measure. It is left out of every interval
    of this comparison and counted: `n_full_zero` resamples are excluded, `n_boot_used` remain, `n_boot` were drawn.
    Nothing is substituted, and no exception is raised unless Full is zero on the original items or no resample is left.
    """
    families = _check_pair(data, rate, first, second)
    by_build = measures.primary_per_build(data, first, rate) - measures.primary_per_build(data, second, rate)
    drawn = describe_draws(by_build.tolist())
    sample = bootstrap_differences(data, rate, first, second, n_boot=n_boot, seed=seed)
    usable = sample.valid
    ci95 = _percentiles(sample.delta, usable, (2.5, 97.5))
    (lower_bound,) = _percentiles(sample.delta, usable, (5.0,))

    sampled_delta = np.mean([sample.kept_delta[f] for f in SAMPLED_FAMILIES], axis=0)
    not_sampled_delta = np.mean([sample.kept_delta[f] for f in NOT_SAMPLED_FAMILIES], axis=0)
    observed_parts = {
        "sampled": np.mean(
            [
                (measures.kept_scores(data, first, rate, f) - measures.kept_scores(data, second, rate, f)).mean()
                for f in SAMPLED_FAMILIES
            ]
        ),
        "not_sampled": np.mean(
            [
                (measures.kept_scores(data, first, rate, f) - measures.kept_scores(data, second, rate, f)).mean()
                for f in NOT_SAMPLED_FAMILIES
            ]
        ),
    }
    parts = {
        "sampled": {
            "delta": float(observed_parts["sampled"]),
            "ci95": _percentiles(sampled_delta, usable, (2.5, 97.5)),
        },
        "not_sampled": {
            "delta": float(observed_parts["not_sampled"]),
            "ci95": _percentiles(not_sampled_delta, usable, (2.5, 97.5)),
        },
    }
    family_rows: dict[str, dict[str, Any]] = {}
    for family in families:
        mask = usable if family in PRIMARY_FAMILIES else ~np.isnan(sample.kept_delta[family])
        x_score = measures.family_scores(data.arm(first, rate)[family])
        y_score = measures.family_scores(data.arm(second, rate)[family])
        family_rows[family] = {
            "kept_delta": float(
                (
                    measures.kept_scores(data, first, rate, family) - measures.kept_scores(data, second, rate, family)
                ).mean()
            ),
            "kept_ci95": _percentiles(sample.kept_delta[family], mask, (2.5, 97.5)),
            "score_delta": float((x_score - y_score).mean()),
            "score_ci95": _percentiles(sample.score_delta[family], mask, (2.5, 97.5)),
        }
    test = permutation_test(data, rate, first, second, n_perm=n_perm, seed=seed) if permutation else None
    return Comparison(
        role=data.role,
        rate=rate,
        first=first,
        second=second,
        delta=float(by_build.mean()),
        by_build=by_build.tolist(),
        range=(drawn["min"], drawn["max"]),
        n_ahead=drawn["n_ahead"],
        n_tied=drawn["n_tied"],
        n_behind=drawn["n_behind"],
        ci95=ci95,
        lower_bound_95=lower_bound,
        n_boot=n_boot,
        n_boot_used=int(usable.sum()),
        n_full_zero=int((~usable).sum()),
        parts=parts,
        families=family_rows,
        permutation=test,
    )


# ---- one arm ----------------------------------------------------------------------------------------------------


def arm_intervals(data: RoleData, arm: str, rate: int, *, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Score and kept score of every family with two-sided 95% intervals, and the primary measure with its interval.

    Same resamples as `compare` (same indices for all builds and Full, Full recomputed). Intervals of Summary, Math and
    Code and of the primary measure use the resamples whose three Full scores are positive; Short QA and Classification
    use the resamples where their own Full score is positive.
    """
    families = [
        f for f in FAMILIES if f in data.arm(arm, rate) and f in data.scores[("Full", 0)] and f in data.item_ids
    ]
    if not all(f in families for f in PRIMARY_FAMILIES):
        raise ValueError(f"the primary measure needs summary, math and code; found {families}")
    for family in families:
        measures.full_score(data, family)
    resampled = _resampled_means(data, [(arm, rate)], families, n_boot, seed)
    kept: dict[str, np.ndarray] = {}
    score: dict[str, np.ndarray] = {}
    for family, ((mean,), full_mean) in resampled.items():
        score[family] = 100.0 * mean
        usable = full_mean > 0
        ratio = np.full(n_boot, np.nan)
        ratio[usable] = 100.0 * mean[usable] / full_mean[usable]
        kept[family] = ratio
    valid = np.all([~np.isnan(kept[f]) for f in PRIMARY_FAMILIES], axis=0)
    primary = np.full(n_boot, np.nan)
    primary[valid] = np.mean([kept[f][valid] for f in PRIMARY_FAMILIES], axis=0)
    rows: dict[str, dict[str, Any]] = {}
    for family in families:
        mask = valid if family in PRIMARY_FAMILIES else ~np.isnan(kept[family])
        kept_by_build = measures.kept_scores(data, arm, rate, family)
        rows[family] = {
            "score": float(measures.family_scores(data.arm(arm, rate)[family]).mean()),
            "score_ci95": _percentiles(score[family], mask, (2.5, 97.5)),
            "kept": float(kept_by_build.mean()),
            "kept_ci95": _percentiles(kept[family], mask, (2.5, 97.5)),
        }
    by_build = measures.primary_per_build(data, arm, rate)
    return {
        "arm": arm,
        "rate": rate,
        "n_boot": n_boot,
        "n_boot_used": int(valid.sum()),
        "n_full_zero": int((~valid).sum()),
        "families": rows,
        "primary": {
            "value": float(by_build.mean()),
            "by_build": by_build.tolist(),
            "ci95": _percentiles(primary, valid, (2.5, 97.5)),
        },
    }
