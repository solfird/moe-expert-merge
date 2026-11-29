"""The measures of PROTOCOL A0.6.

- Family score: share of items scored 1, from 0 to 100, one value per build.
- Kept score of a family: 100 x arm score / Full score, on the same items. Full is one run (rate 0, draw 0), so the
  same Full score divides every build.
- Primary measure, for one build: mean of the kept scores of Summary, Math and Code (a mean of ratios, not a ratio
  of means). The primary measure of an arm, for selection, is the mean of its builds.
- Two parts (fixed secondary analysis): sampled as a calibration domain (Math, Code) and not sampled (Summary).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .data import RoleData
from .schema import FORMAT_FLAGS, NOT_SAMPLED_FAMILIES, PRIMARY_FAMILIES, SAMPLED_FAMILIES


def family_scores(array: np.ndarray) -> np.ndarray:
    """Share of items scored 1, from 0 to 100, one value per build (rows of `array`)."""
    return 100.0 * np.asarray(array, dtype=np.float64).mean(axis=1)


def full_score(data: RoleData, family: str) -> float:
    score = float(100.0 * data.full(family).astype(np.float64).mean())
    if score == 0.0:
        raise ValueError(
            f"Full score of zero on the {data.n_items(family)} {family} items of role {data.role!r}: "
            "the kept score (arm / Full) is undefined"
        )
    return score


def kept_scores(data: RoleData, arm: str, rate: int, family: str) -> np.ndarray:
    """100 x arm score / Full score on the same items, one value per build."""
    return 100.0 * family_scores(data.arm(arm, rate)[family]) / full_score(data, family)


def _mean_of_families(data: RoleData, arm: str, rate: int, families: Sequence[str]) -> np.ndarray:
    return np.mean([kept_scores(data, arm, rate, f) for f in families], axis=0)


def primary_per_build(data: RoleData, arm: str, rate: int) -> np.ndarray:
    """Primary measure of each build: mean of the kept scores of Summary, Math and Code."""
    return _mean_of_families(data, arm, rate, PRIMARY_FAMILIES)


def primary_measure(data: RoleData, arm: str, rate: int) -> float:
    """Primary measure of an arm: the mean of its builds. Selection ranks arms by this value."""
    return float(primary_per_build(data, arm, rate).mean())


def parts_per_build(data: RoleData, arm: str, rate: int) -> dict[str, np.ndarray]:
    """The primary measure in two parts: sampled as a calibration domain (Math, Code), not sampled (Summary)."""
    return {
        "sampled": _mean_of_families(data, arm, rate, SAMPLED_FAMILIES),
        "not_sampled": _mean_of_families(data, arm, rate, NOT_SAMPLED_FAMILIES),
    }


def arm_rows(data: RoleData, arm: str, rate: int, families: Sequence[str]) -> list[dict[str, Any]]:
    """One row per family: score and kept score per build and their mean, Full score. Every family is always shown."""
    rows = []
    for family in families:
        scores = family_scores(data.arm(arm, rate)[family])
        kept = kept_scores(data, arm, rate, family)
        rows.append(
            {
                "family": family,
                "score_by_build": scores.tolist(),
                "score": float(scores.mean()),
                "kept_by_build": kept.tolist(),
                "kept": float(kept.mean()),
                "full_score": full_score(data, family),
            }
        )
    return rows


def format_failure_rows(data: RoleData) -> list[dict[str, Any]]:
    """Format-failure counts per arm, rate and family, summed over builds. Empty when the role carries no counts."""
    grouped: dict[tuple[str, int, str], dict[str, int]] = {}
    for (arm, rate, _draw, family), counts in data.format_counts.items():
        cell = grouped.setdefault(
            (arm, rate, family),
            {
                "n_builds": 0,
                "n_items": 0,
                **dict.fromkeys(FORMAT_FLAGS, 0),
                "any": 0,
                "cut_or_repeat_scored_correct": 0,
                "empty_or_unparseable_scored_correct": 0,
            },
        )
        cell["n_builds"] += 1
        cell["n_items"] += counts.n_items
        for flag in FORMAT_FLAGS:
            cell[flag] += counts.flags[flag]
        cell["any"] += counts.any_flag
        cell["cut_or_repeat_scored_correct"] += counts.cut_or_repeat_scored_correct
        cell["empty_or_unparseable_scored_correct"] += counts.empty_or_unparseable_scored_correct
    return [
        {"arm": arm, "rate": rate, "family": family, **cell} for (arm, rate, family), cell in sorted(grouped.items())
    ]
