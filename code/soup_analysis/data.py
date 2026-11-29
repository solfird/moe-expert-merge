"""In-memory scores of one role. Built by `loading.load_role` from the record files, or by the simulation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .schema import FORMAT_FLAGS, ROLES


@dataclass(frozen=True)
class FormatCounts:
    """Format-failure counts of one run and family (A0.6, section 4, A0.15): how many items carry each flag.

    A0.15: an empty or unparseable answer scores 0; a cut or repeated answer keeps the score its metric gives.
    `cut_or_repeat_scored_correct` is the count A0.15 asks to report. `empty_or_unparseable_scored_correct` must be 0;
    it is counted, not enforced, so that a runner defect shows in the tables instead of stopping them.
    """

    n_items: int
    flags: dict[str, int]
    any_flag: int
    cut_or_repeat_scored_correct: int
    empty_or_unparseable_scored_correct: int

    def __post_init__(self) -> None:
        if set(self.flags) != set(FORMAT_FLAGS):
            raise ValueError(f"format counts need exactly the flags {FORMAT_FLAGS}, got {tuple(self.flags)}")


@dataclass
class RoleData:
    """Scores of one role.

    `scores[(arm, rate)][family]` is an array of shape (builds, items) holding 0 or 1, items in the order of the
    committed item file, builds in increasing draw order. A baseline has one build (rate 0), P-random and every other
    arm five. `item_ids[family]` are the committed item ids in the same order.
    """

    role: str
    item_ids: dict[str, tuple[int, ...]]
    scores: dict[tuple[str, int], dict[str, np.ndarray]]
    format_counts: dict[tuple[str, int, int, str], FormatCounts] = field(default_factory=dict)
    identity_differences: dict[str, int] = field(
        default_factory=dict
    )  # family -> outputs of Identity that differ from Full
    sources: dict[str, str] = field(default_factory=dict)  # file path -> sha256 of the bytes read

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"unknown role {self.role!r}, expected one of {ROLES}")
        if ("Full", 0) not in self.scores:
            raise ValueError("RoleData needs the Full run (arm 'Full', rate 0): every kept score divides by it")
        for (arm, rate), per_family in self.scores.items():
            for family, array in per_family.items():
                if family not in self.item_ids:
                    raise ValueError(f"{arm} r{rate} {family}: no item ids for this family")
                if array.ndim != 2 or array.shape[1] != len(self.item_ids[family]):
                    raise ValueError(
                        f"{arm} r{rate} {family}: width {array.shape} does not match {len(self.item_ids[family])} items"
                    )
                if array.size and not np.isin(array, (0, 1)).all():
                    raise ValueError(f"{arm} r{rate} {family}: scores must be 0 or 1")

    def n_items(self, family: str) -> int:
        return len(self.item_ids[family])

    def has(self, arm: str, rate: int) -> bool:
        return (arm, rate) in self.scores

    def arm(self, arm: str, rate: int) -> dict[str, np.ndarray]:
        try:
            return self.scores[(arm, rate)]
        except KeyError:
            raise KeyError(f"no scores for arm {arm!r} at rate {rate} in role {self.role!r}") from None

    def n_builds(self, arm: str, rate: int) -> int:
        per_family = self.arm(arm, rate)
        return int(next(iter(per_family.values())).shape[0])

    def full(self, family: str) -> np.ndarray:
        return self.scores[("Full", 0)][family][0]

    def arms_at(self, rate: int) -> tuple[str, ...]:
        return tuple(arm for (arm, r) in self.scores if r == rate)
