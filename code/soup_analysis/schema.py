"""Names, constants and the study plan.

The arm names are those of `expert_soup.plan.ARMS`; a test checks that the two lists agree. They are repeated here so
that this package imports numpy only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FAMILIES = ("summary", "math", "code", "short_qa", "classification")
PRIMARY_FAMILIES = ("summary", "math", "code")  # A0.6: the primary measure
SAMPLED_FAMILIES = ("math", "code")  # A0.6: sampled as a calibration domain
NOT_SAMPLED_FAMILIES = ("summary",)  # A0.6: not sampled as a calibration domain
ROLES = ("design", "validation", "test")
FORMAT_FLAGS = ("empty", "cut", "repeat", "unparseable")
RATES = (25, 50)
DRAWS = (1, 2, 3, 4, 5)

BASELINE_ARMS = ("Full", "Identity", "No-model")  # one run each: rate 0, draw 0
RANDOM_ARM = "P-random"  # five seeds, stored as draws 1..5
PRUNING_ARMS = ("P-freq", "P-REAP", "P-HOPE")  # the pruning arms of the gate (section 7)
FAMILY_A_ARMS = (
    "P-random",
    "P-freq",
    "P-REAP",
    "P-HOPE",
    "M-fold",
    "S1-avg",
    "S1-rep",
    "S4-avg",
    "S4-rep",
    "S4-rand",
    "S4-sal",
    "S4-align",
    "S4-TIES",
)
FAMILY_B_ARMS = ("B-zero", "B-const", "B-rep4", "B-soup1", "B-soup4", "B-cluster")

# A0.15: the soup arms that selection may pick. S1-rep and S4-rep are controls and are never selected.
ELIGIBLE_SOUP_ARMS = ("S1-avg", "S4-avg", "S4-rand", "S4-sal", "S4-align", "S4-TIES")
CONTROL_ARMS = ("S1-rep", "S4-rep")

_SOUP_COUNT = re.compile(r"^S(\d+)-")


def control_of(arm: str) -> str:
    """The control of an eligible soup arm: S1-rep for S1-*, S4-rep for S4-* (A0.15, attribution comparison)."""
    if arm not in ELIGIBLE_SOUP_ARMS:
        raise ValueError(f"{arm!r} is not an eligible soup arm {ELIGIBLE_SOUP_ARMS}, it has no control")
    return f"S{soup_count(arm)}-rep"


def soup_count(name: str) -> int:
    """Number of soups of an arm, read from its name: S1-avg is 1, S4-avg is 4."""
    match = _SOUP_COUNT.match(name)
    if match is None:
        raise ValueError(f"cannot read the soup count of arm {name!r}: expected a name like 'S4-avg'")
    return int(match.group(1))


@dataclass(frozen=True)
class StudyPlan:
    """What must exist on disk: arm to rates, the draws of every non-baseline run, the families of every run.

    Baselines (Full, Identity, No-model) run once, at rate 0, draw 0. Every other arm runs at its rates, on every draw.
    A dropped arm (amendment A1) is dropped from `arms` explicitly, in a plan file; a missing arm is otherwise an error.
    """

    arms: dict[str, tuple[int, ...]]
    draws: tuple[int, ...]
    families: tuple[str, ...]
    eligible_soup_arms: tuple[str, ...]  # explicit (A0.15): the arms selection may pick, a subset of ELIGIBLE_SOUP_ARMS

    def __post_init__(self) -> None:
        if "Full" not in self.arms:
            raise ValueError("the plan must contain Full: every kept score divides by it")
        for arm in self.eligible_soup_arms:
            if arm not in ELIGIBLE_SOUP_ARMS:
                raise ValueError(f"{arm!r} cannot be eligible for selection: only {ELIGIBLE_SOUP_ARMS} can (A0.15)")
            if arm not in self.arms:
                raise ValueError(f"eligible arm {arm} is not in the plan: drop it from the eligible list too")
            if control_of(arm) not in self.arms:
                raise ValueError(f"eligible arm {arm} needs its control {control_of(arm)} in the plan")
        for arm, rates in self.arms.items():
            if arm in BASELINE_ARMS:
                if tuple(rates) != (0,):
                    raise ValueError(f"baseline {arm!r} runs at rate 0 only, got rates {tuple(rates)}")
            elif not rates or any(rate <= 0 for rate in rates):
                raise ValueError(f"arm {arm!r} needs real rates (above 0), got rates {tuple(rates)}")

    @staticmethod
    def default() -> StudyPlan:
        arms: dict[str, tuple[int, ...]] = dict.fromkeys(BASELINE_ARMS, (0,))
        for name in (*FAMILY_A_ARMS, *FAMILY_B_ARMS):
            arms[name] = RATES
        return StudyPlan(arms=arms, draws=DRAWS, families=FAMILIES, eligible_soup_arms=ELIGIBLE_SOUP_ARMS)

    def arms_at(self, rate: int) -> tuple[str, ...]:
        return tuple(arm for arm, rates in self.arms.items() if rate in rates)

    def expected_runs(self) -> list[tuple[str, int, int]]:
        runs: list[tuple[str, int, int]] = []
        for arm, rates in self.arms.items():
            for rate in rates:
                for draw in (0,) if arm in BASELINE_ARMS else self.draws:
                    runs.append((arm, rate, draw))
        return runs

    def to_dict(self) -> dict[str, Any]:
        return {
            "arms": {arm: list(rates) for arm, rates in self.arms.items()},
            "draws": list(self.draws),
            "families": list(self.families),
            "eligible_soup_arms": list(self.eligible_soup_arms),
        }

    @staticmethod
    def from_json(path: Path | str) -> StudyPlan:
        raw = json.loads(Path(path).read_text())
        if "eligible_soup_arms" not in raw:
            raise ValueError(f"{path}: the plan must list 'eligible_soup_arms' explicitly (A0.15)")
        return StudyPlan(
            arms={arm: tuple(rates) for arm, rates in raw["arms"].items()},
            draws=tuple(raw["draws"]),
            families=tuple(raw["families"]),
            eligible_soup_arms=tuple(raw["eligible_soup_arms"]),
        )
