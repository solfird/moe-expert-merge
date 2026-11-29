"""The gate on the test set (PROTOCOL A0.7 and A0.15), once, in fixed order.

For each rate: the soup arm selected on validation against the pruning arm selected on validation, both read from the
committed selection file. Two conditions, both reported, both needed:
- the one-sided paired permutation test over items passes (10,000 permutations, seed 0, p <= 0.05);
- the soup arm is ahead of the pruning arm on all five builds, build D1 against D1 and so on, on the primary
  measure (a difference within 1e-9 is a tie, and a tie is not ahead).
The gate passes at a rate when both hold. Fixed order: 50% first; 25% only if 50% passes (its comparisons are not even
computed otherwise). A result at 25% alone cannot be claimed.

Decision states per rate (A0.15), on the combined pass:
- "at least 2 points": the gate passes and the lower bound of the one-sided 95% bootstrap interval is above 2;
- "positive": the gate passes;
- "not supported by this design": every other case, including a rate not tested because 50% did not pass.

Attribution (A0.15), computed at each rate where the gate was computed and never tested: the selected soup arm against
its control (S1-rep for S1-*, S4-rep for S4-*) on the test set, with the statistic and the intervals of
`inference.compare`. `interval_excludes_zero` is true when the two-sided 95% interval does not contain zero (either
side); `interval_above_zero` is true when it lies above zero, which is the case that supports attribution to the merged
weights. If the interval includes zero, the report says the gain cannot be attributed to the merged weights.

The gate never selects. `run_gate` takes a `Selection` (from `selection.load_selection` or, in the simulation, from
`selection.select_arms` on validation data); `run_gate_from_file` reads the committed file and checks it is committed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import inference
from .data import RoleData
from .inference import ALPHA, MEANINGFUL_POINTS, N_BOOT, N_PERM, SEED, Comparison
from .schema import ELIGIBLE_SOUP_ARMS, PRUNING_ARMS, control_of
from .selection import Selection, load_committed_selection, load_selection

GATE_RATES = (50, 25)  # fixed order
REQUIRED_BUILDS = 5
STATE_AT_LEAST = "at least 2 points"
STATE_POSITIVE = "positive"
STATE_NOT_SUPPORTED = "not supported by this design"
NOTE = (
    "Fixed order: 50% first, 25% only if 50% passes. A result at 25% alone cannot be claimed under this rule. "
    "A rate passes when the one-sided paired permutation test gives p <= 0.05 and the soup arm is ahead of the "
    "pruning arm on all five builds; both conditions are shown. The attribution comparison has no test."
)

__all__ = [
    "ALPHA",
    "GATE_RATES",
    "MEANINGFUL_POINTS",
    "STATE_AT_LEAST",
    "STATE_NOT_SUPPORTED",
    "STATE_POSITIVE",
    "Attribution",
    "GateError",
    "GateResult",
    "RateResult",
    "decision_state",
    "evaluate_rate",
    "run_gate",
    "run_gate_from_file",
]


class GateError(Exception):
    """The gate cannot be run on what it was given."""


def decision_state(*, passed: bool, lower_bound: float) -> str:
    if not passed:
        return STATE_NOT_SUPPORTED
    return STATE_AT_LEAST if lower_bound > MEANINGFUL_POINTS else STATE_POSITIVE


@dataclass(frozen=True)
class Attribution:
    """The selected soup arm against its control on the test set. Statistic and intervals, no test."""

    control: str
    comparison: Comparison  # soup arm minus control; `comparison.permutation` is None
    interval_excludes_zero: bool  # the two-sided 95% interval does not contain zero
    interval_above_zero: bool  # the interval lies above zero: the soup arm keeps more than its control

    def to_dict(self) -> dict[str, Any]:
        return {
            "control": self.control,
            "interval_excludes_zero": self.interval_excludes_zero,
            "interval_above_zero": self.interval_above_zero,
            "comparison": self.comparison.to_dict(),
        }


@dataclass(frozen=True)
class RateResult:
    rate: int
    soup_arm: str
    pruning_arm: str
    tested: bool
    permutation_passed: bool | None  # None when the rate was not tested
    ahead_on_all_builds: bool | None
    n_builds_ahead: int | None
    n_builds: int | None
    passed: bool  # both conditions
    state: str
    comparison: Comparison | None
    attribution: Attribution | None
    reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rate": self.rate,
            "soup_arm": self.soup_arm,
            "pruning_arm": self.pruning_arm,
            "tested": self.tested,
            "permutation_passed": self.permutation_passed,
            "ahead_on_all_builds": self.ahead_on_all_builds,
            "n_builds_ahead": self.n_builds_ahead,
            "n_builds": self.n_builds,
            "passed": self.passed,
            "state": self.state,
            "reason": self.reason,
            "comparison": None if self.comparison is None else self.comparison.to_dict(),
            "attribution": None if self.attribution is None else self.attribution.to_dict(),
        }


@dataclass(frozen=True)
class GateResult:
    rates: list[RateResult]
    alpha: float = ALPHA

    def at(self, rate: int) -> RateResult:
        return next(r for r in self.rates if r.rate == rate)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "order": [r.rate for r in self.rates],
            "meaningful_points": MEANINGFUL_POINTS,
            "required_builds_ahead": REQUIRED_BUILDS,
            "rates": [r.to_dict() for r in self.rates],
            "h1_claimed_at": [r.rate for r in self.rates if r.passed],
            "note": NOTE,
        }


def _check(test: RoleData, selection: Selection) -> None:
    if test.role != "test":
        raise GateError(f"the gate runs on the test role only, got {test.role!r}")
    if selection.role != "validation":
        raise GateError(f"the selection must come from the validation role, got {selection.role!r}")
    for rate in GATE_RATES:
        if rate not in selection.rates:
            raise GateError(f"the selection has no entry for rate {rate}")
        entry = selection.rates[rate]
        if entry.soup_arm not in ELIGIBLE_SOUP_ARMS or entry.soup_arm not in selection.eligible_soup_arms:
            raise GateError(
                f"rate {rate}: selected soup arm {entry.soup_arm!r} is not eligible "
                f"(eligible: {selection.eligible_soup_arms}; controls are never selected)"
            )
        if entry.pruning_arm not in PRUNING_ARMS:
            raise GateError(f"rate {rate}: selected pruning arm {entry.pruning_arm!r} is not one of {PRUNING_ARMS}")
        for arm in (entry.soup_arm, entry.pruning_arm):
            if not test.has(arm, rate):
                raise GateError(f"rate {rate}: the test data has no run of the selected arm {arm!r}")
        control = control_of(entry.soup_arm)
        if not test.has(control, rate):
            raise GateError(f"rate {rate}: the test data has no run of control {control} (attribution comparison)")
        for arm in (entry.soup_arm, entry.pruning_arm):
            if test.n_builds(arm, rate) != REQUIRED_BUILDS:
                raise GateError(
                    f"rate {rate}: {arm} has {test.n_builds(arm, rate)} builds, the gate needs five builds per arm"
                )


def evaluate_rate(
    test: RoleData, selection: Selection, rate: int, *, n_boot: int = N_BOOT, n_perm: int = N_PERM, seed: int = SEED
) -> RateResult:
    """Both conditions, the state and the attribution of one rate. It does not apply the fixed order: `run_gate` is the
    procedure. This is what `run_gate` runs at each rate it tests, and what a diagnostic can ask for another rate."""
    _check(test, selection)
    if rate not in GATE_RATES:
        raise GateError(f"the gate has no rate {rate}, only {GATE_RATES}")
    entry = selection.rates[rate]
    comparison = inference.compare(
        test, rate, entry.soup_arm, entry.pruning_arm, n_boot=n_boot, n_perm=n_perm, seed=seed, permutation=True
    )
    assert comparison.permutation is not None
    permutation_passed = comparison.permutation.p_value <= ALPHA
    n_builds = len(comparison.by_build)
    ahead = comparison.n_ahead == n_builds
    passed = permutation_passed and ahead
    control = inference.compare(test, rate, entry.soup_arm, entry.control, n_boot=n_boot, seed=seed, permutation=False)
    return RateResult(
        rate=rate,
        soup_arm=entry.soup_arm,
        pruning_arm=entry.pruning_arm,
        tested=True,
        permutation_passed=permutation_passed,
        ahead_on_all_builds=ahead,
        n_builds_ahead=comparison.n_ahead,
        n_builds=n_builds,
        passed=passed,
        state=decision_state(passed=passed, lower_bound=comparison.lower_bound_95),
        comparison=comparison,
        attribution=Attribution(
            control=entry.control,
            comparison=control,
            interval_excludes_zero=control.ci95[0] > 0.0 or control.ci95[1] < 0.0,
            interval_above_zero=control.ci95[0] > 0.0,
        ),
        reason=None,
    )


def run_gate(
    test: RoleData, selection: Selection, *, n_boot: int = N_BOOT, n_perm: int = N_PERM, seed: int = SEED
) -> GateResult:
    """Run the gate on test data with a selection made on validation. Defaults are the protocol values."""
    _check(test, selection)
    results: list[RateResult] = []
    previous_passed = True
    for rate in GATE_RATES:
        entry = selection.rates[rate]
        if not previous_passed:
            results.append(
                RateResult(
                    rate=rate,
                    soup_arm=entry.soup_arm,
                    pruning_arm=entry.pruning_arm,
                    tested=False,
                    permutation_passed=None,
                    ahead_on_all_builds=None,
                    n_builds_ahead=None,
                    n_builds=None,
                    passed=False,
                    state=STATE_NOT_SUPPORTED,
                    comparison=None,
                    attribution=None,
                    reason="not tested: the gate at 50% did not pass, and 25% is tested only after a pass at 50%",
                )
            )
            continue
        result = evaluate_rate(test, selection, rate, n_boot=n_boot, n_perm=n_perm, seed=seed)
        results.append(result)
        previous_passed = result.passed
    return GateResult(rates=results)


def run_gate_from_file(
    test: RoleData,
    path: Path | str,
    *,
    require_committed: bool = True,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
    seed: int = SEED,
) -> GateResult:
    """Run the gate with the selection read from the committed `analysis/selection.json`."""
    chosen = load_committed_selection(path) if require_committed else load_selection(path)
    return run_gate(test, chosen, n_boot=n_boot, n_perm=n_perm, seed=seed)
