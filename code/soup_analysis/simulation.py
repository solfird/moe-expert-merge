"""Power and false-positive simulation of the complete gate procedure (PROTOCOL A0.7, "Power").

A simulated study draws validation data and test data, calls `selection.select_arms` on the validation data and
`gate.run_gate` on the test data with that selection: the package's own selection, permutation test, bootstrap and
fixed-order rule, nothing reimplemented. Only the data are simulated.

**Data model** (every number is a parameter in `SimConfig`, to be replaced by the noise-pilot estimates):
- Items: each item has a shared difficulty s ~ N(0, 1), drawn once per item and role and shared by Full, every arm,
  every build and both rates. An output succeeds when sqrt(rho) s + sqrt(1 - rho) e < z(p), with e ~ N(0, 1) drawn
  for each arm, rate, build and item, rho = `item_corr`. The marginal success rate is exactly p. rho is the latent
  (tetrachoric) correlation: two arms' outputs on one item agree on more items as rho grows.
- Success probability p of an arm: `base_prob[rate][family]`, the same for every soup arm, control and pruning arm
  (no difference between arms), plus a build effect, plus, for `effect_arm` at `effect_rates`, `effect_points`.
- Build effect: for each arm, rate and build, a shift of the kept score in points of the primary measure,
  N(0, build_sd^2), identical for the three families (kept points / 100 x Full score = a shift of p). Two arms share
  a fraction `build_corr` of the variance of the shift of the same draw (the same calibration draw feeds both).
  The shifts of a study are drawn once and apply to validation and test alike: a build is the same checkpoint on both.
- Full: success probability `full_prob[family]`, one run, no build effect.
- Item counts: the real ones of `items/MANIFEST.json` (`sizes_from_manifest`).

Reported per case, with Monte Carlo standard errors sqrt(p (1 - p) / n_sims): the claim rate at 50% and at 25% by the
procedure (25% is tested only after a pass at 50%), the claim of any kind, the state "at least 2 points", the share of
studies that select the effect arm, the power (a claim at the rate with the effect arm selected), and how often each
condition of the A0.15 gate passes alone: the permutation test, and the soup arm ahead on all five builds. The claim is
`RateResult.passed` of `gate.run_gate`; the conditions are `RateResult` fields, and `gate.evaluate_rate` supplies them
at 25% when the gate did not get there. Selection picks among the eligible arms only (A0.15); the controls S1-rep and
S4-rep are simulated, never selected, and enter the gate's attribution comparison. Under no difference the claim of any
kind is the false positive rate of the whole procedure.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import ndtri

from . import gate, selection
from .data import RoleData
from .gate import STATE_AT_LEAST, STATE_NOT_SUPPORTED, STATE_POSITIVE
from .schema import ELIGIBLE_SOUP_ARMS, PRIMARY_FAMILIES, control_of

RATES = (25, 50)
BUILDS = 5
ROLES = ("validation", "test")

_DEFAULT_SOUP_ARMS = ("S1-avg", "S1-rep", "S4-avg", "S4-rep", "S4-rand", "S4-sal", "S4-align", "S4-TIES")
_DEFAULT_PRUNING_ARMS = ("P-freq", "P-REAP", "P-HOPE")
# PLACEHOLDERS, not estimates: the noise pilot replaces them.
_DEFAULT_FULL = {"summary": 0.75, "math": 0.85, "code": 0.60}
_DEFAULT_BASE = {
    "25": {"summary": 0.70, "math": 0.78, "code": 0.55},
    "50": {"summary": 0.60, "math": 0.68, "code": 0.45},
}


def sizes_from_manifest(path: Path | str) -> dict[str, dict[str, int]]:
    """Item counts per role and family from `items/MANIFEST.json`."""
    counts = json.loads(Path(path).read_text())["counts"]
    return {role: {family: int(counts[f"{family}.{role}"]) for family in PRIMARY_FAMILIES} for role in ROLES}


def _probability(name: str, value: float, *, low_open: bool) -> None:
    ok = (0.0 < value <= 1.0) if low_open else (0.0 <= value <= 1.0)
    if not ok:
        raise ValueError(f"{name} must be a probability, got {value}")


@dataclass(frozen=True)
class SimConfig:
    sizes: dict[str, dict[str, int]]
    n_sims: int = 2000
    seed: int = 1
    n_perm: int = 10_000
    n_boot: int = 10_000
    soup_arms: tuple[str, ...] = _DEFAULT_SOUP_ARMS
    pruning_arms: tuple[str, ...] = _DEFAULT_PRUNING_ARMS
    full_prob: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_FULL))
    base_prob: dict[str, dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in _DEFAULT_BASE.items()}
    )
    item_corr: float = 0.85
    build_sd: float = 1.0
    build_corr: float = 0.0
    effect_points: float = 2.0
    effect_arm: str = "S4-avg"
    effect_rates: tuple[int, ...] = RATES
    placeholder: bool = True

    def __post_init__(self) -> None:
        if self.n_sims < 1:
            raise ValueError(f"n_sims must be at least 1, got {self.n_sims}")
        if not 0.0 <= self.item_corr < 1.0:
            raise ValueError(f"item_corr must be in [0, 1), got {self.item_corr}")
        if not 0.0 <= self.build_corr <= 1.0:
            raise ValueError(f"build_corr must be in [0, 1], got {self.build_corr}")
        if self.build_sd < 0.0:
            raise ValueError(f"build_sd must be 0 or more, got {self.build_sd}")
        if self.effect_arm not in ELIGIBLE_SOUP_ARMS:
            raise ValueError(f"effect_arm {self.effect_arm!r} is not eligible for selection {ELIGIBLE_SOUP_ARMS}")
        if self.effect_arm not in self.soup_arms:
            raise ValueError(f"effect_arm {self.effect_arm!r} is not in soup_arms {self.soup_arms}")
        for arm in self.eligible_arms:
            if control_of(arm) not in self.soup_arms:
                raise ValueError(f"eligible arm {arm} needs its control {control_of(arm)} in soup_arms")
        for family in PRIMARY_FAMILIES:
            if family not in self.full_prob:
                raise ValueError(f"full_prob has no value for {family}")
            _probability(f"full_prob[{family}]", self.full_prob[family], low_open=True)
            for rate in RATES:
                value = self.base_prob.get(str(rate), {}).get(family)
                if value is None:
                    raise ValueError(f"base_prob[{rate}][{family}] is missing")
                _probability(f"base_prob[{rate}][{family}]", value, low_open=False)
        for role in ROLES:
            for family in PRIMARY_FAMILIES:
                if self.sizes.get(role, {}).get(family, 0) < 1:
                    raise ValueError(f"sizes[{role}][{family}] must be at least 1")

    @property
    def eligible_arms(self) -> tuple[str, ...]:
        """The simulated soup arms that selection may pick (A0.15); the controls are simulated but never selected."""
        return tuple(a for a in self.soup_arms if a in ELIGIBLE_SOUP_ARMS)

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> SimConfig:
        if "sizes" not in raw:
            raise ValueError("the config needs 'sizes' (per role and family); see sizes_from_manifest")
        values = dict(raw)
        for key in ("soup_arms", "pruning_arms", "effect_rates"):
            if key in values:
                values[key] = tuple(values[key])
        return SimConfig(**values)

    @staticmethod
    def from_json(path: Path | str) -> SimConfig:
        return SimConfig.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---- the data ------------------------------------------------------------------------------------


def simulate_study_data(
    config: SimConfig, *, effect_points: float, rng: np.random.Generator
) -> tuple[RoleData, RoleData]:
    """Validation and test data of one simulated study. `effect_points` goes to `effect_arm` at `effect_rates`."""
    arms = (*config.soup_arms, *config.pruning_arms)
    n_arms, n_rates = len(arms), len(RATES)
    sd, shared = config.build_sd, config.build_corr
    common = rng.standard_normal((1, n_rates, BUILDS)) * sd
    own = rng.standard_normal((n_arms, n_rates, BUILDS)) * sd
    shift = math.sqrt(shared) * common + math.sqrt(1.0 - shared) * own  # kept-score points, per arm, rate, build
    effect_index = arms.index(config.effect_arm)
    for r, rate in enumerate(RATES):
        if rate in config.effect_rates:
            shift[effect_index, r, :] += effect_points
    a, b = math.sqrt(config.item_corr), math.sqrt(1.0 - config.item_corr)

    roles: list[RoleData] = []
    for role in ROLES:
        scores: dict[tuple[str, int], dict[str, np.ndarray]] = {("Full", 0): {}}
        for arm in arms:
            for rate in RATES:
                scores[(arm, rate)] = {}
        item_ids: dict[str, tuple[int, ...]] = {}
        for family in PRIMARY_FAMILIES:
            n = config.sizes[role][family]
            item_ids[family] = tuple(range(n))
            difficulty = rng.standard_normal(n)
            full_threshold = ndtri(config.full_prob[family])
            full = (a * difficulty + b * rng.standard_normal((1, n)) < full_threshold).astype(np.uint8)
            scores[("Full", 0)][family] = full
            base = np.array([config.base_prob[str(rate)][family] for rate in RATES])
            probability = np.clip(base[None, :, None] + shift / 100.0 * config.full_prob[family], 1e-6, 1.0 - 1e-6)
            threshold = ndtri(probability)  # (arms, rates, builds)
            latent = a * difficulty + b * rng.standard_normal((n_arms, n_rates, BUILDS, n))
            outcome = (latent < threshold[..., None]).astype(np.uint8)
            for i, arm in enumerate(arms):
                for r, rate in enumerate(RATES):
                    scores[(arm, rate)][family] = outcome[i, r]
        roles.append(RoleData(role=role, item_ids=item_ids, scores=scores))
    return roles[0], roles[1]


# ---- the procedure -------------------------------------------------------------------------------


def _entry(count: int, n: int) -> dict[str, float | int]:
    rate = count / n
    return {"count": count, "rate": rate, "se": math.sqrt(rate * (1.0 - rate) / n)}


def _case_counted(config: SimConfig, effect_points: float, soup_arm: str) -> bool:
    """Under no difference every selected arm counts; under a true difference only the effect arm does (power)."""
    return effect_points == 0.0 or soup_arm == config.effect_arm


def run_scenario(config: SimConfig, *, effect_points: float, label: str | None = None) -> dict[str, Any]:
    """Simulate `config.n_sims` complete studies at one true effect and summarize the outcomes.

    The claim is the gate's own combined pass (`gate.run_gate`). Each condition alone (the permutation test, five of
    five) is read from the gate result; at 25%, when the gate did not test it because 50% failed, the conditions are
    asked from `gate.evaluate_rate` for the same selected pair, as a diagnostic that is not part of the procedure.
    """
    n = config.n_sims
    picked: dict[int, Counter[str]] = {50: Counter(), 25: Counter()}
    effect_selected = {50: 0, 25: 0}
    claims = {50: 0, 25: 0}
    power = {50: 0, 25: 0}
    permutation_alone = {50: 0, 25: 0}
    ahead_alone = {50: 0, 25: 0}
    both_alone = {50: 0, 25: 0}
    states: dict[int, Counter[str]] = {50: Counter(), 25: Counter()}
    agreement = 0.0
    for child in np.random.SeedSequence(config.seed).spawn(n):
        rng = np.random.default_rng(child)
        validation, test = simulate_study_data(config, effect_points=effect_points, rng=rng)
        chosen = selection.select_arms(validation, eligible=config.eligible_arms)
        outcome = gate.run_gate(test, chosen, n_perm=config.n_perm, n_boot=config.n_boot, seed=0)
        for result in outcome.rates:
            picked[result.rate][result.soup_arm] += 1
            effect_selected[result.rate] += result.soup_arm == config.effect_arm
            claims[result.rate] += result.passed
            power[result.rate] += result.passed and result.soup_arm == config.effect_arm
            states[result.rate]["not tested" if not result.tested else result.state] += 1
            alone = (
                result
                if result.tested
                else gate.evaluate_rate(test, chosen, result.rate, n_perm=config.n_perm, n_boot=config.n_boot, seed=0)
            )
            if _case_counted(config, effect_points, result.soup_arm):
                permutation_alone[result.rate] += bool(alone.permutation_passed)
                ahead_alone[result.rate] += bool(alone.ahead_on_all_builds)
                both_alone[result.rate] += bool(alone.permutation_passed and alone.ahead_on_all_builds)
        first = outcome.rates[0]
        x, y = test.arm(first.soup_arm, 50), test.arm(first.pruning_arm, 50)
        agreement += float(np.mean([(x[f] == y[f]).mean() for f in PRIMARY_FAMILIES]))
    any_claim = claims[50]  # 25% is tested only after a pass at 50%, so a claim of any kind is a pass at 50%
    return {
        "scenario": label or ("null" if effect_points == 0.0 else "alternative"),
        "effect_points": effect_points,
        "build_sd": config.build_sd,
        "effect_arm": config.effect_arm,
        "n_sims": n,
        "placeholder_parameters": config.placeholder,
        "claim_at_50": _entry(claims[50], n),
        "claim_at_25_by_the_procedure": _entry(claims[25], n),
        "any_claim": _entry(any_claim, n),
        "at_least_2_points_at_50": _entry(states[50][STATE_AT_LEAST], n),
        "at_least_2_points_at_25_by_the_procedure": _entry(states[25][STATE_AT_LEAST], n),
        "power_at_50": _entry(power[50], n),
        "power_at_25_by_the_procedure": _entry(power[25], n),
        "conditions": {
            str(rate): {
                "permutation_alone": _entry(permutation_alone[rate], n),
                "five_of_five_alone": _entry(ahead_alone[rate], n),
                "both": _entry(both_alone[rate], n),
            }
            for rate in (50, 25)
        },
        "selected_effect_arm": {str(rate): _entry(effect_selected[rate], n) for rate in (50, 25)},
        "selected_soup_arm": {str(rate): dict(sorted(picked[rate].items())) for rate in (50, 25)},
        "states": {
            str(rate): {s: states[rate][s] for s in (STATE_AT_LEAST, STATE_POSITIVE, STATE_NOT_SUPPORTED, "not tested")}
            for rate in (50, 25)
        },
        "mean_agreement_selected_pair_at_50": agreement / n,
    }


def standard_cases() -> list[dict[str, Any]]:
    """The grid asked for in the A0.15 follow-up: no difference at build_sd 0, 1, 2; a true difference of 2 and of 5
    points at build_sd 0.5, 1, 2."""
    cases: list[dict[str, Any]] = [
        {"label": f"null_build_sd_{sd}", "effect_points": 0.0, "build_sd": sd} for sd in (0.0, 1.0, 2.0)
    ]
    cases += [
        {"label": f"alt_{points}pts_build_sd_{sd}", "effect_points": points, "build_sd": sd}
        for points in (2.0, 5.0)
        for sd in (0.5, 1.0, 2.0)
    ]
    return cases


def run_cases(config: SimConfig, cases: list[dict[str, Any]]) -> dict[str, Any]:
    start = time.perf_counter()
    scenarios = [
        run_scenario(replace(config, build_sd=c["build_sd"]), effect_points=c["effect_points"], label=c["label"])
        for c in cases
    ]
    return {"config": config.to_dict(), "scenarios": scenarios, "seconds": time.perf_counter() - start}


def run_grid(config: SimConfig) -> dict[str, Any]:
    """The standard grid, every case with `config.n_sims` studies."""
    return run_cases(config, standard_cases())


def run_report(config: SimConfig) -> dict[str, Any]:
    """Three scenarios and the run time: no difference between any arms; the same with builds of equal quality
    (between-build SD 0); a true difference of `config.effect_points`."""
    return run_cases(
        config,
        [
            {"label": "null", "effect_points": 0.0, "build_sd": config.build_sd},
            {"label": "null_without_build_variance", "effect_points": 0.0, "build_sd": 0.0},
            {"label": "alternative", "effect_points": config.effect_points, "build_sd": config.build_sd},
        ],
    )


# ---- Markdown ------------------------------------------------------------------------------------


def _cell(entry: dict[str, Any]) -> str:
    return f"{100 * entry['rate']:.1f}% (SE {100 * entry['se']:.1f}%)"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def render_markdown(report: dict[str, Any]) -> str:
    config = report["config"]
    scenarios = report["scenarios"]
    lines = ["# Gate simulation (A0.7 Power, A0.15 gate)"]
    if config.get("placeholder", True):
        lines.append(
            "**PLACEHOLDER parameters, not estimates.** The probabilities, correlations and spreads below are not "
            "measured on the study. Replace them with the noise-pilot values and set `placeholder` to false."
        )
    lines.append(
        f"Procedure: selection of one eligible soup arm and one pruning arm per rate on validation, then the gate on "
        f"test: 50% first, 25% only if 50% passes. A rate passes when the one-sided paired permutation test "
        f"({config['n_perm']} permutations, seed 0, alpha 0.05) passes AND the soup arm is ahead of the pruning arm on "
        f"all five builds. Lower bound from {config['n_boot']} bootstrap resamples. "
        f"Items: {json.dumps(config['sizes'])}."
    )
    lines.append(
        f"Parameters: item_corr {config['item_corr']}, build_corr {config['build_corr']}, "
        f"full_prob {json.dumps(config['full_prob'])}, base_prob {json.dumps(config['base_prob'])}, "
        f"simulated soup arms {', '.join(config['soup_arms'])}, pruning arms {', '.join(config['pruning_arms'])}. "
        f"The between-build SD (points of the primary measure) is set per case."
    )
    lines.append(
        "The permutation test is over items, with the five builds fixed (A0.7). It does not model between-build "
        "variation. Cases with between-build SD 0 have builds of equal quality and show each condition at its own "
        "level. With a between-build SD above zero, the permutation test alone can pass between arms of equal expected "
        "quality; the five-of-five condition holds that rate near 1 in 32 (about 3%). Condition columns count the "
        "condition alone for the selected pair (with a true difference, only studies that selected the effect arm); "
        "at 25% they are computed for every study, as if 25% were tested alone."
    )
    n_sims = {s["n_sims"] for s in scenarios}
    lines.append(
        f"{', '.join(str(n) for n in sorted(n_sims))} simulations per case. SE is the Monte Carlo standard error."
    )
    nulls = [s for s in scenarios if s["effect_points"] == 0.0]
    alts = [s for s in scenarios if s["effect_points"] != 0.0]
    if nulls:
        head = [
            "Case",
            "Between-build SD",
            "False positive rate of the whole procedure (claim at 50%)",
            "Permutation test alone, 50%",
            "Five of five alone, 50%",
            "Claim at 25% by the procedure",
            "Permutation test alone, 25%",
            "Five of five alone, 25%",
        ]
        rows = [
            [
                s["scenario"],
                f"{s['build_sd']}",
                _cell(s["any_claim"]),
                _cell(s["conditions"]["50"]["permutation_alone"]),
                _cell(s["conditions"]["50"]["five_of_five_alone"]),
                _cell(s["claim_at_25_by_the_procedure"]),
                _cell(s["conditions"]["25"]["permutation_alone"]),
                _cell(s["conditions"]["25"]["five_of_five_alone"]),
            ]
            for s in nulls
        ]
        lines.append("## No difference between any arms\n\n" + _table(head, rows))
    if alts:
        head = [
            "Case",
            "True difference (points)",
            "Between-build SD",
            "Power at 50% (gate passes, effect arm selected)",
            "Permutation test alone, 50%",
            "Five of five alone, 50%",
            "Power at 25% by the procedure",
            "Permutation test alone, 25%",
            "Five of five alone, 25%",
            "Effect arm selected at 50%",
            "State 'at least 2 points' at 50%",
        ]
        rows = [
            [
                s["scenario"],
                f"{s['effect_points']}",
                f"{s['build_sd']}",
                _cell(s["power_at_50"]),
                _cell(s["conditions"]["50"]["permutation_alone"]),
                _cell(s["conditions"]["50"]["five_of_five_alone"]),
                _cell(s["power_at_25_by_the_procedure"]),
                _cell(s["conditions"]["25"]["permutation_alone"]),
                _cell(s["conditions"]["25"]["five_of_five_alone"]),
                _cell(s["selected_effect_arm"]["50"]),
                _cell(s["at_least_2_points_at_50"]),
            ]
            for s in alts
        ]
        lines.append(
            f"## A true difference for {alts[0]['effect_arm']}\n\n"
            "Power is a pass of the gate with the effect arm selected.\n\n" + _table(head, rows)
        )
    total = sum(s["n_sims"] for s in scenarios)
    lines.append(f"Run time: {report['seconds']:.1f} seconds for {total} simulated studies.")
    return "\n\n".join(lines) + "\n"
