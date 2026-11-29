"""Serializable per-layer plan of the study: which experts stay, which go, how the removed ones are grouped.

A plan is data. It names the arm of amendment A0.2, the kept set, the removed set, the groups of removed experts,
the recipe with its settings and the seed. `LayerPlan` validates itself on construction, so a plan that exists is
a plan that `build.py` can execute. The statistics that a build also needs (selection counts, REAP scores,
probe) are inputs of the build and live in the HOPE statistics file, not in the plan.

Conventions that make the JSON canonical: expert ids and group members are sorted ascending, groups are ordered by
their smallest member, keys are sorted.

Two arms exist for the design role only (amendment A0.26, the closing round of the feasibility look): B-soup4-TIES and
B-soup4-align. They are not arms of the study ("the two new arms do not enter A0.2"), so `ARM_SPECS`, `ARMS`,
`FAMILY_A_ARMS` and `FAMILY_B_ARMS` do not list them; `DESIGN_ONLY_ARM_SPECS` does, and `spec_of` looks an arm up in
both. The harness refuses them outside the design role (`soup_eval.schema.check_cell`).

Slot order of a stock-format build, fixed here because the router rows depend on it: kept originals in ascending
id, then one new expert per group in group order.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

FORMAT_VERSION = 1

NO_GROUPS = "none"  # no group: pruning arms, B-zero, B-const
FIXED_GROUPS = "fixed"  # `n_groups` groups that cover the removed set
ANCHORED_GROUPS = "anchored"  # M-fold: one group per anchor (a kept expert), groups cover the removed set
ALL_GROUPS = "all"  # B-cluster: `target_experts` groups that cover every expert, no kept set

SIGN_RULES = ("mass", "count")
TIES_SETTINGS = ("trim", "scale", "sign_rule")


class PlanError(ValueError):
    """A plan that cannot be executed or that contradicts amendment A0.2."""


@dataclass(frozen=True)
class ArmSpec:
    """What an arm of A0.2 requires of its plan."""

    family: str  # "A" stock format, "B" redirect format
    group_mode: str
    n_groups: int  # for FIXED_GROUPS
    recipe: str
    seed_required: bool = False

    @property
    def new_experts(self) -> int:
        """Experts that replace kept originals in a stock build: one per group, none for fold."""
        return self.n_groups if self.family == "A" and self.group_mode == FIXED_GROUPS else 0


def _spec(family: str, mode: str, n: int, recipe: str, seed: bool = False) -> ArmSpec:
    return ArmSpec(family, mode, n, recipe, seed)


_STOCK_SOUP_RECIPES = {"avg": "avg", "rep": "rep"}
ARM_SPECS: dict[str, ArmSpec] = {
    "P-random": _spec("A", NO_GROUPS, 0, "none", seed=True),
    "P-freq": _spec("A", NO_GROUPS, 0, "none"),
    "P-REAP": _spec("A", NO_GROUPS, 0, "none"),
    "P-HOPE": _spec("A", NO_GROUPS, 0, "none"),
    "M-fold": _spec("A", ANCHORED_GROUPS, 0, "fold_avg"),
    "S1-avg": _spec("A", FIXED_GROUPS, 1, "avg"),
    "S1-rep": _spec("A", FIXED_GROUPS, 1, "rep"),
    "S4-avg": _spec("A", FIXED_GROUPS, 4, "avg"),
    "S4-rep": _spec("A", FIXED_GROUPS, 4, "rep"),
    "S4-rand": _spec("A", FIXED_GROUPS, 4, "avg", seed=True),
    "S4-sal": _spec("A", FIXED_GROUPS, 4, "avg_reap"),
    "S4-align": _spec("A", FIXED_GROUPS, 4, "align_avg"),
    "S4-TIES": _spec("A", FIXED_GROUPS, 4, "ties"),
    "B-zero": _spec("B", NO_GROUPS, 0, "none"),
    "B-const": _spec("B", NO_GROUPS, 0, "const"),
    "B-rep4": _spec("B", FIXED_GROUPS, 4, "rep"),
    "B-soup1": _spec("B", FIXED_GROUPS, 1, "avg"),
    "B-soup4": _spec("B", FIXED_GROUPS, 4, "avg"),
    "B-cluster": _spec("B", ALL_GROUPS, 0, "avg"),
}
FAMILY_A_ARMS = tuple(a for a, s in ARM_SPECS.items() if s.family == "A")
FAMILY_B_ARMS = tuple(a for a, s in ARM_SPECS.items() if s.family == "B")
ARMS = tuple(ARM_SPECS)

# A0.26: the same kept set and the same four groups as B-soup4, only the recipe differs. Design role only.
DESIGN_ONLY_ARM_SPECS: dict[str, ArmSpec] = {
    "B-soup4-TIES": _spec("B", FIXED_GROUPS, 4, "ties"),
    "B-soup4-align": _spec("B", FIXED_GROUPS, 4, "align_avg"),
}
DESIGN_ONLY_ARMS = tuple(DESIGN_ONLY_ARM_SPECS)

# A0.33: one more arm on Gemma 4, design role only: the kept set, the new row and the gate rule of S1-avg, the new
# expert has all weights zero. Not an arm of A0.2 and not a family B arm of A0.26, so `DESIGN_ONLY_ARMS` omits it.
GEMMA_DESIGN_ONLY_ARM_SPECS: dict[str, ArmSpec] = {"S1-zero": _spec("A", FIXED_GROUPS, 1, "zero")}
GEMMA_DESIGN_ONLY_ARMS = tuple(GEMMA_DESIGN_ONLY_ARM_SPECS)
_ALL_SPECS: dict[str, ArmSpec] = {**ARM_SPECS, **DESIGN_ONLY_ARM_SPECS, **GEMMA_DESIGN_ONLY_ARM_SPECS}


def spec_of(arm: str) -> ArmSpec:
    """The spec of an arm of A0.2, of a design-only arm of A0.26 or of the Gemma arm of A0.33; `PlanError` otherwise."""
    if arm not in _ALL_SPECS:
        raise PlanError(f"unknown arm {arm!r}")
    return _ALL_SPECS[arm]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PlanError(message)


def _check_ids(name: str, ids: Sequence[int], num_experts: int) -> None:
    _require(
        all(isinstance(i, int) and not isinstance(i, bool) for i in ids),
        f"{name}: ids must be integers",
    )
    _require(all(0 <= i < num_experts for i in ids), f"{name}: id out of range 0..{num_experts - 1}")
    _require(list(ids) == sorted(set(ids)), f"{name} must be sorted and distinct")


def _check_settings(recipe: str, settings: Mapping[str, Any]) -> None:
    if recipe != "ties":
        _require(not settings, f"settings must be empty for recipe {recipe!r}")
        return
    _require(set(settings) == set(TIES_SETTINGS), f"settings of ties must be exactly {TIES_SETTINGS}")
    trim, scale = settings["trim"], settings["scale"]
    _require(
        isinstance(trim, int | float) and 0 < trim <= 1,
        "trim is the kept fraction and must be in (0, 1]",
    )
    _require(isinstance(scale, int | float) and scale > 0, "scale must be positive")
    _require(settings["sign_rule"] in SIGN_RULES, f"sign_rule must be one of {SIGN_RULES}")


@dataclass(frozen=True)
class LayerPlan:
    """Plan of one layer. Validated on construction; raises PlanError."""

    layer: int
    arm: str
    num_experts: int
    target_experts: int
    kept: tuple[int, ...]
    removed: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...]
    anchors: tuple[int, ...]
    recipe: str
    settings: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None

    def __post_init__(self) -> None:
        spec = spec_of(self.arm)
        _require(isinstance(self.layer, int) and self.layer >= 0, "layer must be a non-negative integer")
        e = self.num_experts
        _require(isinstance(e, int) and e > 0, "num_experts must be a positive integer")
        _require(
            isinstance(self.target_experts, int) and 0 < self.target_experts <= e,
            "target_experts must be in 1..num_experts",
        )
        object.__setattr__(self, "kept", tuple(self.kept))
        object.__setattr__(self, "removed", tuple(self.removed))
        object.__setattr__(self, "groups", tuple(tuple(g) for g in self.groups))
        object.__setattr__(self, "anchors", tuple(self.anchors))
        object.__setattr__(self, "settings", dict(self.settings))
        _check_ids("kept", self.kept, e)
        _check_ids("removed", self.removed, e)
        _require(not set(self.kept) & set(self.removed), "kept and removed overlap")
        _require(len(self.kept) + len(self.removed) == e, "kept and removed must partition all experts")
        self._check_sizes(spec)
        self._check_groups(spec)
        _require(self.recipe == spec.recipe, f"recipe {self.recipe!r} does not belong to arm {self.arm}")
        _check_settings(self.recipe, self.settings)
        if spec.seed_required:
            _require(
                isinstance(self.seed, int) and not isinstance(self.seed, bool),
                f"arm {self.arm} needs an integer seed",
            )

    @property
    def family(self) -> str:
        return spec_of(self.arm).family

    @property
    def new_experts(self) -> int:
        """Number of new experts a stock build adds after the kept originals."""
        return spec_of(self.arm).new_experts

    def _check_sizes(self, spec: ArmSpec) -> None:
        expected_kept = 0 if spec.group_mode == ALL_GROUPS else self.target_experts - spec.new_experts
        _require(
            len(self.kept) == expected_kept,
            f"arm {self.arm}: kept has {len(self.kept)} experts, expected {expected_kept}",
        )

    def _check_groups(self, spec: ArmSpec) -> None:
        groups = self.groups
        if spec.group_mode == NO_GROUPS:
            _require(not groups, f"arm {self.arm} takes no groups")
        _require(spec.group_mode == ANCHORED_GROUPS or not self.anchors, "anchors belong to M-fold only")
        if spec.group_mode == FIXED_GROUPS:
            _require(
                len(groups) == spec.n_groups,
                f"arm {self.arm} needs {spec.n_groups} {'group' if spec.n_groups == 1 else 'groups'}",
            )
        if spec.group_mode == ALL_GROUPS:
            _require(
                len(groups) == self.target_experts,
                f"arm {self.arm} needs {self.target_experts} groups",
            )
        if spec.group_mode == ANCHORED_GROUPS:
            _require(len(self.anchors) == len(groups), "anchors and groups must have the same length")
            _check_ids("anchors", sorted(set(self.anchors)), self.num_experts)
            _require(len(set(self.anchors)) == len(self.anchors), "anchors must be distinct")
            _require(set(self.anchors) <= set(self.kept), "every anchor must be a kept expert")
        if spec.group_mode == NO_GROUPS:
            return
        _require(all(groups), "a group is empty")
        for g in groups:
            _check_ids("group", g, self.num_experts)
        members = [m for g in groups for m in g]
        _require(len(members) == len(set(members)), "groups must be disjoint")
        _require(set(members) <= set(self.removed), "a group member is not removed")
        _require(set(members) == set(self.removed), "every removed expert must be in exactly one group")
        _require(
            [g[0] for g in groups] == sorted(g[0] for g in groups),
            "groups must be in order of their smallest member",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchors": list(self.anchors),
            "arm": self.arm,
            "groups": [list(g) for g in self.groups],
            "kept": list(self.kept),
            "layer": self.layer,
            "num_experts": self.num_experts,
            "recipe": self.recipe,
            "removed": list(self.removed),
            "seed": self.seed,
            "settings": dict(sorted(self.settings.items())),
            "target_experts": self.target_experts,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LayerPlan:
        keys = {
            "anchors", "arm", "groups", "kept", "layer", "num_experts", "recipe", "removed", "seed",
            "settings", "target_experts",
        }  # fmt: skip
        _require(set(data) == keys, f"plan keys must be exactly {sorted(keys)}")
        return cls(
            layer=data["layer"],
            arm=data["arm"],
            num_experts=data["num_experts"],
            target_experts=data["target_experts"],
            kept=tuple(data["kept"]),
            removed=tuple(data["removed"]),
            groups=tuple(tuple(g) for g in data["groups"]),
            anchors=tuple(data["anchors"]),
            recipe=data["recipe"],
            settings=dict(data["settings"]),
            seed=data["seed"],
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, text: str) -> LayerPlan:
        return cls.from_dict(json.loads(text))


def _check_model_plan(plans: Sequence[LayerPlan]) -> None:
    layers = [p.layer for p in plans]
    _require(len(layers) == len(set(layers)), "duplicate layer in the plan")
    for field_name in ("arm", "num_experts", "target_experts"):
        values = {getattr(p, field_name) for p in plans}
        _require(
            len(values) <= 1,
            f"{field_name} must be the same in every layer, found {sorted(map(str, values))}",
        )


def plans_to_json(plans: Sequence[LayerPlan]) -> str:
    """JSON of the plan of a whole model. Every layer has the same arm, expert count and target (invariant I3)."""
    _check_model_plan(plans)
    return json.dumps({"format": FORMAT_VERSION, "layers": [p.to_dict() for p in plans]}, sort_keys=True, indent=2)


def plans_from_json(text: str) -> list[LayerPlan]:
    data = json.loads(text)
    _require(data.get("format") == FORMAT_VERSION, f"unsupported plan format {data.get('format')!r}")
    plans = [LayerPlan.from_dict(d) for d in data["layers"]]
    _check_model_plan(plans)
    return plans
