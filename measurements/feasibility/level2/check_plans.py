"""Second check of the Level 2 plans, written without importing the study's code (A0.21, A0.24).

Reads only `layer_stats.D1.safetensors` and the plan files, with numpy, safetensors and json. For each layer it
recomputes the REAP score (gate_norm_sums / selection count, 0 for an expert never selected, as in the docstring of
`stats.LayerStats.reap_scores`) and the kept set (best score first, the lower expert index wins a tie, A0.13), and
compares it with the plan: the kept set, the removed set, and the groups (their number, that they partition the
removed set, that each is sorted, that they are ordered by smallest member). Plans of one family of arms must keep the
same set (P-REAP, B-zero, B-const, B-soup1, B-soup4, B-soup4-TIES and B-soup4-align at one rate), and the kept set at
75% must lie inside the one at 50%. The groups themselves come from the probe similarity and cannot be recomputed
here; only their shape is checked. A0.26: B-soup4-TIES and B-soup4-align must have, in all 40 layers and at each rate,
the same four groups as B-soup4 (the plans are made by separate runs, so the check is on the files), the recipe of
their arm and its settings (TIES: trim 0.2, scale 1.0, sign by mass; the alignment: none), and the rate, draw and
number of layers of the provenance block.

    python feasibility/level2/check_plans.py <calibration folder> <plans folder>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

# plan name -> (experts kept in every layer, number of groups of removed experts)
PLANS = {
    "P-REAP.r50": (128, 0),
    "B-zero.r50": (128, 0),
    "B-const.r50": (128, 0),
    "S1-avg.r50": (127, 1),
    "S1-rep.r50": (127, 1),
    "S4-avg.r50": (124, 4),
    "B-soup1.r50": (128, 1),
    "B-soup4.r50": (128, 4),
    "P-REAP.r75": (64, 0),
    "B-zero.r75": (64, 0),
    "B-soup4.r75": (64, 4),
    "B-soup4-TIES.r50": (128, 4),
    "B-soup4-align.r50": (128, 4),
    "B-soup4-TIES.r75": (64, 4),
    "B-soup4-align.r75": (64, 4),
}
RECIPES = {  # plan name prefix -> (recipe, settings) of every layer (A0.3, A0.13, A0.26)
    "B-soup4-TIES": ("ties", {"scale": 1.0, "sign_rule": "mass", "trim": 0.2}),
    "B-soup4-align": ("align_avg", {}),
    "B-soup4": ("avg", {}),
}
SAME_GROUPS = (
    ("B-soup4.r50", ("B-soup4-TIES.r50", "B-soup4-align.r50")),
    ("B-soup4.r75", ("B-soup4-TIES.r75", "B-soup4-align.r75")),
)
SAME_KEPT = (
    (
        "P-REAP.r50",
        ("B-zero.r50", "B-const.r50", "B-soup1.r50", "B-soup4.r50", "B-soup4-TIES.r50", "B-soup4-align.r50"),
    ),
    ("P-REAP.r75", ("B-zero.r75", "B-soup4.r75", "B-soup4-TIES.r75", "B-soup4-align.r75")),
)
EXPERTS = 256


def best(reap: np.ndarray, n: int) -> list[int]:
    order = sorted(range(len(reap)), key=lambda e: (-reap[e], e))
    return sorted(order[:n])


def kept_sets(plan: dict) -> list[list[int]]:
    return [p["kept"] for p in plan["layers"]]


def group_sets(plan: dict) -> list[list[list[int]]]:
    return [p["groups"] for p in plan["layers"]]


def main(calibration: Path, plans: Path) -> int:
    problems: list[str] = []
    loaded = {name: json.loads((plans / f"{name}.D1.plan.json").read_text()) for name in PLANS}
    with safe_open(str(calibration / "layer_stats.D1.safetensors"), framework="numpy") as handle:
        for name, plan in loaded.items():
            n_kept, n_groups = PLANS[name]
            if [p["layer"] for p in plan["layers"]] != list(range(40)):
                problems.append(f"{name}: layers are {[p['layer'] for p in plan['layers']]}")
                continue
            for p in plan["layers"]:
                layer = p["layer"]
                counts = np.diagonal(handle.get_tensor(f"layer{layer}.coselect_counts")).astype(np.float64)
                gnorm = handle.get_tensor(f"layer{layer}.gate_norm_sums").astype(np.float64)
                reap = np.divide(gnorm, counts, out=np.zeros_like(gnorm), where=counts > 0)
                want = best(reap, n_kept)
                where = f"{name} layer {layer}"
                if p["kept"] != want:
                    problems.append(f"{where}: kept differs from the best {n_kept} by REAP score")
                removed = sorted(set(range(EXPERTS)) - set(want))
                if p["removed"] != removed:
                    problems.append(f"{where}: removed is not the complement of the kept set")
                groups = p["groups"]
                if len(groups) != n_groups:
                    problems.append(f"{where}: {len(groups)} groups, expected {n_groups}")
                if n_groups:
                    if sorted(e for g in groups for e in g) != removed:
                        problems.append(f"{where}: the groups are not a partition of the removed experts")
                    if any(not g or g != sorted(g) for g in groups):
                        problems.append(f"{where}: a group is empty or not sorted")
                    if [g[0] for g in groups] != sorted(g[0] for g in groups):
                        problems.append(f"{where}: groups are not ordered by smallest member")
    for lead, others in SAME_KEPT:
        for other in others:
            if kept_sets(loaded[other]) != kept_sets(loaded[lead]):
                problems.append(f"{other}: kept set differs from {lead}")
    for lead, others in SAME_GROUPS:
        for other in others:
            if group_sets(loaded[other]) != group_sets(loaded[lead]):
                problems.append(f"{other}: the groups differ from {lead}")
    for name, plan in loaded.items():
        prefix = name.rsplit(".", 1)[0]
        if prefix in RECIPES:
            recipe, settings = RECIPES[prefix]
            for p in plan["layers"]:
                if p["arm"] != prefix or p["recipe"] != recipe or p["settings"] != settings:
                    problems.append(f"{name} layer {p['layer']}: arm, recipe or settings differ from {prefix}")
        rate = int(name.rsplit(".r", 1)[1])
        prov = plan.get("provenance", {})
        if prov.get("rate_percent") != rate or prov.get("draw") != 1 or prov.get("layers") != list(range(40)):
            problems.append(f"{name}: provenance rate {prov.get('rate_percent')}, draw {prov.get('draw')}")
    for small, large in (("P-REAP.r75", "P-REAP.r50"), ("S4-avg.r50", "P-REAP.r50"), ("S1-avg.r50", "P-REAP.r50")):
        for a, b in zip(kept_sets(loaded[small]), kept_sets(loaded[large]), strict=True):
            if not set(a) <= set(b):
                problems.append(f"{small}: a kept set is not inside the kept set of {large}")
                break
    for line in problems:
        print("PROBLEM", line)
    print(f"{len(problems)} problem(s); {len(PLANS)} plans; 40 layers each")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
