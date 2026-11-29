"""Check of one redirect spec against slow references, on one layer, before any scoring (A0.26 step 2).

    python feasibility/level2/check_spec.py <vendor folder> <calibration folder> <plan file> <redirect.json> <layer>

What is checked, for the layer given:

1. Structure. The spec replaces exactly the removed experts of the plan, each by the extra expert of its group, and no
   kept expert. (`soup_eval.redirect_io.load_redirect_specs` reads the file as the harness does.)
2. The extra experts. Each group of the plan is merged again here with a slow, explicit recipe, in float64, from the
   full-precision vendor tensors, and compared with the stored extra expert (stored in bf16: the tolerance is one unit
   in the last place of bf16, 2^-7 of the value). This file does not import the study's recipes:
   - B-soup4-TIES: `slow_ties`, from the TIES paper (Yadav et al., arXiv 2306.01708, section 3) and the registered
     method of mergekit 0.1.5, `mergekit/merge_methods/generalized_task_arithmetic.py` lines 91 to 145 (`merge_group`)
     and 148 to 172 (`get_mask`), `mergekit/sparsify.py` lines 56 to 78 (`magnitude`): base = mean of the members,
     deltas from the base, the k = max(1, int(trim x numel)) entries of largest magnitude kept per member and per
     tensor, the sign elected by the sign of the sum of the trimmed deltas (an exact zero elects +), the mean of the
     agreeing deltas, scaled, added to the base. The one thing the sources leave open is which entries are kept when
     several have the magnitude of the k-th; mergekit uses `torch.argsort`, which is not stable, and `slow_ties` takes
     the lower flat index. The positions at which this can matter (an entry of the threshold magnitude that one rule
     keeps and the other drops, in any member) are left out of the comparison, and their number is printed.
   - B-soup4-align: `slow_align_average`, from A0.3: the activations `act(gate) x up` of every member on the probe,
     the Pearson correlation between the units of the group's best member (best REAP score) and the units of the
     other member, the Hungarian assignment that maximizes the total correlation
     (`scipy.optimize.linear_sum_assignment`, the standard solver), the gate rows, up rows and down columns of the
     member permuted to that order, the mean.
   - B-soup4 (the arm that has no recipe of its own): the mean.
3. The forward pass. On the first `TOKENS` probe tokens of the layer, the routed output that
   `expert_soup.reference.redirect_reference` gives (the slow reference, one token and one slot at a time, written
   from the vendor code) is compared with the fast float32 path of Level 1 (`feas_level1.fast_redirect_routed`).

Prints one line per check and `PROBLEM ...` for each failure. Exit code 1 when there is a problem.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from expert_soup.build import LayerInputs
from expert_soup.reference import RedirectSpec
from expert_soup.weights import MoEWeights

USAGE = (
    "usage: python feasibility/level2/check_spec.py <vendor folder> <calibration folder> <plan> <redirect.json> <layer>"
)
TOKENS = 48
ASSIGNMENT_GAP = 1e-6  # total correlation: for members without dead units the float32 assignment is optimal to this
BF16_REL = 2.0**-7  # one unit in the last place of bf16, relative to the value
FORWARD_REL = 1e-5  # share of the largest magnitude, as in tests/test_mlx_redirect.py
TIES_PLAN_SETTINGS = {"scale": 1.0, "sign_rule": "mass", "trim": 0.2}


# ---- slow references ---------------------------------------------------------------------------------------------


def slow_ties(members: torch.Tensor, trim: float, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """TIES of one tensor (members stacked on dim 0), float32 as A0.3 says, with the sign elected by mass.

    The arithmetic is done in float32 on purpose. With two members the deltas from the mean are equal and opposite, so
    the elected sign is decided by rounding at every position where both are kept: only the same float32 operations
    give the same sign as mergekit's. Returns the merged tensor and a boolean mask, in the shape of one member, of the
    positions at which the choice among entries of equal magnitude at the k-th place could change the result: an entry
    of the threshold magnitude (when it is not 0) that the tie rule keeps or drops, in any member."""
    stack = members.float()
    base = stack.mean(dim=0)
    kept_deltas = []
    ambiguous = torch.zeros(base.numel(), dtype=torch.bool)
    for member in stack:
        flat = (member - base).reshape(-1)
        k = max(1, int(trim * flat.numel()))
        order = torch.argsort(flat.abs(), descending=True, stable=True)
        mask = torch.zeros(flat.numel(), dtype=torch.bool)
        mask[order[:k]] = True
        threshold = flat.abs()[order[k - 1]]
        at_threshold = flat.abs() == threshold
        # entries of magnitude 0 are no matter of choice: a zero delta has no sign and enters no sum
        if threshold > 0 and int(at_threshold.sum()) > int((at_threshold & mask).sum()):
            ambiguous |= at_threshold
        kept_deltas.append((flat * mask).reshape(base.shape))
    deltas = torch.stack(kept_deltas)
    elected = torch.where(deltas.sum(dim=0) >= 0, 1.0, -1.0)
    agree = (torch.sign(deltas) == elected).float()
    divisor = agree.sum(dim=0)
    divisor[divisor == 0] = 1
    merged = base + scale * (deltas * agree).sum(dim=0) / divisor
    return merged, ambiguous.reshape(base.shape)


def _pearson(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Correlation over the rows (probe tokens) of every unit of `a` with every unit of `b`; 0 where a unit has no
    variance. Written here from the definition of the Pearson coefficient."""
    a, b = a - a.mean(dim=0), b - b.mean(dim=0)
    norms = a.norm(dim=0)[:, None] * b.norm(dim=0)[None, :]
    return torch.where(
        norms > 0, (a.T @ b) / torch.where(norms > 0, norms, torch.ones_like(norms)), torch.zeros_like(norms)
    )


def _activations(x: torch.Tensor, gate_up: torch.Tensor) -> torch.Tensor:
    width = gate_up.shape[0] // 2
    return torch.nn.functional.silu(x @ gate_up[:width].T) * (x @ gate_up[width:].T)


def _dead_units(acts: torch.Tensor) -> int:
    """Units whose activations have no variance on the probe, as the correlation sees them (centered norm 0)."""
    return int(((acts - acts.mean(dim=0)).norm(dim=0) == 0).sum())


def slow_align_average(
    gate_up: torch.Tensor, down: torch.Tensor, probe: torch.Tensor, reference: int
) -> tuple[torch.Tensor, torch.Tensor, int, dict[str, float | int]]:
    """Alignment of A0.3 and the mean, in float32 as A0.3 says.

    Every member's units are matched to those of member `reference` by the assignment that maximizes the total Pearson
    correlation of the activations on the probe (`scipy.optimize.linear_sum_assignment`), the gate rows, the up rows
    and the down columns of the member are put in that order, and the members are averaged.

    The assignment is computed from float32 correlations, as A0.3 says, so that the merged weights can be compared with
    the stored ones bit for bit. In float32 the activation of a unit can underflow to exactly 0 (a gate far below 0)
    and the unit then has no variance: its correlations are all 0 and the assignment among such units is arbitrary,
    while float64 still sees them. The float64 computation is kept as a diagnostic. Returns the merged gate_up and
    down, the number of units moved, and `info`: `shortfall`, the largest amount by which the total correlation of a
    member's float32 assignment, measured on float64 correlations, falls short of the float64 optimum; `unexplained`,
    the same for the members that have no unit without variance in float32 (it must be 0 for them); `dead_units`, the
    number of units without variance in float32 over the reference and the members; `members_with_dead_units`."""
    x32, x64 = probe.float(), probe.double()
    width = down.shape[2]
    ref32, ref64 = _activations(x32, gate_up[reference].float()), _activations(x64, gate_up[reference].double())
    dead_reference = _dead_units(ref32)
    aligned_gu, aligned_dn, moved = [], [], 0
    info: dict[str, float | int] = {"shortfall": 0.0, "unexplained": 0.0, "dead_units": dead_reference}
    info["members_with_dead_units"] = 0
    rows = np.arange(width)
    for j in range(gate_up.shape[0]):
        if j == reference:
            aligned_gu.append(gate_up[j].float())
            aligned_dn.append(down[j].float())
            continue
        act32 = _activations(x32, gate_up[j].float())
        perm = linear_sum_assignment(_pearson(ref32, act32).double().numpy(), maximize=True)[1]
        corr64 = _pearson(ref64, _activations(x64, gate_up[j].double())).numpy()
        best = linear_sum_assignment(corr64, maximize=True)[1]
        gap = float(corr64[rows, best].sum() - corr64[rows, perm].sum())
        dead = _dead_units(act32)
        info["shortfall"] = max(info["shortfall"], gap)
        info["dead_units"] += dead
        info["members_with_dead_units"] += dead > 0
        if dead == 0 and dead_reference == 0:
            info["unexplained"] = max(info["unexplained"], gap)
        moved += int((perm != rows).sum())
        order = torch.as_tensor(perm, dtype=torch.long)
        aligned_gu.append(torch.cat([gate_up[j][:width][order], gate_up[j][width:][order]]).float())
        aligned_dn.append(down[j][:, order].float())
    return torch.stack(aligned_gu).mean(dim=0), torch.stack(aligned_dn).mean(dim=0), moved, info


# ---- the check ---------------------------------------------------------------------------------------------------


def _relative_gap(stored: torch.Tensor, expected: torch.Tensor, ignore: torch.Tensor | None = None) -> int:
    """The number of entries of `stored` farther from `expected` than one unit in the last place of bf16 (2^-7 of the
    value), leaving out the positions in `ignore`."""
    s, e = stored.double().reshape(-1), expected.double().reshape(-1)
    over = (s - e).abs() > BF16_REL * e.abs() + 1e-30
    if ignore is not None:
        over &= ~ignore.reshape(-1)
    return int(over.sum())


def check_layer(
    vendor_dir: str | Path,
    calibration_dir: str | Path,
    plan_path: str | Path,
    spec_path: str | Path,
    layer: int,
    tokens: int = TOKENS,
) -> tuple[list[str], list[str]]:
    """The problems and the report lines of one layer of one spec, read from the files of the run."""
    from expert_soup.assemble import VendorFolder
    from expert_soup.calibrate import CalibrationFolder
    from soup_eval.redirect_io import load_redirect_specs

    plan = {p["layer"]: p for p in json.loads(Path(plan_path).read_text())["layers"]}[layer]
    spec = load_redirect_specs(Path(spec_path))[layer]
    w = VendorFolder(vendor_dir).layer(layer)
    inputs = CalibrationFolder(calibration_dir, draw=1).layer_inputs(layer)
    return check_objects(w, inputs, plan, spec, layer, tokens)


def check_objects(
    w: MoEWeights, inputs: LayerInputs, plan: dict, spec: RedirectSpec, layer: int, tokens: int = TOKENS
) -> tuple[list[str], list[str]]:
    """The checks of the module text on a layer already in memory: `plan` is one layer of a plan file as a dict."""
    from expert_soup.feas_level1 import fast_redirect_routed, full_pass
    from expert_soup.reference import redirect_reference

    problems: list[str] = []
    report: list[str] = []
    arm = plan["arm"]
    where = f"{arm} layer {layer}"

    # 1. structure
    removed = set(plan["removed"])
    if set(spec.replacements) != removed:
        problems.append(f"{where}: the spec replaces {len(spec.replacements)} experts, the plan removes {len(removed)}")
    for g, group in enumerate(plan["groups"]):
        for member in group:
            rep = spec.replacements.get(member)
            if rep is None or rep.kind != "extra" or rep.index != g:
                problems.append(f"{where}: removed expert {member} of group {g} is answered by {rep}")
    if spec.extra_gate_up is None or spec.extra_gate_up.shape[0] != len(plan["groups"]):
        problems.append(f"{where}: the spec holds the wrong number of extra experts")
    report.append(f"{where}: structure: {len(spec.replacements)} replaced experts, {len(plan['groups'])} extra experts")
    if problems:
        return problems, report

    # 2. the extra experts against the slow recipe
    for g, group in enumerate(plan["groups"]):
        index = torch.tensor(group, dtype=torch.long)
        gate_up, down = w.gate_up_proj[index], w.down_proj[index]
        note = ""
        ignore: dict[str, torch.Tensor | None] = {"gate_up": None, "down": None}
        if arm == "B-soup4-TIES":
            if plan["settings"] != TIES_PLAN_SETTINGS:
                problems.append(f"{where}: TIES settings {plan['settings']}, A0.26 says {TIES_PLAN_SETTINGS}")
            expected_gu, ignore["gate_up"] = slow_ties(gate_up, 0.2, 1.0)
            expected_dn, ignore["down"] = slow_ties(down, 0.2, 1.0)
        elif arm == "B-soup4-align":
            best = int(inputs.reap[index].argmax())  # the first position on a tie of float64 scores
            expected_gu, expected_dn, moved, info = slow_align_average(gate_up, down, inputs.probe, best)
            note = (
                f", reference member {group[best]}, units moved {moved}, units without variance in float32: "
                f"{info['dead_units']} (in {info['members_with_dead_units']} members), assignment shortfall against "
                f"the float64 optimum {info['shortfall']:.1e} (members without such units: {info['unexplained']:.1e})"
            )
            if info["unexplained"] > ASSIGNMENT_GAP:
                problems.append(
                    f"{where}: group {g}: the float32 assignment falls short of the float64 optimum "
                    f"by {info['unexplained']:.3e} for a member that has no unit without variance"
                )
        elif arm == "B-soup4":
            expected_gu, expected_dn = gate_up.double().mean(dim=0), down.double().mean(dim=0)
        else:
            problems.append(f"{where}: no slow reference for arm {arm}")
            return problems, report
        for name, stored, expected in (
            ("gate_up", spec.extra_gate_up[g], expected_gu),
            ("down", spec.extra_down[g], expected_dn),
        ):
            left_out = ignore[name]
            over = _relative_gap(stored, expected, left_out)
            if left_out is not None:
                note = f", {int(left_out.sum())} of {left_out.numel()} positions open to the tie rule, left out"
            report.append(f"{where}: group {g} ({len(group)} members) {name}: {over} entries beyond bf16{note}")
            if over:
                problems.append(
                    f"{where}: group {g} {name}: {over} entries differ from the slow {arm} by more than bf16"
                )

    # 3. the forward pass
    hidden = inputs.probe[:tokens].float()
    slow = redirect_reference(hidden, w, spec).routed
    fast = fast_redirect_routed(hidden, full_pass(hidden, w), w, spec)
    gap = float((slow - fast).abs().max())
    limit = FORWARD_REL * float(slow.abs().max())
    report.append(f"{where}: forward on {tokens} probe tokens: largest gap {gap:.3e}, limit {limit:.3e}")
    if not gap <= limit:
        problems.append(
            f"{where}: the fast redirect path differs from the slow reference by {gap:.3e} (limit {limit:.3e})"
        )
    return problems, report


def main(argv: list[str]) -> int:
    if len(argv) != 5 or not argv[4].isdigit():
        print(USAGE, file=sys.stderr)
        return 2
    problems, report = check_layer(argv[0], argv[1], argv[2], argv[3], int(argv[4]))
    for line in report:
        print(line)
    for line in problems:
        print("PROBLEM", line)
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
