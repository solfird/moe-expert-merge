"""The plan of a whole model for one arm of A0.2 (amendment A0.18): `python -m expert_soup.make_plan`.

Inputs: the full-precision vendor folder (read lazily, one layer at a time, and only for the arms that need expert
weights), the statistics and the shared probe of one calibration draw (the folder `calibrate.py` writes), the arm, the
rate (25 or 50 percent of the experts removed, the same count in every layer; 75 for the Level 2 feasibility look of
A0.24, where the harness accepts it for the design role only) and the draw number. Output: one JSON
file that `plans_from_json` reads (`assemble.py`, `redirect_writer.py`, the harness's `--plan`), with a `provenance`
object beside the layers.

What each arm takes (the rules are those of `select.plan_layer` and A0.2, A0.3, A0.13):
- kept set: P-random a seeded random draw; P-freq the most selected; P-HOPE the prune set of `hope solve` (the JSON
  `{"<moe_layer_index>": [expert ids to prune]}`, checked like `hope prune` checks it, and against the rate); every
  other arm the best REAP scores, N-1 or N-4 of them for the stock soups;
- groups: the removed experts as one group (S1-*, B-soup1) or four groups by average linkage on the probe similarity
  (S4-avg, S4-rep, S4-sal, S4-align, S4-TIES, B-rep4, B-soup4), random groups for S4-rand, each removed expert folded
  into its nearest kept expert for M-fold; none for the pruning arms, B-zero and B-const;
- similarity (A0.3, A0.18): every expert of the layer runs on the probe hidden states of the calibration run, with
  the full-precision vendor weights, in float32, and the cosines of the outputs are averaged over the tokens;
- seeds: the draw number, for P-random and S4-rand;
- S4-TIES settings: trim 0.2, scale 1, sign by mass (A0.3, A0.13); `--ties-trim` changes the trim (the two other
  trims of A0.3 are tried on design items).
B-cluster is refused: it is on hold in A0.18.

Two design-only arms (A0.26, the closing round of the feasibility look), B-soup4-TIES and B-soup4-align: the kept set
and the four groups of B-soup4 at the same rate, the recipe of the arm (TIES with the settings above, or the alignment
of A0.3). They are not arms of the study; the harness refuses them outside the design role.

A stock soup whose group was never selected on the calibration tokens has no router row direction (A0.13: no
fallback, the build stops). The plan stops first, with the layer and the group named.

The plan file records, under `provenance`: the arm, family, rate, number of experts removed and left, draw, seed,
TIES settings, the SHA-256 of the calibration run's meta file (which holds the hashes of its other files), the vendor
revision (`--vendor-revision`, or the commit in a `snapshots/<commit>` path; never guessed), the SHA-256 of the
vendor config and index, the SHA-256 of the HOPE prune set, how the similarity was computed, and the choices below.
It holds no path and no time: two runs give the same bytes. It is written to a temporary file and linked to the final
name, which fails if the name exists.

Choices the protocol does not fix (also in the file): the vendor revision is given or read from a snapshot path; the
number of removed experts must be a whole number (no rounding rule exists); the plan stops on a group that was never
selected instead of leaving it to the build; the `reap` scores are float64 (the type of the sums, as in the
assembler); the P-random seed is the draw number, as the coordinator's instruction for the random arms says.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from expert_soup.assemble import AssembleError, VendorFolder
from expert_soup.build import LayerInputs
from expert_soup.calibrate import CalibrationError, CalibrationFolder
from expert_soup.plan import (
    ANCHORED_GROUPS,
    ARMS,
    DESIGN_ONLY_ARMS,
    FIXED_GROUPS,
    LayerPlan,
    PlanError,
    plans_to_json,
    spec_of,
)
from expert_soup.select import kept_from_pruned, plan_layer
from expert_soup.stats import probe_similarity
from expert_soup.weights import MoEWeights

RATES = (25, 50, 75)  # 75: the feasibility look of A0.24; the harness refuses it outside the design role
DEFAULT_TIES = {"trim": 0.2, "scale": 1.0, "sign_rule": "mass"}  # A0.3 (trim 20%, scale 1), A0.13 (sign by mass)
PROVENANCE_VERSION = 1

CHOICES = (
    "the number of removed experts is rate x experts / 100 and must be a whole number",
    "the vendor revision is given or read from a snapshots/<commit> path",
    "a stock soup whose group was never selected stops the plan, not only the build (A0.13)",
    "reap scores are float64",
    "the seed of P-random and S4-rand is the draw number",
)

ESTIMATE = (
    "Estimate, reasoned and not measured. Memory: the arms that group or fold experts by similarity (M-fold, S4-avg, "
    "S4-rep, S4-sal, S4-align, S4-TIES, B-rep4, B-soup4) read one vendor layer at a time: gate_up and down in bf16 = "
    "256 x 3 x 2048 x 512 x 2 B = 1.5 GiB, plus the similarity buffers = the outputs of 256 experts on 256 probe "
    "tokens in float32, 256 x 256 x 2048 x 4 B = 0.5 GiB, about four copies alive at once = 2.0 GiB, plus 0.5 GiB of "
    "libraries: about 4 GiB at the peak. The other arms read no expert tensor and need under 1 GiB (the statistics of "
    "one layer, 5 MB, and its probe, 16.8 MB). Disk: the plan file, 40 layers x about 4 KB = about 0.2 MB. Work: "
    "the similarity is 256 experts x 2,048 tokens x (2 x 2048 x 1024 + 2 x 512 x 2048) FLOPs = 3.3e12 per layer, "
    "1.3e14 for 40 layers."
)


class MakePlanError(ValueError):
    """A request, an input file or a statistic that no plan can be made from. The message names the item."""


# ---- rates, similarity, vendor revision -------------------------------------------------------------------------


def removed_per_layer(num_experts: int, rate: int) -> int:
    """Experts removed in every layer at `rate` percent; a count that is not a whole number is refused."""
    if rate not in RATES:
        raise MakePlanError(f"the rate must be 25, 50 or 75 percent, got {rate}")
    removed, rest = divmod(num_experts * rate, 100)
    if rest:
        raise MakePlanError(f"{rate}% of {num_experts} experts is not a whole number of experts")
    return removed


def layer_similarity(w: MoEWeights, probe: torch.Tensor) -> torch.Tensor:
    """A0.3: every expert of the layer on the shared probe, cosine of the outputs averaged over the tokens, (E, E).

    The expert weights are those of the vendor folder, cast to float32 expert by expert; the probe is the float32
    hidden states of the calibration run."""
    return probe_similarity(probe, w.gate_up_proj, w.down_proj, w.act_fn)


def needs_similarity(arm: str) -> bool:
    spec = spec_of(arm)
    return spec.group_mode == ANCHORED_GROUPS or (
        spec.group_mode == FIXED_GROUPS and spec.n_groups > 1 and not spec.seed_required
    )


_SNAPSHOT = re.compile(r"[0-9a-f]{40}")


def vendor_revision(vendor_dir: str | Path, given: str | None) -> str:
    """The revision of the vendor weights: the one given, or the commit of a `.../snapshots/<commit>` path."""
    if given:
        return given
    parts = Path(vendor_dir).absolute().parts
    for i, part in enumerate(parts[:-1]):
        if part == "snapshots" and _SNAPSHOT.fullmatch(parts[i + 1]):
            return parts[i + 1]
    raise MakePlanError(
        f"{vendor_dir}: the vendor revision is neither given nor in a snapshots/<commit> path: pass --vendor-revision"
    )


# ---- the prune set of HOPE -------------------------------------------------------------------------------------


def load_hope_pruned(
    path: str | Path, moe_layers: Sequence[int], num_experts: int, removed: int
) -> dict[int, tuple[int, ...]]:
    """The kept set of each layer from the JSON `hope solve` writes: `{"<moe_layer_index>": [expert ids to prune]}`.

    The keys count the MoE layers from 0, as `hope prune` reads them (`load_pruneset`); the result is keyed by the
    layer of the model. Every layer must list exactly `removed` distinct ids in range."""
    path = Path(path)
    if not path.is_file():
        raise MakePlanError(f"{path} not found")
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise MakePlanError(f"{path.name}: not JSON ({error.msg})") from error
    if not isinstance(data, dict):
        raise MakePlanError(f"{path.name}: must be a JSON object of layer index to expert ids")
    for key in data:
        if not key.isdigit():
            raise MakePlanError(f"{path.name}: key {key!r} is not a MoE layer index")
    by_index = {int(key): value for key, value in data.items()}
    if len(by_index) != len(data) or sorted(by_index) != list(range(len(moe_layers))):
        raise MakePlanError(
            f"{path.name}: the prune set must cover all {len(moe_layers)} MoE layers (0..{len(moe_layers) - 1}), "
            f"got keys {sorted(data)}"
        )
    kept: dict[int, tuple[int, ...]] = {}
    for index, layer in enumerate(moe_layers):
        ids = by_index[index]
        where = f"{path.name}: layer {index}"
        if not isinstance(ids, list):
            raise MakePlanError(f"{where} has a value that is not a list of expert ids")
        if not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
            raise MakePlanError(f"{where} has ids that are not integers")
        if len(ids) != removed:
            raise MakePlanError(f"{where} lists {len(ids)} experts to prune, the rate removes {removed}")
        if len(set(ids)) != len(ids):
            raise MakePlanError(f"{where} lists an expert twice: ids must be distinct")
        if min(ids, default=0) < 0 or max(ids, default=0) >= num_experts:
            raise MakePlanError(f"{where} has an id out of range 0..{num_experts - 1}")
        kept[layer] = kept_from_pruned(ids, num_experts)
    return kept


# ---- the plans --------------------------------------------------------------------------------------------------


def _check_arm(arm: str) -> None:
    if arm == "B-cluster":
        raise MakePlanError(
            "arm B-cluster is on hold (amendment A0.18): its merged experts need 32 GB in the redirect file format at "
            "50% removed and the format has to change first; it is decided in A1"
        )
    if arm not in (*ARMS, *DESIGN_ONLY_ARMS):
        raise MakePlanError(f"unknown arm {arm!r}; the arms are {[*ARMS, *DESIGN_ONLY_ARMS]}")


def make_plans(
    vendor: VendorFolder,
    layer_inputs: Callable[[int], LayerInputs],
    *,
    arm: str,
    rate: int,
    draw: int,
    hope_kept: Mapping[int, Sequence[int]] | None = None,
    ties: Mapping[str, Any] | None = None,
) -> list[LayerPlan]:
    """The plan of every MoE layer of `vendor` for `arm` at `rate` percent removed, from the statistics of `draw`."""
    _check_arm(arm)
    spec = spec_of(arm)
    removed = removed_per_layer(vendor.num_experts, rate)
    target = vendor.num_experts - removed
    if arm == "P-HOPE":
        if hope_kept is None:
            raise MakePlanError("P-HOPE needs the prune set of `hope solve` (--hope-pruned)")
        if sorted(hope_kept) != list(vendor.layers):
            raise MakePlanError(f"the prune set covers layers {sorted(hope_kept)}, the model has {vendor.layers}")
    elif hope_kept is not None:
        raise MakePlanError(f"only P-HOPE takes a prune set, not {arm}")
    if spec.recipe == "ties":
        ties = dict(DEFAULT_TIES if ties is None else ties)
    elif ties is not None:
        raise MakePlanError(f"TIES settings belong to S4-TIES and B-soup4-TIES, not {arm}")
    seed = draw if spec.seed_required else None
    plans = []
    for layer in vendor.layers:
        inputs = layer_inputs(layer)
        similarity = None
        if needs_similarity(arm):
            if inputs.probe is None:
                raise MakePlanError(
                    f"layer {layer}: arm {arm} groups experts by similarity and the statistics hold no probe"
                )
            w = vendor.layer(layer)
            similarity = layer_similarity(w, inputs.probe)
            del w
        try:
            plan = plan_layer(
                arm, layer, vendor.num_experts, target, counts=inputs.counts, reap=inputs.reap,
                similarity=similarity, seed=seed,
                hope_kept=None if hope_kept is None else hope_kept[layer], ties=ties,
            )  # fmt: skip
        except ValueError as error:
            raise MakePlanError(f"layer {layer}: {error}") from error
        _check_router_rows(plan, inputs)
        plans.append(plan)
    return plans


def _check_router_rows(plan: LayerPlan, inputs: LayerInputs) -> None:
    """A stock soup's new router row comes from the selection counts of its members (A0.3): none selected, no row."""
    if plan.family != "A" or plan.arm == "M-fold" or not plan.groups:
        return
    if inputs.counts is None:
        raise MakePlanError(f"layer {plan.layer}: arm {plan.arm} needs the selection counts for its new router rows")
    for k, group in enumerate(plan.groups):
        if int(inputs.counts[list(group)].sum()) == 0:
            raise MakePlanError(
                f"layer {plan.layer}: every member of group {k} {list(group)} was never selected on the calibration "
                "tokens, so the new router row has no direction (A0.13: no fallback is defined; the case needs an "
                "amendment)"
            )


def make_plans_from_calibration(
    vendor: VendorFolder,
    folder: Any,
    *,
    arm: str,
    rate: int,
    draw: int,
    hope_kept: Mapping[int, Sequence[int]] | None = None,
    ties: Mapping[str, Any] | None = None,
) -> list[LayerPlan]:
    """`make_plans` with the statistics of a finished calibration run (`CalibrationFolder`)."""
    if tuple(folder.layers) != tuple(vendor.layers):
        raise MakePlanError(
            f"the calibration run covers layers {tuple(folder.layers)}, "
            f"the vendor folder has MoE layers {vendor.layers}"
        )
    if folder.draw != draw:
        raise MakePlanError(f"the calibration folder is draw {folder.draw}, draw {draw} was asked")
    return make_plans(vendor, folder.layer_inputs, arm=arm, rate=rate, draw=draw, hope_kept=hope_kept, ties=ties)


# ---- the file ---------------------------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_provenance(
    plans: Sequence[LayerPlan],
    *,
    rate: int,
    draw: int,
    vendor: VendorFolder,
    revision: str,
    meta_path: Path,
    probe_positions: int,
    hope_path: Path | None,
) -> dict[str, Any]:
    arm = plans[0].arm
    spec = spec_of(arm)
    index = vendor.folder / "model.safetensors.index.json"
    return {
        "version": PROVENANCE_VERSION,
        "tool": "expert_soup.make_plan",
        "arm": arm,
        "family": plans[0].family,
        "rate_percent": rate,
        "num_experts": plans[0].num_experts,
        "target_experts": plans[0].target_experts,
        "removed_per_layer": plans[0].num_experts - plans[0].target_experts,
        "draw": draw,
        "seed": plans[0].seed,
        "ties": dict(plans[0].settings) if spec.recipe == "ties" else None,
        "layers": [p.layer for p in plans],
        "calibration": {"meta_file": meta_path.name, "meta_sha256": _sha256(meta_path)},
        "vendor": {
            "revision": revision,
            "config_sha256": _sha256(vendor.folder / "config.json"),
            "index_sha256": _sha256(index) if index.is_file() else None,
        },
        "hope_pruned": None if hope_path is None else {"file_name": hope_path.name, "sha256": _sha256(hope_path)},
        "similarity": {
            "used": needs_similarity(arm),
            "probe_positions": probe_positions,
            "definition": "every expert of the layer on the probe hidden states of the calibration run, vendor "
            "weights cast to float32 expert by expert, cosine of the outputs averaged over the probe tokens "
            "(A0.3, A0.18)",
        },
        "reap_dtype": "float64",
        "choices": list(CHOICES),
    }


def plan_text(plans: Sequence[LayerPlan], provenance: Mapping[str, Any]) -> str:
    obj = json.loads(plans_to_json(plans))
    obj["provenance"] = dict(provenance)
    return json.dumps(obj, sort_keys=True, indent=2) + "\n"


def write_plan_file(out: Path, text: str) -> None:
    """Write `text` to a temporary file beside `out` and link it to `out`: this fails if `out` exists, whenever it
    appeared. The temporary file is removed in every case."""
    handle, name = tempfile.mkstemp(prefix=f".{out.name}.plan-", dir=out.parent)
    tmp = Path(name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            f.write(text)
        os.link(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


# ---- command line -----------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m expert_soup.make_plan",
        description=f"{__doc__.split(chr(10) * 2)[0]}\n\n{ESTIMATE}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--vendor", required=True, help="vendor folder of full-precision safetensors (read lazily)")
    parser.add_argument("--calibration", required=True, help="calibration folder written by expert_soup.calibrate")
    parser.add_argument(
        "--arm",
        required=True,
        choices=[*ARMS, *DESIGN_ONLY_ARMS],
        help="an arm of A0.2 (B-cluster is on hold) or a design-only arm of A0.26",
    )
    parser.add_argument("--rate", required=True, type=int, choices=list(RATES), help="percent of experts removed")
    parser.add_argument(
        "--draw", required=True, type=int, help="calibration draw number (also the seed of random arms)"
    )
    parser.add_argument("--out", required=True, help="plan file to create; must not exist")
    parser.add_argument("--hope-pruned", default=None, help="JSON written by `hope solve` (P-HOPE only)")
    parser.add_argument("--vendor-revision", default=None, help="revision of the vendor weights (recorded)")
    parser.add_argument(
        "--ties-trim", type=float, default=None, help="S4-TIES and B-soup4-TIES: share of entries kept (default 0.2)"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as stop:
        return int(stop.code) if isinstance(stop.code, int) else 2
    out = Path(args.out)
    try:
        if out.exists():
            raise FileExistsError(out)
        _check_arm(args.arm)
        if args.hope_pruned and args.arm != "P-HOPE":
            raise MakePlanError(f"only P-HOPE takes --hope-pruned, not {args.arm}")
        if args.arm == "P-HOPE" and not args.hope_pruned:
            raise MakePlanError("P-HOPE needs the prune set of `hope solve` (--hope-pruned)")
        ties = None if args.ties_trim is None else {**DEFAULT_TIES, "trim": args.ties_trim}
        vendor = VendorFolder(args.vendor)
        revision = vendor_revision(vendor.folder, args.vendor_revision)
        folder = CalibrationFolder(args.calibration, draw=args.draw)
        hope_path = Path(args.hope_pruned) if args.hope_pruned else None
        hope_kept = None
        if hope_path is not None:
            hope_kept = load_hope_pruned(
                hope_path, vendor.layers, vendor.num_experts, removed_per_layer(vendor.num_experts, args.rate)
            )
        plans = make_plans_from_calibration(
            vendor, folder, arm=args.arm, rate=args.rate, draw=args.draw, hope_kept=hope_kept, ties=ties
        )
        provenance = plan_provenance(
            plans,
            rate=args.rate,
            draw=args.draw,
            vendor=vendor,
            revision=revision,
            meta_path=folder.meta_path,
            probe_positions=int(folder.meta["probe"]["positions_per_layer"]),
            hope_path=hope_path,
        )
        write_plan_file(out, plan_text(plans, provenance))
    except (MakePlanError, CalibrationError, AssembleError, PlanError, FileExistsError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(
        f"{out}: arm {args.arm}, {args.rate}% removed, {plans[0].target_experts} experts per layer, "
        f"{len(plans)} layers, draw {args.draw}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
