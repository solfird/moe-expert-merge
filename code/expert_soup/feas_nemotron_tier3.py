"""Tier 3 of amendment A0.36 on Nemotron 3.5 Lightning 30B A3B: generated answers in the redirect format, with a stop
rule. Exploratory, zero spend, the 250 design items, the token limits of `feasibility/level2/limits.2048.json`,
calibration D1 of A0.28, one build per arm.

    python -m expert_soup.feas_nemotron_tier3 prompts --folder <snapshot> --out <file> [--items <dir>]
    python -m expert_soup.feas_nemotron_tier3 build   --folder <snapshot> --calibration <dir> --arm <arm> --rate <50|75>
                                                      --out <dir> [--draw <1|2>]
    python -m expert_soup.feas_nemotron_tier3 parity  --folder <snapshot> --calibration <dir> --arm <arm> --rate <50|75>
                                                      --out <dir> [--draw <1|2>]
    python -m expert_soup.feas_nemotron_tier3 rescore --runs-root <dir> [--runs-root <dir> ...] --out <stem>
    python -m expert_soup.feas_nemotron_tier3 summary --folder <snapshot> --tier3 <dir> --out <dir> ...

`<dir>` is `feasibility/models/nemotron/tier3/`. The order of A0.36: the prompts (the harness's own, the chat
template of the snapshot with thinking off, one item per family, and the stop ids 2 and 11), the plans and the spec
files of the arms (`build`), the parity check I6 of every arm on layers 1, 27 and 51 (`parity`; the harness refuses to
run an arm whose parity has not passed), the runs of the harness (`python -m soup_eval run ... --arm-spec <spec>`), the
rescoring of every code record in the sandbox (`rescore`, `expert_soup.feas_models_rescore`) and the summary with the
stop rule (`summary`, `expert_soup.feas_nemotron_tier3_report`).

`build` writes `plans/<arm>.r<rate>.D<draw>.plan.json` (the plan of every layer, with its provenance) and
`specs/<arm>.r<rate>.json` with its tensors (`nemotron_arms`). The kept set is the REAP kept set of the calibration
(statistics of `feasibility/models/nemotron/calibration/`, the lower expert id first on a tie, A0.13), the groups are
the removed experts as one group (B-soup1) or four groups by average linkage on the probe similarity (B-soup4-align,
the cosine of the expert outputs on the 2,048 probe tokens, A0.3). The recipes are those of A0.3: uniform average, and
alignment of the hidden units (the 1,856 rows of `fc1` with the columns of `fc2`) to the group's best member on the
probe. P-REAP and B-zero build no tensor.

Choices the protocol does not fix are in `CHOICES` and are copied into every plan.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from expert_soup import feas_models_tier3 as gemma_tier3
from expert_soup import nemotron_arms as na
from expert_soup.build import LayerInputs
from expert_soup.calibrate import CalibrationError, CalibrationFolder
from expert_soup.feas_defs import FeasibilityError
from expert_soup.feas_models import DRAW, adapter_for
from expert_soup.feas_reader import sha256_file
from expert_soup.make_plan import needs_similarity, plan_text, removed_per_layer, write_plan_file
from expert_soup.models.base import Adapter
from expert_soup.plan import PlanError, plans_to_json
from expert_soup.select import plan_layer
from expert_soup.stats import probe_similarity_from_outputs
from soup_eval.items import Item

PLAN_VERSION = 1
CHUNK_TOKENS = 256  # the chunk of the probe similarity (the memory of the output buffer, it changes no result)
PREFIX = "backbone.layers."
TITLE = "# Nemotron 3.5 Lightning, Tier 3 (A0.36): the first design prompt of each family, as the harness sends it"

CHOICES = (
    "the weights are the dequantized 4-bit weights of the model (A0.28: the full-precision files are not on disk); a "
    "soup is the float32 result of the builders of the study, stored in bf16 (A0.3) and quantized to 4 bits, group "
    "size 64, affine, when the arm is installed, with the bits, group size and mode of the experts it sits beside",
    "the expert has two matrices: `fc1` is held where the builders hold `gate_up_proj`, `fc2` where they hold "
    "`down_proj`, with `gated` False; the hidden units of an expert are the rows of `fc1` and the columns of `fc2`",
    "in the redirect format the gate of a slot is the original gate (the plain score divided by the sum over the six "
    "selected experts, times 2.5), and a soup receives the sum of the gates of its selected members; a redirect arm "
    "has no new router row and no new bias entry",
    "P-REAP excludes a removed expert by setting its `e_score_correction_bias` entry to minus infinity in the call of "
    "the model's own `group_expert_select`, which gives a ranking value of minus infinity and leaves the plain scores "
    "that gate untouched; the rows and the bias entries of the kept experts are unchanged",
    "the alignment of B-soup4-align reads the probe through the input of the experts, the normalized hidden state that "
    "the calibration stores (A0.28), with the relu2 of the model",
    "a group whose members have no selection in the calibration run builds a soup like any other (the redirect recipes "
    "use no selection count); the groups concerned are listed per layer in `groups_without_selections`",
    "sizes are computed from the shapes of the tensors of the folder: an arm is counted with the experts and the "
    "router rows (the gate rows and their bias entries) it holds (a redirect arm keeps every row and holds the kept "
    "experts and its soups); the process that runs a redirect arm holds the whole model, the number is that of the "
    "equivalent assembled folder",
    "generation stops before the ids 2 and 11, the union of the ids of the tokenizer and of `config.json` (facts "
    "sheet); the prompts step and the harness refuse a folder for which that union is another set",
)

Tier3Error = gemma_tier3.Tier3Error


def plan_path(out: Path, arm: str, rate: int, draw: int = DRAW) -> Path:
    return Path(out) / "plans" / f"{arm}.r{rate}.D{draw}.plan.json"


def spec_path(out: Path, arm: str, rate: int) -> Path:
    return Path(out) / "specs" / f"{arm}.r{rate}.json"


# ---- the plans and the spec files ----------------------------------------------------------------------------------


def _open(
    model_folder: Path, calibration_dir: Path, arm: str, rate: int, draw: int
) -> tuple[Adapter, CalibrationFolder]:
    na.check_cell(arm, rate)
    if not Path(model_folder).is_dir():
        raise Tier3Error(
            f"{model_folder} is not a folder: the local snapshot of Nemotron is read, nothing is downloaded"
        )
    adapter = adapter_for("nemotron", model_folder)
    try:
        calibration = CalibrationFolder(Path(calibration_dir), draw=draw)
    except CalibrationError as error:
        raise Tier3Error(f"calibration {calibration_dir}: {error}") from error
    if tuple(calibration.layers) != tuple(adapter.layers):
        raise Tier3Error(
            f"calibration {calibration_dir}: the run covers layers {tuple(calibration.layers)}, "
            f"the model has {adapter.layers}"
        )
    return adapter, calibration


def build_arm(
    model_folder: Path, calibration_dir: Path, arm: str, rate: int, out: Path, draw: int = DRAW
) -> dict[str, Any]:
    """The plan and the spec file of `arm` at `rate` percent removed, from the statistics of calibration draw `draw`,
    written under `out` (they must not exist)."""
    adapter, calibration = _open(model_folder, calibration_dir, arm, rate, draw)
    plan_file, spec_file = plan_path(out, arm, rate, draw), spec_path(out, arm, rate)
    for target in (plan_file, spec_file, spec_file.with_suffix(".safetensors")):
        if target.exists():
            raise FileExistsError(f"{target} exists: move it away to build the arm again")
    experts = adapter.num_experts
    target = experts - removed_per_layer(experts, rate)
    plans, layers, silent = [], {}, {}
    for layer in adapter.layers:
        lw = adapter.layer(layer)
        inputs = calibration.layer_inputs(layer)
        x = adapter.expert_input(inputs.probe.float(), lw)
        similarity = None
        if needs_similarity(arm):
            similarity = probe_similarity_from_outputs(
                lambda c, lw=lw: adapter.expert_outputs(c, lw), x, experts, CHUNK_TOKENS
            )
        try:
            plan = plan_layer(
                arm, layer, experts, target, counts=inputs.counts, reap=inputs.reap, similarity=similarity
            )
            built = na.build_layer_arm(
                plan,
                na.nemotron_weights(adapter, lw),
                LayerInputs(counts=inputs.counts, reap=inputs.reap, probe=x, constants=None),
            )
        except (ValueError, PlanError) as error:
            raise Tier3Error(f"layer {layer}, arm {arm}: {error}") from error
        plans.append(plan)
        layers[layer] = built
        silent[str(layer)] = [k for k, g in enumerate(plan.groups) if int(inputs.counts[list(g)].sum()) == 0]
        del lw
        print(f"build {arm} r{rate}: layer {layer}", flush=True)
    provenance = {
        "version": PLAN_VERSION,
        "amendment": "A0.36",
        "tool": "expert_soup.feas_nemotron_tier3",
        "arm": arm,
        "family": plans[0].family,
        "rate_percent": rate,
        "num_experts": experts,
        "target_experts": target,
        "removed_per_layer": experts - target,
        "draw": draw,
        "layers": [p.layer for p in plans],
        "calibration": {"meta_file": calibration.meta_path.name, "meta_sha256": sha256_file(calibration.meta_path)},
        "model": adapter.folder.identity(),
        "similarity": {
            "used": needs_similarity(arm),
            "probe_positions": int(calibration.meta["probe"]["positions_per_layer"]),
            "definition": "every expert of the layer on the expert input computed from the probe hidden states of the "
            "calibration run, dequantized weights in float32, cosine of the outputs averaged over the probe tokens "
            "(A0.3)",
        },
        "groups_without_selections": silent,
        "reap_dtype": "float64",
        "choices": list(CHOICES),
    }
    plan_file.parent.mkdir(parents=True, exist_ok=True)
    spec_file.parent.mkdir(parents=True, exist_ok=True)
    plans_to_json(plans)  # the plan of a whole model must hold together before anything is written
    write_plan_file(plan_file, plan_text(plans, provenance))
    na.write_arm_spec(
        spec_file,
        arm,
        rate,
        draw,
        layers,
        plan_sha256=na.sha256_of(plan_file),
        provenance={
            "tool": "expert_soup.feas_nemotron_tier3",
            "plan_file": plan_file.name,
            "calibration_meta_sha256": provenance["calibration"]["meta_sha256"],
            "model": provenance["model"],
        },
    )
    return {"arm": arm, "rate": rate, "plan": str(plan_file), "spec": str(spec_file), "layers": len(layers)}


# ---- sizes (computed, not measured) --------------------------------------------------------------------------------


def _tensor_bytes(adapter: Adapter, names: list[str]) -> int:
    return sum(int(adapter.folder.array(n).nbytes) for n in names)


def computed_size(adapter: Adapter, arm: str, rate: int) -> dict[str, Any]:
    """The size of the model of an arm from the shapes of the tensors of the folder (A0.36: "sizes are computed, not
    measured"). `Full` is every tensor. An arm is the Full model without the experts (and, for P-REAP, the gate rows
    and bias entries) it does not hold, plus the soups it adds: P-REAP holds `N` experts and `N` rows per layer, a
    redirect arm keeps the 128 rows and holds `N` kept experts and its soups."""
    folder = adapter.folder
    full = _tensor_bytes(adapter, folder.names())
    experts = adapter.num_experts
    per_layer = []
    for layer in adapter.layers:
        p = f"{PREFIX}{layer}.mixer."
        expert_names = [
            f"{p}switch_mlp.{m}.{kind}"
            for m in ("fc1", "fc2")
            for kind in ("weight", "scales", "biases")
            if folder.has(f"{p}switch_mlp.{m}.{kind}")
        ]
        row_names = [f"{p}gate.weight", f"{p}gate.e_score_correction_bias"]
        per_layer.append(
            (_tensor_bytes(adapter, expert_names) // experts, _tensor_bytes(adapter, row_names) // experts)
        )
    if len(set(per_layer)) != 1:
        raise Tier3Error(f"{folder.folder}: the experts or the router rows differ in size from one layer to another")
    per_expert, per_row = per_layer[0]
    record: dict[str, Any] = {"arm": arm, "rate": rate, "expert_bytes": per_expert, "router_row_bytes": per_row}
    if arm == "Full":
        return {**record, "bytes": full, "gib": full / 2**30, "experts_held": experts, "router_rows": experts}
    na.check_cell(arm, rate)
    layers = len(adapter.layers)
    target = experts - removed_per_layer(experts, rate)
    extras = {"P-REAP": 0, "B-zero": 0, "B-soup1": 1, "B-soup4-align": 4}[arm]
    if na.mode_of(arm) == na.STOCK:
        held, rows = target, target
        size = full - layers * (experts - target) * (per_expert + per_row)
    else:
        held, rows = target + extras, experts
        size = full - layers * (experts - target) * per_expert + layers * extras * per_expert
    return {**record, "bytes": int(size), "gib": size / 2**30, "experts_held": held, "router_rows": rows}


# ---- the prompts the harness sends ---------------------------------------------------------------------------------


def stop_ids_of(tokenizer: Any, config: dict[str, Any]) -> list[int]:
    """The ids that end a generation, as the harness's generator reads them (`mlx_taps.eos_ids_of`)."""
    from expert_soup.mlx_taps import eos_ids_of

    return sorted(eos_ids_of(tokenizer, config))


def run_prompts(
    model_folder: Path | None,
    items_dir: Path,
    out: Path,
    *,
    tokenizer: Any = None,
    load: Callable[[str], Item] | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    """Write the first design prompt of each family as Nemotron's template renders it, then the stop ids. Refuses a
    template that ignores `enable_thinking` and a folder whose stop ids are not 2 and 11 (A0.36)."""
    if tokenizer is None:
        from mlx_lm.utils import load_tokenizer

        tokenizer = load_tokenizer(Path(model_folder))  # type: ignore[arg-type]
    if config is None:
        config = json.loads((Path(model_folder) / "config.json").read_text())  # type: ignore[arg-type]
    stops = stop_ids_of(tokenizer, config)
    if stops != sorted(na.STOP_IDS):
        raise Tier3Error(f"stop ids {stops} (tokenizer and config.json), A0.36 says {sorted(na.STOP_IDS)}")
    extra = f"\n## Stop ids\n\nGeneration stops before the ids {stops}.\n"
    return gemma_tier3.run_prompts(
        model_folder, items_dir, out, tokenizer=tokenizer, load=load, title=TITLE, extra=extra
    )


# ---- command line --------------------------------------------------------------------------------------------------

DELEGATED = {
    "rescore": "the code rescoring in the sandbox (expert_soup.feas_models_rescore, its own arguments)",
    "summary": "the summary and the stop rule (expert_soup.feas_nemotron_tier3_report, its own arguments)",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m expert_soup.feas_nemotron_tier3", description=__doc__.split("\n\n")[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str, *, arm: bool = True) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--folder", required=True, help="the local snapshot of Nemotron (read, never written)")
        if arm:
            p.add_argument("--calibration", required=True, help="feasibility/models/nemotron/calibration/")
            p.add_argument("--arm", required=True, choices=sorted(na.ARM_RATES))
            p.add_argument("--rate", required=True, type=int, choices=(50, 75))
            p.add_argument("--draw", type=int, default=DRAW, help="the calibration draw of the arm (A0.36: 1 or 2)")
            p.add_argument("--out", required=True, help="feasibility/models/nemotron/tier3/")
        return p

    add("build", "write the plan and the spec file of an arm")
    add("parity", "invariant I6 of an arm on layers 1, 27 and 51 (the harness refuses an arm without it)")
    p = add("prompts", "print the first design prompt of each family as the model receives it", arm=False)
    p.add_argument("--items", default=None, help="item files folder (default: items/ of the repository)")
    p.add_argument("--out", required=True, help="the text file to write")
    for name, text in DELEGATED.items():
        sub.add_parser(name, help=text, add_help=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    import sys

    from expert_soup.feas_state import REPO_ROOT
    from expert_soup.nemotron_arms_parity import ArmParityError, run_arm_parity

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "rescore":
        from expert_soup import feas_models_rescore

        return feas_models_rescore.main(argv[1:])
    if argv and argv[0] == "summary":
        from expert_soup import feas_nemotron_tier3_report

        return feas_nemotron_tier3_report.main(argv[1:])
    args = build_parser().parse_args(argv)
    errors = (Tier3Error, FeasibilityError, na.ArmError, ArmParityError, FileExistsError, PlanError)
    try:
        if args.command == "build":
            summary = build_arm(
                Path(args.folder), Path(args.calibration), args.arm, args.rate, Path(args.out), args.draw
            )
            print(f"{summary['spec']}: arm {args.arm}, {args.rate}% removed, {summary['layers']} layers")
        elif args.command == "parity":
            spec = spec_path(Path(args.out), args.arm, args.rate)
            doc = run_arm_parity(spec, Path(args.folder), Path(args.calibration))
            print(f"{'PASS' if doc['passed'] else 'FAIL'} I6 {args.arm} r{args.rate}: {doc['summary']}")
            return 0 if doc["passed"] else 1
        else:
            items_dir = Path(args.items) if args.items else REPO_ROOT / "items"
            print(run_prompts(Path(args.folder), items_dir, Path(args.out)))
    except errors as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
