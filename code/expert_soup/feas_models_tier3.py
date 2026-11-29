"""Tier 3 of amendment A0.32 on Gemma 4 26B A4B: generated answers, with a stop rule. Exploratory, zero spend, the 250
design items, the token limits of `feasibility/level2/limits.2048.json`, calibration D1 of A0.28, one build per arm.

    python -m expert_soup.feas_models_tier3 prompts --folder <snapshot> --out <file> [--items <dir>]
    python -m expert_soup.feas_models_tier3 build   --folder <snapshot> --calibration <dir> --arm <arm> --rate <50|75>
                                                    --out <dir>
    python -m expert_soup.feas_models_tier3 parity  --folder <snapshot> --calibration <dir> --arm <arm> --rate <50|75>
                                                    --out <dir>
    python -m expert_soup.feas_models_tier3 rescore --runs-root <dir> [--runs-root <dir> ...] --out <file>
    python -m expert_soup.feas_models_tier3 summary --runs-root <dir> --out <dir> ...

`<dir>` is `feasibility/models/gemma4/tier3/`. The order of A0.32: the prompts (the harness's own, Gemma's chat template
with thinking off, one item per family), the plans and the spec files of the arms (`build`), the parity check I6 of
every arm on layers 0, 15 and 29 (`parity`; the harness refuses to run an arm whose parity has not passed), the runs of
the harness (`python -m soup_eval run ... --arm-spec <spec>`), the rescoring of every code record in the sandbox
(`rescore`) and the summary with the stop rule (`summary`).

`build` writes `plans/<arm>.r<rate>.D1.plan.json` (the plan of every layer, with its provenance) and
`specs/<arm>.r<rate>.json` with its tensors (`gemma_arms`). The kept set is the REAP kept set of the calibration
(statistics of `feasibility/models/gemma4/calibration/`, the lower expert id first on a tie, A0.13), the groups are
the removed experts as one group (B-soup1, S1-avg, S1-rep) or four groups by average linkage on the probe similarity
(B-soup4-align, the cosine of the expert outputs on the 2,048 probe tokens, A0.3). The recipes are those of A0.3:
uniform average, representative, alignment of the hidden units to the group's best member on the probe.

Choices the protocol does not fix are in `CHOICES` and are copied into every plan.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from expert_soup import gemma_arms as ga
from expert_soup.build import LayerInputs
from expert_soup.calibrate import CalibrationError, CalibrationFolder
from expert_soup.feas_defs import FeasibilityError
from expert_soup.feas_models import DRAW, adapter_for
from expert_soup.feas_reader import sha256_file
from expert_soup.feas_state import write_result
from expert_soup.make_plan import needs_similarity, plan_text, removed_per_layer, write_plan_file
from expert_soup.models.base import Adapter
from expert_soup.plan import PlanError, plans_to_json
from expert_soup.select import plan_layer
from expert_soup.stats import probe_similarity_from_outputs
from soup_eval import prompts as harness_prompts
from soup_eval import tasks
from soup_eval.items import Item

PLAN_VERSION = 1
CHUNK_TOKENS = 256  # the chunk of the probe similarity (the memory of the output buffer, it changes no result)
PREFIX = "language_model.model.layers."

CHOICES = (
    "the weights are the dequantized 4-bit weights of the model (A0.28: the full-precision files are not on disk); a "
    "soup is the float32 result of the builders of the study, stored in bf16 (A0.3) and quantized to 4 bits when the "
    "arm is installed, with the group size and mode of the experts it sits beside",
    "a new router row is stored in bf16 and quantized with the bits of the 8-bit router when the arm is installed",
    "in the redirect format the gate of a slot is the applied gate (the softmax over the k selected scores times "
    "`per_expert_scale`), and a soup receives the sum of the applied gates of its selected members",
    "S1-avg and S1-rep use the new row of A0.3 (the weighted mean row of the removed experts, weights are the "
    "selection counts of the calibration run); S1-rep keeps the best member by REAP score unchanged and its "
    "`per_expert_scale`",
    "S1-zero (A0.33) is S1-avg with a new expert whose weights are all zero: the same kept set, the same new row and "
    "the same `per_expert_scale` rule (the mean of the members' scales, weights are the selection counts)",
    "a stock soup whose members were never selected on the calibration tokens stops the build (A0.13, A0.29 gives no "
    "rule for a stock arm)",
    "the alignment of B-soup4-align reads the probe through the input of the experts, `pre_feedforward_layernorm_2` of "
    "the residual that the calibration stores (A0.28), with the gelu of the model",
    "sizes are computed from the shapes of the tensors of the folder: an arm is counted with the experts and the "
    "router rows it holds (the redirect arms keep every router row and hold the kept experts and the soups); the "
    "process that runs a redirect arm holds the whole model, the number is that of the equivalent assembled folder",
)


class Tier3Error(FeasibilityError):
    """A request of the Tier 3 tool that cannot be served as it is. The message names the file or the item."""


def plan_path(out: Path, arm: str, rate: int, draw: int = DRAW) -> Path:
    return Path(out) / "plans" / f"{arm}.r{rate}.D{draw}.plan.json"


def spec_path(out: Path, arm: str, rate: int) -> Path:
    return Path(out) / "specs" / f"{arm}.r{rate}.json"


# ---- the plans and the spec files --------------------------------------------------------------------------------


def _open(
    model_folder: Path, calibration_dir: Path, arm: str, rate: int, draw: int
) -> tuple[Adapter, CalibrationFolder]:
    ga.check_cell(arm, rate)
    if not Path(model_folder).is_dir():
        raise Tier3Error(
            f"{model_folder} is not a folder: the local snapshot of Gemma 4 is read, nothing is downloaded"
        )
    adapter = adapter_for("gemma4", model_folder)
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
    plans, layers = [], {}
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
            built = ga.build_layer_arm(
                plan,
                ga.gemma_weights(adapter, lw),
                LayerInputs(counts=inputs.counts, reap=inputs.reap, probe=x, constants=None),
                lw.extras["per_expert_scale"].float(),
            )
        except (ValueError, PlanError) as error:
            raise Tier3Error(f"layer {layer}, arm {arm}: {error}") from error
        plans.append(plan)
        layers[layer] = built
        del lw
        print(f"build {arm} r{rate}: layer {layer}", flush=True)
    provenance = {
        "version": PLAN_VERSION,
        "tool": "expert_soup.feas_models_tier3",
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
        "reap_dtype": "float64",
        "choices": list(CHOICES),
    }
    plan_file.parent.mkdir(parents=True, exist_ok=True)
    spec_file.parent.mkdir(parents=True, exist_ok=True)
    plans_to_json(plans)  # the plan of a whole model must hold together before anything is written
    write_plan_file(plan_file, plan_text(plans, provenance))
    ga.write_arm_spec(
        spec_file,
        arm,
        rate,
        draw,
        layers,
        plan_sha256=ga.sha256_of(plan_file),
        provenance={
            "tool": "expert_soup.feas_models_tier3",
            "plan_file": plan_file.name,
            "calibration_meta_sha256": provenance["calibration"]["meta_sha256"],
            "model": provenance["model"],
        },
    )
    return {"arm": arm, "rate": rate, "plan": str(plan_file), "spec": str(spec_file), "layers": len(layers)}


# ---- sizes (computed, not measured) ------------------------------------------------------------------------------


def _tensor_bytes(adapter: Adapter, names: list[str]) -> int:
    return sum(int(adapter.folder.array(n).nbytes) for n in names)


def computed_size(adapter: Adapter, arm: str, rate: int) -> dict[str, Any]:
    """The size of the model of an arm from the shapes of the tensors of the folder (A0.32: "sizes are computed, not
    measured"). `Full` is every tensor. An arm is the Full model without the experts (and, for a stock arm, the router
    rows) it does not hold, plus the soups it adds: a stock arm holds `N` experts and `N` rows per layer, a redirect
    arm keeps the 128 rows and holds `N` kept experts and its soups."""
    folder = adapter.folder
    every = folder.names()
    full = _tensor_bytes(adapter, every)
    experts = adapter.num_experts
    per_layer = []
    for layer in adapter.layers:
        p = f"{PREFIX}{layer}."
        expert_names = [
            f"{p}experts.switch_glu.{m}.{kind}"
            for m in ("gate_proj", "up_proj", "down_proj")
            for kind in ("weight", "scales", "biases")
            if folder.has(f"{p}experts.switch_glu.{m}.{kind}")
        ]
        row_names = [
            f"{p}router.proj.{kind}" for kind in ("weight", "scales", "biases") if folder.has(f"{p}router.proj.{kind}")
        ] + [f"{p}router.per_expert_scale"]
        per_layer.append(
            (_tensor_bytes(adapter, expert_names) // experts, _tensor_bytes(adapter, row_names) // experts)
        )
    if len(set(per_layer)) != 1:
        raise Tier3Error(f"{folder.folder}: the experts or the router rows differ in size from one layer to another")
    per_expert, per_row = per_layer[0]
    record: dict[str, Any] = {"arm": arm, "rate": rate, "expert_bytes": per_expert, "router_row_bytes": per_row}
    if arm == "Full":
        return {**record, "bytes": full, "gib": full / 2**30, "experts_held": experts, "router_rows": experts}
    ga.check_cell(arm, rate)
    layers = len(adapter.layers)
    target = experts - removed_per_layer(experts, rate)
    extras = {"P-REAP": 0, "B-zero": 0, "B-soup1": 1, "B-soup4-align": 4, "S1-avg": 1, "S1-rep": 1, "S1-zero": 1}[arm]
    if ga.mode_of(arm) == ga.STOCK:
        held, rows = target, target
        size = full - layers * (experts - target) * (per_expert + per_row)
    else:
        held, rows = target + extras, experts
        size = full - layers * (experts - target) * per_expert + layers * extras * per_expert
    return {**record, "bytes": int(size), "gib": size / 2**30, "experts_held": held, "router_rows": rows}


# ---- the prompts the harness sends -------------------------------------------------------------------------------

PROMPT_FAMILIES = ("math", "code", "short_qa", "classification")  # the families of the Level 2 look and of Tier 3


def render_prompts(tokenizer: Any, first_items: Mapping[str, Item], title: str | None = None) -> str:
    """The first design item of each family as the model receives it: the harness's prompt in Gemma's chat template with
    the options of the harness (`enable_thinking=False`, `add_generation_prompt=True`), as text and as a token count.

    Refuses a tokenizer whose template does not change when `enable_thinking` does: the switch would not be off.
    `title` replaces the first line (Tier 3 of another model, A0.36)."""
    options = harness_prompts.CHAT_OPTIONS
    out = [
        title or "# Gemma 4, Tier 3 (A0.32): the first design prompt of each family, as the harness sends it",
        "",
        f"Chat template of the model's tokenizer, options {', '.join(f'{k}={v}' for k, v in options.items())}, "
        "one user turn, no system prompt (`soup_eval.prompts.chat_prompt_ids`). The text below is the rendered "
        "template, which is what is tokenized.",
        "",
    ]
    for family in PROMPT_FAMILIES:
        item = first_items[family]
        user = tasks.build_prompt(item)
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": user}], **options, tokenize=False)
        flipped = tokenizer.apply_chat_template(
            [{"role": "user", "content": user}], **{**options, "enable_thinking": True}, tokenize=False
        )
        if rendered == flipped:
            raise Tier3Error(
                f"the chat template renders the same text with enable_thinking False and True ({family}): the "
                "switch has no effect, thinking would not be off"
            )
        ids = harness_prompts.chat_prompt_ids(tokenizer, user)
        out += [f"## {family}, item {item.item_id}", "", f"{len(ids)} tokens.", "", "```text", rendered, "```", ""]
    return "\n".join(out)


def run_prompts(
    model_folder: Path | None,
    items_dir: Path,
    out: Path,
    *,
    tokenizer: Any = None,
    load: Callable[[str], Item] | None = None,
    title: str | None = None,
    extra: str = "",
) -> Path:
    """Write the file of `render_prompts` for the first design item of each family, then `extra`. `tokenizer` and `load`
    replace the tokenizer of the folder and the item loader (the tests use them)."""
    if tokenizer is None:
        from mlx_lm.utils import load_tokenizer

        tokenizer = load_tokenizer(Path(model_folder))  # type: ignore[arg-type]
    if load is None:
        from soup_eval import items as item_module

        revisions = item_module.pinned_revisions(Path(items_dir), PROMPT_FAMILIES, roles=("design",))
        source = item_module.pinned_source(revisions)

        def load(family: str) -> Item:
            return item_module.load_items(Path(items_dir), family, "design", source, limit=1)[0]

    first = {family: load(family) for family in PROMPT_FAMILIES}
    write_result(Path(out), render_prompts(tokenizer, first, title) + extra)
    return Path(out)


# ---- command line ------------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m expert_soup.feas_models_tier3", description=__doc__.split("\n\n")[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str, *, arm: bool = True) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--folder", required=True, help="the local snapshot of Gemma 4 (read, never written)")
        if arm:
            p.add_argument("--calibration", required=True, help="feasibility/models/gemma4/calibration/")
            p.add_argument("--arm", required=True, choices=sorted(ga.ARM_RATES))
            p.add_argument("--rate", required=True, type=int, choices=(50, 75))
            p.add_argument("--draw", type=int, default=DRAW, help="the calibration draw of the arm (A0.32: 1 or 2)")
            p.add_argument("--out", required=True, help="feasibility/models/gemma4/tier3/")
        return p

    add("build", "write the plan and the spec file of an arm")
    add("parity", "invariant I6 of an arm on layers 0, 15 and 29 (the harness refuses an arm without it)")
    p = add("prompts", "print the first design prompt of each family as the model receives it", arm=False)
    p.add_argument("--items", default=None, help="item files folder (default: items/ of the repository)")
    p.add_argument("--out", required=True, help="the text file to write")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    import sys

    from expert_soup.feas_state import REPO_ROOT
    from expert_soup.gemma_arms_parity import ArmParityError, run_arm_parity

    args = build_parser().parse_args(argv)
    errors = (Tier3Error, FeasibilityError, ga.ArmError, ArmParityError, FileExistsError, PlanError)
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
