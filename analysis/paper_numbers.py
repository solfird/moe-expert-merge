"""The numbers of the report, read from the result files and nothing else: `python analysis/paper_numbers.py`.

Reads `feasibility/` (the summaries and per-layer files written by the study's tools) and `runs/` (one record per item),
and writes `results/numbers.json`: a flat, sorted map from a dotted name to a number. Nothing is typed here. Every
function below is one family of numbers and returns its own flat dict; `collect` merges them and refuses a name
produced twice. `check_numbers.py`, `tables_gen.py` and `make_figures.py` read `numbers.json` (or call `collect`) and
never the result files directly, except for the per-layer series of `pair_distributions`.

Name of the file. The task called it `numbers.py`. That name shadows the standard module `numbers` for every script that
runs from this folder (`python analysis/check_numbers.py` puts this folder first on `sys.path`, and `decimal`,
`fractions`
and numpy then fail on `import numbers`). Hence `paper_numbers.py`. The output file keeps the name `numbers.json`.

Naming. Lower-case dotted names, arms with the dash dropped (`B-soup4-align` is `bsoup4align`, `P-REAP` is `preap`).
Models: `qwen` (Qwen3.5-35B-A3B, full precision for the weight and pair measures), `qwen4bit` (the 4-bit control),
`gemma`, `nemotron`. Cells of the answer runs: `<model>.r<rate>.<arm>.<family>_correct` for Qwen (one calibration
draw), `<model>.r<rate>.d<draw>.<arm>.<family>_correct` for Gemma, `<model>.full.<family>_correct` for the full model.
A name ending in `_share` is a fraction between 0 and 1 (`check_numbers.py` multiplies it by 100 for a printed
percent); a name ending in `_points` is in points of a family score (0 to 100); a name ending in `_correct`, `_count`,
`_items` is a count of items.

What each family reads, and what it refuses:
- Item counts, thresholds, calibration size: `feasibility/level2.json` against `feasibility/models/gemma4/tier3.json`
  (refused when the two differ).
- Model facts, weight measures, pair counts, shared component, selection shares of the new rows, removed gate share:
  `feasibility/models/summary.json`, after its recorded input hashes are checked against the current files (a changed
  input refuses the run: regenerate the summary first); `feasibility/models/nemotron/facts.md` for the 52 layers;
  `feasibility/level2/selection_share.json` for the Qwen member counts; `.../shared.json` for the layers with a similar
  pair.
- Layer error: `feasibility/level1.json`, mean of the per-layer error over the layers.
- Answer scores: the record files under `runs/design/` (Qwen), `runs/gemma4/design/` (Gemma, draws D1 and D2) and
  `runs/nemotron/design/` (Nemotron, draw D1 only). A run folder is refused when its meta file or a record names
  another arm, rate, draw, family or role, when an item is missing or twice, when a score is not 0 or 1. The totals are
  then checked against `level2.json` (Qwen), `tier3.json` (Gemma D1; `nemotron/tier3.json` for Nemotron) and the code
  rescores (`qwen-rescore.json`, `tier3.rescore.json`, which cover D2 too; `nemotron/tier3.rescore.json`): a
  disagreement refuses the run. This is how the corrected Gemma P-REAP code records (A0.34: 25 of 50, stored as 4) are
  enforced. For Nemotron the same file also carries the pooled pairs and the lines of the stop rule of A0.36: both are
  recomputed from the records and a difference refuses the run; its design items, calibration size, calibration draw,
  rates and thresholds must be those of `level2.json` and of the Gemma `tier3.json`; a run folder that it does not list,
  a rescore entry that is missing and a second draw are refused.
- Parity: the parity files of every Gemma spec (`tier3/specs`, `tier3.D2/specs`), of every Nemotron spec
  (`nemotron/tier3/specs`) and `checks/parity.json` (Qwen).
- Rescore: the three rescore files, the log of the Qwen closing round before its fix, and the log of the second rescore
  of the Nemotron code records (`nemotron/tier3/logs/rescore.audit.out`, which must have checked every record of every
  run).

Choices the protocol does not fix (also listed in the report to the author):
- Which pairs of arms get paired counts: every arm against B-zero at the same rate and draw, B-zero against P-REAP, and
  for Gemma S1-avg against S1-zero, P-REAP and S1-rep. Counts are `only_first`, `only_second`, `differ` (their sum)
  over the pooled items and per family; a difference in points is the first family score minus the second.
- "A lead holds on both draws" is `points >= stop_rule_points` (8) of B-soup4-align over B-zero on D1 and on D2, the
  letter of A0.32 ("8 points or more").
- Draw-to-draw movement is the absolute difference between D1 and D2 correct items (and its points) per arm, rate and
  family, for the arms that have both draws.
- The records, not a summary file, are the source of every correct count: the summaries are used to check them.
- Claim values (`qwen.r<rate>.claim.*`, `gemma.r50.claim.*`): the largest family difference, in points, behind the
  draft's sentences of the form "no arm differs from answer nothing by 8 points". Qwen: over every arm but TIES against
  B-zero, over the three soup arms against B-zero (`..._soups_vs_bzero`), over every arm but TIES against the full
  model, and the smallest difference of the TIES arm to B-zero. Gemma: S1-avg against S1-zero. Nemotron
  (`nemotron.r<rate>.claim.max_abs_points_soups_vs_bzero`: B-soup1 and B-soup4-align against B-zero, as for Qwen;
  `nemotron.claim.stop_rule.largest_lead_points`: the largest signed lead of B-soup1 or B-soup4-align over B-zero in any
  family at either rate, the number of A0.37; `nemotron.claim.stop_rule.leads_count`: the cells where that lead is at
  least `protocol.stop_rule_points`). They are numbers, not verdicts.
- Nemotron has one draw: its names carry no draw (`nemotron.r50.bzero.math_correct`), as Qwen's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent  # root of the repository
DATA = REPO / "measurements"  # feasibility/, runs/, checks/, items/: the files the numbers are read from
FAMILIES = ("math", "code", "short_qa", "classification")
Numbers = dict[str, int | float]

LEVEL2 = "feasibility/level2.json"
TIER3 = "feasibility/models/gemma4/tier3.json"
PAIRS = "feasibility/level2/pairs.json"
SUMMARY = "feasibility/models/summary.json"
SELECTION = "feasibility/level2/selection_share.json"
LEVEL1 = "feasibility/level1.json"
QWEN_RESCORE = "feasibility/models/qwen-rescore.json"
GEMMA_RESCORE = "feasibility/models/gemma4/tier3.rescore.json"
QWEN_PARITY = "checks/parity.json"
CLOSING_LOG = "feasibility/level2/logs/audit.closing.rescore_before_fix.out"
NEMOTRON_FACTS = "feasibility/models/nemotron/facts.md"
NEMOTRON_TIER3 = "feasibility/models/nemotron/tier3.json"
NEMOTRON_RESCORE = "feasibility/models/nemotron/tier3.rescore.json"
NEMOTRON_AUDIT = "feasibility/models/nemotron/tier3/logs/rescore.audit.out"
GEMMA_PARITY_DIRS = ("feasibility/models/gemma4/tier3/specs", "feasibility/models/gemma4/tier3.D2/specs")
NEMOTRON_PARITY_DIRS = ("feasibility/models/nemotron/tier3/specs",)
SOUP_ARMS = ("bsoup1", "bsoup4", "bsoup4align")  # the arms that merge removed experts into soups, redirect format
RUN_BASE = {"qwen": "runs/design", "gemma": "runs/gemma4/design", "nemotron": "runs/nemotron/design"}
ALLOWED_DRAWS = {"nemotron": (0, 1)}  # A0.37: no second draw was built; 0 is the full model
NEMOTRON_REUSE_ARMS = ("B-soup1", "B-soup4-align")  # the reuse arms of the stop rule of A0.36
SUMMARY_ROW = {"qwen": "Qwen full", "qwen4bit": "Qwen 4-bit", "gemma": "gemma4", "nemotron": "nemotron"}
SHARED_FILE = {
    "qwen": "feasibility/models/qwen-full/shared.json",
    "qwen4bit": "feasibility/models/qwen-4bit/shared.json",
    "gemma": "feasibility/models/gemma4/shared.json",
    "nemotron": "feasibility/models/nemotron/shared.json",
}
RAW_PAIR_FILE = {
    "qwen": PAIRS,
    "gemma": "feasibility/models/gemma4/tier2.json",
    "nemotron": "feasibility/models/nemotron/tier2.json",
}


class NumbersError(Exception):
    """A result file is missing, malformed or inconsistent. The message names the file and the item."""


# ---- reading ---------------------------------------------------------------------------------------------------


def arm_key(arm: str) -> str:
    """`B-soup4-align` -> `bsoup4align`."""
    return arm.lower().replace("-", "")


def read_json(root: Path, rel: str) -> Any:
    path = root / rel
    if not path.is_file():
        raise NumbersError(f"{rel}: file not found")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise NumbersError(f"{rel}: not valid JSON ({exc})") from exc


def dig(obj: Any, rel: str, *path: str | int) -> Any:
    """`obj[path[0]][path[1]]...`, or an error that names the file and the key that is missing."""
    cur = obj
    for step in path:
        try:
            cur = cur[step]
        except (KeyError, IndexError, TypeError):
            where = ".".join(str(p) for p in path)
            raise NumbersError(f"{rel}: missing key {where} (nothing at {step!r})") from None
    return cur


def merge(*parts: Mapping[str, int | float]) -> Numbers:
    out: Numbers = {}
    for part in parts:
        for name, value in part.items():
            if name in out:
                raise NumbersError(f"{name}: produced twice by two families of numbers")
            out[name] = value
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(root: Path) -> dict[str, Any]:
    """`summary.json`, after the hash of each of its inputs is compared with the file on disk."""
    data = read_json(root, SUMMARY)
    for rel, recorded in dig(data, SUMMARY, "inputs").items():
        path = root / rel
        if not path.is_file():
            raise NumbersError(f"{SUMMARY}: its input {rel} is missing")
        if sha256_file(path) != recorded:
            raise NumbersError(
                f"{SUMMARY}: its input {rel} changed since the summary was written (hash differs); "
                "regenerate the summary"
            )
    return data  # type: ignore[no-any-return]


def summary_row(root: Path, model: str) -> dict[str, Any]:
    short = SUMMARY_ROW[model]
    for row in dig(summary(root), SUMMARY, "rows"):
        if row.get("short") == short:
            return row  # type: ignore[no-any-return]
    raise NumbersError(f"{SUMMARY}: no row named {short!r}")


# ---- design, models, weights, pairs ----------------------------------------------------------------------------


def _same(root: Path, key: str) -> Any:
    """The value of `key` in level2.json, which must equal the one in tier3.json."""
    a = dig(read_json(root, LEVEL2), LEVEL2, key)
    b = dig(read_json(root, TIER3), TIER3, key)
    if a != b:
        raise NumbersError(f"{key} differs between {TIER3} ({b}) and {LEVEL2} ({a})")
    return a


def design_numbers(root: Path) -> Numbers:
    level2, tier3 = read_json(root, LEVEL2), read_json(root, TIER3)
    items = _same(root, "design_items")
    out: Numbers = {f"design.items.{k}": int(v) for k, v in items.items()}
    out["design.calibration_prompts"] = int(_same(root, "calibration_prompts"))
    out["design.probe_tokens"] = int(dig(read_json(root, PAIRS), PAIRS, "settings", "probe_tokens"))
    for key in ("resolution_points", "wide_margin_points"):
        a = dig(level2, LEVEL2, "thresholds", key)
        b = dig(tier3, TIER3, "thresholds", key)
        if a != b:
            raise NumbersError(f"thresholds.{key} differs between {TIER3} ({b}) and {LEVEL2} ({a})")
        out[f"protocol.{key}"] = float(a)
    out["protocol.stop_rule_points"] = float(dig(tier3, TIER3, "thresholds", "stop_rule_points"))
    rates = sorted(int(k) for k in dig(tier3, TIER3, "rates"))
    if len(rates) != 2:
        raise NumbersError(f"{TIER3}: expected two rates, found {rates}")
    out["design.rate.low_share"], out["design.rate.high_share"] = rates[0] / 100, rates[1] / 100
    return out


def model_numbers(root: Path) -> Numbers:
    out: Numbers = {}
    for model in ("qwen", "gemma", "nemotron"):
        row = summary_row(root, model)
        out[f"model.{model}.moe_layers"] = int(row["layers"])
        out[f"model.{model}.experts"] = int(row["experts"])
        out[f"model.{model}.top_k"] = int(row["top_k"])
    facts = root / NEMOTRON_FACTS
    if not facts.is_file():
        raise NumbersError(f"{NEMOTRON_FACTS}: file not found")
    found = re.search(r"^- (\d+) of (\d+) layers", facts.read_text(), flags=re.MULTILINE)
    if not found:
        raise NumbersError(f"{NEMOTRON_FACTS}: no line of the form '- N of M layers' for the MoE layers")
    moe, total = int(found.group(1)), int(found.group(2))
    if moe != out["model.nemotron.moe_layers"]:
        raise NumbersError(f"{NEMOTRON_FACTS}: {moe} MoE layers, but {SUMMARY} says {out['model.nemotron.moe_layers']}")
    out["model.nemotron.total_layers"] = total
    return out


def weight_numbers(root: Path) -> Numbers:
    out: Numbers = {}
    for model in SUMMARY_ROW:
        level0 = dig(summary_row(root, model), SUMMARY, "level0")
        out[f"weights.{model}.cosine"] = level0["weight cosine both"]
        out[f"weights.{model}.sign_agreement"] = level0["sign agreement both"]
        out[f"weights.{model}.mean_expert_ratio"] = level0["mean-expert ratio both"]
        out[f"weights.{model}.difference_ratio"] = level0["difference ratio both"]
    return out


def _pair_block(prefix: str, block: Mapping[str, Any], rel: str) -> Numbers:
    out: Numbers = {f"{prefix}.total": int(dig(block, rel, "pairs"))}
    for tag, key in (("ge01", "ge_0.1"), ("ge02", "ge_0.2"), ("ge05", "ge_0.5")):
        out[f"{prefix}.{tag}_count"] = int(dig(block, rel, "counts", key))
        out[f"{prefix}.{tag}_share"] = float(dig(block, rel, "shares", key))
    out[f"{prefix}.max"] = float(dig(block, rel, "max"))
    out[f"{prefix}.p99_9"] = float(dig(block, rel, "p99_9"))
    return out


def pair_numbers(root: Path) -> Numbers:
    settings = dig(read_json(root, PAIRS), PAIRS, "settings")
    thresholds = dict(zip(("ge01", "ge02", "ge05"), settings["thresholds"], strict=True))
    out: Numbers = {f"pairs.threshold.{tag}": float(v) for tag, v in thresholds.items()}
    for model in SUMMARY_ROW:
        row = summary_row(root, model)
        out.update(_pair_block(f"pairs.{model}.raw", dig(row, SUMMARY, "pairs"), SUMMARY))
        out.update(_pair_block(f"pairs.{model}.centered", dig(row, SUMMARY, "shared", "pairs"), SUMMARY))
        rel = SHARED_FILE[model]
        pooled = dig(read_json(root, rel), rel, "pairs", "pooled")
        out[f"pairs.{model}.centered.layers"] = int(pooled["layers"])
        out[f"pairs.{model}.centered.ge05_layers"] = int(dig(pooled, rel, "layers_with_a_similar_pair", "all"))
    return out


def shared_numbers(root: Path) -> Numbers:
    out: Numbers = {}
    for model in SUMMARY_ROW:
        shared = dig(summary_row(root, model), SUMMARY, "shared")
        for stat in ("mean", "min", "max"):
            suffix = "norm_share" if stat == "mean" else f"norm_share_{stat}"
            out[f"shared.{model}.{suffix}"] = float(dig(shared, SUMMARY, "norm_share", stat))
        out[f"shared.{model}.cosine_with_mean"] = float(dig(shared, SUMMARY, "expert_cosine", "mean"))
    return out


def selection_numbers(root: Path) -> Numbers:
    out: Numbers = {}
    for model in SUMMARY_ROW:
        rows = summary_row(root, model).get("new_rows")
        if rows is None:  # the 4-bit control measures weights and pairs only
            continue
        for arm in ("S1-avg", "S4-avg"):
            out[f"selection.{model}.{arm_key(arm)}.new_row_share"] = float(dig(rows, SUMMARY, arm, "share_new"))
            out[f"selection.{model}.{arm_key(arm)}.members_share"] = float(dig(rows, SUMMARY, arm, "share_members"))
    selection = read_json(root, SELECTION)
    stock = dig(selection, SELECTION, "stock", "S1-avg.r50", "mean", "groups", 0)
    out["selection.qwen.s1avg.members"] = int(stock["members"])
    out["selection.qwen.s1avg.new_row_share_max_layer"] = float(stock["share_new_max"])
    redirect = dig(selection, SELECTION, "redirect", "B-soup1.r50", "mean", "all_removed")
    out["selection.qwen.bsoup1.members"] = int(redirect["members"])
    out["selection.qwen.bsoup1.members_share"] = float(redirect["share"])
    return out


def removal_numbers(root: Path) -> Numbers:
    out: Numbers = {}
    for model in ("qwen", "gemma", "nemotron"):
        removal = summary_row(root, model).get("removal") or {}
        for rate, cell in removal.items():
            out[f"removal.{model}.r{rate}.gate_share"] = float(dig(cell, SUMMARY, "gate_calibration"))
            out[f"removal.{model}.r{rate}.selection_share"] = float(dig(cell, SUMMARY, "selection_calibration"))
    return out


def layer_error_numbers(root: Path) -> Numbers:
    """Mean over the MoE layers of the layer error of each arm (Level 1, REAP kept set, full-model inputs)."""
    layers = dig(read_json(root, LEVEL1), LEVEL1, "layers")
    if sorted(int(k) for k in layers) != list(range(len(layers))):
        raise NumbersError(f"{LEVEL1}: the layers are not numbered 0 to {len(layers) - 1}")
    out: Numbers = {}
    rates = sorted(dig(layers["0"], LEVEL1, "rates"), key=int)
    if rates != ["25", "50"]:
        raise NumbersError(f"{LEVEL1}: expected the rates 25 and 50, found {rates}")
    out["layer_error.rate.low_share"], out["layer_error.rate.high_share"] = int(rates[0]) / 100, int(rates[1]) / 100
    for rate in rates:
        arms = sorted(dig(layers["0"], LEVEL1, "rates", rate, "arms"))
        for arm in arms:
            errors = [dig(layers[str(i)], LEVEL1, "rates", rate, "arms", arm, "error") for i in range(len(layers))]
            out[f"layer_error.qwen.r{rate}.{arm_key(arm)}"] = statistics.fmean(errors)
    return out


# ---- the answer runs -------------------------------------------------------------------------------------------

Cell = dict[int, int]  # item id -> score (0 or 1)


class Run:
    """One run folder: the score of every item of every family."""

    def __init__(self, arm: str, rate: int, draw: int, items: dict[str, Cell], rel: str) -> None:
        self.arm, self.rate, self.draw, self.items, self.rel = arm, rate, draw, items, rel

    def correct(self, family: str) -> int:
        return sum(self.items[family].values())


def _read_family(root: Path, rel: str, arm: str, rate: int, draw: int, family: str, expected: int) -> Cell:
    path = root / rel
    if not path.is_file():
        raise NumbersError(f"{rel}: file not found")
    cell: Cell = {}
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise NumbersError(f"{rel} line {number}: not valid JSON ({exc})") from exc
        for key, want in (("arm", arm), ("rate", rate), ("draw", draw), ("family", family), ("role", "design")):
            if record.get(key) != want:
                raise NumbersError(f"{rel} line {number}: {key} is {record.get(key)!r}, the run folder says {want!r}")
        item, score = record.get("item_id"), record.get("score")
        if score not in (0, 1) or isinstance(score, bool):
            raise NumbersError(f"{rel} line {number}: score {score!r} is not 0 or 1")
        if item in cell:
            raise NumbersError(f"{rel} line {number}: item {item} twice")
        cell[item] = int(score)
    if len(cell) != expected:
        raise NumbersError(f"{rel}: {len(cell)} records, design_items says {expected}")
    return cell


def read_runs(root: Path, model: str, items: Mapping[str, int]) -> dict[tuple[str, int, int], Run]:
    base = root / RUN_BASE[model]
    runs: dict[tuple[str, int, int], Run] = {}
    for folder in sorted(base.glob("*/r*/D*")):
        if not folder.is_dir():
            continue
        arm, rate_dir, draw_dir = folder.parts[-3:]
        rate, draw = int(rate_dir[1:]), int(draw_dir[1:])
        rel = f"{RUN_BASE[model]}/{arm}/{rate_dir}/{draw_dir}"
        if draw not in ALLOWED_DRAWS.get(model, (draw,)):
            raise NumbersError(f"{rel}: draw {draw} found; the study has draw 1 only for {model} (A0.37)")
        meta_rel = f"{rel}/meta.json"
        meta = read_json(root, meta_rel)
        for key, want in (("arm", arm), ("rate", rate), ("draw", draw), ("role", "design")):
            if meta.get(key) != want:
                raise NumbersError(f"{meta_rel}: {key} is {meta.get(key)!r}, the run folder says {want!r}")
        cells = {f: _read_family(root, f"{rel}/records.{f}.jsonl", arm, rate, draw, f, items[f]) for f in FAMILIES}
        runs[(arm, rate, draw)] = Run(arm, rate, draw, cells, rel)
    if not runs:
        raise NumbersError(f"{RUN_BASE[model]}: no run folder found")
    return runs


def _agree(rel: str, label: str, family: str, stated: int, run: Run) -> None:
    got = run.correct(family)
    if stated != got:
        raise NumbersError(f"{rel}: {label}, {family}: it says {stated} correct, the records at {run.rel} give {got}")


def _find(runs: Mapping[tuple[str, int, int], Run], rel: str, arm: str, rate: int, draw: int = 1) -> Run:
    key = (arm, 0, 0) if arm == "Full" else (arm, rate, draw)
    if key not in runs:
        raise NumbersError(f"{rel}: it lists {arm} at {rate}%, but there is no run folder for it")
    return runs[key]


def _check_scores(runs: Mapping[tuple[str, int, int], Run], rel: str, scores: Mapping[str, Any], rate: int) -> None:
    for arm, families in scores.items():
        run = _find(runs, rel, arm, rate)
        for family in FAMILIES:
            _agree(rel, f"{arm} at {rate}%", family, int(dig(families, rel, family, "correct")), run)


def _check_rescore(root: Path, rel: str, runs: Mapping[tuple[str, int, int], Run], prefix: str) -> None:
    data = read_json(root, rel)
    for entry in dig(data, rel, "runs"):
        name = entry["run"]
        if not name.startswith(prefix):
            continue
        arm, rate_dir, draw_dir = name[len(prefix) :].split("/")
        run = _find(runs, rel, arm, int(rate_dir[1:]), int(draw_dir[1:]))
        stated, got = int(entry["recomputed_correct"]), run.correct("code")
        if stated != got:
            raise NumbersError(
                f"{rel}: {name}: sandbox rescore recomputed {stated} correct code items, the records give {got}"
            )


def _pair(a: Run, b: Run) -> Numbers:
    """Paired counts and differences of two runs on the same items: `only_first`, `only_second`, `differ`, per
    family."""
    out: Numbers = {}
    total = Counter[str]()
    for family in FAMILIES:
        ca, cb = a.items[family], b.items[family]
        if ca.keys() != cb.keys():
            raise NumbersError(f"{a.rel} and {b.rel}: {family} records are not on the same items")
        first = sum(1 for i in ca if ca[i] == 1 and cb[i] == 0)
        second = sum(1 for i in ca if ca[i] == 0 and cb[i] == 1)
        out[f"{family}_only_first"], out[f"{family}_only_second"] = first, second
        out[f"{family}_points"] = 100.0 * (sum(ca.values()) - sum(cb.values())) / len(ca)
        total["only_first"] += first
        total["only_second"] += second
        total["items"] += len(ca)
    out["only_first"], out["only_second"] = total["only_first"], total["only_second"]
    out["differ"] = total["only_first"] + total["only_second"]
    out["items"] = total["items"]
    return out


def _cell_numbers(prefix: str, run: Run) -> Numbers:
    out: Numbers = {}
    for family in FAMILIES:
        out[f"{prefix}.{family}_correct"] = run.correct(family)
        out[f"{prefix}.{family}_points"] = 100.0 * run.correct(family) / len(run.items[family])
    return out


def _prefix(model: str, run: Run) -> str:
    if run.arm == "Full":
        return f"{model}.full"
    draw = f".d{run.draw}" if model == "gemma" else ""
    return f"{model}.r{run.rate}{draw}.{arm_key(run.arm)}"


def _pair_prefix(model: str, rate: int, draw: int, a: str, b: str) -> str:
    draw_part = f".d{draw}" if model == "gemma" else ""
    return f"{model}.r{rate}{draw_part}.pair.{arm_key(a)}_vs_{arm_key(b)}"


def _pairs_wanted(model: str, present: set[str]) -> list[tuple[str, str]]:
    """Every arm against B-zero, B-zero against P-REAP, and the Gemma control pairs, where both arms were run."""
    wanted = [(a, "B-zero") for a in sorted(present) if a not in ("B-zero", "Full")]
    wanted.append(("B-zero", "P-REAP"))
    if model == "gemma":
        wanted += [("S1-avg", "S1-zero"), ("S1-avg", "P-REAP"), ("S1-avg", "S1-rep")]
    return [(a, b) for a, b in wanted if a in present and b in present]


def score_numbers(root: Path) -> Numbers:
    items_all = dig(read_json(root, LEVEL2), LEVEL2, "design_items")
    items = {f: int(items_all[f]) for f in FAMILIES}
    level2, tier3 = read_json(root, LEVEL2), read_json(root, TIER3)
    out: Numbers = {}
    for model in ("qwen", "gemma", "nemotron"):
        runs = read_runs(root, model, items)
        if model == "qwen":
            _check_scores(runs, LEVEL2, dig(level2, LEVEL2, "scores"), 50)
            _check_scores(runs, LEVEL2, dig(level2, LEVEL2, "rate75", "scores"), 75)
            for rate in ("50", "75"):
                _check_scores(runs, LEVEL2, dig(level2, LEVEL2, "closing", "rates", rate, "scores"), int(rate))
            _check_rescore(root, QWEN_RESCORE, runs, "design/")
        elif model == "gemma":
            for rate, block in dig(tier3, TIER3, "rates").items():
                _check_scores(runs, TIER3, dig(block, TIER3, "scores"), int(rate))
            _check_rescore(root, GEMMA_RESCORE, runs, "gemma4/design/")
        else:
            _check_nemotron(root, runs, level2, tier3)
        for run in runs.values():
            out.update(_cell_numbers(_prefix(model, run), run))
        out.update(_pair_numbers(model, runs))
        if model == "qwen":
            out.update(_qwen_claims(out))
        elif model == "gemma":
            out.update(_gemma_claims(runs, dig(tier3, TIER3, "thresholds", "stop_rule_points")))
        else:
            threshold = dig(read_json(root, NEMOTRON_TIER3), NEMOTRON_TIER3, "thresholds", "stop_rule_points")
            out.update(_nemotron_claims(out, float(threshold)))
    return out


def _check_nemotron(root: Path, runs: Mapping[tuple[str, int, int], Run], level2: Any, tier3: Any) -> None:
    """Everything that `nemotron/tier3.json` and its rescore file say about the Nemotron records.

    The header (items, calibration, rates, thresholds) must be that of the other models; each score and each code
    rescore must agree with the records; every run folder must be listed and have a rescore entry; the pooled pairs and
    the lines of the stop rule are recomputed from the records.
    """
    rel = NEMOTRON_TIER3
    data = read_json(root, rel)
    if dig(data, rel, "design_items") != dig(level2, LEVEL2, "design_items"):
        raise NumbersError(f"{rel}: design_items {data['design_items']} differ from {LEVEL2} {level2['design_items']}")
    if dig(data, rel, "calibration_prompts") != dig(level2, LEVEL2, "calibration_prompts"):
        raise NumbersError(
            f"{rel}: calibration_prompts {data['calibration_prompts']} differ from {LEVEL2} "
            f"{level2['calibration_prompts']}"
        )
    if dig(data, rel, "calibration_draw") != 1:
        raise NumbersError(f"{rel}: calibration_draw is {data['calibration_draw']}, the records are those of draw 1")
    for key in ("resolution_points", "wide_margin_points", "stop_rule_points"):
        mine, other = dig(data, rel, "thresholds", key), dig(tier3, TIER3, "thresholds", key)
        if mine != other:
            raise NumbersError(f"{rel}: thresholds.{key} is {mine}, {TIER3} says {other}")
    rates = dig(data, rel, "rates")
    if sorted(rates) != sorted(dig(tier3, TIER3, "rates")):
        raise NumbersError(f"{rel}: rates {sorted(rates)} differ from {TIER3} {sorted(tier3['rates'])}")
    for rate, block in rates.items():
        scores = dig(block, rel, "scores")
        _check_scores(runs, rel, scores, int(rate))
        for arm in sorted({a for (a, r, _) in runs if r == int(rate) or a == "Full"} - set(scores)):
            raise NumbersError(f"{rel}: {arm} at {rate}% has a run folder, but is not listed in its scores")
        _check_pooled(runs, rel, int(rate), dig(block, rel, "pooled"))
    _check_stop_rule_lines(runs, rel, dig(data, rel, "stop_rule", "lines"), sorted(int(r) for r in rates))
    _check_rescore(root, NEMOTRON_RESCORE, runs, "nemotron/design/")
    listed = {entry["run"] for entry in dig(read_json(root, NEMOTRON_RESCORE), NEMOTRON_RESCORE, "runs")}
    for run in runs.values():
        name = f"nemotron/design/{run.arm}/r{run.rate}/D{run.draw}"
        if name not in listed:
            raise NumbersError(f"{NEMOTRON_RESCORE}: no rescore entry for {name}")


def _check_pooled(runs: Mapping[tuple[str, int, int], Run], rel: str, rate: int, pooled: list[Any]) -> None:
    for entry in pooled:
        first, second = entry["first"], entry["second"]
        got = _pair(_find(runs, rel, first, rate), _find(runs, rel, second, rate))
        for key in ("only_first", "only_second", "items"):
            if int(dig(entry, rel, key)) != got[key]:
                raise NumbersError(
                    f"{rel}: pooled pair {first} against {second} at {rate}%: {key} is {entry[key]}, "
                    f"the records give {got[key]}"
                )


def _check_stop_rule_lines(
    runs: Mapping[tuple[str, int, int], Run], rel: str, lines: list[Any], rates: list[int]
) -> None:
    seen: set[tuple[str, int, str]] = set()
    for line in lines:
        arm, family, rate = line["arm"], line["family"], int(line["rate_percent"])
        reference = dig(line, rel, "reference")
        got = _pair(_find(runs, rel, arm, rate), _find(runs, rel, reference, rate))[f"{family}_points"]
        stated = float(dig(line, rel, "difference_points"))
        if not math.isclose(stated, got, abs_tol=1e-9):
            raise NumbersError(
                f"{rel}: stop_rule line {arm} against {reference}, {family}, {rate}%: it says {stated} points, "
                f"the records give {got}"
            )
        seen.add((arm, rate, family))
    expected = {(arm, rate, f) for arm in NEMOTRON_REUSE_ARMS for rate in rates for f in FAMILIES}
    if seen != expected:
        raise NumbersError(
            f"{rel}: stop_rule lines are not the reuse arms at every rate and family ({len(seen)} found)"
        )


def _pair_numbers(model: str, runs: Mapping[tuple[str, int, int], Run]) -> Numbers:
    out: Numbers = {}
    for rate in sorted({r for (_, r, _) in runs if r}):
        for draw in sorted({d for (_, r, d) in runs if r == rate}):
            present = {arm for (arm, r, d) in runs if r == rate and d == draw}
            for a, b in _pairs_wanted(model, present):
                prefix = _pair_prefix(model, rate, draw, a, b)
                out.update({f"{prefix}.{k}": v for k, v in _pair(runs[(a, rate, draw)], runs[(b, rate, draw)]).items()})
    return out


def _qwen_claims(numbers: Mapping[str, int | float]) -> Numbers:
    out: Numbers = {}
    for rate in (50, 75):
        plain, soups, ties = [], [], []
        for name, value in numbers.items():
            m = re.fullmatch(rf"qwen\.r{rate}\.pair\.(\w+)_vs_bzero\.(math|code|short_qa|classification)_points", name)
            if not m:
                continue
            if m.group(1) == "bsoup4ties":
                ties.append(abs(value))
                continue
            plain.append(abs(value))
            if m.group(1) in SOUP_ARMS:
                soups.append(abs(value))
        if plain:
            out[f"qwen.r{rate}.claim.max_abs_points_vs_bzero_excluding_ties"] = max(plain)
        if soups:
            out[f"qwen.r{rate}.claim.max_abs_points_soups_vs_bzero"] = max(soups)
        if ties:
            out[f"qwen.r{rate}.claim.min_abs_points_vs_bzero_ties"] = min(ties)
        away = [
            abs(numbers[f"qwen.r{rate}.{arm}.{f}_points"] - numbers[f"qwen.full.{f}_points"])
            for arm in {n.split(".")[2] for n in numbers if re.fullmatch(rf"qwen\.r{rate}\.\w+\.math_points", n)}
            if arm != "bsoup4ties"
            for f in FAMILIES
        ]
        if away:
            out[f"qwen.r{rate}.claim.max_abs_points_vs_full_excluding_ties"] = max(away)
    return out


def _nemotron_claims(numbers: Mapping[str, int | float], threshold: float) -> Numbers:
    """The claim values of Nemotron: B-soup1 and B-soup4-align against B-zero (A0.36, A0.37)."""
    out: Numbers = {}
    leads: list[float] = []
    for rate in (50, 75):
        points = [
            numbers[f"nemotron.r{rate}.pair.{arm_key(arm)}_vs_bzero.{f}_points"]
            for arm in NEMOTRON_REUSE_ARMS
            for f in FAMILIES
        ]
        out[f"nemotron.r{rate}.claim.max_abs_points_soups_vs_bzero"] = max(abs(v) for v in points)
        leads += points
    out["nemotron.claim.stop_rule.largest_lead_points"] = max(leads)
    out["nemotron.claim.stop_rule.leads_count"] = sum(1 for v in leads if v >= threshold)
    return out


def _gemma_claims(runs: Mapping[tuple[str, int, int], Run], threshold: float) -> Numbers:
    out: Numbers = {}
    for rate in sorted({r for (_, r, _) in runs if r}):
        a, z = ("S1-avg", rate, 1), ("S1-zero", rate, 1)
        if a in runs and z in runs:
            pair = _pair(runs[a], runs[z])
            out[f"gemma.r{rate}.claim.s1avg_vs_s1zero.max_abs_points"] = max(abs(pair[f"{f}_points"]) for f in FAMILIES)
        soup, zero = ("B-soup4-align", rate, 1), ("B-zero", rate, 1)
        soup2, zero2 = ("B-soup4-align", rate, 2), ("B-zero", rate, 2)
        if all(k in runs for k in (soup, zero, soup2, zero2)):
            d1, d2 = _pair(runs[soup], runs[zero]), _pair(runs[soup2], runs[zero2])
            for f in FAMILIES:
                out[f"gemma.r{rate}.lead_holds.{f}"] = int(
                    d1[f"{f}_points"] >= threshold and d2[f"{f}_points"] >= threshold
                )
    # draw-to-draw movement of the arms that have both draws
    biggest: dict[str, float] = {}
    for (arm, rate, draw), run1 in runs.items():
        run2 = runs.get((arm, rate, 2))
        if draw != 1 or run2 is None:
            continue
        for f in FAMILIES:
            n = len(run1.items[f])
            moved = abs(run2.correct(f) - run1.correct(f))
            prefix = f"gemma.draw_noise.{arm_key(arm)}.r{rate}.{f}"
            out[f"{prefix}_items"] = moved
            out[f"{prefix}_points"] = 100.0 * moved / n
            biggest[arm] = max(biggest.get(arm, 0.0), 100.0 * moved / n)
    for arm, value in biggest.items():
        out[f"gemma.draw_noise.{arm_key(arm)}.max_points"] = value
    if biggest:
        out["gemma.draw_noise.max_points"] = max(biggest.values())
    return out


# ---- checks that ran, rescores ---------------------------------------------------------------------------------


def _parity_specs(root: Path, folders: tuple[str, ...]) -> tuple[int, int, float]:
    """(layers compared, specs checked, tolerance) of the parity files of `folders`; every spec must have passed and
    must agree with the others on its layers and its tolerance."""
    specs: list[tuple[str, tuple[int, ...], float]] = []
    for folder in folders:
        files = sorted((root / folder).glob("*.parity.json"))
        if not files:
            raise NumbersError(f"{folder}: no parity file found")
        for path in files:
            rel = f"{folder}/{path.name}"
            data = read_json(root, rel)
            if data.get("passed") is not True:
                raise NumbersError(f"{rel}: the parity check did not pass")
            layers = tuple(int(r["layer"]) for r in dig(data, rel, "rows"))
            specs.append((rel, layers, float(dig(data, rel, "tolerance"))))
    ref_layers = Counter(layers for _, layers, _ in specs).most_common(1)[0][0]
    ref_tol = Counter(tol for _, _, tol in specs).most_common(1)[0][0]
    for rel, layers, tol in specs:
        if layers != ref_layers:
            raise NumbersError(
                f"{rel}: layers {list(layers)} ({len(layers)} layers), "
                f"the other specs have {list(ref_layers)} ({len(ref_layers)} layers)"
            )
        if tol != ref_tol:
            raise NumbersError(f"{rel}: tolerance {tol}, the other specs have {ref_tol}")
    return len(ref_layers), len(specs), ref_tol


def parity_numbers(root: Path) -> Numbers:
    gemma_layers, gemma_specs, gemma_tol = _parity_specs(root, GEMMA_PARITY_DIRS)
    nemotron_layers, nemotron_specs, nemotron_tol = _parity_specs(root, NEMOTRON_PARITY_DIRS)
    qwen = read_json(root, QWEN_PARITY)
    if qwen.get("passed") is not True:
        raise NumbersError(f"{QWEN_PARITY}: the parity check did not pass")
    return {
        "parity.gemma.layers_checked": gemma_layers,
        "parity.gemma.specs_checked": gemma_specs,
        "parity.gemma.tolerance": gemma_tol,
        "parity.nemotron.layers_checked": nemotron_layers,
        "parity.nemotron.specs_checked": nemotron_specs,
        "parity.nemotron.tolerance": nemotron_tol,
        "parity.qwen_full.layers_checked": len(dig(qwen, QWEN_PARITY, "details", "layers")),
        "parity.qwen_full.tolerance": float(dig(qwen, QWEN_PARITY, "arguments", "tolerance")),
    }


def rescore_numbers(root: Path) -> Numbers:
    qwen = read_json(root, QWEN_RESCORE)
    gemma = read_json(root, GEMMA_RESCORE)
    out: Numbers = {
        "rescore.qwen.runs": int(dig(qwen, QWEN_RESCORE, "totals", "runs")),
        "rescore.qwen.code_records": int(dig(qwen, QWEN_RESCORE, "totals", "code_records")),
        "rescore.qwen.mismatches": int(dig(qwen, QWEN_RESCORE, "totals", "mismatches")),
        "rescore.gemma.runs": int(dig(gemma, GEMMA_RESCORE, "totals", "runs")),
        "rescore.gemma.code_records": int(dig(gemma, GEMMA_RESCORE, "totals", "code_records")),
        "rescore.gemma.mismatches_found": int(dig(gemma, GEMMA_RESCORE, "totals", "mismatches")),
    }
    flagged = 0
    for entry in dig(gemma, GEMMA_RESCORE, "runs"):
        if entry["mismatches"]:
            flagged += 1
            arm, rate_dir, draw_dir = entry["run"].split("/")[-3:]
            prefix = f"rescore.gemma.{arm_key(arm)}.{rate_dir}.d{draw_dir[1:]}"
            out[f"{prefix}.stored_correct"] = int(entry["stored_correct"])
            out[f"{prefix}.recomputed_correct"] = int(entry["recomputed_correct"])
    out["rescore.gemma.runs_with_mismatches"] = flagged
    log = root / CLOSING_LOG
    if not log.is_file():
        raise NumbersError(f"{CLOSING_LOG}: file not found")
    lines = log.read_text().splitlines()
    head = re.search(r"(\d+) mismatches found", lines[0] if lines else "")
    if not head:
        raise NumbersError(f"{CLOSING_LOG}: the first line has no '<n> mismatches found'")
    listed = [m.group(1) for line in lines if (m := re.match(r"mismatch: (\S+)/records\.code\.jsonl item \d+", line))]
    if int(head.group(1)) != len(listed):
        raise NumbersError(
            f"{CLOSING_LOG}: the first line says {head.group(1)} mismatches found, the file lists {len(listed)}"
        )
    out["rescore.qwen.closing_before_fix.mismatches"] = len(listed)
    out["rescore.qwen.closing_before_fix.runs"] = len(set(listed))
    nemotron = _nemotron_rescore(root)
    out.update(nemotron)
    out["rescore.sandbox_failures_stored_as_wrong.runs"] = (
        len(set(listed)) + flagged + int(nemotron["rescore.nemotron.runs_with_mismatches"])
    )
    return out


AUDIT_HEAD = re.compile(r"(\d+) records checked, \d+ summary scores filled from the verdicts, (\d+) mismatches found")


def _nemotron_rescore(root: Path) -> Numbers:
    """The code rescore of the nine Nemotron runs (A0.37) and the second rescore, which checked every record."""
    data = read_json(root, NEMOTRON_RESCORE)
    entries = dig(data, NEMOTRON_RESCORE, "runs")
    totals = dig(data, NEMOTRON_RESCORE, "totals")
    if int(totals["runs"]) != len(entries):
        raise NumbersError(f"{NEMOTRON_RESCORE}: totals say {totals['runs']} runs, the file lists {len(entries)}")
    records = sum(int(e["code_records"]) for e in entries)
    if int(totals["code_records"]) != records:
        raise NumbersError(
            f"{NEMOTRON_RESCORE}: totals say {totals['code_records']} code records, the runs add up to {records}"
        )
    flagged = sum(1 for e in entries if e["mismatches"])
    mismatches = sum(len(e["mismatches"]) for e in entries)
    if int(totals["mismatches"]) != mismatches:
        raise NumbersError(
            f"{NEMOTRON_RESCORE}: totals say {totals['mismatches']} mismatches, the runs list {mismatches}"
        )
    log = root / NEMOTRON_AUDIT
    if not log.is_file():
        raise NumbersError(f"{NEMOTRON_AUDIT}: file not found")
    lines = log.read_text().splitlines()
    head = AUDIT_HEAD.search(lines[0] if lines else "")
    if not head:
        raise NumbersError(f"{NEMOTRON_AUDIT}: the first line has no '<n> records checked, ... <m> mismatches found'")
    total_items = int(dig(read_json(root, LEVEL2), LEVEL2, "design_items", "total"))
    if int(head.group(1)) != len(entries) * total_items:
        raise NumbersError(
            f"{NEMOTRON_AUDIT}: it checked {head.group(1)} records, the {len(entries)} runs of {total_items} items "
            f"are {len(entries) * total_items}"
        )
    return {
        "rescore.nemotron.runs": len(entries),
        "rescore.nemotron.code_records": records,
        "rescore.nemotron.mismatches": mismatches,
        "rescore.nemotron.runs_with_mismatches": flagged,
        "rescore.nemotron.audit.records_checked": int(head.group(1)),
        "rescore.nemotron.audit.mismatches": int(head.group(2)),
    }


# ---- the per-layer series of the pair figure -------------------------------------------------------------------

SERIES = {
    "qwen": {"raw": (PAIRS, ("layers",)), "centered": (SHARED_FILE["qwen"], ("pairs", "layers"))},
    "gemma": {
        "raw": ("feasibility/models/gemma4/tier2.json", ("pairs", "layers")),
        "centered": (SHARED_FILE["gemma"], ("pairs", "layers")),
    },
    "nemotron": {
        "raw": ("feasibility/models/nemotron/tier2.json", ("pairs", "layers")),
        "centered": (SHARED_FILE["nemotron"], ("pairs", "layers")),
    },
}
SERIES_ORDER = ("q05", "q25", "q50", "q75", "q95", "p99_9", "max")


def pair_distributions(root: Path) -> dict[str, dict[str, list[dict[str, float]]]]:
    """Per model, raw and centered: per layer the quantiles of the cosine between the outputs of two experts.

    The histograms were not stored; each layer has its 5th, 25th, 50th, 75th and 95th percentile, its mean, the 99.9th
    percentile and its maximum, over all pairs of the layer. The summary's input hashes are checked first, so that the
    series and `numbers.json` come from the same files. Refused: a layer count other than the summary's, layer numbers
    that do not increase, quantiles that are not in order.
    """
    summary(root)
    out: dict[str, dict[str, list[dict[str, float]]]] = {}
    for model, kinds in SERIES.items():
        expected = int(summary_row(root, model)["layers"])
        out[model] = {}
        for kind, (rel, path) in kinds.items():
            layers = dig(read_json(root, rel), rel, *path)
            if len(layers) != expected:
                raise NumbersError(f"{rel}: {len(layers)} layers, but {SUMMARY} says {expected}")
            ids = [int(entry["layer"]) for entry in layers]
            if ids != sorted(set(ids)):
                raise NumbersError(f"{rel}: the layer numbers are not increasing ({ids[:6]})")
            series = []
            for entry in layers:
                dist = dig(entry, rel, "distribution")
                stats = {k: float(dist[k]) for k in ("q05", "q25", "q50", "q75", "q95", "mean")}
                stats["p99_9"] = float(dig(entry, rel, "all", "p99_9"))
                stats["max"] = float(dig(entry, rel, "all", "max"))
                chain = [stats[k] for k in SERIES_ORDER]
                if chain != sorted(chain):
                    raise NumbersError(f"{rel}: layer {entry['layer']}: the quantiles are not ordered ({chain})")
                series.append({"layer": float(entry["layer"]), **stats})
            out[model][kind] = series
    return out


# ---- the no-model baseline -------------------------------------------------------------------------------------

BASELINE_DIR = "feasibility/baseline/No-model-design"


def baseline_numbers(root: Path) -> Numbers:
    """The baseline that uses no model: an empty answer for math, code and short QA, one label for classification.

    Read from the records; a missing file, a record of another arm, a non-empty answer in a family that must be empty
    and more than one label in classification stop the run.
    """
    items = {f: int(read_json(root, LEVEL2)["design_items"][f]) for f in FAMILIES}
    out: Numbers = {}
    for family in FAMILIES:
        rel = f"{BASELINE_DIR}/records.{family}.jsonl"
        cell = _read_family(root, rel, "No-model", 0, 0, family, items[family])
        records = [json.loads(line) for line in (root / rel).read_text().splitlines() if line.strip()]
        if family == "classification":
            if len({r["output"] for r in records}) != 1:
                raise NumbersError(f"{rel}: the baseline gives more than one label; it must give one label")
        elif any(r["output"] != "" or not r["format"]["empty"] for r in records):
            raise NumbersError(f"{rel}: the baseline must give an empty answer, and a record is not empty")
        out[f"baseline.{family}_correct"] = sum(cell.values())
        out[f"baseline.{family}_points"] = 100.0 * sum(cell.values()) / items[family]
    return out


# ---- the whole set ---------------------------------------------------------------------------------------------

FAMILY_FUNCTIONS = (
    design_numbers,
    model_numbers,
    weight_numbers,
    pair_numbers,
    shared_numbers,
    selection_numbers,
    removal_numbers,
    layer_error_numbers,
    score_numbers,
    parity_numbers,
    rescore_numbers,
    baseline_numbers,
)


def collect(root: Path = DATA) -> Numbers:
    return merge(*(fn(root) for fn in FAMILY_FUNCTIONS))


def dump(numbers: Mapping[str, int | float], path: Path) -> None:
    for name, value in numbers.items():
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
            raise NumbersError(f"{name}: {value!r} is not a finite number")
    path.write_text(json.dumps(dict(sorted(numbers.items())), indent=1) + "\n")


def write(root: Path, path: Path) -> Numbers:
    numbers = collect(root)
    dump(numbers, path)
    return numbers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write results/numbers.json from the result files.")
    parser.add_argument("--root", type=Path, default=DATA, help="folder of the result files (default: measurements/)")
    parser.add_argument("--out", type=Path, default=REPO / "results" / "numbers.json")
    args = parser.parse_args(argv)
    try:
        numbers = write(args.root, args.out)
    except NumbersError as exc:
        print(f"paper_numbers: {exc}", file=sys.stderr)
        return 2
    print(f"{len(numbers)} numbers written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
