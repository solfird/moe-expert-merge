"""The appendix tables of the report, from result files only: `python analysis/tables_gen.py --latex results/tables`.

Every number of these tables is read from a file: `results/numbers.json`, `PROTOCOL.md`, the parity and recheck files of
`feasibility/` and `checks/`, and the model and data cards of the local Hugging Face cache. Words are typed here, digits
are not.

Tables written (one `.tex` file each, `tab_<name>.tex` or `list_<name>.tex`), and the appendix part that includes them:
- `parity`, `kept`, `recipe`, `recheck`: the checks of every model and arm (appendix A).
- `behind`, `layer_error`, `draw_noise`: the numbers behind statements of the text (appendix B).
- `qwen4bit`: the Qwen 4-bit control (appendix C).
- `list_environment`, `list_models`, `list_data`, `list_scripts`, `list_limit`, `list_protocol`: text pieces of the
  appendix, with Reproduction (appendix D) among them.
`list_models` and `list_data` read a local Hugging Face cache: they are written only when `--hub` is given.
`list_scripts` is not written here.

Choices the protocol does not fix: the labels in words of the arms in the layer-error table, and the order of the rows.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tables_gen import Table, latex_escape, latex_table, markdown

Numbers = Mapping[str, float]

ARM_LABELS = {
    "preap": "Standard pruning",
    "bzero": "Answer nothing",
    "bconst": "Constant output for a removed expert",
    "brep4": "Four real experts, one per group",
    "bsoup1": "One soup",
    "bsoup4": "Four soups",
    "s1avg": "Stock format, one soup",
    "s1rep": "Stock format, one real expert",
    "s4avg": "Stock format, four soups",
    "s4align": "Stock format, four aligned soups",
    "s4rep": "Stock format, four real experts",
}
MODEL_LABELS = {"qwen": "Qwen3.5-35B-A3B", "gemma": "Gemma 4 26B A4B", "nemotron": "Nemotron 3.5 Lightning 30B A3B"}
FAMILIES = ("math", "code", "short_qa", "classification")
FAMILY_LABEL = {"math": "math", "code": "code", "short_qa": "short QA", "classification": "classification"}


class SourceError(Exception):
    """A file or a value that a table needs is missing or does not have the expected form."""


# ---- text helpers ----------------------------------------------------------------------------------------------


def n(numbers: Numbers, name: str) -> float:
    if name not in numbers:
        raise SourceError(f"{name}: not in numbers.json")
    return numbers[name]


def integer(value: float) -> str:
    return f"{int(value):,}"


def pct(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}%"


def _breakable(escaped: str) -> str:
    """Typewriter text that may break after a slash or an escaped underscore."""
    return escaped.replace("/", "/\\allowbreak{}").replace("\\_", "\\_\\allowbreak{}")


# ---- the protocol ----------------------------------------------------------------------------------------------

DATED = re.compile(r"^(?:### A\d+, |\*\*A0\.\d+ [^\n]*?, )(\d{4}-\d{2}-\d{2})", re.M)


def amendment_dates(protocol: str) -> tuple[int, str, str]:
    """(count, first date, last date) of the dated headings of the amendments of `PROTOCOL.md`.

    A dated heading is `### A0, <date>: ...` or `**A0.<n> <title>, <date>.**`; the numbered parts of the first
    amendment and the heading of the amendments to come carry no date and are not counted.
    """
    dates = DATED.findall(protocol)
    if not dates:
        raise SourceError("PROTOCOL.md: no dated amendment heading found")
    return len(dates), min(dates), max(dates)


def list_protocol(protocol: str) -> str:
    count, first, last = amendment_dates(protocol)
    return (
        f"The protocol and its {count} dated amendments, from {first} to {last}, are in the repository. Each "
        "amendment was written before the runs it governs."
    )


# ---- parity, kept experts, recheck -----------------------------------------------------------------------------

TIE = re.compile(r"except (\d+) tokens where the sets differ only at an exact tie \((\d+) tokens have an exact tie")
RECHECK = re.compile(r"(\d+) mismatch\(es\) in (\d+) values checked from the raw (\w+)")


def _load(path: Path) -> Any:
    if not path.is_file():
        raise SourceError(f"{path}: file not found")
    return json.loads(path.read_text())


def _parity_row(model: str, arm: str, removed: str, draw: str, data: Mapping[str, Any]) -> list[str]:
    layers = data.get("rows") or data["details"]["rows"]
    layer_ids = sorted({int(r["layer"]) for r in layers})
    summary = data.get("summary", "")
    tie = TIE.search(summary)
    ties = f"{tie.group(1)} of {tie.group(2)}" if tie else "none"
    result = "passed" if data["passed"] else "not passed"
    return [model, arm, removed, draw, ", ".join(map(str, layer_ids)), result, ties]


def parity_table(root: Path) -> Table:
    rows: list[list[str]] = []
    q = _load(root / "checks" / "parity.json")
    rows.append(["Qwen", "Full model", "-", "-", *_parity_row("", "", "", "", q)[4:]])
    g = _load(root / "feasibility/models/gemma4/parity.json")
    rows.append(["Gemma", "Full model", "-", "-", *_parity_row("", "", "", "", g)[4:]])
    nem = _load(root / "feasibility/models/nemotron/parity.json")
    rows.append(["Nemotron", "Full model", "-", "-", *_parity_row("", "", "", "", nem)[4:]])
    for model, model_folder, folder, draw in (
        ("Gemma", "gemma4", "tier3", "1"),
        ("Gemma", "gemma4", "tier3.D2", "2"),
        ("Nemotron", "nemotron", "tier3", "1"),
    ):
        for path in sorted((root / "feasibility/models" / model_folder / folder / "specs").glob("*.parity.json")):
            d = _load(path)
            rows.append([model, _arm_label(d["arm"]), f"{d['rate']}%", draw, *_parity_row("", "", "", "", d)[4:]])
    caption = (
        "Does each arm compute what a slow reference, written from the model's own code, computes? Checked on probe "
        "tokens. Layers: the layers compared. Exact ties: among the tokens where two experts tie exactly for the last "
        "selected place, the number where the two implementations picked different experts. Every arm was checked "
        "before its answers were scored."
    )
    header = ["Model", "Arm", "Removed", "Draw", "Layers", "Result", "Exact ties"]
    return Table("parity", caption, header, rows)


GEMMA_ARMS = {  # the arm labels of the Gemma and Nemotron parity rows
    "P-REAP": "Standard pruning",
    "B-zero": "Answer nothing",
    "B-soup1": "One soup",
    "B-soup4-align": "Four aligned soups",
    "S1-avg": "Merged soup behind its own row",
    "S1-rep": "Real expert behind the row",
    "S1-zero": "Zero expert behind the row",
}


def _arm_label(arm: str) -> str:
    if arm not in GEMMA_ARMS:
        raise SourceError(f"arm {arm}: no label")
    return GEMMA_ARMS[arm]


I7_LABELS = {
    "P-REAP": "Standard pruning",
    "S1-avg": "Stock format, one soup",
    "S1-rep": "Stock format, one real expert",
}


def kept_table(root: Path) -> Table:
    rows = []
    for path in sorted((root / "feasibility/level2/logs").glob("i7.*.json")):
        d = _load(path)
        arm = d["details"]["arm"]
        removed = "75%" if "r75" in path.name else "50%"
        rows.append(
            [
                I7_LABELS.get(arm, arm),
                removed,
                integer(d["details"]["layers"]),
                integer(d["details"]["compared"]),
                str(len(d["details"]["mismatches"])),
            ]
        )
    caption = (
        "Check that the kept experts are unchanged. For every built Qwen model, the stored 4-bit weight tensors of each "  # noqa: E501
        "kept expert are compared with the full model's. They must be identical."
    )
    return Table("kept", caption, ["Arm", "Removed", "Layers", "Tensors compared", "Differences"], rows)


SPEC_LINE = re.compile(r"(\S+) layer (\d+): forward on (\d+) probe tokens: largest gap (\S+), limit (\S+)")
PROBLEMS = re.compile(r"(\d+) problem\(s\)")
SPEC_ARMS = {"B-soup4-align": "Four aligned soups", "B-soup4-TIES": "TIES"}


def spec_check_row(name: str, text: str) -> list[str]:
    """One row of the single-layer check of a merge recipe, from the output file `spec_check.<arm>[.r75].out`."""
    line = SPEC_LINE.search(text)
    problems = PROBLEMS.search(text)
    if not line or not problems:
        raise SourceError(f"{name}: no forward line or no problem count")
    arm = line.group(1)
    if arm not in SPEC_ARMS:
        raise SourceError(f"arm {arm}: no label")
    removed = "75%" if ".r75." in name else "50%"
    return [SPEC_ARMS[arm], removed, line.group(2), line.group(3), problems.group(1), line.group(4), line.group(5)]


def recipe_table(root: Path) -> Table:
    files = sorted((root / "feasibility/level2/logs").glob("spec_check.*.out"))
    if not files:
        raise SourceError("feasibility/level2/logs: no spec_check files")
    rows = [spec_check_row(p.name, p.read_text()) for p in files]
    rows.sort(key=lambda r: (r[0], r[1]))
    caption = (
        "Check of the two merge recipes on one layer of Qwen3.5-35B-A3B: the layer built by the recipe, run on probe "
        "tokens, is compared with the slow reference. Gap: the largest difference found. Limit: the largest "
        "difference the check allows."
    )
    header = ["Recipe", "Removed", "Layer", "Probe tokens", "Problems", "Largest gap", "Limit"]
    return Table("recipe", caption, header, rows)


RECHECK_FILES = (
    ("feasibility/level2/logs/check_pairs.out", "Qwen", "pair counts"),
    ("feasibility/level2/logs/check_summary.out", "Qwen", "summary rows"),
    ("feasibility/models/qwen-4bit-control.check.after-swap-fix.txt", "Qwen 4-bit", "pair counts"),
    ("feasibility/models/qwen-full/shared.check.after-swap-fix.txt", "Qwen", "shared component"),
    ("feasibility/models/qwen-4bit/shared.check.after-swap-fix.txt", "Qwen 4-bit", "shared component"),
    ("feasibility/models/gemma4/check.after-swap-fix.txt", "Gemma", "tier 1 and 2 values"),
    ("feasibility/models/gemma4/shared.check.after-swap-fix.txt", "Gemma", "shared component"),
    ("feasibility/models/gemma4/tier3.check.txt", "Gemma", "generated answers"),
    ("feasibility/models/nemotron/check.after-swap-fix.txt", "Nemotron", "tier 1 and 2 values"),
    ("feasibility/models/nemotron/shared.check.txt", "Nemotron", "shared component"),
)


def recheck_result(text: str) -> tuple[int, int, str]:
    """(mismatches, values checked, kind of source) from the last line of a recheck output."""
    for line in reversed(text.strip().split("\n")):
        m = RECHECK.search(line)
        if m:
            return int(m.group(1)), int(m.group(2)), m.group(3)
    raise SourceError("no 'mismatch(es) in ... values checked' line")


def recheck_table(root: Path) -> Table:
    rows = []
    for rel, model, what in RECHECK_FILES:
        path = root / rel
        if not path.is_file():
            raise SourceError(f"{rel}: file not found")
        mismatches, values, source = recheck_result(path.read_text())
        rows.append([model, what, integer(values), source, str(mismatches)])
    caption = (
        "Independent recheck. A second script that imports no study code recomputes a sample of the published values "
        "from the raw weights or records and compares them."
    )
    header = ["Model", "Values", "Checked", "From", "Mismatches"]
    return Table("recheck", caption, header, rows)


# ---- numbers behind statements in the text ---------------------------------------------------------------------


def behind_table(numbers: Numbers) -> Table:
    def m(name: str) -> float:
        return n(numbers, name)

    models = ("qwen", "gemma", "nemotron")
    rows = []

    def both(fmt: Any) -> str:
        return "; ".join(f"{MODEL_LABELS[x].split()[0]}: {fmt(x)}" for x in models)

    rows.append(
        (
            "Expert weights, section 3",
            both(
                lambda x: (
                    f"difference from the mean expert {m(f'weights.{x}.difference_ratio'):.3f} of an expert, "
                    f"sign agreement {m(f'weights.{x}.sign_agreement'):.3f}, mean expert {m(f'weights.{x}.mean_expert_ratio'):.3f} "  # noqa: E501
                    "of an expert's norm"
                )
            )
            + ".",
        )
    )
    rows.append(
        (
            "Pairs of expert outputs, section 3",
            both(
                lambda x: (
                    f"{integer(m(f'pairs.{x}.raw.total'))} pairs; at 0.1 or more "
                    f"{integer(m(f'pairs.{x}.raw.ge01_count'))}, at 0.2 or more {integer(m(f'pairs.{x}.raw.ge02_count'))}, "  # noqa: E501
                    f"at 0.5 or more {integer(m(f'pairs.{x}.raw.ge05_count'))}; largest {m(f'pairs.{x}.raw.max'):.2f}"
                )
            )
            + ".",
        )
    )
    rows.append(
        (
            "Pairs with the mean output removed, section 3",
            both(
                lambda x: (
                    f"at 0.1 or more {integer(m(f'pairs.{x}.centered.ge01_count'))}, at 0.2 or more "
                    f"{integer(m(f'pairs.{x}.centered.ge02_count'))}, at 0.5 or more "
                    f"{integer(m(f'pairs.{x}.centered.ge05_count'))}; largest {m(f'pairs.{x}.centered.max'):.2f}"
                )
            )
            + ".",
        )
    )
    rows.append(
        (
            "The shared output component, section 3",
            both(
                lambda x: (
                    f"the mean output carries {pct(m(f'shared.{x}.norm_share'), 1)} of the output energy "
                    f"(layers from {pct(m(f'shared.{x}.norm_share_min'), 1)} to {pct(m(f'shared.{x}.norm_share_max'), 1)}); "  # noqa: E501
                    f"cosine of an expert with the mean output {m(f'shared.{x}.cosine_with_mean'):.2f}"
                )
            )
            + ".",
        )
    )
    rows.append(
        (
            "What the removed experts hold, section 2",
            "Share of gate weight on the calibration tokens, at 25%, 50% and 75% removed. "
            + "; ".join(
                f"{MODEL_LABELS[x].split()[0]}: "
                + ", ".join(
                    pct(m(f"removal.{x}.r{r}.gate_share"), 1)
                    for r in (25, 50, 75)
                    if f"removal.{x}.r{r}.gate_share" in numbers
                )
                for x in models
            )
            + ". Share of the selections that go to a removed expert, same order: "
            + "; ".join(
                f"{MODEL_LABELS[x].split()[0]}: "
                + ", ".join(
                    pct(m(f"removal.{x}.r{r}.selection_share"), 1)
                    for r in (25, 50, 75)
                    if f"removal.{x}.r{r}.selection_share" in numbers
                )
                for x in models
            )
            + ".",
        )
    )
    rows.append(
        (
            "Four soups in the stock format, section 4",
            "New router rows and their members, share of probe tokens that pick one. "
            + "; ".join(
                f"{MODEL_LABELS[x].split()[0]}: rows {pct(m(f'selection.{x}.s4avg.new_row_share'), 1)}, members "
                f"{pct(m(f'selection.{x}.s4avg.members_share'), 1)}"
                for x in models
            )
            + ".",
        )
    )
    rows.append(
        (
            "Qwen, answers that differ, section 5",
            f"Out of {integer(m('qwen.r50.pair.bzero_vs_preap.items'))} items, the number that differ from answer "
            f"nothing at 50% removed: standard pruning {integer(m('qwen.r50.pair.bzero_vs_preap.differ'))}, one soup "
            f"{integer(m('qwen.r50.pair.bsoup1_vs_bzero.differ'))}, four soups "
            f"{integer(m('qwen.r50.pair.bsoup4_vs_bzero.differ'))}, four aligned soups "
            f"{integer(m('qwen.r50.pair.bsoup4align_vs_bzero.differ'))}, TIES "
            f"{integer(m('qwen.r50.pair.bsoup4ties_vs_bzero.differ'))}. At 75% removed: four soups "
            f"{integer(m('qwen.r75.pair.bsoup4_vs_bzero.differ'))}, four aligned soups "
            f"{integer(m('qwen.r75.pair.bsoup4align_vs_bzero.differ'))}, TIES "
            f"{integer(m('qwen.r75.pair.bsoup4ties_vs_bzero.differ'))}.",
        )
    )
    rows.append(
        (
            "Qwen, largest gaps, section 5",
            f"At 50% removed, the largest gap to the full model, TIES excluded, is "
            f"{m('qwen.r50.claim.max_abs_points_vs_full_excluding_ties'):.0f} points of a family score; at 75% removed "
            f"{m('qwen.r75.claim.max_abs_points_vs_full_excluding_ties'):.0f}. The smallest gap of TIES to answer "
            f"nothing is {m('qwen.r50.claim.min_abs_points_vs_bzero_ties'):.0f} points at 50% and "
            f"{m('qwen.r75.claim.min_abs_points_vs_bzero_ties'):.0f} at 75% removed.",
        )
    )
    rows.append(
        (
            "Qwen, standard pruning against answer nothing at 75% removed, section 5",
            f"{integer(m('qwen.r75.pair.bzero_vs_preap.differ'))} items differ, "
            f"{integer(m('qwen.r75.pair.bzero_vs_preap.only_first'))} correct only for answer nothing and "
            f"{integer(m('qwen.r75.pair.bzero_vs_preap.only_second'))} only for standard pruning.",
        )
    )
    rows.append(
        (
            "Gemma, merged soup against its controls, section 6",
            f"Out of {integer(m('gemma.r50.d1.pair.s1avg_vs_s1zero.items'))} items, "
            f"{integer(m('gemma.r50.d1.pair.s1avg_vs_s1zero.differ'))} differ between the merged soup and the zero "
            f"expert ({integer(m('gemma.r50.d1.pair.s1avg_vs_s1zero.only_first'))} correct only for the soup, "
            f"{integer(m('gemma.r50.d1.pair.s1avg_vs_s1zero.only_second'))} only for the zero expert), against "
            f"{integer(m('gemma.r50.d1.pair.s1avg_vs_s1rep.differ'))} between the merged soup and the real expert. "
            f"The largest gap in a family is {m('gemma.r50.claim.s1avg_vs_s1zero.max_abs_points'):.0f} points.",
        )
    )
    rows.append(
        (
            "Gemma, four aligned soups against answer nothing, section 6",
            f"At 50% removed, draw 1: {integer(m('gemma.r50.d1.pair.bsoup4align_vs_bzero.differ'))} items differ, "
            f"{integer(m('gemma.r50.d1.pair.bsoup4align_vs_bzero.only_first'))} for the soups; draw 2: "
            f"{integer(m('gemma.r50.d2.pair.bsoup4align_vs_bzero.differ'))} differ, "
            f"{integer(m('gemma.r50.d2.pair.bsoup4align_vs_bzero.only_first'))} for the soups. At 75% removed, draw 1: "
            f"{integer(m('gemma.r75.d1.pair.bsoup4align_vs_bzero.differ'))} differ, "
            f"{integer(m('gemma.r75.d1.pair.bsoup4align_vs_bzero.only_first'))} for the soups.",
        )
    )
    rows.append(
        (
            "Gemma, standard pruning against answer nothing, section 6",
            f"At 50% removed, draw 1: {integer(m('gemma.r50.d1.pair.bzero_vs_preap.differ'))} items differ, "
            f"{integer(m('gemma.r50.d1.pair.bzero_vs_preap.only_second'))} for standard pruning. At 75% removed: "
            f"{integer(m('gemma.r75.d1.pair.bzero_vs_preap.differ'))} differ, "
            f"{integer(m('gemma.r75.d1.pair.bzero_vs_preap.only_second'))} for standard pruning.",
        )
    )
    rows.append(
        (
            "The one-soup arm on Qwen, section 4",
            f"In the stock format the soup merges {integer(m('selection.qwen.s1avg.members'))} removed experts; in the "
            f"redirect format, {integer(m('selection.qwen.bsoup1.members'))}. Tokens that picked at least one member, in "  # noqa: E501
            f"the redirect format: {pct(m('selection.qwen.bsoup1.members_share'), 1)}. Layers of Qwen: "
            f"{integer(m('model.qwen.moe_layers'))}; the averaged row is in no token's top choices in any of them.",
        )
    )
    rows.append(
        (
            "The cluster of similar pairs on Gemma, section 3",
            f"With the mean output removed, {integer(m('pairs.gemma.centered.ge05_count'))} pairs reach "
            f"{m('pairs.threshold.ge05'):g}, in {integer(m('pairs.gemma.centered.ge05_layers'))} of "
            f"{integer(m('pairs.gemma.centered.layers'))} layers. Before the mean is removed, "
            f"{pct(m('pairs.gemma.raw.ge02_share'), 0)} of pairs reach {m('pairs.threshold.ge02'):g}; afterwards "
            f"{pct(m('pairs.gemma.centered.ge02_share'), 2)}.",
        )
    )
    rows.append(
        (
            "Draws and noise, section 6",
            f"The largest shift between the two calibration draws is {m('gemma.draw_noise.max_points'):.0f} points: the "  # noqa: E501
            f"four aligned soups on short answers at 50% removed, "
            f"{integer(m('gemma.r50.d1.bsoup4align.short_qa_correct'))} to "
            f"{integer(m('gemma.r50.d2.bsoup4align.short_qa_correct'))} of {integer(m('design.items.short_qa'))}. "
            f"Answer nothing alone moves by {integer(m('gemma.draw_noise.bzero.r50.classification_items'))} "
            f"classification items, {m('gemma.draw_noise.bzero.r50.classification_points'):.0f} points, at 50% removed.",  # noqa: E501
        )
    )
    rows.append(
        (
            "Math at 75% removed on Gemma, section 6",
            f"Four aligned soups against answer nothing: {integer(m('gemma.r75.d1.bsoup4align.math_correct'))} against "
            f"{integer(m('gemma.r75.d1.bzero.math_correct'))} correct of {integer(m('design.items.math'))} on the first "  # noqa: E501
            f"draw, {integer(m('gemma.r75.d2.bsoup4align.math_correct'))} against "
            f"{integer(m('gemma.r75.d2.bzero.math_correct'))} on the second.",
        )
    )
    rows.append(
        (
            "Short answers on Gemma, section 6",
            f"Four aligned soups against answer nothing at 50% removed: "
            f"{integer(m('gemma.r50.d1.bsoup4align.short_qa_correct'))} against "
            f"{integer(m('gemma.r50.d1.bzero.short_qa_correct'))} of {integer(m('design.items.short_qa'))} on the first "  # noqa: E501
            f"draw, {integer(m('gemma.r50.d2.bsoup4align.short_qa_correct'))} against "
            f"{integer(m('gemma.r50.d2.bzero.short_qa_correct'))} on the second. The full model gets "
            f"{integer(m('gemma.full.short_qa_correct'))}.",
        )
    )
    rows.append(
        (
            "The no-model baseline, section 2",
            f"Correct items of an empty answer: {integer(m('baseline.math_correct'))} of "
            f"{integer(m('design.items.math'))} on math, {integer(m('baseline.code_correct'))} of "
            f"{integer(m('design.items.code'))} on code, {integer(m('baseline.short_qa_correct'))} of "
            f"{integer(m('design.items.short_qa'))} on short QA. Correct items of the majority label on classification: "  # noqa: E501
            f"{integer(m('baseline.classification_correct'))} of {integer(m('design.items.classification'))}.",
        )
    )
    rows.append(
        (
            "Checks, section 2",
            f"Parity on {integer(m('parity.gemma.layers_checked'))} layers of Gemma for "
            f"{integer(m('parity.gemma.specs_checked'))} specifications, on "
            f"{integer(m('parity.nemotron.layers_checked'))} layers of Nemotron for "
            f"{integer(m('parity.nemotron.specs_checked'))} specifications, and on "
            f"{integer(m('parity.qwen_full.layers_checked'))} layers of the Qwen full model, within "
            f"{m('parity.qwen_full.tolerance'):g}. Rescore of code answers: "
            f"{integer(m('rescore.qwen.code_records'))} Qwen records, {integer(m('rescore.gemma.code_records'))} "
            f"Gemma records and {integer(m('rescore.nemotron.code_records'))} Nemotron records; on Nemotron, "
            f"{integer(m('rescore.nemotron.mismatches'))} mismatches, and "
            f"{integer(m('rescore.nemotron.audit.mismatches'))} in a second rescore of "
            f"{integer(m('rescore.nemotron.audit.records_checked'))} records.",
        )
    )
    rows.append(
        (
            "Items and calibration, section 2",
            f"{integer(m('design.calibration_prompts'))} calibration prompts, a probe of "
            f"{integer(m('design.probe_tokens'))} tokens, {integer(m('design.items.total'))} design items; "
            f"resolution {m('protocol.resolution_points'):.0f} points, and a wide margin of "
            f"{m('protocol.wide_margin_points'):.0f}.",
        )
    )
    caption = "Numbers behind statements in the text that no other table or figure carries."
    body = [[a, b] for a, b in rows]
    return Table("behind", caption, ["Statement", "Numbers"], body)


def layer_error_table(numbers: Numbers) -> Table:
    low, high = (int(100 * n(numbers, f"layer_error.rate.{k}_share")) for k in ("low", "high"))
    rows = []
    for arm, label in ARM_LABELS.items():
        rows.append(
            [
                label,
                f"{n(numbers, f'layer_error.qwen.r25.{arm}'):.3f}",
                f"{n(numbers, f'layer_error.qwen.r50.{arm}'):.3f}",
            ]
        )
    caption = (
        "Error of one layer at a time on Qwen3.5-35B-A3B: how far a layer's output moves from the full model's, as a "
        "share of the size of the full model's output, averaged over probe tokens and then over layers. Each layer is "
        f"fed the full model's own input, so errors do not build up from layer to layer. Columns: {low}% and {high}% "
        "removed."
    )
    return Table("layer_error", caption, ["Arm", f"{low}% removed", f"{high}% removed"], rows)


def draw_noise_table(numbers: Numbers) -> Table:
    rows = []
    for arm, label in (
        ("preap", "Standard pruning"),
        ("bzero", "Answer nothing"),
        ("bsoup4align", "Four aligned soups"),
    ):
        for rate in (50, 75):
            cells = [
                f"{integer(n(numbers, f'gemma.draw_noise.{arm}.r{rate}.{f}_items'))} "
                f"({n(numbers, f'gemma.draw_noise.{arm}.r{rate}.{f}_points'):.0f})"
                for f in FAMILIES
            ]
            rows.append([label, f"{rate}%", *cells])
    caption = (
        "Gemma 4 26B A4B: how much a task score moved when the arm was rebuilt from a second set of calibration "
        "prompts, in correct items and, in brackets, in points of the task score."
    )
    header = ["Arm", "Removed", *(FAMILY_LABEL[f] for f in FAMILIES)]
    return Table("draw_noise", caption, header, rows)


# ---- the Qwen 4-bit control ------------------------------------------------------------------------------------


def qwen4bit_table(numbers: Numbers) -> Table:
    rows = []
    for label, kind in (("All pairs, outputs", "raw"), ("Mean output removed", "centered")):
        for thr in ("01", "02", "05"):
            full = n(numbers, f"pairs.qwen.{kind}.ge{thr}_count")
            four = n(numbers, f"pairs.qwen4bit.{kind}.ge{thr}_count")
            rows.append([label, f"{n(numbers, f'pairs.threshold.ge{thr}'):g} or more", integer(full), integer(four)])
    rows.append(
        [
            "All pairs, outputs",
            "largest cosine",
            f"{n(numbers, 'pairs.qwen.raw.max'):.3f}",
            f"{n(numbers, 'pairs.qwen4bit.raw.max'):.3f}",
        ]
    )
    rows.append(
        [
            "Expert weights",
            "cosine of two experts",
            f"{n(numbers, 'weights.qwen.cosine'):.4f}",
            f"{n(numbers, 'weights.qwen4bit.cosine'):.4f}",
        ]
    )
    total = integer(n(numbers, "pairs.qwen.raw.total"))
    caption = (
        f"Qwen3.5-35B-A3B, full-precision against 4-bit weights: how many expert pairs, out of {total} in all layers, "
        "have output cosines at or above each level, measured on the probe tokens."
    )
    return Table("qwen4bit", caption, ["Measure", "Level", "Full precision", "4-bit"], rows)


# ---- reproduction ----------------------------------------------------------------------------------------------

HUB = Path.home() / ".cache/huggingface/hub"
MODELS = (
    ("models--Qwen--Qwen3.5-35B-A3B", "Qwen/Qwen3.5-35B-A3B", "vendor weights, converted to 4 bits by the study"),
    (
        "models--mlx-community--gemma-4-26b-a4b-it-4bit",
        "mlx-community/gemma-4-26b-a4b-it-4bit",
        "4-bit conversion used as published",
    ),
    (
        "models--mlx-community--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit",
        "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit",
        "4-bit conversion used as published",
    ),
)
DATASETS = (
    (
        "datasets--openai--gsm8k",
        "openai/gsm8k",
        "math items (test split, main configuration) and calibration prompts (train split)",
    ),
    ("datasets--google-research-datasets--mbpp", "google-research-datasets/mbpp", "code items"),
    ("datasets--rajpurkar--squad", "rajpurkar/squad", "short-answer items (validation split)"),
    ("datasets--fancyzhx--ag_news", "fancyzhx/ag_news", "classification items (test split)"),
    ("datasets--theblackcat102--evol-codealpaca-v1", "theblackcat102/evol-codealpaca-v1", "calibration prompts, code"),
    (
        "datasets--databricks--databricks-dolly-15k",
        "databricks/databricks-dolly-15k",
        "calibration prompts, general instructions",
    ),
)


def card_license(readme: str) -> str:
    """The license of a Hub card from its front matter, with its name when the card gives one."""
    front = readme.split("---")[1] if readme.startswith("---") else ""
    name = re.search(r"^license_name:\s*(\S+)", front, re.M)
    value = re.search(r"^license:\s*\n\s*-\s*(\S+)", front, re.M) or re.search(r"^license:[ \t]*(\S+)", front, re.M)
    if value is None:
        raise SourceError("no license in the front matter")
    return f"{value.group(1)} ({name.group(1)})" if name else value.group(1)


def snapshots(folder: str, hub: Path = HUB) -> list[str]:
    path = hub / folder / "snapshots"
    if not path.is_dir():
        raise SourceError(f"{path}: not found; the model and data cards are read from the local cache")
    return sorted(p.name for p in path.iterdir())


def list_models(hub: Path = HUB) -> str:
    items = []
    for folder, name, note in MODELS:
        for rev in snapshots(folder, hub):
            lic = card_license((hub / folder / "snapshots" / rev / "README.md").read_text())
            items.append(
                rf"\item \texttt{{{latex_escape(name)}}}, revision \texttt{{{rev[:8]}}}, {latex_escape(note)}; license {latex_escape(lic)} on the Hub."  # noqa: E501
            )
    return "\\begin{itemize}\n" + "\n".join(items) + "\n\\end{itemize}\n"


def list_data(hub: Path = HUB) -> str:
    items = []
    for folder, name, note in DATASETS:
        revs = snapshots(folder, hub)
        lic = card_license((hub / folder / "snapshots" / revs[-1] / "README.md").read_text())
        items.append(rf"\item \texttt{{{latex_escape(name)}}}: {latex_escape(note)}; license {latex_escape(lic)}.")
    return "\\begin{itemize}\n" + "\n".join(items) + "\n\\end{itemize}\n"


def protocol_fact(protocol: str, pattern: str) -> str:
    m = re.search(pattern, protocol)
    if not m:
        raise SourceError(f"PROTOCOL.md: pattern not found: {pattern}")
    return m.group(1)


def float32_limit(protocol: str) -> str:
    """The sentence on the float32 accumulation limit of the pair similarity, with its figures read from A0.31."""
    limit = protocol_fact(protocol, r"float64 one by up to ([\d.e-]+) on a cosine")
    near = protocol_fact(protocol, r"on a cosine near ([\d.]+)")
    return (
        "the similarity of two experts' outputs accumulates in float32, a sum of about 720,000 terms, and differs "
        f"from a float64 sum by up to {limit} on a cosine near {near}, in two values of one Gemma layer"
    )


def list_environment(protocol: str, root: Path) -> str:
    versions = re.search(r"mlx ([\d.]+), mlx-lm ([\d.]+), transformers (\d+\.\d+\.\d+)", protocol)
    if not versions:
        raise SourceError("PROTOCOL.md: the versions of A0.14 were not found")
    env = _load(root / "feasibility/level2/logs/i7.S1-avg.json")["environment"]
    return (
        f"MacBook Pro, Apple M3 Max, 48~GB. MLX {versions.group(1)}, mlx-lm {versions.group(2)}, transformers "
        f"{versions.group(3)}, Python {env['python']}, PyTorch {env['torch']}. Sums, averages, norms and statistics "
        "accumulate in float32. Storage is bf16, then 4 bits with a group size of 64."
    )


def list_scripts(root: Path) -> str:
    names = [
        "analysis/paper_numbers.py",
        "analysis/check_numbers.py",
        "analysis/tables_gen.py",
        "analysis/make_figures.py",
        "analysis/check_tex_numbers.py",
    ]
    for name in names:
        if not (root / name).is_file():
            raise SourceError(f"{name}: not found")
    return ", ".join(rf"\texttt{{{_breakable(latex_escape(x))}}}" for x in names)


# ---- output ----------------------------------------------------------------------------------------------------

COLSPEC = {
    "parity": "lllllll",
    "kept": "lrrrr",
    "recipe": "llrrrrr",
    "recheck": "llrlr",
    "behind": r"@{}p{0.25\linewidth}p{0.67\linewidth}@{}",
    "layer_error": "lrr",
    "draw_noise": "llrrrr",
    "qwen4bit": "llrr",
}
LONG = {"parity", "behind", "recheck"}
SIZE = {
    "behind": r"\footnotesize",
    "parity": r"\footnotesize",
}


def build_tables(root: Path, numbers: Numbers) -> tuple[list[Table], list[str]]:
    tables = [
        parity_table(root),
        kept_table(root),
        recipe_table(root),
        recheck_table(root),
        behind_table(numbers),
        layer_error_table(numbers),
        draw_noise_table(numbers),
        qwen4bit_table(numbers),
    ]
    sources = [
        "PROTOCOL.md",
        "results/numbers.json",
        "checks/parity.json",
        "feasibility/models/gemma4/parity.json",
        "feasibility/models/nemotron/parity.json",
        "feasibility/level2/logs/i7.S1-avg.json",
        *[rel for rel, *_ in RECHECK_FILES],
        *[
            str(p.relative_to(root))
            for p in sorted((root / "feasibility/models/gemma4").glob("tier3*/specs/*.parity.json"))
        ],
        *[
            str(p.relative_to(root))
            for p in sorted((root / "feasibility/models/nemotron").glob("tier3*/specs/*.parity.json"))
        ],
        *[str(p.relative_to(root)) for p in sorted((root / "feasibility/level2/logs").glob("i7.*.json"))],
        *[str(p.relative_to(root)) for p in sorted((root / "feasibility/level2/logs").glob("spec_check.*.out"))],
    ]
    return tables, sources


CHECKS_TITLE = "Checks and numbers behind the report"
CHECKS_INTRO = (
    "The tables of the checks, the numbers behind statements of the text and the Qwen 4-bit control. They are "
    "written by `analysis/tables_gen.py` from the result files, like the tables of the report."
)


def checks_document(tables: list[Table]) -> str:
    """The appendix tables as one Markdown file for the repository: each caption, then its table."""
    parts = [f"# {CHECKS_TITLE}", "", CHECKS_INTRO, ""]
    for table in tables:
        parts += [f"## {table.caption}", "", markdown(table)]
    return "\n".join(parts)


def protocol_path(root: Path) -> Path:
    """PROTOCOL.md: in `root` when it is there, else next to it (the repository root, above `measurements/`)."""
    inside = root / "PROTOCOL.md"
    return inside if inside.is_file() else root.parent / "PROTOCOL.md"


def write_all(
    root: Path, numbers: Numbers, outdir: Path, hub: Path | None = None, checks_md: Path | None = None
) -> list[Path]:
    """Write every appendix table and list into `outdir`, and the checks document if asked.

    `hub` is a local Hugging Face cache; given, it adds the lists of models and data with their licenses."""
    outdir.mkdir(parents=True, exist_ok=True)
    tables, _ = build_tables(root, numbers)
    if checks_md is not None:
        checks_md.write_text(checks_document(tables))
    paths = []
    for table in tables:
        text = latex_table(
            table,
            COLSPEC[table.title],
            size=SIZE.get(table.title, r"\small"),
            longtable=table.title in LONG,
        )
        path = outdir / f"tab_{table.title}.tex"
        path.write_text(text)
        paths.append(path)
    protocol = protocol_path(root).read_text()
    lists = {
        "list_environment": list_environment(protocol, root),
        "list_limit": float32_limit(protocol),
        "list_protocol": list_protocol(protocol),
    }
    if hub is not None:  # the model and data lists read the cards in a local Hugging Face cache
        lists["list_models"] = list_models(hub)
        lists["list_data"] = list_data(hub)
    for name, text in lists.items():
        path = outdir / f"{name}.tex"
        path.write_text(text.rstrip("\n"))  # no final newline: an \input in a sentence adds no space
        paths.append(path)
    return paths
