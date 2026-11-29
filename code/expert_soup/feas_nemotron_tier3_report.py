"""The summary of Tier 3 of A0.36 (Nemotron 3.5 Lightning, answers, stop rule): `python -m
expert_soup.feas_nemotron_tier3_report` or `python -m expert_soup.feas_nemotron_tier3 summary`.

Reads what the harness wrote (`<runs>/design/<arm>/r<rate>/D1/` and `Full/r0/D0/`, the nine runs of A0.36), the item
files (the ids each run must cover), the spec, plan and parity files of the arms (`feasibility/models/nemotron/tier3/`)
and the computed sizes, and writes `tier3.json` and `tier3.md`. No number is typed here: every figure comes from those
files.

The tables are those of Tier 3 on Gemma 4 (`feas_models_tier3_report`, which this module reuses, and through it those of
the Qwen Level 2 file, `feas_level2`): the family score (share of correct items, 0 to 100) with the kept score against
Full in brackets; the items, the four format-failure counts, the cut or repeated answers and how many of them were
scored correct, the 50th and 90th percentile and the maximum of the generated tokens; per family the paired item-level
counts of the pairs of arms; per pair one pooled line over the 250 items with the two-sided exact sign-test p value on
the discordant items, labeled descriptive, exploratory and not a test of the protocol; one reading line per arm and
family with the words of A0.21.

The stop rule of A0.36. A reuse arm is B-soup1 or B-soup4-align. For each reuse arm, rate and family one line, "ahead of
B-zero by 8 points or more: yes or no (signed difference)": the family score of the arm minus the family score of B-zero
at the same rate, in points, "8 points or more" being `>= 8.0`. The last line is "stop rule: met" when no reuse arm is
ahead of B-zero by 8 points or more in at least one family, at either rate (the look on Nemotron ends), and "stop rule:
not met" otherwise: then the rule lists, per rate, the arms that led and B-zero, which A0.36 rebuilds from a second
calibration draw and scores again (the lead is read only if it holds on both draws). The comparisons with P-REAP are
printed as well, in the same form, and enter no verdict. Nothing else is read.

Refusals (the command stops with a message that names the file and the item, and writes nothing): a missing run
folder or file, a record of another role, arm or cell, an item twice, missing or not in the item file, an unfinished
run, an arm without its spec file or its parity file, a parity that did not pass or was made for another spec, a run
made from another spec or plan than the files named here, runs of two different model folders, token limits other than
those of the limits file, a run whose chat template did not have thinking off.

Choices the protocol does not fix (also in the text): which pairs are listed (B-zero against P-REAP; each reuse arm
against B-zero; each against P-REAP; B-soup4-align against B-soup1); that the size of a redirect arm is that of the
equivalent assembled folder (`feas_nemotron_tier3.computed_size`); that "ahead" for the stop rule is read on the family
score of the run on draw D1, one build per arm; that the rebuild list of a lead is the arm that led and B-zero, at the
rate of the lead.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from expert_soup import feas_level2 as fl
from expert_soup.feas_defs import FeasibilityError
from expert_soup.feas_models_tier3_report import (
    SECOND_DRAW,
    Tier3ReportError,
    _check_arm_files,
    _check_meta,
    _f1_table,
    _load_second_run,
    _need,
    _rate_block,
    _rescore_markdown,
    _rescore_section,
    _sha256,
    _size_table,
    key_of,
)
from expert_soup.feas_state import REPO_ROOT, canonical_json, git_state, write_result
from expert_soup.nemotron_arms import REUSE_ARMS
from soup_eval import records, schema

__all__ = ["Tier3ReportError", "build_tier3", "main", "render_markdown", "run_summary", "stop_rule"]

FAMILIES = fl.FAMILIES
ARMS = ("Full", "P-REAP", "B-zero", "B-soup1", "B-soup4-align")  # at 50% and at 75% removed (Full once)
PAIRS = (
    ("B-zero", "P-REAP"),
    ("B-soup1", "B-zero"),
    ("B-soup4-align", "B-zero"),
    ("B-soup4-align", "B-soup1"),
    ("B-soup1", "P-REAP"),
    ("B-soup4-align", "P-REAP"),
)
RATES = (50, 75)
REUSE = REUSE_ARMS
STOP_REFERENCE = "B-zero"
STOP_POINTS = fl.STOP_RULE_POINTS
MODEL_NAME = "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit"


# ---- the stop rule --------------------------------------------------------------------------------------------------


def stop_rule(blocks: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """The lines of the stop rule of A0.36 and its verdict, from the family scores of the two rate blocks. The lines
    against P-REAP are printed and enter no verdict. `rebuild` lists, per rate, the arms that led and B-zero."""
    lines, p_reap_lines = [], []
    rebuild: dict[str, list[str]] = {}
    for rate, block in sorted(blocks.items()):
        scores = block["scores"]
        for arm in REUSE:
            for f in FAMILIES:
                own, zero = scores[arm][f]["score"], scores[STOP_REFERENCE][f]["score"]
                ahead = fl.ahead_by_the_stop_rule(own, zero)
                lines.append(
                    {
                        "arm": arm, "rate_percent": rate, "family": f, "reference": STOP_REFERENCE,
                        "difference_points": own - zero, "ahead": ahead,
                    }
                )  # fmt: skip
                if ahead and arm not in rebuild.setdefault(str(rate), []):
                    rebuild[str(rate)].append(arm)
        for arm in (STOP_REFERENCE, *REUSE):
            for f in FAMILIES:
                own, other = scores[arm][f]["score"], scores["P-REAP"][f]["score"]
                p_reap_lines.append(
                    {
                        "arm": arm, "rate_percent": rate, "family": f, "reference": "P-REAP",
                        "difference_points": own - other, "ahead": fl.ahead_by_the_stop_rule(own, other),
                    }
                )  # fmt: skip
    rebuild = {rate: [*arms, STOP_REFERENCE] for rate, arms in rebuild.items() if arms}
    return {
        "threshold_points": STOP_POINTS,
        "reference": STOP_REFERENCE,
        "reuse_arms": list(REUSE),
        "lines": lines,
        "p_reap_lines": p_reap_lines,
        "rebuild": rebuild,
        "met": not any(line["ahead"] for line in lines),
    }


def second_draw(
    rule: Mapping[str, Any],
    first_scores: Mapping[int, Mapping[str, Any]],
    second: Mapping[str, Path],
    ids: Mapping[str, Sequence[int]],
    expected_limits: Mapping[str, int],
    config_sha: str | None,
) -> dict[str, Any]:
    """The second-draw section of A0.36: the arms that led on draw 1, and B-zero, rebuilt from calibration draw 2 and
    scored again. The lead of an arm in a family is read only if it holds on both draws."""
    if not rule["rebuild"]:
        raise Tier3ReportError(
            "a second draw is given but no arm is to be rebuilt on the first draw: nothing is rebuilt"
        )
    arms: dict[str, list[str]] = {}
    scores: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for rate, wanted in sorted(rule["rebuild"].items()):
        arms[rate] = list(wanted)
        cells = {}
        for arm in wanted:
            recs, meta = _load_second_run(Path(second["runs_root"]), arm, int(rate), ids)
            config_sha = _check_meta(arm, int(rate), meta, expected_limits, config_sha)
            _check_arm_files(Path(second["tier3_dir"]), arm, int(rate), meta, SECOND_DRAW)
            folder = schema.run_dir(Path(second["runs_root"]), "design", arm, int(rate), SECOND_DRAW)
            for f in FAMILIES:
                hashes[f"{arm}.r{rate}.D{SECOND_DRAW}/{f}"] = _sha256(schema.records_path(folder, f))
            cells[arm] = {f: fl.cell_stats(recs[f]) for f in FAMILIES}
            for f in FAMILIES:
                full = first_scores[int(rate)]["Full"][f]["score"]
                cells[arm][f]["kept"] = 100.0 * cells[arm][f]["score"] / full if full > 0 else None
        scores[rate] = cells
    lines, holding = [], []
    for first in rule["lines"]:
        rate, arm, f = first["rate_percent"], first["arm"], first["family"]
        if str(rate) not in arms or arm not in arms[str(rate)]:
            continue
        own, zero = scores[str(rate)][arm][f]["score"], scores[str(rate)][STOP_REFERENCE][f]["score"]
        ahead2 = fl.ahead_by_the_stop_rule(own, zero)
        holds = bool(first["ahead"]) and ahead2
        lines.append(
            {
                "arm": arm, "rate_percent": rate, "family": f, "reference": STOP_REFERENCE,
                "difference_draw_1": first["difference_points"], "ahead_draw_1": first["ahead"],
                "difference_draw_2": own - zero, "ahead_draw_2": ahead2, "holds_on_both_draws": holds,
            }
        )  # fmt: skip
        if holds:
            holding.append({"arm": arm, "rate_percent": rate, "family": f})
    return {
        "draw": SECOND_DRAW,
        "reference": STOP_REFERENCE,
        "arms": arms,
        "scores": scores,
        "lines": lines,
        "leads_that_hold": holding,
        "records_sha256": hashes,
    }


# ---- the summary document ------------------------------------------------------------------------------------------


def build_tier3(
    runs_root: Path,
    items_dir: Path,
    tier3_dir: Path,
    expected_limits: Mapping[str, int],
    sizes: Mapping[str, Mapping[str, Any]],
    *,
    snapshot: str | None = None,
    second: Mapping[str, Path] | None = None,
    rescore: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The summary document of the nine runs of A0.36 (and, with `rescore`, the result of the rescoring of their code
    records, printed next to the stored scores: nothing is corrected)."""
    runs_root = Path(runs_root)
    ids = fl.load_design_ids(Path(items_dir))
    cache: dict[str, Any] = {}
    blocks, metas = {}, {}
    for rate in RATES:
        try:
            blocks[rate], metas[rate] = _rate_block(runs_root, ids, ARMS, rate, PAIRS, cache)
        except (fl.Level2Error, records.RecordFileError, schema.SchemaError) as error:
            raise Tier3ReportError(str(error)) from error
    config_sha: str | None = None
    parity, runs = {}, {}
    for rate in RATES:
        for arm in ARMS:
            key = key_of(arm, rate)
            if key in runs:
                continue
            meta = metas[rate][arm]
            config_sha = _check_meta(arm, rate, meta, expected_limits, config_sha)
            if arm != "Full":
                parity[key] = _check_arm_files(Path(tier3_dir), arm, rate, meta)
            runs[key] = {
                "seconds": fl.generation_seconds(meta),
                "started": meta["start_time"],
                "ended": meta["end_time"],
            }
    needed = [key_of(a, r) for r in RATES for a in ARMS]
    missing = [k for k in dict.fromkeys(needed) if k not in sizes]
    if missing:
        raise Tier3ReportError(f"computed sizes missing for {missing}")
    totals = {f: len(ids[f]) for f in FAMILIES}
    rule = stop_rule(blocks)
    second_section = None
    if second is not None:
        second_section = second_draw(
            rule, {r: b["scores"] for r, b in blocks.items()}, second, ids, expected_limits, config_sha
        )
    rescored = None if rescore is None else _rescore_section(rescore, list(runs))
    git = git_state()
    return {
        "amendment": "A0.36",
        "model": MODEL_NAME,
        "snapshot": snapshot,
        "calibration_draw": 1,
        "calibration_prompts": 96,
        "design_items": {**totals, "total": sum(totals.values())},
        "thresholds": {
            "resolution_points": fl.RESOLUTION_POINTS,
            "collapse_kept_below": fl.COLLAPSE_KEPT_BELOW,
            "wide_margin_points": fl.WIDE_MARGIN_POINTS,
            "stop_rule_points": STOP_POINTS,
        },
        "limits": dict(expected_limits),
        "arms": {str(rate): list(ARMS) for rate in RATES},
        "rates": {str(rate): block for rate, block in blocks.items()},
        "stop_rule": rule,
        "second_draw": second_section,
        "rescore": rescored,
        "sizes": {k: dict(sizes[k]) for k in dict.fromkeys(needed)},
        "parity": parity,
        "runs": runs,
        "records_sha256": {
            f"{key_of(a, r)}/{f}": _sha256(
                schema.records_path(schema.run_dir(runs_root, "design", a, *fl.cell_of(a, r)), f)
            )
            for r in RATES
            for a in ARMS
            for f in FAMILIES
        },
        "commit": git["commit"],
        "dirty": git["dirty"],
        "tool": "expert_soup.feas_nemotron_tier3_report",
    }


# ---- the text ----------------------------------------------------------------------------------------------------


def _second_draw_markdown(doc: Mapping[str, Any]) -> list[str]:
    sd, rule = doc["second_draw"], doc["stop_rule"]
    out = [
        "## Second draw (A0.36)",
        "",
        "The arms that led on the first draw and B-zero, rebuilt from a second calibration draw of 96 prompts of the "
        "sources of D1 (the next unused prompts, the rule of A0.20) and scored again on the same items. The lead of an "
        f"arm in a family is read only if it holds on both draws: ahead of B-zero by {rule['threshold_points']:g} "
        "points or more on draw 1 and on draw 2.",
        "",
    ]
    for rate, scores in sd["scores"].items():
        out += [
            f"### Scores on draw 2, {rate}% removed",
            "",
            "Family score and, in brackets, the kept score against Full (the Full run does not depend on the "
            "calibration).",
            "",
            *fl._scores_table({"arms": sd["arms"][rate], "scores": scores}),
            "",
        ]
    for x in sd["lines"]:
        out.append(
            f"- second draw, {x['arm']}, {x['rate_percent']}% removed, {x['family']}: ahead of {x['reference']} by "
            f"{rule['threshold_points']:g} points or more on draw 1: {'yes' if x['ahead_draw_1'] else 'no'} "
            f"({fl._signed(x['difference_draw_1'])}), on draw 2: {'yes' if x['ahead_draw_2'] else 'no'} "
            f"({fl._signed(x['difference_draw_2'])}); the lead holds on both draws: "
            f"{'yes' if x['holds_on_both_draws'] else 'no'}"
        )
    holding = ", ".join(f"{x['arm']} ({x['rate_percent']}%, {x['family']})" for x in sd["leads_that_hold"])
    out += ["", f"leads that hold on both draws: {holding or 'none'}", ""]
    return out


def render_markdown(doc: Mapping[str, Any]) -> str:
    d = doc["design_items"]
    rule = doc["stop_rule"]
    out = [
        "# Tier 3 of A0.36: generated answers on Nemotron 3.5 Lightning 30B A3B, with a stop rule",
        "",
        f"Exploratory, zero spend: the {d['total']} design items ({', '.join(f'{f} {d[f]}' for f in FAMILIES)}), the "
        f"token limits of the limits file ({', '.join(f'{k} {v}' for k, v in doc['limits'].items())}), calibration "
        f"draw D{doc['calibration_draw']} of {doc['calibration_prompts']} prompts, one build per arm, no jury. Model "
        f"`{doc['model']}`. The arms are put on the loaded model without an assembler (in the stock format of P-REAP "
        "the removed experts are excluded by setting their ranking value to minus infinity before the top 6; in the "
        "redirect format the original router and top 6 run over all 128 rows and a selected removed expert is "
        "answered by nothing or by its soup); every arm passed the parity check I6 (rule of A0.31) on layers 1, 27 "
        "and 51 before it was scored.",
        "",
    ]
    for rate in ("50", "75"):
        block = doc["rates"][rate]
        out += [
            f"## Scores at {rate}% removed",
            "",
            "Family score (share of correct items, 0 to 100) and, in brackets, the kept score against Full "
            "(100 x arm / Full).",
            "",
            *fl._scores_table(block),
            "",
            f"### Items, format failures, cut or repeated answers, {rate}% removed",
            "",
            *fl._format_table(block),
            "",
            f"### Paired item-level differences, {rate}% removed",
            "",
            *fl._pair_tables(block, "####"),
            f"### Pooled paired differences, {rate}% removed",
            "",
            *fl._pooled_table(block),
            f"### Readings, {rate}% removed",
            "",
            *fl._reading_lines(block, f" r{rate}"),
            "",
            f"### Short QA F1, {rate}% removed (descriptive, not part of the stop rule "
            "(A0.36 uses the scoring of Qwen))",
            "",
            *_f1_table(block),
            "",
        ]
    if doc["rescore"] is not None:
        out += _rescore_markdown(doc)
    out += [
        "## Computed sizes",
        "",
        "From the shapes of the tensors of the model folder (not measured). P-REAP holds the experts and the router "
        "rows it has; a redirect arm keeps every router row and holds the kept experts and its soups (the size of "
        "the equivalent assembled folder).",
        "",
        *_size_table(doc),
        "",
        "## Parity before scoring (I6, A0.31 rule)",
        "",
    ]
    out += [f"- {key}: PASS, {p['summary']}" for key, p in doc["parity"].items()]
    out += [
        "",
        "## Stop rule",
        "",
        f"A0.36: a reuse arm is {' or '.join(rule['reuse_arms'])}. If no reuse arm is ahead of {rule['reference']} by "
        f"{rule['threshold_points']:g} points or more in at least one family, at either rate, the look on Nemotron "
        'ends, and the paper states that the reuse arms add nothing to "answer nothing" on Nemotron either. If one is '
        f"ahead, that arm and {rule['reference']} are rebuilt from a second calibration draw and scored again; the "
        "lead is read only if it holds on both draws. The difference is the family score of the arm minus the family "
        f"score of {rule['reference']} at the same rate, in points of the family score. A family has "
        f"{', '.join(str(d[f]) for f in FAMILIES)} items, so {rule['threshold_points']:g} points is "
        f"{', '.join(f'{rule["threshold_points"] * d[f] / 100:g}' for f in FAMILIES)} items of those families.",
        "",
    ]
    for line in rule["lines"]:
        out.append(
            f"- stop rule, {line['arm']}, {line['rate_percent']}% removed, {line['family']}: "
            f"ahead of {line['reference']} by {rule['threshold_points']:g} points or more: "
            f"{'yes' if line['ahead'] else 'no'} ({fl._signed(line['difference_points'])})"
        )
    out += [
        "",
        "The comparisons with P-REAP, printed as the amendment asks (same form, same threshold, no part of the "
        "verdict):",
        "",
    ]
    for line in rule["p_reap_lines"]:
        out.append(
            f"- {line['arm']}, {line['rate_percent']}% removed, {line['family']}: "
            f"ahead of {line['reference']} by {rule['threshold_points']:g} points or more: "
            f"{'yes' if line['ahead'] else 'no'} ({fl._signed(line['difference_points'])})"
        )
    out.append("")
    if doc["second_draw"] is not None:
        out += _second_draw_markdown(doc)
    elif not rule["met"]:
        out += [
            f"second-draw rebuild, {rate}% removed: {', '.join(arms)}" for rate, arms in sorted(rule["rebuild"].items())
        ]
        out += ["", "The second-draw rebuild of A0.36 applies to the arms that led. Its runs are not in this file.", ""]
    out += [f"stop rule: {'met' if rule['met'] else 'not met'}", ""]
    return "\n".join(out)


def run_summary(
    runs_root: Path,
    items_dir: Path,
    tier3_dir: Path,
    limits_path: Path,
    sizes: Mapping[str, Mapping[str, Any]],
    out: Path,
    *,
    snapshot: str | None = None,
    second: Mapping[str, Path] | None = None,
    rescore_path: Path | None = None,
) -> dict[str, Any]:
    limits = json.loads(_need(Path(limits_path)).read_text())["max_new_tokens"]
    rescore = None if rescore_path is None else json.loads(_need(Path(rescore_path)).read_text())
    doc = build_tier3(runs_root, items_dir, tier3_dir, limits, sizes, snapshot=snapshot, second=second, rescore=rescore)
    out = Path(out)
    write_result(out / "tier3.json", canonical_json(doc))
    write_result(out / "tier3.md", render_markdown(doc))
    return doc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m expert_soup.feas_nemotron_tier3_report", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("--folder", required=True, help="the local snapshot of Nemotron (for the computed sizes)")
    parser.add_argument("--runs-root", default=str(REPO_ROOT / "runs" / "nemotron"))
    parser.add_argument("--items", default=str(REPO_ROOT / "items"))
    parser.add_argument(
        "--tier3", required=True, help="feasibility/models/nemotron/tier3/ (specs, plans, parity files)"
    )
    parser.add_argument("--limits", default=str(REPO_ROOT / "feasibility" / "level2" / "limits.2048.json"))
    parser.add_argument("--out", required=True, help="the folder that gets tier3.json and tier3.md")
    parser.add_argument("--rescore", default=None, help="the .json of `feas_models_rescore` for these runs")
    parser.add_argument(
        "--second-draw-tier3",
        default=None,
        help="the specs, plans and parity files of the second draw (the runs of draw 2 are read from --runs-root)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from expert_soup.feas_models import adapter_for
    from expert_soup.feas_nemotron_tier3 import computed_size
    from expert_soup.nemotron_arms import ArmError

    args = build_parser().parse_args(argv)
    try:
        adapter = adapter_for("nemotron", args.folder)
        sizes: dict[str, Any] = {"Full": computed_size(adapter, "Full", 0)}
        for rate in RATES:
            for arm in ARMS:
                if arm != "Full":
                    sizes[key_of(arm, rate)] = computed_size(adapter, arm, rate)
        run_summary(
            Path(args.runs_root), Path(args.items), Path(args.tier3), Path(args.limits), sizes, Path(args.out),
            snapshot=adapter.folder.revision,
            rescore_path=None if args.rescore is None else Path(args.rescore),
            second=None
            if args.second_draw_tier3 is None
            else {"runs_root": Path(args.runs_root), "tier3_dir": Path(args.second_draw_tier3)},
        )  # fmt: skip
    except (FeasibilityError, ArmError, FileExistsError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{args.out}: tier3 summary written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
