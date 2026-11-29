"""The summary of Tier 3 of A0.32 (Gemma 4, answers, stop rule): `python -m expert_soup.feas_models_tier3_report`.

Reads what the harness wrote (`<runs>/design/<arm>/r<rate>/D1/` and `Full/r0/D0/`, the eleven runs of A0.32), the item
files (the ids each run must cover), the spec, plan and parity files of the arms (`feasibility/models/gemma4/tier3/`)
and the computed sizes, and writes `tier3.json` and `tier3.md`. No number is typed here: every figure comes from those
files.

The tables are those of the Qwen Level 2 file (`feas_level2`, which this module reuses): the family score (share of
correct items, 0 to 100) with the kept score against Full in brackets; the items, the four format-failure counts, the
cut or repeated answers and how many of them were scored correct, the 50th and 90th percentile and the maximum of the
generated tokens; per family the paired item-level counts of the pairs of arms; per pair one pooled line over the 250
items with the two-sided exact sign-test p value on the discordant items, labeled descriptive, exploratory and not a
test of the protocol; one reading line per arm and family with the words of A0.21 (the convention of `feas_level2`).

The stop rule of A0.32. A reuse arm is B-soup1, B-soup4-align or S1-avg. For each reuse arm, rate and family one line,
"ahead of B-zero by 8 points or more: yes or no (signed difference)": the family score of the arm minus the family score
of B-zero at the same rate, in points, "8 points or more" being `>= 8.0`. For S1-avg (50% only) the differences with
P-REAP and with S1-rep are printed as well, in the same form. The last line is "stop rule: met" when no reuse arm is
ahead of B-zero by 8 points or more in at least one family, at either rate (the look on Gemma ends), and "stop rule:
not met" otherwise (the second-draw rebuild of A0.32 applies). Nothing else is read.

Refusals (the command stops with a message that names the file and the item, and writes nothing): a missing run
folder or file, a record of another role, arm or cell, an item twice, missing or not in the item file, an unfinished
run, an arm without its spec file or its parity file, a parity that did not pass or was made for another spec, a run
made from another spec or plan than the files named here, runs of two different model folders, token limits other than
those of the limits file, a run whose chat template did not have thinking off.

Choices the protocol does not fix (also in the text): which pairs are listed (the reuse arms and B-zero against P-REAP;
each reuse arm against B-zero; each against P-REAP; B-soup4-align against B-soup1; S1-avg against S1-rep); that the
size of a redirect arm is that of the equivalent assembled folder (`feas_models_tier3.computed_size`); that "ahead"
for the stop rule is read on the family score of the run on draw D1, one build per arm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from expert_soup import feas_level2 as fl
from expert_soup.feas_defs import FeasibilityError
from expert_soup.feas_state import REPO_ROOT, canonical_json, git_state, write_result
from expert_soup.gemma_arms import REUSE_ARMS
from soup_eval import records, schema

FAMILIES = fl.FAMILIES
ARMS_50 = ("Full", "P-REAP", "B-zero", "B-soup1", "B-soup4-align", "S1-avg", "S1-rep", "S1-zero")
ARMS_75 = ("Full", "P-REAP", "B-zero", "B-soup1", "B-soup4-align")
REUSE = REUSE_ARMS
PAIRS_50 = (
    ("B-zero", "P-REAP"),
    ("B-soup1", "B-zero"),
    ("B-soup4-align", "B-zero"),
    ("S1-avg", "B-zero"),
    ("S1-avg", "P-REAP"),
    ("S1-avg", "S1-rep"),
    ("S1-avg", "S1-zero"),
    ("S1-zero", "B-zero"),
    ("S1-zero", "P-REAP"),
    ("B-soup4-align", "B-soup1"),
    ("B-soup1", "P-REAP"),
    ("B-soup4-align", "P-REAP"),
)
PAIRS_75 = (
    ("B-zero", "P-REAP"),
    ("B-soup1", "B-zero"),
    ("B-soup4-align", "B-zero"),
    ("B-soup4-align", "B-soup1"),
    ("B-soup1", "P-REAP"),
    ("B-soup4-align", "P-REAP"),
)
STOP_REFERENCE = "B-zero"
SECOND_DRAW = 2
A033_POINTS = 8.0  # A0.33: "within 8 points" of S1-zero, and "ahead of S1-zero by 8 points or more"
STOP_POINTS = fl.STOP_RULE_POINTS
MODEL_NAME = "mlx-community/gemma-4-26b-a4b-it-4bit"


class Tier3ReportError(FeasibilityError):
    """An input the summary cannot use as it is. The message names the file and the item."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _need(path: Path) -> Path:
    if not Path(path).is_file():
        raise Tier3ReportError(f"{path} not found")
    return Path(path)


def key_of(arm: str, rate: int) -> str:
    return "Full" if arm == "Full" else f"{arm}.r{rate}"


# ---- the runs and the files that go with them ---------------------------------------------------------------------


def _check_arm_files(tier3: Path, arm: str, rate: int, meta: Mapping[str, Any], draw: int = 1) -> dict[str, Any]:
    """The spec, plan and parity files of an arm and the meta of its run: the run used the files that were checked."""
    spec = _need(Path(tier3) / "specs" / f"{arm}.r{rate}.json")
    plan = _need(Path(tier3) / "plans" / f"{arm}.r{rate}.D{draw}.plan.json")
    parity_file = _need(Path(tier3) / "specs" / f"{arm}.r{rate}.parity.json")
    parity = json.loads(parity_file.read_text())
    if not parity.get("passed"):
        raise Tier3ReportError(f"{parity_file}: parity did not pass ({parity.get('summary')}): no number counts")
    spec_sha = _sha256(spec)
    if parity["inputs"]["spec_sha256"] != spec_sha:
        raise Tier3ReportError(f"{parity_file}: made for another spec than {spec}")
    for name, path in (("redirect", spec), ("plan", plan)):
        recorded = (meta.get(name) or {}).get("sha256")
        if recorded != _sha256(path):
            raise Tier3ReportError(f"run {arm} r{rate}: meta.json records another {name} file than {path}")
    return {"passed": True, "summary": parity["summary"], "spec_sha256": spec_sha, "plan_sha256": _sha256(plan)}


def _check_meta(
    arm: str, rate: int, meta: Mapping[str, Any], expected_limits: Mapping[str, int], config_sha: str | None
) -> str:
    where = f"run {arm} r{rate}"
    if dict(meta["limits"]["max_new_tokens"]) != dict(expected_limits):
        raise Tier3ReportError(
            f"{where}: the token limits {dict(meta['limits']['max_new_tokens'])} are not those of the limits file "
            f"{dict(expected_limits)}"
        )
    if meta["prompts"]["chat"].get("enable_thinking") is not False:
        raise Tier3ReportError(f"{where}: the chat template of this run did not have thinking off")
    sha = meta["model"]["config_sha256"]
    if config_sha is not None and sha != config_sha:
        raise Tier3ReportError(f"{where}: the model config differs from the one of the other runs")
    return sha


def short_qa_f1(
    loaded: Mapping[str, Mapping[str, Mapping[int, Mapping[str, Any]]]], arms: Sequence[str]
) -> dict[str, Any]:
    """Descriptive: the mean of the stored short QA F1 (`aux.f1`) of each arm, and the mean over the items of the F1 of
    the arm minus the F1 of B-zero on the same item (`load_run` has checked that every run covers the same items).
    Nothing is rescored, and the stop rule does not read it."""
    values = {arm: {item: float(rec["aux"]["f1"]) for item, rec in loaded[arm]["short_qa"].items()} for arm in arms}
    zero = values[STOP_REFERENCE]
    mean = {arm: sum(v.values()) / len(v) for arm, v in values.items()}
    paired = {}
    for arm in arms:
        if arm != STOP_REFERENCE:
            paired[arm] = sum(values[arm][i] - zero[i] for i in zero) / len(zero)
    return {"mean": mean, "paired_vs_b_zero": paired}


def _rate_block(
    runs_root: Path,
    ids: Mapping[str, Sequence[int]],
    arms: Sequence[str],
    rate: int,
    pairs: Sequence[tuple[str, str]],
    cache: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    loaded, metas = {}, {}
    for arm in arms:
        key = key_of(arm, rate)
        if key not in cache:
            cache[key] = (
                fl.load_run(runs_root, arm, ids, rate=rate),
                fl.read_meta(runs_root, arm, rate=rate),
            )
        loaded[arm], metas[arm] = cache[key]
    scores = {arm: {f: fl.cell_stats(loaded[arm][f]) for f in FAMILIES} for arm in arms}
    for arm in arms:
        for f in FAMILIES:
            full = scores["Full"][f]["score"]
            scores[arm][f]["kept"] = 100.0 * scores[arm][f]["score"] / full if full > 0 else None
    pair_rows = fl._pair_rows(loaded, arms, pairs)
    readings = []
    for arm in arms:
        if arm == "Full":
            continue
        for f in FAMILIES:
            score = scores[arm][f]["score"]
            readings.append(
                {
                    "arm": arm,
                    "family": f,
                    "against_full": fl.reading_against_full(score, scores["Full"][f]["score"]),
                    "against_p_reap": "reference"
                    if arm == "P-REAP"
                    else fl.reading_against_reference(score, scores["P-REAP"][f]["score"]),
                    "difference_vs_full": score - scores["Full"][f]["score"],
                    "difference_vs_p_reap": score - scores["P-REAP"][f]["score"],
                }
            )
    block = {
        "rate_percent": rate,
        "arms": list(arms),
        "scores": scores,
        "pairs": pair_rows,
        "pooled": fl._pooled_rows(pair_rows, arms, pairs),
        "readings": readings,
        "short_qa_f1": short_qa_f1(loaded, arms),
    }
    return block, metas


def within_a0_33(difference: float) -> bool:
    """A0.33: "within 8 points": the difference of two family scores is under 8 points in absolute value (the rule of
    A0.32 calls 8 points or more "ahead", so 8 is not within)."""
    return abs(difference) < A033_POINTS


def a0_33(scores: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The reading of A0.33 on the family scores at 50% removed: S1-avg against S1-zero. If S1-avg is within 8 points
    of S1-zero in every family, its lead is credited to the new slot and S1-avg is not rebuilt; if it is ahead by 8
    points or more in a family, S1-avg and S1-zero join the rebuild. A0.33 does not say what follows when S1-zero is
    ahead of S1-avg by 8 points or more and S1-avg is ahead nowhere: `undecided`, and S1-avg is not rebuilt."""
    lines = []
    for f in FAMILIES:
        d = scores["S1-avg"][f]["score"] - scores["S1-zero"][f]["score"]
        lines.append({"family": f, "difference_points": d, "within": within_a0_33(d), "ahead": d >= A033_POINTS})
    within = all(x["within"] for x in lines)
    rebuild = any(x["ahead"] for x in lines)
    return {
        "reference": "S1-zero",
        "threshold_points": A033_POINTS,
        "lines": lines,
        "within_in_every_family": within,
        "credited_to_the_slot": within,
        "rebuild_s1_avg": rebuild,
        "undecided": not within and not rebuild,
    }


def stop_rule(blocks: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """The lines of the stop rule of A0.32 and its verdict, from the family scores of the two rate blocks."""
    lines, s1_lines = [], []
    for rate, block in sorted(blocks.items()):
        scores = block["scores"]
        for arm in REUSE:
            if arm not in scores:
                continue
            for f in FAMILIES:
                own, zero = scores[arm][f]["score"], scores[STOP_REFERENCE][f]["score"]
                lines.append(
                    {
                        "arm": arm, "rate_percent": rate, "family": f, "reference": STOP_REFERENCE,
                        "difference_points": own - zero, "ahead": fl.ahead_by_the_stop_rule(own, zero),
                    }
                )  # fmt: skip
        if "S1-avg" in scores:
            for reference in ("P-REAP", "S1-rep"):
                for f in FAMILIES:
                    own, other = scores["S1-avg"][f]["score"], scores[reference][f]["score"]
                    s1_lines.append(
                        {
                            "arm": "S1-avg", "rate_percent": rate, "family": f, "reference": reference,
                            "difference_points": own - other, "ahead": fl.ahead_by_the_stop_rule(own, other),
                        }
                    )  # fmt: skip
    return {
        "threshold_points": STOP_POINTS,
        "reference": STOP_REFERENCE,
        "reuse_arms": list(REUSE),
        "lines": lines,
        "s1_lines": s1_lines,
        "met": not any(line["ahead"] for line in lines),
    }


def _load_second_run(
    runs_root: Path, arm: str, rate: int, ids: Mapping[str, Sequence[int]]
) -> tuple[dict[str, dict[int, dict[str, Any]]], dict[str, Any]]:
    """The records and the meta of a run on calibration draw 2, checked like those of draw 1."""
    folder = schema.run_dir(Path(runs_root), "design", arm, rate, SECOND_DRAW)
    if not folder.is_dir():
        raise Tier3ReportError(f"second draw: run {arm} r{rate}: folder {folder} not found")
    out: dict[str, dict[int, dict[str, Any]]] = {}
    for family in FAMILIES:
        path = schema.records_path(folder, family)
        if not path.is_file():
            raise Tier3ReportError(f"second draw: run {arm} r{rate}: {path} not found")
        by_id: dict[int, dict[str, Any]] = {}
        for rec in records.read_records(path):
            if (rec["role"], rec["arm"], rec["rate"], rec["draw"]) != ("design", arm, rate, SECOND_DRAW):
                raise Tier3ReportError(f"{path}: item {rec['item_id']} is not of the run {arm} r{rate} D{SECOND_DRAW}")
            if rec["item_id"] in by_id:
                raise Tier3ReportError(f"{path}: item {rec['item_id']} twice")
            by_id[int(rec["item_id"])] = rec
        if set(by_id) != set(ids[family]):
            raise Tier3ReportError(f"{path}: the records do not cover the items of the item file exactly")
        out[family] = by_id
    meta_path = _need(folder / "meta.json")
    meta = json.loads(meta_path.read_text())
    if meta.get("end_time") is None or any(x.get("end") is None for x in meta.get("sessions") or [{}]):
        raise Tier3ReportError(f"{meta_path}: the run is not finished (no end time)")
    return out, meta


def second_draw(
    rule: Mapping[str, Any],
    reading: Mapping[str, Any],
    first_scores: Mapping[int, Mapping[str, Any]],
    second: Mapping[str, Path],
    ids: Mapping[str, Sequence[int]],
    expected_limits: Mapping[str, int],
    config_sha: str | None,
) -> dict[str, Any]:
    """The second-draw section of A0.32: the arms that led on draw 1 (a reuse arm ahead of B-zero by 8 points or more in
    a family), B-zero and, for S1-avg, S1-rep and S1-zero (A0.33), rebuilt from calibration draw 2 and scored again.
    The lead of an arm in a family is read only if it holds on both draws. S1-avg is rebuilt only if A0.33 says so."""
    leading: dict[int, list[str]] = {}
    for line in rule["lines"]:
        if line["arm"] == "S1-avg" and not reading["rebuild_s1_avg"]:
            continue  # A0.33: the lead of S1-avg is credited to the new slot, or A0.33 gives no rule: not rebuilt
        if line["ahead"] and line["arm"] not in leading.setdefault(line["rate_percent"], []):
            leading[line["rate_percent"]].append(line["arm"])
    leading = {rate: arms for rate, arms in leading.items() if arms}
    if not leading:
        raise Tier3ReportError(
            "a second draw is given but no arm is to be rebuilt on the first draw: nothing is rebuilt"
        )
    arms: dict[str, list[str]] = {}
    scores: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for rate, ahead in sorted(leading.items()):
        ahead = [a for a in REUSE if a in ahead]
        wanted = [*ahead, STOP_REFERENCE, *(["S1-rep", "S1-zero"] if "S1-avg" in ahead else [])]
        arms[str(rate)] = wanted
        cells = {}
        for arm in wanted:
            recs, meta = _load_second_run(Path(second["runs_root"]), arm, rate, ids)
            config_sha = _check_meta(arm, rate, meta, expected_limits, config_sha)
            _check_arm_files(Path(second["tier3_dir"]), arm, rate, meta, SECOND_DRAW)
            for f in FAMILIES:
                hashes[f"{arm}.r{rate}.D{SECOND_DRAW}/{f}"] = _sha256(
                    schema.records_path(schema.run_dir(Path(second["runs_root"]), "design", arm, rate, SECOND_DRAW), f)
                )
            cells[arm] = {f: fl.cell_stats(recs[f]) for f in FAMILIES}
            for f in FAMILIES:
                full = first_scores[rate]["Full"][f]["score"]
                cells[arm][f]["kept"] = 100.0 * cells[arm][f]["score"] / full if full > 0 else None
        scores[str(rate)] = cells
    lines, s1_rep_lines, s1_zero_lines, holding = [], [], [], []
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
    for first in rule["s1_lines"]:
        rate, f = first["rate_percent"], first["family"]
        if first["reference"] == "S1-rep" and "S1-rep" in arms.get(str(rate), []):
            diff = scores[str(rate)]["S1-avg"][f]["score"] - scores[str(rate)]["S1-rep"][f]["score"]
            s1_rep_lines.append(
                {
                    "arm": "S1-avg", "rate_percent": rate, "family": f, "reference": "S1-rep",
                    "difference_draw_1": first["difference_points"], "difference_draw_2": diff,
                }
            )  # fmt: skip
    for first in reading["lines"] if "S1-zero" in arms.get("50", []) else []:
        f = first["family"]
        diff = scores["50"]["S1-avg"][f]["score"] - scores["50"]["S1-zero"][f]["score"]
        s1_zero_lines.append(
            {
                "arm": "S1-avg", "rate_percent": 50, "family": f, "reference": "S1-zero",
                "difference_draw_1": first["difference_points"], "difference_draw_2": diff,
            }
        )  # fmt: skip
    return {
        "draw": SECOND_DRAW,
        "reference": STOP_REFERENCE,
        "arms": arms,
        "scores": scores,
        "lines": lines,
        "s1_rep_lines": s1_rep_lines,
        "s1_zero_lines": s1_zero_lines,
        "leads_that_hold": holding,
        "records_sha256": hashes,
    }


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
    """The summary document of the eleven runs of A0.32 (and, with `rescore`, the result of the rescoring of their code
    records, printed next to the stored scores: nothing is corrected)."""
    runs_root = Path(runs_root)
    ids = fl.load_design_ids(Path(items_dir))
    cache: dict[str, Any] = {}
    blocks, metas = {}, {}
    for rate, arms, pairs in ((50, ARMS_50, PAIRS_50), (75, ARMS_75, PAIRS_75)):
        try:
            blocks[rate], metas[rate] = _rate_block(runs_root, ids, arms, rate, pairs, cache)
        except (fl.Level2Error, records.RecordFileError, schema.SchemaError) as error:
            raise Tier3ReportError(str(error)) from error
    config_sha: str | None = None
    parity, runs = {}, {}
    for rate in (50, 75):
        for arm in blocks[rate]["arms"]:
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
    needed = [key_of(a, r) for r, arms in ((50, ARMS_50), (75, ARMS_75)) for a in arms]
    missing = [k for k in dict.fromkeys(needed) if k not in sizes]
    if missing:
        raise Tier3ReportError(f"computed sizes missing for {missing}")
    totals = {f: len(ids[f]) for f in FAMILIES}
    rule = stop_rule(blocks)
    reading = a0_33(blocks[50]["scores"])
    second_section = None
    if second is not None:
        second_section = second_draw(
            rule, reading, {r: b["scores"] for r, b in blocks.items()}, second, ids, expected_limits, config_sha
        )
    rescored = None if rescore is None else _rescore_section(rescore, list(runs))
    git = git_state()
    return {
        "amendment": "A0.32",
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
        "arms": {"50": list(ARMS_50), "75": list(ARMS_75)},
        "rates": {str(rate): block for rate, block in blocks.items()},
        "stop_rule": rule,
        "a0_33": reading,
        "second_draw": second_section,
        "rescore": rescored,
        "sizes": {k: dict(sizes[k]) for k in dict.fromkeys(needed)},
        "parity": parity,
        "runs": runs,
        "records_sha256": {
            f"{key_of(a, r)}/{f}": _sha256(
                schema.records_path(schema.run_dir(runs_root, "design", a, *fl.cell_of(a, r)), f)
            )
            for r, arms in ((50, ARMS_50), (75, ARMS_75))
            for a in arms
            for f in FAMILIES
        },
        "commit": git["commit"],
        "dirty": git["dirty"],
        "tool": "expert_soup.feas_models_tier3_report",
    }


# ---- the text -----------------------------------------------------------------------------------------------------


def _rescore_entry(r: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "code_records": r["code_records"],
        "stored_correct": r["stored_correct"],
        "recomputed_correct": r["recomputed_correct"],
        "sandbox_calls": r["sandbox_calls"],
        "statuses": r["statuses"],
        "mismatches": len(r["mismatches"]),
    }


def _rescore_section(rescore: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    """The code rescoring of each run of the summary, from the report of `feas_models_rescore` (the run names end in
    `design/<arm>/r<rate>/D1`, or `design/Full/r0/D0`)."""
    by_name = {r["run"]: r for r in rescore["runs"]}
    out: dict[str, Any] = {}
    for key in keys:
        arm, _, rate = key.partition(".r")
        tail = "design/Full/r0/D0" if key == "Full" else f"design/{arm}/r{rate}/D1"
        found = [r for name, r in by_name.items() if name.endswith(tail)]
        if len(found) != 1:
            raise Tier3ReportError(f"the rescoring has no single run for {key} (a run name ending in {tail})")
        out[key] = _rescore_entry(found[0])
    for name, r in by_name.items():  # the runs of the second calibration draw, when there are some
        parts = name.split("/")
        if len(parts) >= 3 and parts[-1] == f"D{SECOND_DRAW}" and parts[-3] != "repeat":
            out[f"{parts[-3]}.{parts[-2]}.D{SECOND_DRAW}"] = _rescore_entry(r)
    return {"runs": out, "mismatches": sum(v["mismatches"] for v in out.values())}


def _rescore_markdown(doc: Mapping[str, Any]) -> list[str]:
    section = doc["rescore"]
    out = [
        "## Rescoring of the code records in the sandbox",
        "",
        "Every code record of these runs was run again in the sandbox (`expert_soup.feas_models_rescore`). The scores "
        "above are the stored ones: nothing was corrected, and the author decides what follows.",
        "",
    ]
    for key, r in section["runs"].items():
        arm, _, rate = key.partition(".r")
        if key.endswith(f".D{SECOND_DRAW}"):
            rate = rate.removesuffix(f".D{SECOND_DRAW}")
            label = f"{arm}, {rate}% removed, draw {SECOND_DRAW}"
        else:
            label = "Full" if key == "Full" else f"{arm}, {rate}% removed"
        statuses = ", ".join(f"{k} {v}" for k, v in r["statuses"].items())
        if r["mismatches"]:
            out.append(
                f"- {label}: {r['mismatches']} of {r['code_records']} stored code scores differ from the sandbox "
                f"(stored {r['stored_correct']} correct, rescored {r['recomputed_correct']}; "
                f"sandbox statuses: {statuses})"
            )
        else:
            out.append(
                f"- {label}: no mismatch (stored and rescored {r['stored_correct']} correct of {r['code_records']})"
            )
    out += ["", f"Mismatches in all runs: {section['mismatches']}", ""]
    return out


def _size_table(doc: Mapping[str, Any]) -> list[str]:
    full = doc["sizes"]["Full"]["bytes"]
    rows = []
    for key, s in doc["sizes"].items():
        rows.append(
            [
                key.replace(".r", ", ") + "%" if key != "Full" else "Full",
                str(s["experts_held"]),
                str(s["router_rows"]),
                f"{s['gib']:.2f}",
                f"{100.0 * s['bytes'] / full:.1f}%",
            ]
        )
    return fl._table(["arm, rate removed", "experts per layer", "router rows per layer", "GiB", "of Full"], rows)


def _f1_table(block: Mapping[str, Any]) -> list[str]:
    f1 = block["short_qa_f1"]
    return [
        "Mean over the short QA items of the F1 stored in the records (`aux.f1`, the best token F1 over the reference "
        "answers), next to the exact-match family score of the tables above, and the mean over the items of the F1 of "
        f"the arm minus the F1 of {STOP_REFERENCE} on the same item. Nothing was rescored.",
        "",
        *fl._table(
            ["arm", "mean F1", f"mean F1 minus {STOP_REFERENCE} (paired)"],
            [
                [
                    arm,
                    f"{f1['mean'][arm]:.3f}",
                    f"{f1['paired_vs_b_zero'][arm]:+.3f}" if arm in f1["paired_vs_b_zero"] else "n/a",
                ]
                for arm in block["arms"]
            ],
        ),
    ]


def _a0_33_markdown(doc: Mapping[str, Any]) -> list[str]:
    a = doc["a0_33"]
    out = [
        "",
        "## A0.33: S1-avg against S1-zero",
        "",
        "S1-zero has the kept set, the new row and the gate rule of S1-avg, and a new expert whose weights are all "
        f"zero. If S1-avg is within {a['threshold_points']:g} points of S1-zero in every family, the lead of S1-avg is "
        "credited to the new slot and not to the merged weights, and S1-avg is not rebuilt under the stop rule. If "
        "S1-avg is "
        f"ahead of S1-zero by {a['threshold_points']:g} points or more in a family, S1-avg and S1-zero join the "
        "rebuild. Within is read as a difference under 8 points in absolute value.",
        "",
    ]
    out += [
        f"- A0.33, S1-avg minus S1-zero, {x['family']}: {fl._signed(x['difference_points'])} "
        f"(within {a['threshold_points']:g} points: {'yes' if x['within'] else 'no'})"
        for x in a["lines"]
    ]
    out += [
        "",
        f"S1-avg within {a['threshold_points']:g} points of S1-zero in every family: "
        f"{'yes' if a['within_in_every_family'] else 'no'}",
        "",
    ]
    if a["credited_to_the_slot"]:
        out += ["The lead of S1-avg is credited to the new slot. S1-avg is not rebuilt.", ""]
    elif a["rebuild_s1_avg"]:
        out += ["S1-avg is ahead of S1-zero by 8 points or more in a family: S1-avg and S1-zero join the rebuild.", ""]
    else:
        out += [
            "A0.33 gives no rule for this case (S1-zero is ahead of S1-avg by 8 points or more in a family and "
            "S1-avg is ahead nowhere): S1-avg is not rebuilt, and the author decides.",
            "",
        ]
    return out


def _second_draw_markdown(doc: Mapping[str, Any]) -> list[str]:
    sd, rule = doc["second_draw"], doc["stop_rule"]
    out = [
        "## Second draw (A0.32)",
        "",
        "The arms that led on the first draw, B-zero and, for S1-avg, S1-rep, rebuilt from a second calibration draw "
        "of 96 prompts of the sources of D1 (the next unused prompts, the rule of A0.20) and scored again on the same "
        "items. The lead of an arm in a family is read only if it holds on both draws: ahead of B-zero by "
        f"{rule['threshold_points']:g} points or more on draw 1 and on draw 2.",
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
    if sd["s1_zero_lines"]:
        out += ["", "S1-avg against S1-zero, both draws:", ""]
        out += [
            f"- second draw, S1-avg, {x['rate_percent']}% removed, {x['family']}: S1-avg minus S1-zero on draw 1: "
            f"{fl._signed(x['difference_draw_1'])}, on draw 2: {fl._signed(x['difference_draw_2'])}"
            for x in sd["s1_zero_lines"]
        ]
    if sd["s1_rep_lines"]:
        out += ["", "S1-avg against S1-rep, both draws:", ""]
        out += [
            f"- second draw, S1-avg, {x['rate_percent']}% removed, {x['family']}: S1-avg minus S1-rep on draw 1: "
            f"{fl._signed(x['difference_draw_1'])}, on draw 2: {fl._signed(x['difference_draw_2'])}"
            for x in sd["s1_rep_lines"]
        ]
    holding = ", ".join(f"{x['arm']} ({x['rate_percent']}%, {x['family']})" for x in sd["leads_that_hold"])
    out += ["", f"leads that hold on both draws: {holding or 'none'}", ""]
    return out


def render_markdown(doc: Mapping[str, Any]) -> str:
    d = doc["design_items"]
    rule = doc["stop_rule"]
    out = [
        "# Tier 3 of A0.32: generated answers on Gemma 4 26B A4B, with a stop rule",
        "",
        f"Exploratory, zero spend: the {d['total']} design items ({', '.join(f'{f} {d[f]}' for f in FAMILIES)}), the "
        f"token limits of the limits file ({', '.join(f'{k} {v}' for k, v in doc['limits'].items())}), calibration "
        "draw "
        f"D{doc['calibration_draw']} of {doc['calibration_prompts']} prompts, one build per arm, no jury. Model "
        f"`{doc['model']}`. The arms are put on the loaded model without an assembler (removed experts excluded by "
        "setting their router score to minus infinity before the top-k, soups as extra experts with their own rows); "
        "every arm passed the parity check I6 (rule of A0.31) on layers 0, 15 and 29 before it was scored.",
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
            "(A0.32 uses the scoring of Qwen))",
            "",
            *_f1_table(block),
            "",
        ]
    if doc["rescore"] is not None:
        out += _rescore_markdown(doc)
    out += [
        "## Computed sizes",
        "",
        "From the shapes of the tensors of the model folder (not measured). A stock arm holds the experts and the "
        "router "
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
        f"A0.32: a reuse arm is {', '.join(rule['reuse_arms'])}. If no reuse arm is ahead of {rule['reference']} by "
        f"{rule['threshold_points']:g} points or more in at least one family, at either rate, the look on Gemma ends. "
        f"If one is ahead, that arm, {rule['reference']} (and S1-rep for S1-avg) are rebuilt from a second calibration "
        "draw and scored again; the lead is read only if it holds on both draws. The difference is the family score "
        f"of the arm minus the family score of {rule['reference']} at the same rate, in points of the family score. "
        f"A family has {', '.join(str(d[f]) for f in FAMILIES)} items, so {rule['threshold_points']:g} points is "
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
        "S1-avg against P-REAP and against S1-rep, printed as the amendment asks (same form, same threshold):",
        "",
    ]
    for line in rule["s1_lines"]:
        out.append(
            f"- S1-avg, {line['rate_percent']}% removed, {line['family']}: "
            f"ahead of {line['reference']} by {rule['threshold_points']:g} points or more: "
            f"{'yes' if line['ahead'] else 'no'} ({fl._signed(line['difference_points'])})"
        )
    out += _a0_33_markdown(doc)
    if doc["second_draw"] is not None:
        out += _second_draw_markdown(doc)
    elif not rule["met"]:
        out += ["The second-draw rebuild of A0.32 applies to the arms that led. Its runs are not in this file.", ""]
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
        prog="python -m expert_soup.feas_models_tier3_report", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("--folder", required=True, help="the local snapshot of Gemma 4 (for the computed sizes)")
    parser.add_argument("--runs-root", default=str(REPO_ROOT / "runs" / "gemma4"))
    parser.add_argument("--items", default=str(REPO_ROOT / "items"))
    parser.add_argument("--tier3", required=True, help="feasibility/models/gemma4/tier3/ (specs, plans, parity files)")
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
    from expert_soup.feas_models_tier3 import computed_size
    from expert_soup.gemma_arms import ArmError

    args = build_parser().parse_args(argv)
    try:
        adapter = adapter_for("gemma4", args.folder)
        sizes: dict[str, Any] = {"Full": computed_size(adapter, "Full", 0)}
        for rate, arms in ((50, ARMS_50), (75, ARMS_75)):
            for arm in arms:
                if arm != "Full":
                    sizes[key_of(arm, rate)] = computed_size(adapter, arm, rate)
        revision = adapter.folder.revision
        run_summary(
            Path(args.runs_root), Path(args.items), Path(args.tier3), Path(args.limits), sizes, Path(args.out),
            snapshot=revision,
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
