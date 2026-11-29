"""Second check of `feasibility/models/gemma4/tier3.json`, written without importing the study's code (A0.32).

Reads the raw record files (`records.<family>.jsonl`, one JSON object per line) of the eleven runs and the design item
files, and recomputes, with the standard library only, every figure of the summary that comes from the records:

- the number of items of each family and its ids (the ids of `items/<family>.design.json`, each exactly once);
- per arm, rate and family: the number of items, the number correct, the family score, the kept score against Full,
  the four format-failure counts, the cut or repeated answers and how many of them were scored correct, the 50th and
  90th percentile (nearest rank) and the maximum of the generated tokens;
- per pair of arms and family: both right, only the first, only the second, both wrong, and the difference in points;
  per pair, over the four families: the pooled counts, the difference and the two-sided exact sign-test p value (from
  integers, with `fractions.Fraction`);
- the reading words, from the thresholds the JSON states;
- the descriptive short QA F1: the mean of the stored `aux.f1` per arm and the mean per-item difference against B-zero;
- the lines of the stop rule from exact fractions (the difference of two family scores as a `Fraction`, "ahead" when it
  is at least the threshold), the S1-avg lines against P-REAP and S1-rep, and the verdict from the lines of the reuse
  arms against B-zero;
- the SHA-256 of every record file against the JSON.

It also checks the records themselves against the rules of the harness that need no dataset: the role, arm, rate and
draw of each record, a score of 0 or 1 (a short QA record: its `em`), an empty or unparseable answer scores 0 (A0.15),
the cut flag is set exactly when `n_gen` reached the token limit of the family, and `n_gen` never exceeds it. It does
not read the datasets: the score of a record from its output is checked by `soup_eval score` and by the rescoring of
`expert_soup.feas_models_rescore`, not here.

    python feasibility/models/check_tier3.py <runs root> <items folder> <tier3.json>

It prints every disagreement as `MISMATCH`, then the number of values checked. Exit code 1 on a mismatch.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

FAMILIES = ("math", "code", "short_qa", "classification")
FORMAT_KEYS = ("empty", "cut", "repeat", "unparseable")
REUSE = ("B-soup1", "B-soup4-align", "S1-avg")


def load(root: Path, arm: str, rate: int, family: str) -> list[dict[str, Any]]:
    cell = "r0/D0" if arm == "Full" else f"r{rate}/D1"
    path = Path(root) / "design" / arm / cell / f"records.{family}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def nearest_rank(values: list[int], p: int) -> int:
    ordered = sorted(values)
    return ordered[math.ceil(Fraction(p * len(ordered), 100)) - 1]


def sign_test(only_first: int, only_second: int) -> Fraction:
    """Two-sided exact sign test on the discordant items: twice the lower tail of Binomial(n, 1/2), at most 1."""
    n = only_first + only_second
    tail = sum(math.comb(n, i) for i in range(min(only_first, only_second) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**n))


def word_full(score: Fraction, full: Fraction, res: float, collapse: float) -> str:
    if score - full > -Fraction(res):
        return "holds"
    return "collapses" if 100 * score / full < Fraction(collapse) else "not interpreted"


def word_ref(score: Fraction, ref: Fraction, wide: float) -> str:
    return "ahead by a wide margin" if score - ref >= Fraction(wide) else "not interpreted"


class Report:
    def __init__(self) -> None:
        self.problems: list[str] = []
        self.checked = 0

    def same(self, label: str, got: Any, want: Any, tolerance: float = 1e-9) -> None:
        self.checked += 1
        if got is None or want is None:
            ok = got is want
        elif isinstance(want, float) or isinstance(got, float):
            ok = abs(float(got) - float(want)) <= tolerance
        else:
            ok = got == want
        if not ok:
            self.problems.append(f"MISMATCH {label}: json {got!r}, recomputed {want!r}")


def cell_of(arm: str, rate: int) -> tuple[int, int]:
    return (0, 0) if arm == "Full" else (rate, 1)


def check_records(
    report: Report, recs: list[dict[str, Any]], ids: list[int], arm: str, rate: int, family: str, limit: int,
    draw: int | None = None,
) -> None:  # fmt: skip
    """The rules of the harness that need no dataset, record by record. `draw` is the calibration draw of the run
    (the first draw when None)."""
    where = f"{arm} r{rate} {family}"
    report.same(f"{where} item ids", sorted(r["item_id"] for r in recs), sorted(ids))
    want_rate, want_draw = cell_of(arm, rate)
    want_draw = want_draw if draw is None else draw
    for r in recs:
        tag = f"{where} item {r['item_id']}"
        report.same(f"{tag} cell", (r["role"], r["arm"], r["rate"], r["draw"], r["family"]),
                    ("design", arm, want_rate, want_draw, family))  # fmt: skip
        report.same(f"{tag} score is 0 or 1", r["score"] in (0, 1), True)
        if r["format"]["empty"] or r["format"]["unparseable"]:
            report.same(f"{tag} an empty or unparseable answer scores 0", r["score"], 0)
        if family == "short_qa":
            report.same(f"{tag} the score of a short QA record is its em", r["score"], r["aux"]["em"])
            report.same(f"{tag} f1 between 0 and 1", 0 <= r["aux"]["f1"] <= 1, True)
            if r["aux"]["em"] == 1:
                report.same(f"{tag} an exact match has an f1 of 1", r["aux"]["f1"], 1.0)
        report.same(f"{tag} cut flag", r["format"]["cut"], r["n_gen"] >= limit)
        report.same(f"{tag} n_gen within the limit", r["n_gen"] <= limit, True)


def cell_numbers(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    correct = sum(1 for r in recs if r["score"] == 1)
    flagged = [r for r in recs if r["format"]["cut"] or r["format"]["repeat"]]
    tokens = [r["n_gen"] for r in recs]
    return {
        "n": n, "correct": correct, "score": Fraction(100 * correct, n),
        "format": {k: sum(1 for r in recs if r["format"][k]) for k in FORMAT_KEYS},
        "cut_or_repeat": len(flagged), "cut_or_repeat_correct": sum(1 for r in flagged if r["score"] == 1),
        "tokens_p50": nearest_rank(tokens, 50), "tokens_p90": nearest_rank(tokens, 90), "tokens_max": max(tokens),
    }  # fmt: skip


def check_block(report: Report, block: dict[str, Any], runs: Path, ids: dict[str, list[int]], limits: dict[str, int],
                thresholds: dict[str, float]) -> dict[str, dict[str, dict[str, Any]]]:  # fmt: skip
    rate = block["rate_percent"]
    raw = {a: {f: load(runs, a, rate, f) for f in FAMILIES} for a in block["arms"]}
    numbers: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in block["arms"]:
        numbers[arm] = {}
        for f in FAMILIES:
            check_records(report, raw[arm][f], ids[f], arm, rate, f, limits[f])
            numbers[arm][f] = c = cell_numbers(raw[arm][f])
            j = block["scores"][arm][f]
            where = f"{arm} r{rate} {f}"
            report.same(f"{where} items", j["n"], c["n"])
            report.same(f"{where} correct", j["correct"], c["correct"])
            report.same(f"{where} score", j["score"], float(c["score"]))
            full = numbers["Full"][f]["score"] if arm != "Full" else c["score"]
            if "Full" in numbers:
                report.same(f"{where} kept", j["kept"], float(100 * c["score"] / full) if full > 0 else None)
            for k in FORMAT_KEYS:
                report.same(f"{where} format {k}", j["format"][k], c["format"][k])
            for k in ("cut_or_repeat", "cut_or_repeat_correct", "tokens_p50", "tokens_p90", "tokens_max"):
                report.same(f"{where} {k}", j[k], c[k])
    f1 = {a: {r["item_id"]: float(r["aux"]["f1"]) for r in raw[a]["short_qa"]} for a in block["arms"]}
    for arm in block["arms"]:
        report.same(
            f"short_qa f1 mean {arm} r{rate}", block["short_qa_f1"]["mean"][arm], sum(f1[arm].values()) / len(f1[arm])
        )
        if arm != "B-zero":
            diffs = [f1[arm][i] - f1["B-zero"][i] for i in f1["B-zero"] if i in f1[arm]]
            report.same(
                f"short_qa f1 paired {arm} r{rate}",
                block["short_qa_f1"]["paired_vs_b_zero"][arm],
                sum(diffs) / len(diffs),
            )
    report.same(
        f"short_qa f1 paired arms r{rate}",
        sorted(block["short_qa_f1"]["paired_vs_b_zero"]),
        sorted(a for a in block["arms"] if a != "B-zero"),
    )
    for p in block["pairs"]:
        a, b, f = p["first"], p["second"], p["family"]
        ra, rb = {r["item_id"]: r["score"] == 1 for r in raw[a][f]}, {r["item_id"]: r["score"] == 1 for r in raw[b][f]}
        cells = {"both_right": 0, "only_first": 0, "only_second": 0, "both_wrong": 0}
        where = f"pair {a} / {b} r{rate} {f}"
        report.same(f"{where} items on both sides", sorted(ra), sorted(rb))
        for item, x in ra.items():
            if item not in rb:
                continue
            y = rb[item]
            cells["both_right" if x and y else "only_first" if x else "only_second" if y else "both_wrong"] += 1
        for k, v in cells.items():
            report.same(f"{where} {k}", p[k], v)
        report.same(
            f"{where} difference", p["difference_points"], float(numbers[a][f]["score"] - numbers[b][f]["score"])
        )
    for q in block["pooled"]:
        a, b = q["first"], q["second"]
        rows = [p for p in block["pairs"] if (p["first"], p["second"]) == (a, b)]
        cells = {k: sum(p[k] for p in rows) for k in ("both_right", "only_first", "only_second", "both_wrong")}
        items = sum(cells.values())
        where = f"pooled {a} / {b} r{rate}"
        report.same(f"{where} items", q["items"], items)
        for k, v in cells.items():
            report.same(f"{where} {k}", q[k], v)
        report.same(
            f"{where} difference", q["difference_points"], 100 * (cells["only_first"] - cells["only_second"]) / items
        )
        report.same(
            f"{where} sign test p", q["sign_test_p"], float(sign_test(cells["only_first"], cells["only_second"]))
        )
    for r in block["readings"]:
        arm, f = r["arm"], r["family"]
        score, full, reap = (numbers[arm][f]["score"], numbers["Full"][f]["score"], numbers["P-REAP"][f]["score"])
        where = f"reading {arm} r{rate} {f}"
        report.same(
            f"{where} against Full",
            r["against_full"],
            word_full(score, full, thresholds["resolution_points"], thresholds["collapse_kept_below"]),
        )
        report.same(
            f"{where} against P-REAP",
            r["against_p_reap"],
            "reference" if arm == "P-REAP" else word_ref(score, reap, thresholds["wide_margin_points"]),
        )
        report.same(f"{where} difference vs Full", r["difference_vs_full"], float(score - full))
        report.same(f"{where} difference vs P-REAP", r["difference_vs_p_reap"], float(score - reap))
    return numbers


def check_stop_rule(
    report: Report, doc: dict[str, Any], numbers: dict[int, dict[str, dict[str, dict[str, Any]]]]
) -> None:
    rule = doc["stop_rule"]
    threshold = Fraction(rule["threshold_points"])
    report.same("stop rule threshold", rule["threshold_points"], doc["thresholds"]["stop_rule_points"])
    want_lines, want_s1 = [], []
    for rate in (50, 75):
        n = numbers[rate]
        for arm in REUSE:
            if arm not in n:
                continue
            for f in FAMILIES:
                d = n[arm][f]["score"] - n["B-zero"][f]["score"]
                want_lines.append((arm, rate, f, "B-zero", float(d), d >= threshold))
        if "S1-avg" in n:
            for ref in ("P-REAP", "S1-rep"):
                for f in FAMILIES:
                    d = n["S1-avg"][f]["score"] - n[ref][f]["score"]
                    want_s1.append(("S1-avg", rate, f, ref, float(d), d >= threshold))
    for name, want, got in (("lines", want_lines, rule["lines"]), ("s1 lines", want_s1, rule["s1_lines"])):
        report.same(f"stop rule {name} count", len(got), len(want))
        for line, w in zip(got, want, strict=False):
            label = f"stop rule {name} {w[0]} r{w[1]} {w[2]} against {w[3]}"
            report.same(f"{label} key", (line["arm"], line["rate_percent"], line["family"], line["reference"]), w[:4])
            report.same(f"{label} difference", line["difference_points"], w[4])
            report.same(f"{label} ahead", line["ahead"], w[5])
    report.same("stop rule met", rule["met"], not any(w[5] for w in want_lines))


def a0_33_numbers(numbers: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """S1-avg against S1-zero at 50% removed from exact fractions (A0.33): the difference per family, "within" when its
    absolute value is under 8, "ahead" when it is 8 or more; S1-avg is credited to the slot when it is within in every
    family and is rebuilt when it is ahead in a family; neither of the two is `undecided`."""
    lines = []
    for f in FAMILIES:
        d = numbers["S1-avg"][f]["score"] - numbers["S1-zero"][f]["score"]
        lines.append({"family": f, "difference": d, "within": abs(d) < 8, "ahead": d >= 8})
    within = all(x["within"] for x in lines)
    rebuild = any(x["ahead"] for x in lines)
    return {"lines": lines, "within": within, "rebuild": rebuild, "undecided": not within and not rebuild}


def check_a0_33(report: Report, doc: dict[str, Any], numbers: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    a, want = doc["a0_33"], a0_33_numbers(numbers)
    report.same("a0_33 reference", a["reference"], "S1-zero")
    report.same("a0_33 threshold", a["threshold_points"], 8.0)
    report.same("a0_33 lines count", len(a["lines"]), len(want["lines"]))
    for line, w in zip(a["lines"], want["lines"], strict=False):
        label = f"a0_33 line {w['family']}"
        report.same(f"{label} family", line["family"], w["family"])
        report.same(f"{label} difference", line["difference_points"], float(w["difference"]))
        report.same(f"{label} within", line["within"], w["within"])
        report.same(f"{label} ahead", line["ahead"], w["ahead"])
    report.same("a0_33 within in every family", a["within_in_every_family"], want["within"])
    report.same("a0_33 credited to the slot", a["credited_to_the_slot"], want["within"])
    report.same("a0_33 rebuild s1 avg", a["rebuild_s1_avg"], want["rebuild"])
    report.same("a0_33 undecided", a["undecided"], want["undecided"])
    return want


def check_second_draw(
    report: Report, doc: dict[str, Any], runs: Path, ids: dict[str, list[int]], numbers: dict[int, Any], rebuild: bool
) -> None:
    """The second-draw section of A0.32: the scores of the rebuilt arms on draw 2 from the raw records, the lines (the
    difference of two family scores as a `Fraction`, "ahead" when it is at least the threshold on each draw), the leads
    that hold on both draws and the SHA-256 of the record files."""
    sd, rule = doc["second_draw"], doc["stop_rule"]
    threshold = Fraction(rule["threshold_points"])
    leading: dict[str, list[str]] = {}
    for line in rule["lines"]:
        if line["ahead"] and (line["arm"] != "S1-avg" or rebuild):  # A0.33: S1-avg is rebuilt only if it says so
            leading.setdefault(str(line["rate_percent"]), []).append(line["arm"])
    want_arms = {}
    for rate_text, ahead in sorted(leading.items()):
        ahead = [a for a in REUSE if a in ahead]
        want_arms[rate_text] = [*ahead, "B-zero", *(["S1-rep", "S1-zero"] if "S1-avg" in ahead else [])]
    for rate_text in sorted(set(want_arms) | set(sd["arms"])):
        report.same(f"second draw arms r{rate_text}", sd["arms"].get(rate_text), want_arms.get(rate_text))
    missing = [
        f"{arm} r{rate_text} {f}"
        for rate_text, arms in sd["arms"].items()
        for arm in arms
        for f in FAMILIES
        if not (runs / "design" / arm / f"r{rate_text}" / "D2" / f"records.{f}.jsonl").is_file()
    ]
    if missing:
        report.same("second draw record files that exist", missing, [])
        return
    cells: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}
    for rate_text, arms in sd["arms"].items():
        rate = int(rate_text)
        cells[rate] = {}
        for arm in arms:
            cells[rate][arm] = {}
            for f in FAMILIES:
                path = runs / "design" / arm / f"r{rate}" / "D2" / f"records.{f}.jsonl"
                recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                check_records(report, recs, ids[f], arm, rate, f, doc["limits"][f], draw=2)
                cells[rate][arm][f] = c = cell_numbers(recs)
                j = sd["scores"][rate_text][arm][f]
                where = f"second draw {arm} r{rate} {f}"
                report.same(f"{where} correct", j["correct"], c["correct"])
                report.same(f"{where} score", j["score"], float(c["score"]))
                full = numbers[rate]["Full"][f]["score"]
                report.same(f"{where} kept", j["kept"], float(100 * c["score"] / full) if full > 0 else None)
                report.same(f"{where} cut_or_repeat", j["cut_or_repeat"], c["cut_or_repeat"])
                report.same(f"{where} tokens_max", j["tokens_max"], c["tokens_max"])
                key = f"{arm}.r{rate}.D2/{f}"
                report.same(
                    f"second draw records sha256 {key}",
                    sd["records_sha256"][key],
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                )
    want_holding = []
    report.same(
        "second draw lines count",
        len(sd["lines"]),
        sum(1 for x in rule["lines"] if x["arm"] in sd["arms"].get(str(x["rate_percent"]), [])),
    )
    for x in sd["lines"]:
        rate, arm, f = x["rate_percent"], x["arm"], x["family"]
        d1 = numbers[rate][arm][f]["score"] - numbers[rate]["B-zero"][f]["score"]
        d2 = cells[rate][arm][f]["score"] - cells[rate]["B-zero"][f]["score"]
        label = f"second draw line {arm} r{rate} {f}"
        report.same(f"{label} difference draw 1", x["difference_draw_1"], float(d1))
        report.same(f"{label} difference draw 2", x["difference_draw_2"], float(d2))
        report.same(f"{label} ahead draw 1", x["ahead_draw_1"], d1 >= threshold)
        report.same(f"{label} ahead draw 2", x["ahead_draw_2"], d2 >= threshold)
        report.same(f"{label} holds on both draws", x["holds_on_both_draws"], d1 >= threshold and d2 >= threshold)
        if d1 >= threshold and d2 >= threshold:
            want_holding.append({"arm": arm, "rate_percent": rate, "family": f})
    report.same("second draw leads that hold", sd["leads_that_hold"], want_holding)
    for x in sd["s1_zero_lines"]:
        f = x["family"]
        report.same(
            f"second draw s1 zero line {f} difference draw 2",
            x["difference_draw_2"],
            float(cells[50]["S1-avg"][f]["score"] - cells[50]["S1-zero"][f]["score"]),
        )
        report.same(
            f"second draw s1 zero line {f} difference draw 1",
            x["difference_draw_1"],
            float(numbers[50]["S1-avg"][f]["score"] - numbers[50]["S1-zero"][f]["score"]),
        )
    report.same(
        "second draw s1 zero lines count", len(sd["s1_zero_lines"]), 4 if "S1-zero" in sd["arms"].get("50", []) else 0
    )
    for x in sd["s1_rep_lines"]:
        rate, f = x["rate_percent"], x["family"]
        report.same(
            f"second draw s1 line r{rate} {f} difference draw 2",
            x["difference_draw_2"],
            float(cells[rate]["S1-avg"][f]["score"] - cells[rate]["S1-rep"][f]["score"]),
        )
        report.same(
            f"second draw s1 line r{rate} {f} difference draw 1",
            x["difference_draw_1"],
            float(numbers[rate]["S1-avg"][f]["score"] - numbers[rate]["S1-rep"][f]["score"]),
        )


def check_rescore(report: Report, doc: dict[str, Any], runs: Path) -> None:
    """The rescoring block: for each run the number of code records and the number the stored scores call correct, from
    the raw records (the rescored count and the mismatches come from the sandbox and are only checked for coherence)."""
    section = doc["rescore"]
    total = 0
    for key, r in section["runs"].items():
        second_draw = key.endswith(".D2")
        name = key.removesuffix(".D2")
        arm, rate = ("Full", 0) if name == "Full" else (name.rsplit(".r", 1)[0], int(name.rsplit(".r", 1)[1]))
        if second_draw:
            path = runs / "design" / arm / f"r{rate}" / "D2" / "records.code.jsonl"
            recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        else:
            recs = load(runs, arm, rate, "code")
        report.same(f"rescore {key} code_records", r["code_records"], len(recs))
        report.same(f"rescore {key} stored_correct", r["stored_correct"], sum(1 for x in recs if x["score"] == 1))
        report.same(
            f"rescore {key} recomputed differs from stored by at most the mismatches",
            abs(r["recomputed_correct"] - r["stored_correct"]) <= r["mismatches"],
            True,
        )
        total += r["mismatches"]
    report.same("rescore mismatches total", section["mismatches"], total)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    runs, items, path = (Path(a) for a in argv)
    doc = json.loads(path.read_text())
    report = Report()
    ids = {f: json.loads((items / f"{f}.design.json").read_text())["ids"] for f in FAMILIES}
    for f in FAMILIES:
        report.same(f"design items {f}", doc["design_items"][f], len(ids[f]))
    report.same("design items total", doc["design_items"]["total"], sum(len(v) for v in ids.values()))
    numbers: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}
    for rate in (50, 75):
        numbers[rate] = check_block(report, doc["rates"][str(rate)], runs, ids, doc["limits"], doc["thresholds"])
    check_stop_rule(report, doc, numbers)
    if doc.get("rescore") is not None:
        check_rescore(report, doc, runs)
    reading = check_a0_33(report, doc, numbers[50])
    if doc.get("second_draw") is not None:
        check_second_draw(report, doc, runs, ids, numbers, reading["rebuild"])
    for key, want in doc["records_sha256"].items():
        arm_rate, family = key.rsplit("/", 1)
        arm, rate = (
            (arm_rate, 0) if arm_rate == "Full" else (arm_rate.rsplit(".r", 1)[0], int(arm_rate.rsplit(".r", 1)[1]))
        )
        cell = "r0/D0" if arm == "Full" else f"r{rate}/D1"
        file = runs / "design" / arm / cell / f"records.{family}.jsonl"
        report.same(f"records sha256 {key}", want, hashlib.sha256(file.read_bytes()).hexdigest())
    for line in report.problems:
        print(line)
    print(f"{len(report.problems)} mismatch(es) in {report.checked} values checked from the raw records")
    return 1 if report.problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
