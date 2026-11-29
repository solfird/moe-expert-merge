"""Summary of the Level 2 feasibility look (A0.21, A0.22, A0.24): `python -m expert_soup.feas_level2`.

Level 2 runs Full, P-REAP, S1-avg, S1-rep, B-zero, B-const, B-soup1 and B-soup4 at 50% removed, and P-REAP, B-zero and
B-soup4 at 75% removed (64 experts kept, A0.24), on the design items of Math, Code, Short QA and Classification, and
scores them with the harness, at the token limits of A0.22 (2,048 for Math and Code). Full was also run twice at the
limits of A0.21 (512): those two runs are the check of I2 and the "old limit" side of the table of Full at two limits
(A0.22). This module reads the record files that the harness wrote (`<runs>/design/<arm>/r<rate>/D1/...` and
`<runs-512>/design/Full/...`), the item files (for the ids each arm must cover), the timing files of the commands
(`/usr/bin/time -l`), the I7 results and assembly manifests of the assembled arms, the meta file of the calibration
pass, and the selection-share file of `expert_soup.feas_level2_share`. It prints `feasibility/level2.md` and
`feasibility/level2.json`. No number is typed here: every figure comes from those files.

What it reports, per arm and family: the score (share of correct items, 0 to 100), the kept score against Full
(100 x arm / Full), the number of items, the four format-failure counts, the cut or repeated answers and how many of
them were scored correct (A0.15), and the 50th percentile, 90th percentile (nearest rank) and maximum of the generated
tokens (A0.22, A0.23). Per family, the paired item-level counts of the pairs of arms (both right, only the first, only
the second, both wrong). Per pair, one pooled line over the 250 items with the two-sided exact sign-test p value on the
discordant items, labeled descriptive, exploratory and not a test of the protocol (A0.24). Per arm and family, one
reading line with the words of A0.21. The selection shares of the new router rows and of the removed experts. The
memory of the runs before and after the change of the generator (A0.24).

The reading words are the CONVENTION of this look, proposed by this module and accepted in A0.24 (A0.21 gives the words
and one number, about 8 points, and defines nothing else). The convention has no statistical meaning:

- RESOLUTION_POINTS = 8, from A0.21: a gap under 8 points of a family score is below the resolution of 250 items.
- Against Full, d = arm score minus Full score. "collapses": d is 8 points or more under zero and the arm keeps under
  50% of the Full score. "holds": d is above minus 8 (no drop of 8 points or more is visible; a gain also holds).
  Anything else, a drop of 8 points or more that keeps 50% or more, is "not interpreted": neither word applies.
- Against P-REAP, d = arm score minus P-REAP score. "ahead by a wide margin": d is 16 points (twice the resolution) or
  more. Anything else is "not interpreted". The look has no word for "behind"; the signed difference is printed.

Closing round (A0.26, `--closing --pairs <pairs.json>`). A section with B-soup4-TIES and B-soup4-align at 50% and
75% removed, scored like the other arms (same items, same limits, one build on draw D1), next to Full, P-REAP, B-zero
and B-soup4 of the same rate, which are the runs of A0.25 and are read, not rerun. The scores, the items, format
failures and cut answers of the two new arms, the paired item-level differences of each new arm against B-zero, B-soup4
and P-REAP at the same rate (per family and pooled), the pooled table of step 1 from `feasibility/level2/pairs.json`
(`expert_soup.feas_pairs`), and the stop rule: one line per arm, rate and family, "ahead of B-zero by 8 points or more:
yes or no (signed difference)", then one last line, "stop rule: met" or "stop rule: not met". The rule is met when
neither new arm is ahead of B-zero at the same rate by 8 points or more in at least one family (the look then ends,
A0.26) and not met otherwise (the second-draw rebuild of A0.26 then applies). The difference is the family score of the
arm minus the family score of B-zero at the same rate; "8 points or more" is `>= 8.0`. Nothing is read beyond that.

Refusals. A missing folder or file, a record of another role, arm or cell, an item twice, an item that is missing or
that the item file does not list, two token-limit files across the runs (the runs at 512 tokens must share one file
and the arms another), an unfinished run, a time file without its lines, a selection-share entry that is missing, a
closing round without its pairs file, its reference arms or its runs, a pairs file without a value the section needs:
the command stops with a message that names the file and the item, and writes nothing.

Choices the protocol does not fix (also in the text): the file names of the logs folder (`run.<arm>.time`,
`run.<arm>.r75.time`, `limit512.run.Full.time`, `limit512.run.Full.repeat1.time`, `memtest.before.time`,
`memtest.after.time`, `memtest.same.out`, `i7.<arm>.json`, `assembly.<arm>.json`, with `.r75` before the extension at
75%); the nearest-rank percentile; which pairs of arms are listed (the five of Level 2, then B-soup1 and B-soup4 against
B-zero, B-const and P-REAP and against each other; at 75% B-zero, B-soup4 and P-REAP); which runs count as "before" the
generator change (the Level 2 runs of the first report); that a subset of arms is allowed with `--arms` and
`--arms-75` and is recorded in the output. For the closing round: the file names of its logs (`run.<arm>.time`,
`run.<arm>.r75.time`), the pairs of arms it lists (each new arm against B-zero, B-soup4 and P-REAP at the same rate),
"ahead of B-zero by 8 points or more" read as the family score of the arm minus that of B-zero being 8.0 or more, and
"stop rule: met" written when no line says yes (the look then ends, A0.26).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from math import comb
from pathlib import Path
from typing import Any

from soup_eval import compare, records, schema

REPO_ROOT = Path(__file__).resolve().parents[2] / "measurements"  # the study root: items/, runs/, feasibility/
FAMILIES = ("math", "code", "short_qa", "classification")
ALL_ARMS = ("Full", "P-REAP", "S1-avg", "S1-rep", "B-zero", "B-const", "B-soup1", "B-soup4")  # at 50% removed
ARMS_75 = ("Full", "P-REAP", "B-zero", "B-soup4")  # at 75% removed (A0.24)
ASSEMBLED = ("P-REAP", "S1-avg", "S1-rep")
ASSEMBLED_75 = ("P-REAP",)
PAIRS = (
    ("B-zero", "P-REAP"),
    ("B-const", "P-REAP"),
    ("B-const", "B-zero"),
    ("S1-avg", "S1-rep"),
    ("S1-avg", "P-REAP"),
    ("B-soup1", "B-zero"),
    ("B-soup4", "B-zero"),
    ("B-soup4", "B-soup1"),
    ("B-soup1", "B-const"),
    ("B-soup4", "B-const"),
    ("B-soup1", "P-REAP"),
    ("B-soup4", "P-REAP"),
)
PAIRS_75 = (("B-zero", "P-REAP"), ("B-soup4", "B-zero"), ("B-soup4", "P-REAP"))
RATE, RATE_75, DRAW = 50, 75, 1  # the rates and the calibration draw of every arm except Full
STOCK_SHARE = ("S1-avg.r50", "S4-avg.r50")  # the stock-format plans of the selection share, always needed
SHARE_FOR_ARM = {"B-soup1": "B-soup1.r50", "B-soup4": "B-soup4.r50"}  # redirect plans needed when the arm is listed
MEMTEST_RUNS = ("memtest.before", "memtest.after")  # Full on 5 items per family around the generator change (A0.24)
PRE_CHANGE_RUNS = (  # the runs of the first Level 2 report, before the cache limit of the generator
    "limit512.run.Full",
    "limit512.run.Full.repeat1",
    "run.Full",
    "run.P-REAP",
    "run.S1-avg",
    "run.S1-rep",
    "run.B-zero",
    "run.B-const",
)
CLOSING_ARMS = ("B-soup4-TIES", "B-soup4-align")  # A0.26 step 2, at both rates, design role only
CLOSING_REFERENCES = ("B-zero", "B-soup4", "P-REAP")  # the arms each closing arm is paired with, at the same rate
CLOSING_SCORE_ARMS = ("Full", "P-REAP", "B-zero", "B-soup4")  # the arms of the earlier blocks shown next to them
CLOSING_RATES = (RATE, RATE_75)
STOP_REFERENCE = "B-zero"  # A0.26: "ahead of B-zero at the same rate"
STOP_RULE_POINTS = 8.0  # A0.26: "by 8 points or more in at least one family"
WORDS = ("collapses", "holds", "ahead by a wide margin", "not interpreted")
RESOLUTION_POINTS = 8.0
COLLAPSE_KEPT_BELOW = 50.0
WIDE_MARGIN_POINTS = 16.0
FORMAT_KEYS = schema.FORMAT_KEYS
GIB = 1 << 30
LIMIT512_RUN = "limit512.run.Full"  # log name of Full at 512 tokens (A0.22); its repeat adds ".repeat1"
INVALID_TIMING_FILE = "timing_invalid.txt"  # optional, in the logs folder: `<log name> <reason>` per line
LIMIT_FAMILIES = ("math", "code")  # the families of the table of Full at 512 against Full at the new limits


class Level2Error(ValueError):
    """An input that the summary cannot use as it is. The message names the file and the item."""


# ---- reading words ------------------------------------------------------------------------------------------------


def reading_against_full(score: float, full: float) -> str:
    """ "collapses", "holds" or "not interpreted" for an arm's family score against Full's (see the module text)."""
    d = score - full
    if d > -RESOLUTION_POINTS:
        return "holds"
    kept = 100.0 * score / full  # full > 0 here: with full == 0, d >= 0 is above -8
    return "collapses" if kept < COLLAPSE_KEPT_BELOW else "not interpreted"


def ahead_by_the_stop_rule(score: float, reference: float) -> bool:
    """A0.26: an arm is ahead of B-zero when its family score is 8 points or more above B-zero's."""
    return score - reference >= STOP_RULE_POINTS


def reading_against_reference(score: float, reference: float) -> str:
    """ "ahead by a wide margin" or "not interpreted" for an arm's family score against P-REAP's."""
    return "ahead by a wide margin" if score - reference >= WIDE_MARGIN_POINTS else "not interpreted"


# ---- inputs -------------------------------------------------------------------------------------------------------


def cell_of(arm: str, rate: int = RATE) -> tuple[int, int]:
    """(rate, draw) of an arm's run folder: Full is a baseline (0, 0); the other arms use `rate`, draw D1."""
    return (0, 0) if arm == "Full" else (rate, DRAW)


def load_design_ids(items_dir: Path) -> dict[str, list[int]]:
    """The ids of the design item file of each family, in file order."""
    out: dict[str, list[int]] = {}
    for family in FAMILIES:
        path = Path(items_dir) / f"{family}.design.json"
        if not path.is_file():
            raise Level2Error(f"{path} not found")
        obj = json.loads(path.read_text())
        if obj.get("role") != "design" or obj.get("family") != family:
            raise Level2Error(
                f"{path.name}: role {obj.get('role')!r} and family {obj.get('family')!r}, expected design and {family}"
            )
        ids = [int(i) for i in obj.get("ids", [])]
        if obj.get("count") != len(ids) or len(set(ids)) != len(ids):
            raise Level2Error(f"{path.name}: count {obj.get('count')} does not match {len(ids)} distinct ids")
        out[family] = ids
    return out


def _check_record(rec: Mapping[str, Any], arm: str, rate_of_run: int, file_name: str) -> None:
    """The role, the arm and the cell of a record. Its family is checked by `records.read_records` (file name)."""
    rate, draw = cell_of(arm, rate_of_run)
    for key, want in (("role", "design"), ("arm", arm), ("rate", rate), ("draw", draw)):
        if rec[key] != want:
            raise Level2Error(f"{file_name}: item {rec['item_id']} has {key} {rec[key]}, this run is {key} {want}")


def load_run(
    runs_root: Path, arm: str, ids: Mapping[str, Sequence[int]], repeat: int = 0, rate: int = RATE
) -> dict[str, dict[int, dict[str, Any]]]:
    """Every record of a run folder by family and item id, checked against the item files."""
    folder = schema.run_dir(Path(runs_root), "design", arm, *cell_of(arm, rate), repeat)
    if not folder.is_dir():
        raise Level2Error(f"arm {arm}: run folder {folder} not found")
    out: dict[str, dict[int, dict[str, Any]]] = {}
    for family in FAMILIES:
        path = schema.records_path(folder, family)
        if not path.is_file():
            raise Level2Error(f"arm {arm}: {path} not found")
        by_id: dict[int, dict[str, Any]] = {}
        for rec in records.read_records(path):
            _check_record(rec, arm, rate, f"{path}")
            item = int(rec["item_id"])
            if item in by_id:
                raise Level2Error(f"{path}: item {item} twice")
            by_id[item] = rec
        wanted = set(ids[family])
        missing, extra = sorted(wanted - set(by_id)), sorted(set(by_id) - wanted)
        if missing:
            raise Level2Error(f"{path}: item(s) missing from the records: {', '.join(map(str, missing))}")
        if extra:
            raise Level2Error(f"{path}: item(s) not in the item file: {', '.join(map(str, extra))}")
        out[family] = by_id
    return out


def read_meta(runs_root: Path, arm: str, repeat: int = 0, rate: int = RATE) -> dict[str, Any]:
    folder = schema.run_dir(Path(runs_root), "design", arm, *cell_of(arm, rate), repeat)
    path = schema.meta_path(folder)
    if not path.is_file():
        raise Level2Error(f"arm {arm}: {path} not found")
    meta: dict[str, Any] = json.loads(path.read_text())
    sessions = meta.get("sessions") or []
    if meta.get("end_time") is None or not sessions or any(s.get("end") is None for s in sessions):
        raise Level2Error(f"arm {arm}: {path}: the run is not finished (no end time)")
    return meta


def generation_seconds(meta: Mapping[str, Any]) -> float:
    """Wall time between the start and the end of each session of a run, added."""
    return sum(
        (datetime.fromisoformat(s["end"]) - datetime.fromisoformat(s["start"])).total_seconds()
        for s in meta["sessions"]
    )


# ---- statistics ---------------------------------------------------------------------------------------------------


def percentile_nearest_rank(values: Sequence[int], p: int) -> int:
    """The p-th percentile by the nearest-rank rule: the smallest value with at least p% of the values at or below it
    (the value of rank ceil(p x n / 100) in the sorted list; integer arithmetic, no interpolation)."""
    ordered = sorted(values)
    rank = -(-p * len(ordered) // 100)
    return ordered[rank - 1]


def cell_stats(recs: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    tokens = [int(r["n_gen"]) for r in recs.values()]
    correct = sum(1 for r in recs.values() if r["score"] == 1)
    flagged = [r for r in recs.values() if r["format"]["cut"] or r["format"]["repeat"]]
    return {
        "n": n,
        "correct": correct,
        "score": 100.0 * correct / n,
        "kept": None,
        "format": {k: sum(1 for r in recs.values() if r["format"][k]) for k in FORMAT_KEYS},
        "cut_or_repeat": len(flagged),
        "cut_or_repeat_correct": sum(1 for r in flagged if r["score"] == 1),
        "gen_tokens": sum(tokens),
        "tokens_p50": percentile_nearest_rank(tokens, 50),
        "tokens_p90": percentile_nearest_rank(tokens, 90),
        "tokens_max": max(tokens),
    }


def sign_test_p(only_first: int, only_second: int) -> float:
    """Two-sided exact sign test on the discordant items: twice the lower tail of Binomial(n, 1/2), at most 1.

    n is the number of items that exactly one of the two arms got right. With no such item the tail is 1 of 1 and the
    p value is 1."""
    n = only_first + only_second
    tail = sum(comb(n, i) for i in range(min(only_first, only_second) + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2**n)))


def paired_counts(first: Mapping[int, Mapping[str, Any]], second: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """Item by item: both right, only the first right, only the second right, both wrong."""
    if set(first) != set(second):
        raise Level2Error("a pair of arms must cover the same items")
    cells = {"both_right": 0, "only_first": 0, "only_second": 0, "both_wrong": 0}
    for item, rec in first.items():
        a, b = rec["score"] == 1, second[item]["score"] == 1
        cells["both_right" if a and b else "only_first" if a else "only_second" if b else "both_wrong"] += 1
    n = len(first)
    cells["difference_points"] = (
        100.0 * (cells["both_right"] + cells["only_first"]) / n
        - 100.0 * (cells["both_right"] + cells["only_second"]) / n
    )
    return cells


# ---- timing files -------------------------------------------------------------------------------------------------

_REAL = re.compile(r"^\s*([0-9]+(?:[.,][0-9]+)?)\s+real\b", re.MULTILINE)
_RSS = re.compile(r"^\s*([0-9]+)\s+maximum resident set size", re.MULTILINE)
_FOOTPRINT = re.compile(r"^\s*([0-9]+)\s+peak memory footprint", re.MULTILINE)


@dataclass(frozen=True)
class TimeUse:
    wall_seconds: float
    max_rss_bytes: int
    peak_footprint_bytes: int


def parse_time(text: str, name: str) -> TimeUse:
    """The wall time and the two peak-memory figures of `/usr/bin/time -l` (decimal mark: a point or a comma)."""
    found = []
    for label, pattern in (("real", _REAL), ("maximum resident set size", _RSS), ("peak memory footprint", _FOOTPRINT)):
        matches = pattern.findall(text)
        if not matches:
            raise Level2Error(f"{name}: no `{label}` line of /usr/bin/time -l")
        found.append(matches[-1])
    return TimeUse(float(found[0].replace(",", ".")), int(found[1]), int(found[2]))


def read_times(logs: Path, required: Sequence[str]) -> dict[str, TimeUse]:
    """Every `*.time` file of the logs folder; the names in `required` must be there."""
    for name in required:
        if not (Path(logs) / f"{name}.time").is_file():
            raise Level2Error(f"{Path(logs) / f'{name}.time'} not found")
    out = {}
    for path in sorted(Path(logs).glob("*.time")):
        out[path.stem] = parse_time(path.read_text(), str(path))
    return out


def read_invalid_timing(logs: Path, known: Sequence[str]) -> dict[str, str]:
    """The steps whose wall time is not valid (the machine slept during them), from the optional file of the logs
    folder: one line per step, the log name and then the reason. A name with no time file, or with no reason, is
    refused."""
    path = Path(logs) / INVALID_TIMING_FILE
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        name, _, reason = line.strip().partition(" ")
        if name not in known:
            raise Level2Error(f"{path}: {name} is not a step with a time file")
        if not reason.strip():
            raise Level2Error(f"{path}: {name} has no reason")
        out[name] = reason.strip()
    return out


def _read_text(path: Path) -> str:
    if not path.is_file():
        raise Level2Error(f"{path} not found")
    return path.read_text()


def read_json(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise Level2Error(f"{path} not found")
    obj = json.loads(path.read_text())
    if not isinstance(obj, dict):
        raise Level2Error(f"{path} must hold a JSON object")
    return obj


# ---- the summary --------------------------------------------------------------------------------------------------


def _check_arms(arms: Sequence[str], allowed: Sequence[str], where: str) -> tuple[str, ...]:
    arms = tuple(arms)
    unknown = [a for a in arms if a not in allowed]
    if unknown:
        raise Level2Error(f"unknown arm(s) {unknown} for {where}; the arms are {list(allowed)}")
    for need in ("Full", "P-REAP"):
        if need not in arms:
            raise Level2Error(f"the arms of {where} must include {need}: every kept score and reading is against it")
    return arms


def _pair_rows(
    loaded: Mapping[str, Any], arms: Sequence[str], pairs: Sequence[tuple[str, str]]
) -> list[dict[str, Any]]:
    """The paired counts of every pair of `pairs` whose two arms are in `arms`, family by family."""
    return [
        {"first": a, "second": b, "family": f, **paired_counts(loaded[a][f], loaded[b][f])}
        for f in FAMILIES
        for a, b in pairs
        if a in arms and b in arms
    ]


def _pooled_rows(
    pair_rows: Sequence[Mapping[str, Any]], arms: Sequence[str], pairs: Sequence[tuple[str, str]]
) -> list[dict[str, Any]]:
    """One line per pair over the four families, with the two-sided exact sign test on the discordant items."""
    pooled = []
    for a, b in pairs:
        if a in arms and b in arms:
            rows = [p for p in pair_rows if (p["first"], p["second"]) == (a, b)]
            cells = {k: sum(p[k] for p in rows) for k in ("both_right", "only_first", "only_second", "both_wrong")}
            items = sum(cells.values())
            pooled.append(
                {
                    "first": a,
                    "second": b,
                    "items": items,
                    **cells,
                    "difference_points": 100.0 * (cells["only_first"] - cells["only_second"]) / items,
                    "sign_test_p": sign_test_p(cells["only_first"], cells["only_second"]),
                }
            )
    return pooled


def _block(
    runs_root: Path,
    ids: Mapping[str, Sequence[int]],
    logs: Path,
    arms: Sequence[str],
    rate: int,
    pairs: Sequence[tuple[str, str]],
    assembled: Sequence[str],
    suffix: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Scores, pairs, pooled pairs, readings and assembly checks of the arms of one rate (Full is shared)."""
    loaded = {arm: load_run(runs_root, arm, ids, rate=rate) for arm in arms}
    metas = {arm: read_meta(runs_root, arm, rate=rate) for arm in arms}
    scores = {arm: {f: cell_stats(loaded[arm][f]) for f in FAMILIES} for arm in arms}
    for arm in arms:
        for f in FAMILIES:
            full = scores["Full"][f]["score"]
            scores[arm][f]["kept"] = 100.0 * scores[arm][f]["score"] / full if full > 0 else None
    pair_rows = _pair_rows(loaded, arms, pairs)
    pooled = _pooled_rows(pair_rows, arms, pairs)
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
                    "against_full": reading_against_full(score, scores["Full"][f]["score"]),
                    "against_p_reap": "reference"
                    if arm == "P-REAP"
                    else reading_against_reference(score, scores["P-REAP"][f]["score"]),
                    "difference_vs_full": score - scores["Full"][f]["score"],
                    "difference_vs_p_reap": score - scores["P-REAP"][f]["score"],
                }
            )
    checks = {}
    for arm in (a for a in arms if a in assembled):
        i7 = read_json(Path(logs) / f"i7.{arm}{suffix}.json")
        manifest = read_json(Path(logs) / f"assembly.{arm}{suffix}.json")
        checks[arm] = {
            "i7_passed": bool(i7["passed"]),
            "i7_summary": i7.get("summary"),
            "kept_tensors_checked": manifest["kept_tensors_checked"],
            "total_size": manifest["total_size"],
        }
    block = {
        "rate_percent": rate,
        "arms": list(arms),
        "scores": scores,
        "pairs": pair_rows,
        "pooled": pooled,
        "readings": readings,
        "checks": checks,
    }
    return block, loaded, metas


def _share_entries(
    share: Mapping[str, Any], arms: Sequence[str], arms_75: Sequence[str], path: Path
) -> dict[str, dict[str, Any]]:
    """The mean-over-layers part of the selection-share entries this summary needs, from the share file."""
    wanted: dict[str, list[str]] = {"stock": list(STOCK_SHARE), "redirect": []}
    wanted["redirect"] += [name for arm, name in SHARE_FOR_ARM.items() if arm in arms]
    if "B-soup4" in arms_75:
        wanted["redirect"].append("B-soup4.r75")
    out: dict[str, dict[str, Any]] = {"stock": {}, "redirect": {}}
    for kind, names in wanted.items():
        for name in names:
            entry = share.get(kind, {}).get(name)
            if not isinstance(entry, dict) or "mean" not in entry:
                raise Level2Error(f"{path}: no {kind} entry {name}")
            out[kind][name] = {"top_k": entry["top_k"], **entry["mean"]}
    return out


def _need(doc: Mapping[str, Any], path: Path, dotted: str) -> Any:
    """The value at a dotted key of a JSON object; a missing key or a null is refused with the file and the key."""
    value: Any = doc
    for key in dotted.split("."):
        value = value.get(key) if isinstance(value, Mapping) else None
    if value is None:
        raise Level2Error(f"{path}: no {dotted}")
    return value


PAIRS_KEYS = (
    "pooled.layers",
    "pooled.pairs",
    "pooled.all",
    "pooled.coselected",
    "pooled.similar_pairs",
    "pooled.layers_with_a_similar_pair",
    "pooled.top_pairs",
    "pooled.coselected_top_pairs",
    "settings.min_coselected_tokens",
    "settings.experts",
    "settings.pairs_per_layer",
    "level1_agreement",
)


def read_pairs(path: Path) -> dict[str, Any]:
    """The step 1 values the closing section prints, from the file `expert_soup.feas_pairs` wrote."""
    doc = read_json(Path(path))
    for key in PAIRS_KEYS:
        _need(doc, Path(path), key)
    return {
        "settings": doc["settings"],
        "pooled": doc["pooled"],
        "level1_agreement": doc["level1_agreement"],
    }


def _closing(
    runs_root: Path,
    ids: Mapping[str, Sequence[int]],
    blocks: Mapping[int, tuple[Mapping[str, Any], Mapping[str, Any]]],
    pairs_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The closing round of A0.26: scores, pairs, pooled lines, the stop rule and the step 1 values.

    `blocks` maps a rate to the (block, loaded runs) of the 50% and 75% blocks; Full, P-REAP, B-zero and B-soup4 are
    read from them. Returns the section, and the loaded records and metas of the closing runs by run name."""
    rates: dict[str, Any] = {}
    run_records: dict[str, Any] = {}
    run_metas: dict[str, Any] = {}
    for rate in CLOSING_RATES:
        block, loaded = blocks[rate]
        for need in CLOSING_SCORE_ARMS:
            if need not in block["arms"]:
                raise Level2Error(f"the {rate}% block must include {need} for the closing round (A0.26)")
        scores = {arm: block["scores"][arm] for arm in CLOSING_SCORE_ARMS}
        combined = {arm: loaded[arm] for arm in CLOSING_SCORE_ARMS}
        for arm in CLOSING_ARMS:
            combined[arm] = load_run(runs_root, arm, ids, rate=rate)
            name = f"run.{arm}" if rate == RATE else f"run.{arm}.r75"
            run_records[name], run_metas[name] = combined[arm], read_meta(runs_root, arm, rate=rate)
            scores[arm] = {f: cell_stats(combined[arm][f]) for f in FAMILIES}
            for f in FAMILIES:
                full = scores["Full"][f]["score"]
                scores[arm][f]["kept"] = 100.0 * scores[arm][f]["score"] / full if full > 0 else None
        pairs = [(arm, ref) for arm in CLOSING_ARMS for ref in CLOSING_REFERENCES]
        pair_rows = _pair_rows(combined, list(combined), pairs)
        rates[str(rate)] = {
            "rate_percent": rate,
            "arms": list(scores),
            "scores": scores,
            "pairs": pair_rows,
            "pooled": _pooled_rows(pair_rows, list(combined), pairs),
        }
    lines = []
    for rate in CLOSING_RATES:
        scores = rates[str(rate)]["scores"]
        for arm in CLOSING_ARMS:
            for f in FAMILIES:
                own, zero = scores[arm][f]["score"], scores[STOP_REFERENCE][f]["score"]
                lines.append(
                    {
                        "arm": arm,
                        "rate_percent": rate,
                        "family": f,
                        "reference": STOP_REFERENCE,
                        "difference_points": own - zero,
                        "ahead": ahead_by_the_stop_rule(own, zero),
                    }
                )
    section = {
        "arms": list(CLOSING_ARMS),
        "reference_arms": list(CLOSING_SCORE_ARMS),
        "rates": rates,
        "step1": read_pairs(pairs_path),
        "pairs_sha256": hashlib.sha256(Path(pairs_path).read_bytes()).hexdigest(),
        "stop_rule": {
            "threshold_points": STOP_RULE_POINTS,
            "reference": STOP_REFERENCE,
            "lines": lines,
            "met": not any(line["ahead"] for line in lines),
        },
    }
    return section, run_records, run_metas


def build_summary(
    runs_root: Path,
    items_dir: Path,
    logs: Path,
    calibration: Path,
    *,
    runs_512: Path,
    share: Path,
    arms: Sequence[str] = ALL_ARMS,
    arms_75: Sequence[str] = ARMS_75,
    closing: bool = False,
    pairs: Path | None = None,
) -> dict[str, Any]:
    """The whole result as one JSON-able object. Raises `Level2Error` (or a record-file error) on a broken input.

    `arms` are the arms at 50% removed (Full included), `arms_75` the arms at 75% removed (Full included), or empty for
    no 75% block. `closing` adds the closing round of A0.26, which needs `pairs` (the file of step 1), the 75% block and
    B-zero, B-soup4 and P-REAP in both blocks."""
    arms = _check_arms(arms, ALL_ARMS, "the 50% block")
    arms_75 = _check_arms(arms_75, ARMS_75, "the 75% block") if arms_75 else ()
    ids = load_design_ids(items_dir)
    block, loaded, metas = _block(runs_root, ids, logs, arms, RATE, PAIRS, ASSEMBLED, "")
    block75 = None
    if arms_75:
        block75, loaded75, metas75 = _block(runs_root, ids, logs, arms_75, RATE_75, PAIRS_75, ASSEMBLED_75, ".r75")
    else:
        loaded75, metas75 = {}, {}
    closing_doc: dict[str, Any] | None = None
    closing_records: dict[str, Any] = {}
    closing_metas: dict[str, Any] = {}
    if closing:
        if pairs is None:
            raise Level2Error("--pairs: the closing round needs the pairs file of step 1 (A0.26)")
        if block75 is None:
            raise Level2Error("the 75% block is needed for the closing round (A0.26): its arms run at both rates")
        closing_doc, closing_records, closing_metas = _closing(
            runs_root, ids, {RATE: (block, loaded), RATE_75: (block75, loaded75)}, Path(pairs)
        )
    all_metas = [*metas.values(), *metas75.values(), *closing_metas.values()]
    limits = {m["limits"]["sha256"] for m in all_metas}
    if len(limits) != 1:
        raise Level2Error(f"the runs used {len(limits)} different token limits files: {sorted(limits)}")
    one = all_metas[0]
    full512 = load_run(runs_512, "Full", ids)
    repeat512 = load_run(runs_512, "Full", ids, repeat=1)
    meta512 = {"Full": read_meta(runs_512, "Full"), "Full.repeat1": read_meta(runs_512, "Full", repeat=1)}
    limits512 = {m["limits"]["sha256"] for m in meta512.values()}
    if len(limits512) != 1:
        raise Level2Error(f"the two runs at 512 tokens used different token limits files: {sorted(limits512)}")
    if limits512 & limits:
        raise Level2Error(
            "the runs at 512 tokens and the runs of the arms have the same token limits file: the comparison of the "
            "two limits needs two files"
        )
    scores = block["scores"]
    folder512 = schema.run_dir(Path(runs_512), "design", "Full", 0, 0)
    same = compare.compare_runs(folder512, folder512 / "repeat1", FAMILIES)
    stats512 = {f: cell_stats(full512[f]) for f in FAMILIES}
    limit_comparison = [
        {
            "family": f,
            "items": scores["Full"][f]["n"],
            "limit_512": meta512["Full"]["limits"]["max_new_tokens"][f],
            "correct_512": stats512[f]["correct"],
            "cut_512": stats512[f]["format"]["cut"],
            "limit_main": one["limits"]["max_new_tokens"][f],
            "correct_main": scores["Full"][f]["correct"],
            "cut_main": scores["Full"][f]["format"]["cut"],
        }
        for f in LIMIT_FAMILIES
    ]
    run_names = [f"run.{a}" for a in arms] + [f"run.{a}.r75" for a in arms_75 if a != "Full"] + list(closing_records)
    times = read_times(Path(logs), [*run_names, LIMIT512_RUN, f"{LIMIT512_RUN}.repeat1", *MEMTEST_RUNS])
    token_runs = {f"run.{a}": loaded[a] for a in arms} | {f"run.{a}.r75": loaded75[a] for a in arms_75 if a != "Full"}
    token_runs |= {LIMIT512_RUN: full512, f"{LIMIT512_RUN}.repeat1": repeat512} | closing_records
    run_metas = {f"run.{a}": metas[a] for a in arms} | {f"run.{a}.r75": metas75[a] for a in arms_75 if a != "Full"}
    run_metas |= {LIMIT512_RUN: meta512["Full"], f"{LIMIT512_RUN}.repeat1": meta512["Full.repeat1"]} | closing_metas
    invalid = read_invalid_timing(Path(logs), list(times))
    runs = []
    for name, use in times.items():
        row: dict[str, Any] = {
            "name": name,
            "wall_seconds": use.wall_seconds,
            "max_rss_bytes": use.max_rss_bytes,
            "peak_footprint_bytes": use.peak_footprint_bytes,
            "timing_valid": name not in invalid,
        }
        if name in invalid:
            row["timing_note"] = invalid[name]
        if name in token_runs:
            tokens = sum(s["gen_tokens"] for s in (cell_stats(token_runs[name][f]) for f in FAMILIES))
            seconds = generation_seconds(run_metas[name])
            row |= {
                "gen_tokens": tokens,
                "generation_seconds": seconds,
                "tokens_per_second": tokens / seconds if seconds > 0 else None,
            }
        runs.append(row)
    same_text = _read_text(Path(logs) / "memtest.same.out")
    before = [r["peak_footprint_bytes"] for r in runs if r["name"] in PRE_CHANGE_RUNS]
    after = [
        r["peak_footprint_bytes"] for r in runs if r["name"].startswith("run.") and r["name"] not in PRE_CHANGE_RUNS
    ]
    smoke = {r["name"]: r for r in runs if r["name"] in MEMTEST_RUNS}
    memory = {
        "smoke_before": smoke["memtest.before"],
        "smoke_after": smoke["memtest.after"],
        "smoke_outputs_identical": "identical: no output differs" in same_text,
        "runs_before_change": {
            "names": [r["name"] for r in runs if r["name"] in PRE_CHANGE_RUNS],
            "peak_footprint_bytes": before,
        },
        "runs_after_change": {
            "names": [r["name"] for r in runs if r["name"].startswith("run.") and r["name"] not in PRE_CHANGE_RUNS],
            "peak_footprint_bytes": after,
        },
    }
    share_doc = read_json(Path(share))
    cal = read_json(Path(calibration) / "meta.D1.json")
    design = {f: len(ids[f]) for f in FAMILIES}
    return {
        "status": "exploratory, supports no claim (A0.17, A0.21, A0.24)",
        "arms": list(arms),
        "arms_75": list(arms_75),
        "rate_percent": RATE,
        "calibration_draw": DRAW,
        "calibration_prompts": int(cal["prompts"]["count"]),
        "design_items": {**design, "total": sum(design.values())},
        "thresholds": {
            "status": "convention of this look, accepted in A0.24, no statistical meaning",
            "resolution_points": RESOLUTION_POINTS,
            "collapse_kept_below_percent": COLLAPSE_KEPT_BELOW,
            "wide_margin_points": WIDE_MARGIN_POINTS,
        },
        "token_limits": one["limits"]["max_new_tokens"],
        "token_limits_512": meta512["Full"]["limits"]["max_new_tokens"],
        "limits_sha256": next(iter(limits)),
        "git": [
            list(pair)
            for pair in sorted(
                {(m["git"]["commit"], m["git"]["dirty"]) for m in [*all_metas, *meta512.values()]}, key=str
            )
        ],
        "scores": block["scores"],
        "pairs": block["pairs"],
        "pooled": block["pooled"],
        "readings": block["readings"],
        "checks": block["checks"],
        "rate75": block75,
        "closing": closing_doc,
        "limit_comparison": limit_comparison,
        "i2": {
            "identical": same.identical,
            "compared": same.compared,
            "differing": same.differing,
            "only_a": same.only_a,
            "only_b": same.only_b,
        },
        "selection_share": _share_entries(share_doc, arms, arms_75, Path(share)),
        "memory": memory,
        "runs": runs,
        "total_seconds": sum(r["wall_seconds"] for r in runs if r["timing_valid"]),
        "timing_excluded": [r["name"] for r in runs if not r["timing_valid"]],
    }


# ---- the text -----------------------------------------------------------------------------------------------------


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def _kept(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def _signed(value: float) -> str:
    return f"{value:+.1f}"


def _pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def _gib(value: float) -> str:
    return f"{value / GIB:.1f}"


def _scores_table(block: Mapping[str, Any]) -> list[str]:
    s = block["scores"]
    return _table(
        ["arm", *FAMILIES],
        [[a, *(f"{s[a][f]['score']:.1f} ({_kept(s[a][f]['kept'])})" for f in FAMILIES)] for a in block["arms"]],
    )


def _format_table(block: Mapping[str, Any]) -> list[str]:
    return _table(
        [
            "arm",
            "family",
            "items",
            "correct",
            "empty",
            "cut",
            "repeat",
            "unparseable",
            "cut or repeated",
            "of which scored correct",
            "tokens p50",
            "tokens p90",
            "tokens max",
        ],
        [
            [
                a,
                f,
                str(c["n"]),
                str(c["correct"]),
                *(str(c["format"][k]) for k in ("empty", "cut", "repeat", "unparseable")),
                str(c["cut_or_repeat"]),
                str(c["cut_or_repeat_correct"]),
                str(c["tokens_p50"]),
                str(c["tokens_p90"]),
                str(c["tokens_max"]),
            ]
            for a in block["arms"]
            for f in FAMILIES
            for c in (block["scores"][a][f],)
        ],
    )


def _pair_tables(block: Mapping[str, Any], level: str) -> list[str]:
    out = [
        "First arm minus second arm, in points of the family score. Counts of items: both right, only the first "
        "right, only the second right, both wrong.",
        "",
    ]
    for f in FAMILIES:
        out += [f"{level} {f}", ""]
        out += _table(
            ["first", "second", "difference", "both right", "only first", "only second", "both wrong"],
            [
                [
                    p["first"],
                    p["second"],
                    _signed(p["difference_points"]),
                    str(p["both_right"]),
                    str(p["only_first"]),
                    str(p["only_second"]),
                    str(p["both_wrong"]),
                ]
                for p in block["pairs"]
                if p["family"] == f
            ],
        )
        out.append("")
    return out


def _pooled_table(block: Mapping[str, Any]) -> list[str]:
    return [
        "Items pooled over the four families (descriptive, exploratory, not a test of the protocol). The p value is "
        "the two-sided exact sign test on the discordant items (only the first right, only the second right), each "
        "equally likely under no difference; it has no statistical meaning for this study.",
        "",
        *_table(
            [
                "first",
                "second",
                "items",
                "difference",
                "both right",
                "only first",
                "only second",
                "both wrong",
                "sign test p",
            ],
            [
                [
                    p["first"],
                    p["second"],
                    str(p["items"]),
                    _signed(p["difference_points"]),
                    str(p["both_right"]),
                    str(p["only_first"]),
                    str(p["only_second"]),
                    str(p["both_wrong"]),
                    f"{p['sign_test_p']:.3f}",
                ]
                for p in block["pooled"]
            ],
        ),
        "",
    ]


def _reading_lines(block: Mapping[str, Any], label: str) -> list[str]:
    out = []
    for r in block["readings"]:
        reap = (
            r["against_p_reap"]
            if r["against_p_reap"] == "reference"
            else f"{r['against_p_reap']} ({_signed(r['difference_vs_p_reap'])})"
        )
        out.append(
            f"- reading: {r['arm']}{label}, {r['family']}: against Full: {r['against_full']} "
            f"({_signed(r['difference_vs_full'])}); against P-REAP: {reap}"
        )
    return out


def _check_lines(block: Mapping[str, Any], label: str) -> list[str]:
    return [
        f"- {arm}{label}: I7 {'PASS' if c['i7_passed'] else 'FAIL'} ({c['i7_summary']}); the assembler compared "
        f"{c['kept_tensors_checked']} kept tensors with a fresh quantization of the vendor tensors; folder "
        f"{c['total_size'] / 2**30:.2f} GiB."
        for arm, c in block["checks"].items()
    ]


def _share_tables(s: Mapping[str, Any]) -> list[str]:
    out = [
        "## Selection share on the probe (A0.24)",
        "",
        "Shares of the 2,048 probe tokens of the calibration run (hidden states of the Full model), mean over the 40 "
        "layers, with the lowest and highest layer in brackets. A gate is the mean over tokens of the gate a row "
        "receives (0 when it is not in the top-8). `expert_soup.feas_level2_share` computes them with no model: the "
        "router weights of the vendor folder and the statistics of the calibration run.",
        "",
        "### Stock format: the new router rows",
        "",
        "Each new row is built by the assembler's rule (A0.3). The members columns are the experts of the group in the "
        "Full model: the share of tokens that select at least one of them, their summed gate, and the mean number of "
        "them in the top-8.",
        "",
    ]
    for name, entry in s["stock"].items():
        out += [f"#### {name}", ""]
        out += _table(
            [
                "group",
                "members",
                "new row: share",
                "new row: gate",
                "rank among kept",
                "members in Full: share",
                "members in Full: gate",
                "members in Full: in top-8",
            ],
            [
                [
                    str(j),
                    f"{g['members']:.0f}",
                    f"{_pct(g['share_new'])} ({_pct(g['share_new_min'])} to {_pct(g['share_new_max'])})",
                    f"{g['gate_new']:.5f}",
                    f"{g['mean_rank_among_kept']:.1f}",
                    _pct(g["share_members"]),
                    f"{g['gate_members']:.4f}",
                    f"{g['slots_members']:.3f}",
                ]
                for j, g in enumerate(entry["groups"])
            ],
        )
        out.append("")
    out += [
        "### Redirect format: the removed experts that a soup would answer",
        "",
        "A soup receives the gates of the removed experts of its group. Share: tokens with at least one selected "
        "member. Gate: mean summed gate of the selected members. In top-8: mean number of selected members.",
        "",
    ]
    for name, entry in s["redirect"].items():
        out += [f"#### {name}", ""]
        rows = [
            [
                str(j),
                f"{g['members']:.0f}",
                f"{_pct(g['share'])} ({_pct(g['share_min'])} to {_pct(g['share_max'])})",
                f"{g['gate']:.4f}",
                f"{g['slots']:.3f}",
            ]
            for j, g in enumerate(entry["groups"])
        ]
        a = entry["all_removed"]
        rows.append(["all removed", f"{a['members']:.0f}", _pct(a["share"]), f"{a['gate']:.4f}", f"{a['slots']:.3f}"])
        out += _table(["group", "members", "share", "gate", "in top-8"], rows)
        out.append("")
    return out


def _memory_lines(m: Mapping[str, Any]) -> list[str]:
    def span(values: Sequence[int]) -> str:
        return f"{_gib(min(values))} to {_gib(max(values))} GiB" if values else "no run"

    a, b = m["smoke_before"], m["smoke_after"]
    return [
        "## Memory (A0.24)",
        "",
        "The generator now sets an MLX cache limit (2 GiB by default) and clears the cache after every item. "
        "The check: Full on 5 design items per family, before and after the change, same outputs "
        f"({'identical, `soup_eval same`' if m['smoke_outputs_identical'] else 'DIFFERENT: this is not a result'}).",
        "",
        *_table(
            ["run", "wall seconds", "peak footprint GiB", "max resident GiB"],
            [
                [
                    "20 items before the change",
                    f"{a['wall_seconds']:.1f}",
                    _gib(a["peak_footprint_bytes"]),
                    _gib(a["max_rss_bytes"]),
                ],
                [
                    "20 items after the change",
                    f"{b['wall_seconds']:.1f}",
                    _gib(b["peak_footprint_bytes"]),
                    _gib(b["max_rss_bytes"]),
                ],
            ],
        ),
        "",
        f"Peak footprint of the full runs before the change ({len(m['runs_before_change']['names'])} runs): "
        f"{span(m['runs_before_change']['peak_footprint_bytes'])}. After the change "
        f"({len(m['runs_after_change']['names'])} runs): {span(m['runs_after_change']['peak_footprint_bytes'])}.",
        "",
    ]


def _step1_tables(step1: Mapping[str, Any]) -> list[str]:
    pooled, settings = step1["pooled"], step1["settings"]
    minimum = settings["min_coselected_tokens"]

    def row(label: str, v: Mapping[str, Any]) -> list[str]:
        return [
            label,
            str(v["n"]),
            _four(v["max"]),
            _four(v["p99"]),
            _four(v["p99_9"]),
            str(v["ge_0.1"]),
            str(v["ge_0.2"]),
            str(v["ge_0.5"]),
        ]

    def top_rows(rows: Sequence[Mapping[str, Any]]) -> list[list[str]]:
        return [
            [
                str(rank),
                str(r["layer"]),
                f"{r['first']}, {r['second']}",
                _four(r["cosine"]),
                *(f"{m['frequency_rank']} ({m['reap_at_50']})" for m in r["members"]),
            ]
            for rank, r in enumerate(rows, 1)
        ]

    sim, with_pairs = pooled["similar_pairs"], pooled["layers_with_a_similar_pair"]
    out = [
        "### Step 1: do similar experts exist?",
        "",
        "No generated answer. The cosine of A0.3 between the outputs of every pair of the "
        f"{settings['experts']} experts of a layer on the probe ({settings['pairs_per_layer']} pairs "
        f"per layer), {pooled['layers']} layers, {pooled['pairs']} pairs pooled. Percentiles by linear interpolation. "
        "The co-selected variant uses the probe tokens whose top-8 holds both experts of the pair, for the pairs "
        f"that have at least {minimum} such tokens. Per layer values, and the ten highest pairs of each layer: "
        "`feasibility/level2/pairs.txt` and `pairs.json`, written by `expert_soup.feas_pairs`.",
        "",
        *_table(
            ["pairs", "n", "max", "p99", "p99.9", "at or above 0.1", "at or above 0.2", "at or above 0.5"],
            [
                row("all pairs, pooled", pooled["all"]),
                row(f"co-selected pairs, pooled (at least {minimum} tokens)", pooled["coselected"]),
            ],
        ),
        "",
        f"similar pairs (cosine at or above 0.5): {sim['all']} of {pooled['pairs']} pairs on all probe tokens, in "
        f"{with_pairs['all']} layers; {sim['coselected']} of {pooled['coselected']['eligible_pairs']} co-selected "
        f"pairs, in {with_pairs['coselected']} layers.",
        "",
        "The ten highest pairs, pooled, on all probe tokens. The last two columns give the frequency rank of each "
        "member in its layer (1 is the most selected) and whether REAP keeps or removes it at 50%.",
        "",
        *_table(
            ["rank", "layer", "experts", "cosine", "member 1: rank (REAP)", "member 2: rank (REAP)"],
            top_rows(pooled["top_pairs"]),
        ),
        "",
        "The ten highest pairs, pooled, among the co-selected pairs (cosine on the co-selected tokens).",
        "",
        *_table(
            ["rank", "layer", "experts", "cosine", "member 1: rank (REAP)", "member 2: rank (REAP)"],
            top_rows(pooled["coselected_top_pairs"]),
        ),
        "",
        "Agreement with Level 1: the distribution of the pair cosines of each layer against `pairs.all` of "
        f"`feasibility/level1.json`, {step1['level1_agreement']['layers']} layers. The columns are the largest "
        "absolute difference over the layers and the mean over the layers of each statistic in this run and in "
        "Level 1.",
        "",
        *_table(
            ["statistic", "largest difference", "mean here", "mean in Level 1"],
            [
                [
                    k,
                    f"{v['max_abs_difference']:.3e}",
                    v["mean_over_layers_here_3_decimals"],
                    v["mean_over_layers_level_1_3_decimals"],
                ]
                for k, v in step1["level1_agreement"]["keys"].items()
            ],
        ),
        "",
    ]
    return out


def _four(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _closing_markdown(s: Mapping[str, Any]) -> list[str]:
    c = s["closing"]
    rates = c["rates"]
    rule = c["stop_rule"]
    ref = rule["reference"]
    d = s["design_items"]
    out = [
        "",
        "## Closing round (A0.26)",
        "",
        f"Exploratory, same rules as A0.17, A0.21 and A0.24: the {d['total']} design items, calibration draw "
        f"D{s['calibration_draw']} of {s['calibration_prompts']} prompts, one build per arm, the token limits of "
        "A0.22. "
        "Step 1 asks whether similar experts exist and needs no generated answer. Step 2 scores two recipes in the "
        f"redirect format, {' and '.join(c['arms'])}, at 50% and at 75% removed. Each has the kept set and the four "
        "groups of B-soup4 at the same rate; only the recipe differs. Full, P-REAP, B-zero and B-soup4 are the runs "
        "shown above, not rerun.",
        "",
    ]
    for rate in CLOSING_RATES:
        out += [
            f"### Scores at {rate}% removed",
            "",
            "Family score (share of correct items, 0 to 100) and, in brackets, the kept score against Full "
            "(100 x arm / Full).",
            "",
            *_scores_table(rates[str(rate)]),
            "",
        ]
    out += [
        "### Items, format failures, cut or repeated answers",
        "",
        "The two new arms. The other arms are in the tables above.",
        "",
    ]
    for rate in CLOSING_RATES:
        block = {"arms": list(c["arms"]), "scores": rates[str(rate)]["scores"]}
        out += [f"#### {rate}% removed", "", *_format_table(block), ""]
    out += ["### Paired item-level differences", ""]
    for rate in CLOSING_RATES:
        out += [f"#### {rate}% removed", "", *_pair_tables(rates[str(rate)], "#####")]
    out += ["### Pooled paired differences", ""]
    for rate in CLOSING_RATES:
        out += [f"#### {rate}% removed", "", *_pooled_table(rates[str(rate)])]
    out += _step1_tables(c["step1"])
    out += [
        "### Stop rule",
        "",
        f"A0.26: if neither new arm is ahead of {ref} at the same rate by {rule['threshold_points']:g} points or more "
        "in at least one family, the look ends: no further recipe, row rule or format is tried, and the full study "
        f"of this protocol is not run. If one arm is ahead by {rule['threshold_points']:g} points or more in a "
        f"family, that arm and {ref} are rebuilt from a second calibration draw and scored again before anything is "
        f"read from it. The difference is the family score of the arm minus the family score of {ref} at the same "
        f"rate, in points of the family score. A family has {', '.join(str(d[f]) for f in FAMILIES)} items, so "
        f"{rule['threshold_points']:g} points is "
        f"{', '.join(f'{rule["threshold_points"] * d[f] / 100:g}' for f in FAMILIES)} items of those families.",
        "",
    ]
    for line in rule["lines"]:
        out.append(
            f"- stop rule, {line['arm']}, {line['rate_percent']}% removed, {line['family']}: "
            f"ahead of {line['reference']} by {rule['threshold_points']:g} points or more: "
            f"{'yes' if line['ahead'] else 'no'} ({_signed(line['difference_points'])})"
        )
    out += ["", f"stop rule: {'met' if rule['met'] else 'not met'}", ""]
    return out


def render_markdown(s: Mapping[str, Any]) -> str:
    arms, d, t = s["arms"], s["design_items"], s["thresholds"]
    per_family = ", ".join(f"{f} {d[f]}" for f in FAMILIES)
    res_items = ", ".join(f"{t['resolution_points'] * d[f] / 100:g}" for f in FAMILIES)
    block75 = s["rate75"]
    out = [
        "# Feasibility look, Level 2: generated answers on design items",
        "",
        f"This look is exploratory and supports no claim (A0.17, A0.21, A0.24). "
        f"{d['total']} design items ({per_family}), "
        f"one calibration pass of {s['calibration_prompts']} prompts (draw D{s['calibration_draw']}), one build per "
        f"arm, {s['rate_percent']}% of the experts removed"
        + (", and a second block at 75% removed (64 experts kept) for the arms of A0.24" if block75 else "")
        + ". No validation item and no test item is scored, no jury "
        "is used. Greedy decoding, one fixed token limit per family "
        f"({', '.join(f'{f} {s["token_limits"][f]}' for f in FAMILIES)}; provisional; A0.22 raised math from "
        f"{s['token_limits_512']['math']} and code from {s['token_limits_512']['code']}, A1 fixes the limits of the "
        "study).",
        "",
        "Arms at 50%: " + ", ".join(arms) + ". Kept set and constants come from the Level 1 statistics. P-REAP, S1-avg "
        "and S1-rep are assembled 4-bit folders; B-zero, B-const, B-soup1 and B-soup4 are redirect specs installed on "
        "the Full model."
        + (" At 75%: " + ", ".join(block75["arms"]) + ", same kept set rule, same calibration." if block75 else "")
        + (
            " The closing round of A0.26 (two recipes in the redirect format, step 1 on the experts) has its own "
            "section."
            if s.get("closing")
            else ""
        ),
        "",
        "## Reading rule",
        "",
        f"A0.21: with 250 items, a difference under about {t['resolution_points']:g} points of a family score is not "
        'interpreted. The look can say "collapses", "holds" or "ahead by a wide margin", per arm and family. '
        "A0.21 does not define the three words. A0.24 accepts the definitions below as the convention of this look. "
        "They have no statistical meaning.",
        "",
        f"- Resolution: {t['resolution_points']:g} points of a family score (A0.21).",
        f'- Against Full, d is the arm score minus the Full score. "collapses": d is {t["resolution_points"]:g} '
        f"points or more below zero and the arm keeps under {t['collapse_kept_below_percent']:g}% of the Full score. "
        f'"holds": d is above minus {t["resolution_points"]:g}. Anything else is "not interpreted".',
        f'- Against P-REAP, d is the arm score minus the P-REAP score. "ahead by a wide margin": d is '
        f'{t["wide_margin_points"]:g} points or more. Anything else is "not interpreted". There is no word for '
        "behind; the signed difference is printed.",
        f"- A family has {', '.join(f'{d[f]}' for f in FAMILIES)} items ({', '.join(FAMILIES)}), so "
        f"{t['resolution_points']:g} points is {res_items} items of those families.",
        "",
        "## Scores",
        "",
        "Family score (share of correct items, 0 to 100) and, in brackets, the kept score against Full "
        "(100 x arm / Full).",
        "",
        *_scores_table(s),
        "",
        "## Items, format failures, cut or repeated answers",
        "",
        "Generated tokens per answer: the 50th and 90th percentile by the nearest-rank rule, and the maximum.",
        "",
        *_format_table(s),
    ]
    first = s["limit_comparison"][0]
    out += [
        "",
        f"## Full at {first['limit_512']} tokens against Full at {first['limit_main']} tokens",
        "",
        "Correct and cut answers of the Full model, same items, at the limits of A0.21 and at the limits of A0.22. "
        "The kept scores above use the run at the new limits.",
        "",
        *_table(
            [
                "family",
                "items",
                "old limit",
                "correct at the old limit",
                "cut at the old limit",
                "new limit",
                "correct at the new limit",
                "cut at the new limit",
            ],
            [
                [
                    r["family"],
                    str(r["items"]),
                    str(r["limit_512"]),
                    str(r["correct_512"]),
                    str(r["cut_512"]),
                    str(r["limit_main"]),
                    str(r["correct_main"]),
                    str(r["cut_main"]),
                ]
                for r in s["limit_comparison"]
            ],
        ),
        "",
        "## Paired item-level differences",
        "",
        *_pair_tables(s, "###"),
        "## Pooled paired differences",
        "",
        *_pooled_table(s),
        "## Readings",
        "",
        "One line per arm and family, with the words of A0.21 and the signed differences in "
        "points of the family score.",
        "",
        *_reading_lines(s, ""),
    ]
    i2 = s["i2"]
    out += ["", "## Checks", ""]
    if i2["identical"]:
        out.append(
            "- I2, the two Full runs at the old limits (A0.22, `soup_eval same`): identical, no output differs, "
            + ", ".join(f"{f} {n} items" for f, n in i2["compared"].items())
            + "."
        )
    else:
        out.append(
            "- I2, the two Full runs at the old limits (A0.22, `soup_eval same`): BROKEN INVARIANT. "
            "This is not a result."
        )
        for label, found in (
            ("differ", i2["differing"]),
            ("only in the first", i2["only_a"]),
            ("only in the second", i2["only_b"]),
        ):
            for f, items in found.items():
                out.append(f"  - {label}, {f}: {', '.join(map(str, items))}")
    out += _check_lines(s, "")
    if block75:
        out += [
            "",
            "## 75% removed (64 experts kept)",
            "",
            "Same Full run, same items, same limits. Kept scores are against that Full run. The reference of the "
            "readings is P-REAP at 75%.",
            "",
            "### Scores at 75%",
            "",
            *_scores_table(block75),
            "",
            "### Items, format failures, cut or repeated answers at 75%",
            "",
            *_format_table(block75),
            "",
            "### Paired item-level differences at 75%",
            "",
            *_pair_tables(block75, "####"),
            "### Pooled paired differences at 75%",
            "",
            *_pooled_table(block75),
            "### Readings at 75%",
            "",
            *_reading_lines(block75, " at 75%"),
            "",
            *_check_lines(block75, " at 75%"),
        ]
    if s.get("closing"):
        out += _closing_markdown(s)
    out += ["", *_share_tables(s["selection_share"]), *_memory_lines(s["memory"])]
    out += [
        "## Runs",
        "",
        "Wall time and peak memory are those of `/usr/bin/time -l` for the whole command (model load included). "
        "Generation time is the time between the start and the end of the run in its meta file; tokens per "
        "second is generated tokens over generation time (prompt processing and scoring included).",
        "",
        *_table(
            [
                "step",
                "wall seconds",
                "generated tokens",
                "generation seconds",
                "tokens per second",
                "peak footprint GiB",
                "max resident GiB",
            ],
            [
                [
                    r["name"],
                    f"{r['wall_seconds']:.1f}" + ("" if r["timing_valid"] else f" (not valid: {r['timing_note']})"),
                    str(r.get("gen_tokens", "")),
                    f"{r['generation_seconds']:.1f}" if "generation_seconds" in r else "",
                    f"{r['tokens_per_second']:.1f}" if r.get("tokens_per_second") is not None else "",
                    _gib(r["peak_footprint_bytes"]),
                    _gib(r["max_rss_bytes"]),
                ]
                for r in s["runs"]
            ],
        ),
        "",
        f"Total wall time of the steps listed: {s['total_seconds']:.0f} seconds "
        f"({s['total_seconds'] / 3600:.2f} hours)."
        + (
            f" It leaves out {len(s['timing_excluded'])} step{'s' if len(s['timing_excluded']) > 1 else ''} whose "
            f"wall time includes sleep ({', '.join(s['timing_excluded'])})."
            if s["timing_excluded"]
            else ""
        ),
        "",
        "## Provenance",
        "",
        f"Token limits file SHA-256 {s['limits_sha256']}. "
        + "Commit and dirty flag recorded by the runs: "
        + "; ".join(f"{c} ({'dirty' if dirty else 'clean'})" for c, dirty in s["git"])
        + ".",
        "",
    ]
    return "\n".join(out)


# ---- command line -------------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m expert_soup.feas_level2", description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", default=str(REPO_ROOT / "runs"), help="folder of the runs (design role)")
    parser.add_argument(
        "--runs-512",
        default=str(REPO_ROOT / "runs" / "limit512"),
        help="runs root of Full and its repeat at the limits of A0.21 (the I2 check, A0.22)",
    )
    parser.add_argument("--items", default=str(REPO_ROOT / "items"), help="folder of the item files")
    parser.add_argument(
        "--logs", default=str(REPO_ROOT / "feasibility" / "level2" / "logs"), help="timing, I7, assembly"
    )
    parser.add_argument("--calibration", default=str(REPO_ROOT / "feasibility" / "calibration"))
    parser.add_argument(
        "--share",
        default=str(REPO_ROOT / "feasibility" / "level2" / "selection_share.json"),
        help="JSON of `expert_soup.feas_level2_share` (A0.24)",
    )
    parser.add_argument("--out-md", default=str(REPO_ROOT / "feasibility" / "level2.md"))
    parser.add_argument("--out-json", default=str(REPO_ROOT / "feasibility" / "level2.json"))
    parser.add_argument("--arms", nargs="+", default=list(ALL_ARMS), help="the arms at 50% (default: all)")
    parser.add_argument(
        "--arms-75", nargs="*", default=list(ARMS_75), help="the arms at 75% (default: all; none: no block)"
    )
    parser.add_argument(
        "--closing", action="store_true", help="add the closing round of A0.26 (needs --pairs and the 75% block)"
    )
    parser.add_argument(
        "--pairs", default=None, help="JSON of `expert_soup.feas_pairs` (step 1 of A0.26), for --closing"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as stop:
        return int(stop.code) if isinstance(stop.code, int) else 2
    try:
        summary = build_summary(
            Path(args.runs),
            Path(args.items),
            Path(args.logs),
            Path(args.calibration),
            runs_512=Path(args.runs_512),
            share=Path(args.share),
            arms=args.arms,
            arms_75=args.arms_75,
            closing=args.closing,
            pairs=None if args.pairs is None else Path(args.pairs),
        )
        text = render_markdown(summary)
    except (Level2Error, records.RecordFileError, schema.SchemaError, compare.CompareError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    Path(args.out_json).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    Path(args.out_md).write_text(text)
    print(f"{args.out_md}, {args.out_json}: {len(summary['arms'])} arms, {summary['design_items']['total']} items")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
