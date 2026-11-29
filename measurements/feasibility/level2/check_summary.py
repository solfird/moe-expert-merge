"""Second check of `feasibility/level2.json`, written without importing the study's code (A0.21 to A0.24).

Reads the raw record files (`records.<family>.jsonl`, one JSON object per line) of every arm at both rates and
recomputes, with the standard library and scipy (for the sign test) only: the score, the kept score, the four
format-failure counts, the cut or repeated answers and the number of them scored correct, the 50th and 90th percentile
(nearest rank) and the maximum of the generated tokens, the paired counts, the pooled counts and the two-sided exact
sign-test p value of each pair, the reading words (from the thresholds the JSON states), the table of Full at the two
limits, I2 at 512 tokens, and the means over the layers of the selection-share entries (from the per-layer values of
the share file). It compares each value with the JSON and prints every disagreement.

The closing round of A0.26 (`closing` in the JSON, when it is not null) is checked the same way: the two blocks of
rates (scores of the six arms, kept scores, format counts, tokens, paired and pooled counts) from the raw records, with
the same code as the other blocks; the 16 lines of the stop rule from exact fractions (the difference of two family
scores as a `Fraction`, "ahead" when it is 8 or more) and the final verdict from them; and the step 1 values from
`pairs.json` itself: the SHA-256 of the file, the pooled values the section prints against the file, the pooled counts,
the maximum, the similar pairs, the number of layers with a similar pair and the ten highest pairs from the per-layer
records of the file, and the agreement with Level 1 from the distribution of each layer in `pairs.json` and `pairs.all`
of the Level 1 file.

    python feasibility/level2/check_summary.py <runs> <runs at 512 tokens> <level2.json> <selection_share.json> \
        [<pairs.json> <level1.json>]
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

from scipy.stats import binomtest

FAMILIES = ("math", "code", "short_qa", "classification")


def load(root: Path, arm: str, family: str, rate: int) -> dict[int, dict]:
    cell = "r0/D0" if arm == "Full" else f"r{rate}/D1"
    path = root / "design" / arm / cell / f"records.{family}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_id = {r["item_id"]: r for r in rows}
    assert len(by_id) == len(rows), f"{path}: an item twice"
    return by_id


def nearest_rank(values: list[int], p: int) -> int:
    ordered = sorted(values)
    return ordered[math.ceil(Fraction(p * len(ordered), 100)) - 1]


def word_full(score: float, full: float, res: float, collapse: float) -> str:
    if score - full > -res:
        return "holds"
    return "collapses" if 100 * score / full < collapse else "not interpreted"


def word_ref(score: float, ref: float, wide: float) -> str:
    return "ahead by a wide margin" if score - ref >= wide else "not interpreted"


def cell_key(a: dict, b: dict) -> str:
    if a["score"] and b["score"]:
        return "both_right"
    if a["score"]:
        return "only_first"
    return "only_second" if b["score"] else "both_wrong"


def check_closing(
    c: dict, runs: Path, same: Callable[[str, object, object], None], pairs_path: Path | None, level1_path: Path | None
) -> None:
    """The stop rule, the pairs table and the agreement with Level 1 of the closing round, from the raw files."""
    if pairs_path is None or level1_path is None:
        raise SystemExit("the JSON has a closing round: give <pairs.json> and <level1.json> after the share file")
    check_stop_rule(c, runs, same)
    check_step1(c, same, pairs_path, level1_path)


def check_stop_rule(c: dict, runs: Path, same: Callable[[str, object, object], None]) -> None:
    """The 16 lines of the stop rule and its verdict, from the raw records and exact fractions."""
    rule = c["stop_rule"]
    same("stop rule threshold", rule["threshold_points"], 8.0)
    same("stop rule reference", rule["reference"], "B-zero")
    want = []
    for rate in (50, 75):
        for arm in c["arms"]:
            for f in FAMILIES:
                own, zero = load(runs, arm, f, rate), load(runs, "B-zero", f, rate)
                n = len(own)
                diff = Fraction(100 * sum(r["score"] for r in own.values()), n) - Fraction(
                    100 * sum(r["score"] for r in zero.values()), n
                )
                want.append((arm, rate, f, diff))
    same("stop rule lines", len(rule["lines"]), len(want))
    for line, (arm, rate, f, diff) in zip(rule["lines"], want, strict=False):
        where = f"stop rule {arm} r{rate} {f}"
        same(f"{where} identity", [line["arm"], line["rate_percent"], line["family"]], [arm, rate, f])
        same(f"{where} difference", line["difference_points"], float(diff))
        same(f"{where} ahead", line["ahead"], diff >= 8)
    same("stop rule met", rule["met"], not any(diff >= 8 for *_, diff in want))


def check_step1(c: dict, same: Callable[[str, object, object], None], pairs_path: Path, level1_path: Path) -> None:
    """The step 1 values of the closing section against `pairs.json` and the Level 1 file."""
    pairs_text = pairs_path.read_bytes()
    same("pairs sha256", c["pairs_sha256"], hashlib.sha256(pairs_text).hexdigest())
    doc = json.loads(pairs_text)
    for key in ("settings", "level1_agreement"):
        same(f"step 1 {key}", c["step1"][key], doc[key])
    pooled = c["step1"]["pooled"]
    same("step 1 pooled is the pooled of the file", pooled, doc["pooled"])
    layers = doc["layers"]
    same("pooled layers", pooled["layers"], len(layers))
    same("pooled pairs", pooled["pairs"], sum(r["pairs"] for r in layers))
    for part, label in (("all", "all pairs"), ("coselected", "co-selected pairs")):
        records = [r[part] for r in layers]
        used = [r for r in records if r["n"] > 0]
        same(f"pooled {label} n", pooled[part]["n"], sum(r["n"] for r in records))
        same(f"pooled {label} max", pooled[part]["max"], max((r["max"] for r in used), default=None))
        for key in ("ge_0.1", "ge_0.2", "ge_0.5"):
            same(f"pooled {label} {key}", pooled[part][key], sum(r[key] for r in records))
    same(
        "pooled eligible pairs",
        pooled["coselected"]["eligible_pairs"],
        sum(r["coselected"]["eligible_pairs"] for r in layers),
    )
    same("similar pairs, all", pooled["similar_pairs"]["all"], sum(r["all"]["ge_0.5"] for r in layers))
    same(
        "similar pairs, co-selected",
        pooled["similar_pairs"]["coselected"],
        sum(r["coselected"]["ge_0.5"] for r in layers),
    )
    same(
        "layers with a similar pair, all",
        pooled["layers_with_a_similar_pair"]["all"],
        sum(r["all"]["ge_0.5"] > 0 for r in layers),
    )
    same(
        "layers with a similar pair, co-selected",
        pooled["layers_with_a_similar_pair"]["coselected"],
        sum(r["coselected"]["ge_0.5"] > 0 for r in layers),
    )
    for key, label in (("top_pairs", "top pair"), ("coselected_top_pairs", "co-selected top pair")):
        merged = sorted(
            ((-row["cosine"], r["layer"], row["first"], row["second"]) for r in layers for row in r[key]),
        )[:10]
        got = [(-row["cosine"], row["layer"], row["first"], row["second"]) for row in pooled[key]]
        same(f"pooled {label}s", got, merged)
    level1 = json.loads(level1_path.read_text())["layers"]
    keys = ("q05", "q25", "q50", "q75", "q95", "mean")
    for k in keys:
        here = [r["distribution"][k] for r in layers]
        there = [level1[str(r["layer"])]["pairs"]["all"][k] for r in layers]
        v = c["step1"]["level1_agreement"]["keys"][k]
        same(
            f"level 1 {k} largest difference",
            v["max_abs_difference"],
            max(abs(a - b) for a, b in zip(here, there, strict=True)),
        )
        same(f"level 1 {k} mean here", v["mean_over_layers_here"], sum(here) / len(here))
        same(f"level 1 {k} mean in Level 1", v["mean_over_layers_level_1"], sum(there) / len(there))
        same(f"level 1 {k} mean here 3 decimals", v["mean_over_layers_here_3_decimals"], f"{sum(here) / len(here):.3f}")
        same(
            f"level 1 {k} mean in Level 1 3 decimals",
            v["mean_over_layers_level_1_3_decimals"],
            f"{sum(there) / len(there):.3f}",
        )


def main(
    runs: Path,
    runs512: Path,
    path: Path,
    share_path: Path,
    pairs_path: Path | None = None,
    level1_path: Path | None = None,
) -> int:
    s = json.loads(path.read_text())
    problems: list[str] = []
    checked = [0]

    def same(label: str, got: object, want: object) -> None:
        checked[0] += 1
        ok = math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-9) if isinstance(want, float) else got == want
        if not ok:
            problems.append(f"{label}: json {got!r}, recomputed {want!r}")

    th = s["thresholds"]
    blocks = [(50, s, "r50"), *([(75, s["rate75"], "r75")] if s["rate75"] is not None else [])]
    if s["closing"] is not None:
        blocks += [(int(rate), block, f"closing r{rate}") for rate, block in s["closing"]["rates"].items()]
    for rate, block, tag in blocks:
        data = {arm: {f: load(runs, arm, f, rate) for f in FAMILIES} for arm in block["arms"]}
        for arm in block["arms"]:
            for f in FAMILIES:
                rows = list(data[arm][f].values())
                n, correct = len(rows), sum(r["score"] for r in rows)
                cell = block["scores"][arm][f]
                where = f"{tag} {arm} {f}"
                same(f"{where} n", cell["n"], n)
                same(f"{where} correct", cell["correct"], correct)
                same(f"{where} score", cell["score"], 100 * correct / n)
                full = 100 * sum(r["score"] for r in data["Full"][f].values()) / len(data["Full"][f])
                same(f"{where} kept", cell["kept"], 100 * (100 * correct / n) / full if full > 0 else None)
                for key in ("empty", "cut", "repeat", "unparseable"):
                    same(f"{where} {key}", cell["format"][key], sum(1 for r in rows if r["format"][key]))
                flagged = [r for r in rows if r["format"]["cut"] or r["format"]["repeat"]]
                same(f"{where} cut or repeated", cell["cut_or_repeat"], len(flagged))
                same(
                    f"{where} cut or repeated and correct",
                    cell["cut_or_repeat_correct"],
                    sum(r["score"] for r in flagged),
                )
                tokens = [r["n_gen"] for r in rows]
                same(f"{where} tokens", cell["gen_tokens"], sum(tokens))
                same(f"{where} p50", cell["tokens_p50"], nearest_rank(tokens, 50))
                same(f"{where} p90", cell["tokens_p90"], nearest_rank(tokens, 90))
                same(f"{where} max", cell["tokens_max"], max(tokens))
        for p in block["pairs"]:
            a, b, f = data[p["first"]][p["family"]], data[p["second"]][p["family"]], p["family"]
            cells = {"both_right": 0, "only_first": 0, "only_second": 0, "both_wrong": 0}
            for item, ra in a.items():
                cells[cell_key(ra, b[item])] += 1
            for key, value in cells.items():
                same(f"{tag} pair {p['first']} {p['second']} {f} {key}", p[key], value)
            diff = 100 * (sum(r["score"] for r in a.values()) - sum(r["score"] for r in b.values())) / len(a)
            same(f"{tag} pair {p['first']} {p['second']} {f} difference", p["difference_points"], diff)
        for p in block["pooled"]:
            cells = {"both_right": 0, "only_first": 0, "only_second": 0, "both_wrong": 0}
            items = 0
            for f in FAMILIES:
                a, b = data[p["first"]][f], data[p["second"]][f]
                for item, ra in a.items():
                    cells[cell_key(ra, b[item])] += 1
                    items += 1
            where = f"{tag} pooled {p['first']} {p['second']}"
            same(f"{where} items", p["items"], items)
            for key, value in cells.items():
                same(f"{where} {key}", p[key], value)
            same(
                f"{where} difference",
                p["difference_points"],
                100 * (cells["only_first"] - cells["only_second"]) / items,
            )
            discordant = cells["only_first"] + cells["only_second"]
            want_p = 1.0 if discordant == 0 else float(binomtest(cells["only_first"], discordant, 0.5).pvalue)
            same(f"{where} sign test p", p["sign_test_p"], want_p)
        for r in block.get("readings", []):  # the blocks of the closing round have no readings
            f = r["family"]

            def pct(arm: str, family: str = f, rows: dict = data) -> float:
                return 100 * sum(x["score"] for x in rows[arm][family].values()) / len(rows[arm][family])

            score, full, reap = pct(r["arm"]), pct("Full"), pct("P-REAP")
            where = f"{tag} reading {r['arm']} {f}"
            same(
                f"{where} vs Full",
                r["against_full"],
                word_full(score, full, th["resolution_points"], th["collapse_kept_below_percent"]),
            )
            want = "reference" if r["arm"] == "P-REAP" else word_ref(score, reap, th["wide_margin_points"])
            same(f"{where} vs P-REAP", r["against_p_reap"], want)
            same(f"{where} d vs Full", r["difference_vs_full"], score - full)
            same(f"{where} d vs P-REAP", r["difference_vs_p_reap"], score - reap)
    if s["closing"] is not None:
        check_closing(s["closing"], runs, same, pairs_path, level1_path)
    for row in s["limit_comparison"]:
        f = row["family"]
        old = list(load(runs512, "Full", f, 0).values())
        new = list(load(runs, "Full", f, 0).values())
        same(f"limits {f} correct old", row["correct_512"], sum(r["score"] for r in old))
        same(f"limits {f} cut old", row["cut_512"], sum(1 for r in old if r["format"]["cut"]))
        same(f"limits {f} correct new", row["correct_main"], sum(r["score"] for r in new))
        same(f"limits {f} cut new", row["cut_main"], sum(1 for r in new if r["format"]["cut"]))
    repeat_root = runs512 / "design" / "Full" / "r0" / "D0" / "repeat1"
    for f in FAMILIES:
        first = {i: r["output"] for i, r in load(runs512, "Full", f, 0).items()}
        rows = [json.loads(line) for line in (repeat_root / f"records.{f}.jsonl").read_text().splitlines() if line]
        second = {r["item_id"]: r["output"] for r in rows}
        differing = sorted(i for i in first if first[i] != second.get(i))
        same(f"I2 {f} differing", s["i2"]["differing"].get(f, []), differing)
    share = json.loads(share_path.read_text())
    for kind in ("stock", "redirect"):
        for name, entry in s["selection_share"][kind].items():
            layers = share[kind][name]["layers"]
            same(f"share {kind} {name} layers", len(layers), 40)
            for j, g in enumerate(entry["groups"]):
                for key, value in g.items():
                    values = [layer["groups"][j][key] for layer in layers if key in layer["groups"][j]]
                    if values:
                        want = max(values) if key == "max_margin_over_8th_kept" else sum(values) / len(values)
                        same(f"share {kind} {name} group {j} {key}", value, want)
                lead = "share_new" if kind == "stock" else "share"
                same(
                    f"share {kind} {name} group {j} min",
                    g[f"{lead}_min"],
                    min(layer["groups"][j][lead] for layer in layers),
                )
                same(
                    f"share {kind} {name} group {j} max",
                    g[f"{lead}_max"],
                    max(layer["groups"][j][lead] for layer in layers),
                )
            if kind == "redirect":
                for key, value in entry["all_removed"].items():
                    same(
                        f"share {kind} {name} all removed {key}",
                        value,
                        sum(layer["all_removed"][key] for layer in layers) / len(layers),
                    )
    for line in problems:
        print("MISMATCH", line)
    print(f"{len(problems)} mismatch(es) in {checked[0]} values checked from the raw records")
    return 1 if problems else 0


if __name__ == "__main__":
    extra = [Path(a) for a in sys.argv[5:7]]
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), *extra))
