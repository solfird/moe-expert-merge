"""The Level 2 summary (A0.21, A0.22, A0.24): scores, kept scores, format counts, pairs, pooled sign tests, readings.

Synthetic record files only (a handful of items per family), no model, no network. Every figure the summary prints is
checked against a count done by hand in this file.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from expert_soup import feas_level2 as fl
from soup_eval import records

FAMILIES = ("math", "code", "short_qa", "classification")
IDS = {"math": [3, 5, 8, 9], "code": [1, 2, 4], "short_qa": [7, 11, 12], "classification": [0, 6, 13]}
ARMS = ("Full", "P-REAP", "S1-avg", "S1-rep", "B-zero", "B-const", "B-soup1", "B-soup4")
ARMS75 = ("Full", "P-REAP", "B-zero", "B-soup4")
ASSEMBLED = ("P-REAP", "S1-avg", "S1-rep")

# right (1) or wrong (0) per item, in the order of IDS
SCORES = {
    "Full": {"math": [1, 1, 1, 0], "code": [1, 1, 0], "short_qa": [1, 0, 1], "classification": [1, 1, 1]},
    "P-REAP": {"math": [0, 0, 1, 0], "code": [0, 0, 0], "short_qa": [0, 0, 1], "classification": [1, 1, 0]},
    "S1-avg": {"math": [0, 0, 1, 0], "code": [0, 0, 0], "short_qa": [0, 0, 0], "classification": [1, 0, 0]},
    "S1-rep": {"math": [0, 1, 1, 0], "code": [0, 0, 1], "short_qa": [0, 0, 1], "classification": [1, 1, 0]},
    "B-zero": {"math": [1, 1, 0, 0], "code": [1, 0, 0], "short_qa": [1, 0, 1], "classification": [1, 1, 1]},
    "B-const": {"math": [1, 1, 1, 0], "code": [1, 0, 1], "short_qa": [1, 0, 1], "classification": [1, 1, 1]},
    "B-soup1": {"math": [1, 1, 0, 0], "code": [1, 1, 0], "short_qa": [1, 0, 0], "classification": [1, 1, 1]},
    "B-soup4": {"math": [1, 0, 0, 0], "code": [1, 0, 0], "short_qa": [0, 0, 1], "classification": [1, 0, 1]},
}
# the arms at 75% removed
SCORES75 = {
    "P-REAP": {"math": [0, 0, 0, 0], "code": [0, 0, 0], "short_qa": [0, 0, 0], "classification": [1, 0, 0]},
    "B-zero": {"math": [1, 0, 0, 0], "code": [1, 0, 0], "short_qa": [0, 0, 1], "classification": [1, 1, 0]},
    "B-soup4": {"math": [1, 1, 1, 0], "code": [1, 1, 0], "short_qa": [1, 0, 1], "classification": [1, 1, 1]},
}

TIME_TEXT = """\
       {real} real        {user} user         {sys} sys
{rss:>20}  maximum resident set size
{footprint:>20}  peak memory footprint
"""


def cell(arm: str, rate: int = 50) -> tuple[int, int]:
    return (0, 0) if arm in ("Full", "Identity") else (rate, 1)


def record(arm: str, family: str, item_id: int, score: int, rate: int = 50, **over: object) -> dict:
    rate, draw = cell(arm, rate)
    flags = {"empty": False, "cut": False, "repeat": False, "unparseable": False}
    flags.update(over.pop("flags", {}))  # type: ignore[arg-type]
    rec = {
        "arm": arm,
        "rate": rate,
        "draw": draw,
        "role": "design",
        "family": family,
        "item_id": item_id,
        "output": f"answer {arm} {item_id}",
        "score": score,
        "aux": {"em": score, "f1": float(score)} if family == "short_qa" else {},
        "format": flags,
        "n_prompt": 10,
        "n_gen": 5,
    }
    rec.update(over)
    return rec


def write_records(folder: Path, family: str, recs: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"records.{family}.jsonl").write_bytes(b"".join(records.encode_record(r) for r in recs))


def write_meta(folder: Path, arm: str, rate: int = 50, **over: object) -> None:
    rate, draw = cell(arm, rate)
    meta = {
        "arm": arm,
        "rate": rate,
        "draw": draw,
        "role": "design",
        "start_time": "2026-11-19T10:00:00+00:00",
        "end_time": "2026-11-19T10:10:00+00:00",
        "sessions": [{"start": "2026-11-19T10:00:00+00:00", "end": "2026-11-19T10:10:00+00:00", "limit": None}],
        "git": {"commit": "abc123", "dirty": False},
        "limits": LIMITS_MAIN,
        "families": list(FAMILIES),
    }
    meta.update(over)
    (folder / "meta.json").write_text(json.dumps(meta))


def arm_folder(runs: Path, arm: str, rate: int = 50) -> Path:
    rate, draw = cell(arm, rate)
    return runs / "design" / arm / f"r{rate}" / f"D{draw}"


def write_arm(runs: Path, arm: str, scores: dict[str, list[int]], special: dict | None = None, rate: int = 50) -> Path:
    special = special or {}
    folder = arm_folder(runs, arm, rate)
    for family in FAMILIES:
        recs = [
            record(arm, family, i, s, rate=rate, **special.get((family, i), {}))
            for i, s in zip(IDS[family], scores[family], strict=True)
        ]
        write_records(folder, family, recs)
    write_meta(folder, arm, rate)
    return folder


def write_items(items: Path) -> None:
    items.mkdir(parents=True, exist_ok=True)
    for family in FAMILIES:
        obj = {
            "family": family,
            "role": "design",
            "count": len(IDS[family]),
            "ids": IDS[family],
            "items": [{"id": i} for i in IDS[family]],
        }
        (items / f"{family}.design.json").write_text(json.dumps(obj))


def write_time(path: Path, real: str = "12,50", rss: int = 1_000_000_000, footprint: int = 2_000_000_000) -> None:
    path.write_text(TIME_TEXT.format(real=real, user="3,00", sys="1,00", rss=rss, footprint=footprint))


# Full at 512 tokens (A0.22): math right/wrong per item and which answers were cut at the limit
SCORES_512 = {
    "math": [1, 0, 1, 0],
    "code": [1, 0, 0],
    "short_qa": SCORES["Full"]["short_qa"],
    "classification": SCORES["Full"]["classification"],
}
CUT_512 = {
    ("math", 5): {"flags": {"cut": True}},
    ("math", 9): {"flags": {"cut": True}},
    ("code", 4): {"flags": {"cut": True}},
}
LIMITS_512 = {"sha256": "lim512", "max_new_tokens": {"math": 512, "code": 512, "short_qa": 32, "classification": 8}}
LIMITS_MAIN = {"sha256": "lim", "max_new_tokens": {"math": 2048, "code": 2048, "short_qa": 32, "classification": 8}}


def write_full_512(runs512: Path, repeat_changes: dict[tuple[str, int], str] | None = None) -> None:
    folder = write_arm(runs512, "Full", SCORES_512, CUT_512)
    write_meta(folder, "Full", limits=LIMITS_512)
    repeat = folder / "repeat1"
    for family in FAMILIES:
        recs = [
            record("Full", family, i, s, **CUT_512.get((family, i), {}))
            for i, s in zip(IDS[family], SCORES_512[family], strict=True)
        ]
        for rec in recs:
            if (family, rec["item_id"]) in (repeat_changes or {}):
                rec["output"] = repeat_changes[(family, rec["item_id"])]
        write_records(repeat, family, recs)
    write_meta(repeat, "Full", repeat=1, limits=LIMITS_512)


SHARE_STOCK = {
    "top_k": 8,
    "groups": [
        {
            "members": 33.0, "share_new": 0.01, "share_new_min": 0.0, "share_new_max": 0.05, "gate_new": 0.001,
            "mean_rank_among_kept": 110.0, "max_margin_over_8th_kept": -0.5, "share_members": 0.7,
            "gate_members": 0.2, "slots_members": 1.1,
        }
    ],
}  # fmt: skip
SHARE_REDIRECT = {
    "top_k": 8,
    "groups": [{"members": 64.0, "share": 0.8, "share_min": 0.1, "share_max": 0.99, "gate": 0.3, "slots": 2.5}],
    "all_removed": {"members": 128.0, "share": 0.9, "gate": 0.4, "slots": 3.0},
}


def write_share(path: Path) -> None:
    doc = {
        "stock": {name: {"top_k": 8, "layers": [], "mean": SHARE_STOCK} for name in ("S1-avg.r50", "S4-avg.r50")},
        "redirect": {
            name: {"top_k": 8, "layers": [], "mean": SHARE_REDIRECT}
            for name in ("B-soup1.r50", "B-soup4.r50", "B-soup4.r75")
        },
    }
    path.write_text(json.dumps(doc))


@pytest.fixture
def world(tmp_path: Path) -> dict[str, Path]:
    runs, runs512 = tmp_path / "runs", tmp_path / "runs512"
    items, logs, cal = tmp_path / "items", tmp_path / "logs", tmp_path / "cal"
    write_items(items)
    for arm in ARMS:
        folder = write_arm(runs, arm, SCORES[arm])
        write_meta(folder, arm, limits=LIMITS_MAIN)
    for arm in ARMS75[1:]:
        folder = write_arm(runs, arm, SCORES75[arm], rate=75)
        write_meta(folder, arm, rate=75, limits=LIMITS_MAIN)
    write_full_512(runs512)
    logs.mkdir()
    write_time(logs / "run.Full.time")
    write_time(logs / "limit512.run.Full.time", real="30,00")
    write_time(logs / "limit512.run.Full.repeat1.time", real="31,00")
    for arm in ARMS[1:]:
        write_time(logs / f"run.{arm}.time", real="20,00", footprint=3_000_000_000)
    for arm in ARMS75[1:]:
        write_time(logs / f"run.{arm}.r75.time", real="21,00", footprint=1_000_000_000)
    write_time(logs / "memtest.before.time", real="70,00", footprint=25_000_000_000)
    write_time(logs / "memtest.after.time", real="66,00", footprint=20_000_000_000)
    (logs / "memtest.same.out").write_text("math: 5 items on both sides\nidentical: no output differs\n")
    for arm, suffix in [*((a, "") for a in ASSEMBLED), ("P-REAP", ".r75")]:
        write_time(logs / f"assemble.{arm}{suffix}.time", real="100,00")
        (logs / f"i7.{arm}{suffix}.json").write_text(
            json.dumps(
                {"check": "i7", "passed": True, "summary": f"ok {arm}", "details": {"compared": 12, "expected": 12}}
            )
        )
        (logs / f"assembly.{arm}{suffix}.json").write_text(json.dumps({"kept_tensors_checked": 7, "total_size": 99}))
    cal.mkdir()
    (cal / "meta.D1.json").write_text(json.dumps({"prompts": {"count": 96}}))
    write_share(tmp_path / "share.json")
    return {
        "runs": runs, "runs512": runs512, "items": items, "logs": logs, "cal": cal, "tmp": tmp_path,
        "share": tmp_path / "share.json",
    }  # fmt: skip


def build(world: dict[str, Path]) -> dict:
    return fl.build_summary(
        world["runs"],
        world["items"],
        world["logs"],
        world["cal"],
        runs_512=world["runs512"],
        share=world["share"],
        arms=ARMS,
        arms_75=ARMS75,
    )


# ---- scores ----------------------------------------------------------------------------------------------------


def test_scores_are_shares_of_correct_items_between_0_and_100(world):
    s = build(world)["scores"]
    assert s["Full"]["math"]["score"] == 75.0 and s["Full"]["math"]["correct"] == 3 and s["Full"]["math"]["n"] == 4
    assert s["P-REAP"]["code"]["score"] == 0.0
    assert s["B-zero"]["short_qa"]["score"] == pytest.approx(200 / 3)
    assert s["Full"]["classification"]["score"] == 100.0


def test_kept_score_is_100_times_arm_over_full_and_full_keeps_100(world):
    s = build(world)["scores"]
    assert s["Full"]["math"]["kept"] == 100.0
    assert s["B-zero"]["math"]["kept"] == pytest.approx(100 * 50.0 / 75.0)
    assert s["S1-rep"]["code"]["kept"] == pytest.approx(100 * (100 / 3) / (200 / 3))


def test_kept_score_is_none_when_full_scores_zero(world):
    write_arm(world["runs"], "Full", {"math": [0, 0, 0, 0], **{f: SCORES["Full"][f] for f in FAMILIES[1:]}})
    s = build(world)["scores"]
    assert s["Full"]["math"]["kept"] is None and s["B-zero"]["math"]["kept"] is None


def test_format_counts_and_cut_or_repeated_answers_scored_correct(world):
    special = {
        ("math", 3): {"flags": {"cut": True}},  # right and cut
        ("math", 5): {"flags": {"repeat": True}},  # right and repeated
        ("math", 8): {"flags": {"cut": True, "repeat": True}},  # right, cut and repeated: one answer
        ("math", 9): {"flags": {"empty": True}, "output": ""},  # wrong and empty
    }
    write_arm(
        world["runs"], "B-zero", {"math": [1, 1, 1, 0], **{f: SCORES["B-zero"][f] for f in FAMILIES[1:]}}, special
    )
    cell_ = build(world)["scores"]["B-zero"]["math"]
    assert cell_["format"] == {"empty": 1, "cut": 2, "repeat": 2, "unparseable": 0}
    assert cell_["cut_or_repeat_correct"] == 3
    assert cell_["cut_or_repeat"] == 3


def test_a_wrong_cut_answer_is_counted_as_cut_but_not_as_correct(world):
    special = {("code", 1): {"flags": {"cut": True}}}
    write_arm(world["runs"], "P-REAP", SCORES["P-REAP"], special)
    cell_ = build(world)["scores"]["P-REAP"]["code"]
    assert cell_["format"]["cut"] == 1 and cell_["cut_or_repeat_correct"] == 0 and cell_["cut_or_repeat"] == 1


def test_generated_tokens_are_summed_per_arm_and_family(world):
    special = {("math", 3): {"n_gen": 100}, ("math", 5): {"n_gen": 7}}
    write_arm(world["runs"], "S1-avg", SCORES["S1-avg"], special)
    s = build(world)["scores"]["S1-avg"]
    assert s["math"]["gen_tokens"] == 100 + 7 + 5 + 5
    assert s["code"]["gen_tokens"] == 15


# ---- pairs -----------------------------------------------------------------------------------------------------


def pair(summary: dict, first: str, second: str, family: str) -> dict:
    (found,) = [p for p in summary["pairs"] if (p["first"], p["second"], p["family"]) == (first, second, family)]
    return found


def test_the_pairs_are_listed_for_each_family(world):
    s = build(world)
    got = {(p["first"], p["second"]) for p in s["pairs"]}
    level2 = {
        ("B-zero", "P-REAP"),
        ("B-const", "P-REAP"),
        ("B-const", "B-zero"),
        ("S1-avg", "S1-rep"),
        ("S1-avg", "P-REAP"),
    }
    soups = {
        ("B-soup1", "B-zero"),
        ("B-soup4", "B-zero"),
        ("B-soup4", "B-soup1"),
        ("B-soup1", "B-const"),
        ("B-soup4", "B-const"),
        ("B-soup1", "P-REAP"),
        ("B-soup4", "P-REAP"),
    }
    assert got == level2 | soups == set(fl.PAIRS)
    assert len(s["pairs"]) == 12 * len(FAMILIES)
    assert {(p["first"], p["second"]) for p in s["rate75"]["pairs"]} == {
        ("B-zero", "P-REAP"),
        ("B-soup4", "B-zero"),
        ("B-soup4", "P-REAP"),
    }


def test_paired_counts_by_hand(world):
    s = build(world)
    # math, items 3 5 8 9: B-zero 1 1 0 0, P-REAP 0 0 1 0: both right 0, only B-zero 2 (3, 5), only P-REAP 1 (8), none 1
    p = pair(s, "B-zero", "P-REAP", "math")
    assert (p["both_right"], p["only_first"], p["only_second"], p["both_wrong"]) == (0, 2, 1, 1)
    assert p["difference_points"] == pytest.approx(25.0)
    # math: B-const 1 1 1 0 against B-zero 1 1 0 0 -> 2, 1, 0, 1
    p = pair(s, "B-const", "B-zero", "math")
    assert (p["both_right"], p["only_first"], p["only_second"], p["both_wrong"]) == (2, 1, 0, 1)
    # code, items 1 2 4: S1-avg 0 0 0 against S1-rep 0 0 1 -> 0, 0, 1, 2
    p = pair(s, "S1-avg", "S1-rep", "code")
    assert (p["both_right"], p["only_first"], p["only_second"], p["both_wrong"]) == (0, 0, 1, 2)
    assert p["difference_points"] == pytest.approx(-100 / 3)


def test_the_four_cells_of_each_pair_add_up_to_the_item_count(world):
    s = build(world)
    for p in s["pairs"]:
        n = len(IDS[p["family"]])
        assert p["both_right"] + p["only_first"] + p["only_second"] + p["both_wrong"] == n


# ---- the reading words -----------------------------------------------------------------------------------------


def test_the_thresholds_are_the_proposal_of_the_header():
    assert (fl.RESOLUTION_POINTS, fl.COLLAPSE_KEPT_BELOW, fl.WIDE_MARGIN_POINTS) == (8.0, 50.0, 16.0)


@pytest.mark.parametrize(
    ("score", "full", "word"),
    [
        (90.0, 90.0, "holds"),
        (95.0, 90.0, "holds"),  # above Full
        (82.1, 90.0, "holds"),  # 7.9 points under: below the resolution
        (82.0, 90.0, "not interpreted"),  # 8 points under, kept 91 %: a drop that is not a collapse
        (45.0, 90.0, "not interpreted"),  # kept exactly 50 %: not under 50
        (44.9, 90.0, "collapses"),  # kept under 50 % and more than 8 points under
        (0.0, 90.0, "collapses"),
        (3.0, 8.0, "holds"),  # 5 points under, kept 37 %: the 8-point rule keeps it out of "collapses"
        (0.0, 0.0, "holds"),  # Full at zero: nothing to lose
        (5.0, 0.0, "holds"),
    ],
)
def test_reading_against_full(score, full, word):
    assert fl.reading_against_full(score, full) == word


@pytest.mark.parametrize(
    ("score", "reference", "word"),
    [
        (66.0, 50.0, "ahead by a wide margin"),  # exactly 16 points
        (65.9, 50.0, "not interpreted"),
        (50.0, 50.0, "not interpreted"),
        (30.0, 50.0, "not interpreted"),  # behind: the look has no word for it
        (100.0, 0.0, "ahead by a wide margin"),
    ],
)
def test_reading_against_the_reference(score, reference, word):
    assert fl.reading_against_reference(score, reference) == word


def test_one_reading_line_per_arm_and_family_without_full(world):
    s = build(world)
    lines = s["readings"]
    assert len(lines) == (len(ARMS) - 1) * len(FAMILIES)
    assert {(r["arm"], r["family"]) for r in lines} == {(a, f) for a in ARMS[1:] for f in FAMILIES}
    assert all(r["against_full"] in fl.WORDS and r["against_p_reap"] in (*fl.WORDS, "reference") for r in lines)
    (preap,) = [r for r in lines if (r["arm"], r["family"]) == ("P-REAP", "math")]
    assert preap["against_p_reap"] == "reference"


def test_reading_words_follow_the_scores_of_the_fixture(world):
    s = build(world)
    by = {(r["arm"], r["family"]): r for r in s["readings"]}
    # P-REAP code: 0 against Full 66.7, kept 0 %: collapses. B-const classification: 100 against 100: holds.
    assert by[("P-REAP", "code")]["against_full"] == "collapses"
    assert by[("B-const", "classification")]["against_full"] == "holds"
    # B-zero math 50 against P-REAP 25: 25 points ahead: a wide margin. S1-avg math 25 against 25: not interpreted.
    assert by[("B-zero", "math")]["against_p_reap"] == "ahead by a wide margin"
    assert by[("S1-avg", "math")]["against_p_reap"] == "not interpreted"
    assert by[("B-zero", "math")]["difference_vs_p_reap"] == pytest.approx(25.0)
    assert by[("B-zero", "math")]["difference_vs_full"] == pytest.approx(-25.0)


# ---- checks, repeat, runs --------------------------------------------------------------------------------------


def test_i2_is_identical_when_the_repeat_has_the_same_outputs(world):
    i2 = build(world)["i2"]
    assert i2["identical"] is True and i2["differing"] == {}
    assert i2["compared"] == {f: len(IDS[f]) for f in FAMILIES}


def test_i2_names_the_differing_item_when_an_output_changes(world):
    repeat = arm_folder(world["runs512"], "Full") / "repeat1"
    recs = [record("Full", "math", i, s) for i, s in zip(IDS["math"], SCORES["Full"]["math"], strict=True)]
    recs[2]["output"] = "something else"
    write_records(repeat, "math", recs)
    i2 = build(world)["i2"]
    assert i2["identical"] is False and i2["differing"] == {"math": [IDS["math"][2]]}


def test_i7_and_assembly_checks_are_read_for_the_assembled_arms(world):
    s = build(world)
    assert set(s["checks"]) == set(ASSEMBLED)
    assert s["checks"]["S1-avg"]["i7_passed"] is True and s["checks"]["S1-avg"]["i7_summary"] == "ok S1-avg"
    assert s["checks"]["S1-avg"]["kept_tensors_checked"] == 7


def test_a_failed_i7_is_reported_not_hidden(world):
    (world["logs"] / "i7.S1-rep.json").write_text(json.dumps({"check": "i7", "passed": False, "summary": "3 differ"}))
    assert build(world)["checks"]["S1-rep"]["i7_passed"] is False


def test_runs_report_tokens_time_and_peak_memory(world):
    s = build(world)
    run = {r["name"]: r for r in s["runs"]}["run.B-zero"]
    assert run["wall_seconds"] == 20.0
    assert run["peak_footprint_bytes"] == 3_000_000_000 and run["max_rss_bytes"] == 1_000_000_000
    assert run["gen_tokens"] == 5 * sum(len(v) for v in IDS.values())
    assert run["generation_seconds"] == 600.0
    assert run["tokens_per_second"] == pytest.approx(run["gen_tokens"] / 600.0)
    assert s["total_seconds"] == pytest.approx(
        12.5 + 30.0 + 31.0 + 7 * 20.0 + 3 * 21.0 + 70.0 + 66.0 + 4 * 100.0
    )  # every .time file of the logs folder


def test_time_file_parses_both_decimal_marks():
    comma = fl.parse_time(
        "       37,36 real        17,88 user        15,22 sys\n 11234574336  maximum resident set size\n"
        " 23359339808  peak memory footprint\n",
        "f",
    )
    dot = fl.parse_time(
        "       37.36 real        17.88 user        15.22 sys\n 11234574336  maximum resident set size\n"
        " 23359339808  peak memory footprint\n",
        "f",
    )
    assert comma == dot
    assert comma.wall_seconds == 37.36 and comma.max_rss_bytes == 11234574336
    assert comma.peak_footprint_bytes == 23359339808


def test_time_file_with_a_missing_line_is_refused_with_its_name():
    with pytest.raises(fl.Level2Error, match=r"run\.x\.time.*peak memory footprint"):
        fl.parse_time("12,0 real 1,0 user 1,0 sys\n 5  maximum resident set size\n", "run.x.time")


# ---- refusals --------------------------------------------------------------------------------------------------


def test_a_missing_run_folder_is_refused_with_the_arm(world):
    import shutil

    shutil.rmtree(arm_folder(world["runs"], "B-const"))
    with pytest.raises(fl.Level2Error, match=r"arm B-const: .*run folder .*not found"):
        build(world)


def test_a_missing_family_file_is_refused_with_its_name(world):
    (arm_folder(world["runs"], "S1-rep") / "records.code.jsonl").unlink()
    with pytest.raises(fl.Level2Error, match=r"records\.code\.jsonl not found"):
        build(world)


def test_a_missing_item_is_refused_with_its_id(world):
    folder = arm_folder(world["runs"], "P-REAP")
    recs = [record("P-REAP", "math", i, 0) for i in IDS["math"][:-1]]
    write_records(folder, "math", recs)
    with pytest.raises(fl.Level2Error, match=r"records\.math\.jsonl.*missing.*9"):
        build(world)


def test_an_extra_item_is_refused_with_its_id(world):
    folder = arm_folder(world["runs"], "P-REAP")
    recs = [record("P-REAP", "math", i, 0) for i in [*IDS["math"], 77]]
    write_records(folder, "math", recs)
    with pytest.raises(fl.Level2Error, match=r"records\.math\.jsonl.*not in the item file.*77"):
        build(world)


def test_a_duplicate_item_is_refused(world):
    folder = arm_folder(world["runs"], "P-REAP")
    recs = [record("P-REAP", "math", i, 0) for i in IDS["math"]]
    recs.append(record("P-REAP", "math", IDS["math"][0], 0))
    write_records(folder, "math", recs)
    with pytest.raises(fl.Level2Error, match=r"records\.math\.jsonl: item 3 twice"):
        build(world)


def test_a_record_of_another_role_is_refused(world):
    folder = arm_folder(world["runs"], "P-REAP")
    recs = [record("P-REAP", "math", i, 0, role="validation") for i in IDS["math"]]
    write_records(folder, "math", recs)
    with pytest.raises(fl.Level2Error, match=r"records\.math\.jsonl.*role validation"):
        build(world)


def test_a_record_of_another_arm_is_refused(world):
    folder = arm_folder(world["runs"], "P-REAP")
    recs = [record("S1-avg", "math", i, 0) for i in IDS["math"]]
    write_records(folder, "math", recs)
    with pytest.raises(fl.Level2Error, match=r"records\.math\.jsonl.*arm S1-avg"):
        build(world)


def test_a_record_of_another_cell_is_refused(world):
    folder = arm_folder(world["runs"], "P-REAP")
    recs = [record("P-REAP", "math", i, 0, rate=25) for i in IDS["math"]]
    write_records(folder, "math", recs)
    with pytest.raises(fl.Level2Error, match=r"records\.math\.jsonl.*rate 25"):
        build(world)


def test_a_bad_record_line_stops_with_the_file_and_the_line(world):
    folder = arm_folder(world["runs"], "P-REAP")
    path = folder / "records.math.jsonl"
    path.write_text(path.read_text() + "not json\n")
    with pytest.raises(records.RecordFileError, match=r"records\.math\.jsonl line 5"):
        build(world)


def test_an_item_file_of_another_role_is_refused(world):
    path = world["items"] / "math.design.json"
    obj = json.loads(path.read_text())
    obj["role"] = "validation"
    path.write_text(json.dumps(obj))
    with pytest.raises(fl.Level2Error, match=r"math\.design\.json.*role"):
        build(world)


def test_a_run_that_did_not_finish_is_refused(world):
    write_meta(
        arm_folder(world["runs"], "B-zero"),
        "B-zero",
        end_time=None,
        sessions=[{"start": "2026-11-19T10:00:00+00:00", "end": None, "limit": None}],
    )
    with pytest.raises(fl.Level2Error, match=r"B-zero.*meta\.json.*not finished"):
        build(world)


def test_a_missing_meta_file_is_refused(world):
    (arm_folder(world["runs"], "B-zero") / "meta.json").unlink()
    with pytest.raises(fl.Level2Error, match=r"B-zero.*meta\.json.*not found"):
        build(world)


def test_runs_with_two_limits_files_are_refused(world):
    write_meta(arm_folder(world["runs"], "B-zero"), "B-zero", limits={"sha256": "other", "max_new_tokens": {}})
    with pytest.raises(fl.Level2Error, match=r"token limits"):
        build(world)


def test_a_missing_time_file_is_refused_with_its_name(world):
    (world["logs"] / "run.S1-avg.time").unlink()
    with pytest.raises(fl.Level2Error, match=r"run\.S1-avg\.time"):
        build(world)


def test_a_missing_i7_file_is_refused_with_its_name(world):
    (world["logs"] / "i7.P-REAP.json").unlink()
    with pytest.raises(fl.Level2Error, match=r"i7\.P-REAP\.json"):
        build(world)


def test_a_missing_calibration_meta_is_refused(world):
    (world["cal"] / "meta.D1.json").unlink()
    with pytest.raises(fl.Level2Error, match=r"meta\.D1\.json"):
        build(world)


def summary(world: dict[str, Path], **over: object) -> dict:
    kwargs: dict = {"runs_512": world["runs512"], "share": world["share"], "arms": ARMS, "arms_75": ARMS75}
    kwargs.update(over)
    return fl.build_summary(world["runs"], world["items"], world["logs"], world["cal"], **kwargs)


def test_an_unknown_arm_is_refused(world):
    with pytest.raises(fl.Level2Error, match=r"unknown arm"):
        summary(world, arms=("Full", "S4-avg"))
    with pytest.raises(fl.Level2Error, match=r"unknown arm.*75% block"):
        summary(world, arms_75=("Full", "P-REAP", "S1-avg"))


def test_full_and_p_reap_must_be_in_the_arms(world):
    with pytest.raises(fl.Level2Error, match=r"Full"):
        summary(world, arms=("P-REAP", "B-zero"))
    with pytest.raises(fl.Level2Error, match=r"P-REAP"):
        summary(world, arms=("Full", "B-zero"))
    with pytest.raises(fl.Level2Error, match=r"75% block must include Full"):
        summary(world, arms_75=("P-REAP", "B-zero"))
    with pytest.raises(fl.Level2Error, match=r"75% block must include P-REAP"):
        summary(world, arms_75=("Full", "B-zero"))


def test_a_subset_of_arms_lists_only_the_pairs_it_holds(world):
    s = summary(world, arms=("Full", "P-REAP", "B-zero"), arms_75=())
    assert {(p["first"], p["second"]) for p in s["pairs"]} == {("B-zero", "P-REAP")}
    assert set(s["scores"]) == {"Full", "P-REAP", "B-zero"}
    assert set(s["checks"]) == {"P-REAP"}
    assert s["arms"] == ["Full", "P-REAP", "B-zero"]
    assert s["rate75"] is None and s["arms_75"] == []


# ---- the header and the text -----------------------------------------------------------------------------------


def test_the_header_repeats_the_status_with_counts_read_from_the_inputs(world):
    s = build(world)
    assert s["design_items"] == {"math": 4, "code": 3, "short_qa": 3, "classification": 3, "total": 13}
    assert s["calibration_prompts"] == 96
    text = fl.render_markdown(s)
    head = text.split("## ", 1)[0]
    for phrase in (
        "exploratory",
        "supports no claim",
        "13 design items",
        "one calibration pass of 96 prompts",
        "one build per arm",
    ):
        assert phrase in head
    assert "convention" in text and "A0.21" in text and "A0.24" in text
    assert "my proposal" not in text and "no statistical meaning" in text
    assert s["thresholds"]["status"] == "convention of this look, accepted in A0.24, no statistical meaning"
    assert "75% removed (64 experts kept)" in head or "second block at 75% removed (64 experts kept)" in head


def test_the_text_has_no_em_dash_and_no_ellipsis(world):
    text = fl.render_markdown(build(world))
    assert "—" not in text and "…" not in text and "..." not in text


def test_every_score_of_the_text_comes_from_the_json(world):
    s = build(world)
    text = fl.render_markdown(s)
    for arm in ARMS:
        for family in FAMILIES:
            assert f"{s['scores'][arm][family]['score']:.1f}" in text


def test_the_reading_lines_use_the_four_words_only(world):
    text = fl.render_markdown(build(world))
    lines = [line for line in text.splitlines() if line.startswith("- reading:")]
    assert len(lines) == (len(ARMS) - 1) * len(FAMILIES) + (len(ARMS75) - 1) * len(FAMILIES)
    assert sum(" at 75%," in line for line in lines) == (len(ARMS75) - 1) * len(FAMILIES)
    for line in lines:
        assert any(w in line for w in fl.WORDS)


def test_json_and_text_are_the_same_bytes_on_a_second_build(world):
    a, b = build(world), build(world)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert fl.render_markdown(a) == fl.render_markdown(b)


# ---- the command line ------------------------------------------------------------------------------------------


def cli_args(world: dict[str, Path], **over: str) -> list[str]:
    out = world["tmp"]
    args = {
        "--runs": str(world["runs"]),
        "--runs-512": str(world["runs512"]),
        "--items": str(world["items"]),
        "--logs": str(world["logs"]),
        "--calibration": str(world["cal"]),
        "--share": str(world["share"]),
        "--out-md": str(out / "level2.md"),
        "--out-json": str(out / "level2.json"),
    }
    args.update(over)
    return [x for kv in args.items() for x in kv]


def test_the_command_writes_both_files_and_a_second_run_gives_the_same_bytes(world):
    assert fl.main(cli_args(world)) == 0
    md, js = (world["tmp"] / "level2.md").read_bytes(), (world["tmp"] / "level2.json").read_bytes()
    assert md.startswith(b"# Feasibility look, Level 2") and json.loads(js)["arms"] == list(ARMS)
    assert fl.main(cli_args(world)) == 0
    assert (world["tmp"] / "level2.md").read_bytes() == md and (world["tmp"] / "level2.json").read_bytes() == js


def test_the_command_refuses_a_broken_input_with_exit_2_and_writes_nothing(world, capsys):
    (arm_folder(world["runs"], "S1-rep") / "records.code.jsonl").unlink()
    assert fl.main(cli_args(world)) == 2
    assert "records.code.jsonl" in capsys.readouterr().err
    assert not (world["tmp"] / "level2.md").exists() and not (world["tmp"] / "level2.json").exists()


def test_the_command_takes_a_subset_of_arms(world):
    assert fl.main([*cli_args(world, **{"--arms": "Full"}), "P-REAP", "B-zero"]) == 0
    assert json.loads((world["tmp"] / "level2.json").read_text())["arms"] == ["Full", "P-REAP", "B-zero"]


# ---- guards that need their own input ---------------------------------------------------------------------------


def test_the_item_file_count_must_match_its_ids(world):
    path = world["items"] / "math.design.json"
    obj = json.loads(path.read_text())
    obj["count"] = 99
    path.write_text(json.dumps(obj))
    with pytest.raises(fl.Level2Error, match=r"math\.design\.json: count 99"):
        build(world)


def test_the_item_file_ids_must_be_distinct(world):
    path = world["items"] / "math.design.json"
    obj = json.loads(path.read_text())
    obj["ids"] = [3, 3, 8, 9]
    path.write_text(json.dumps(obj))
    with pytest.raises(fl.Level2Error, match=r"math\.design\.json: count 4 does not match 4 distinct ids"):
        build(world)


def test_a_missing_item_file_is_refused_with_its_name(world):
    (world["items"] / "code.design.json").unlink()
    with pytest.raises(fl.Level2Error, match=r"code\.design\.json not found"):
        build(world)


def test_a_json_file_that_is_not_an_object_is_refused(world):
    (world["logs"] / "i7.S1-avg.json").write_text("[1, 2]")
    with pytest.raises(fl.Level2Error, match=r"i7\.S1-avg\.json must hold a JSON object"):
        build(world)


def test_paired_counts_refuse_two_arms_that_do_not_cover_the_same_items():
    one = {1: {"score": 1}, 2: {"score": 0}}
    other = {1: {"score": 1}, 3: {"score": 0}}
    with pytest.raises(fl.Level2Error, match="same items"):
        fl.paired_counts(one, other)


def test_a_run_with_no_generation_time_has_no_speed(world):
    stamp = "2026-11-19T10:00:00+00:00"
    write_meta(arm_folder(world["runs"], "B-zero"), "B-zero", sessions=[{"start": stamp, "end": stamp, "limit": None}])
    run = {r["name"]: r for r in build(world)["runs"]}["run.B-zero"]
    assert run["generation_seconds"] == 0.0 and run["tokens_per_second"] is None


def test_two_sessions_of_a_resumed_run_are_added(world):
    sessions = [
        {"start": "2026-11-19T10:00:00+00:00", "end": "2026-11-19T10:01:00+00:00", "limit": None},
        {"start": "2026-11-19T11:00:00+00:00", "end": "2026-11-19T11:02:00+00:00", "limit": None},
    ]
    write_meta(arm_folder(world["runs"], "B-zero"), "B-zero", sessions=sessions)
    run = {r["name"]: r for r in build(world)["runs"]}["run.B-zero"]
    assert run["generation_seconds"] == 180.0


def test_the_commits_of_the_runs_are_listed_once_each(world):
    write_meta(arm_folder(world["runs"], "B-zero"), "B-zero", git={"commit": "def456", "dirty": True})
    assert build(world)["git"] == [["abc123", False], ["def456", True]]


def test_the_text_says_when_the_second_run_of_full_differs(world):
    repeat = arm_folder(world["runs512"], "Full") / "repeat1"
    recs = [record("Full", "math", i, s) for i, s in zip(IDS["math"], SCORES["Full"]["math"], strict=True)]
    recs[1]["output"] = "changed"
    write_records(repeat, "math", recs)
    text = fl.render_markdown(build(world))
    assert "BROKEN INVARIANT" in text and f"differ, math: {IDS['math'][1]}" in text


def test_the_text_reports_a_failed_i7(world):
    (world["logs"] / "i7.S1-rep.json").write_text(json.dumps({"check": "i7", "passed": False, "summary": "3 differ"}))
    text = fl.render_markdown(build(world))
    assert "S1-rep: I7 FAIL (3 differ)" in text and "S1-avg: I7 PASS (ok S1-avg)" in text


# ---- the limits of A0.22: tokens, Full at 512 against Full at 2048, I2 at 512 --------------------------------------


@pytest.mark.parametrize(
    ("values", "p", "want"),
    [
        (list(range(1, 11)), 50, 5),  # nearest rank: the 5th of 10
        (list(range(1, 11)), 90, 9),  # the 9th of 10
        (list(range(1, 11)), 100, 10),
        (list(range(1, 11)), 1, 1),
        ([7], 50, 7),
        ([10, 20, 30, 40], 50, 20),
        ([10, 20, 30, 40], 90, 40),  # ceil(3.6) = 4th
        ([40, 10, 30, 20], 50, 20),  # the input need not be sorted
        ([3, 3, 3, 9, 9], 60, 3),  # ceil(3.0) = 3rd, no float error
    ],
)
def test_percentile_is_the_nearest_rank_value(values, p, want):
    assert fl.percentile_nearest_rank(values, p) == want


def test_generated_tokens_have_p50_p90_and_max_per_arm_and_family(world):
    special = {("math", i): {"n_gen": n} for i, n in zip(IDS["math"], (10, 20, 30, 40), strict=True)}
    write_arm(world["runs"], "P-REAP", SCORES["P-REAP"], special)
    s = build(world)["scores"]["P-REAP"]
    assert (s["math"]["tokens_p50"], s["math"]["tokens_p90"], s["math"]["tokens_max"]) == (20, 40, 40)
    assert (s["code"]["tokens_p50"], s["code"]["tokens_p90"], s["code"]["tokens_max"]) == (5, 5, 5)


def test_full_at_512_against_full_at_2048_for_math_and_code(world):
    rows = {r["family"]: r for r in build(world)["limit_comparison"]}
    assert set(rows) == {"math", "code"}
    assert rows["math"] == {
        "family": "math", "items": 4, "limit_512": 512, "correct_512": 2, "cut_512": 2,
        "limit_main": 2048, "correct_main": 3, "cut_main": 0,
    }  # fmt: skip
    assert rows["code"] == {
        "family": "code", "items": 3, "limit_512": 512, "correct_512": 1, "cut_512": 1,
        "limit_main": 2048, "correct_main": 2, "cut_main": 0,
    }  # fmt: skip


def test_the_text_shows_the_limit_table(world):
    text = fl.render_markdown(build(world))
    assert "## Full at 512 tokens against Full at 2048 tokens" in text
    assert "| math | 4 | 512 | 2 | 2 | 2048 | 3 | 0 |" in text
    assert "| code | 3 | 512 | 1 | 1 | 2048 | 2 | 0 |" in text


def test_the_two_full_runs_must_not_share_a_token_limits_file(world):
    write_meta(arm_folder(world["runs512"], "Full"), "Full", limits=LIMITS_MAIN)
    write_meta(arm_folder(world["runs512"], "Full") / "repeat1", "Full", repeat=1, limits=LIMITS_MAIN)
    with pytest.raises(fl.Level2Error, match=r"same token limits"):
        build(world)


def test_the_two_runs_at_512_must_share_their_token_limits_file(world):
    other = {**LIMITS_512, "sha256": "lim512b"}
    write_meta(arm_folder(world["runs512"], "Full") / "repeat1", "Full", repeat=1, limits=other)
    with pytest.raises(fl.Level2Error, match=r"two runs at 512 tokens"):
        build(world)


def test_the_i2_check_is_read_from_the_runs_at_512(world):
    s = build(world)
    assert s["i2"]["identical"] is True and s["i2"]["compared"] == {f: len(IDS[f]) for f in FAMILIES}
    assert s["token_limits_512"] == LIMITS_512["max_new_tokens"]
    assert s["token_limits"] == LIMITS_MAIN["max_new_tokens"]


def test_a_missing_runs_root_at_512_is_refused(world):
    import shutil

    shutil.rmtree(world["runs512"])
    with pytest.raises(fl.Level2Error, match=r"arm Full: run folder .*not found"):
        build(world)


def test_the_repeat_at_512_is_required(world):
    import shutil

    shutil.rmtree(arm_folder(world["runs512"], "Full") / "repeat1")
    with pytest.raises(fl.Level2Error, match=r"repeat1.*not found"):
        build(world)


def test_the_time_files_of_the_runs_at_512_are_required(world):
    (world["logs"] / "limit512.run.Full.repeat1.time").unlink()
    with pytest.raises(fl.Level2Error, match=r"limit512\.run\.Full\.repeat1\.time"):
        build(world)


def test_the_runs_at_512_report_their_tokens_and_speed(world):
    runs = {r["name"]: r for r in build(world)["runs"]}
    assert runs["limit512.run.Full"]["gen_tokens"] == 5 * sum(len(v) for v in IDS.values())
    assert runs["limit512.run.Full.repeat1"]["wall_seconds"] == 31.0
    assert "gen_tokens" in runs["run.Full"] and "run.Full.repeat1" not in runs


def test_the_header_names_both_limits(world):
    head = fl.render_markdown(build(world)).split("## ", 1)[0]
    assert "math 2048" in head and "code 2048" in head and "512" in head


def test_the_cli_takes_the_runs_root_at_512(world):
    assert fl.main(cli_args(world)) == 0
    assert json.loads((world["tmp"] / "level2.json").read_text())["token_limits_512"]["math"] == 512


# ---- the guards the mutation check found without a test of their own --------------------------------------------


def test_a_record_of_another_draw_is_refused(world):
    folder = arm_folder(world["runs"], "P-REAP")
    recs = [record("P-REAP", "math", i, 0, draw=2) for i in IDS["math"]]
    write_records(folder, "math", recs)
    with pytest.raises(fl.Level2Error, match=r"records\.math\.jsonl.*draw 2"):
        build(world)


def test_a_record_file_named_for_another_family_is_refused(world):
    folder = arm_folder(world["runs"], "P-REAP")
    recs = [record("P-REAP", "code", i, 0) for i in IDS["math"]]
    (folder / "records.math.jsonl").write_bytes(b"".join(records.encode_record(r) for r in recs))
    with pytest.raises(records.RecordFileError, match=r"records\.math\.jsonl line 1"):
        build(world)


def test_an_item_file_of_another_family_is_refused(world):
    path = world["items"] / "math.design.json"
    obj = json.loads(path.read_text())
    obj["family"] = "code"
    path.write_text(json.dumps(obj))
    with pytest.raises(fl.Level2Error, match=r"math\.design\.json: role 'design' and family 'code'"):
        build(world)


@pytest.mark.parametrize(
    "over",
    [
        {"end_time": None},
        {"sessions": []},
        {"sessions": [{"start": "2026-11-19T10:00:00+00:00", "end": None, "limit": None}]},
    ],
    ids=["no end time", "no session", "a session without an end"],
)
def test_each_sign_of_an_unfinished_run_is_enough_to_refuse_it(world, over):
    write_meta(arm_folder(world["runs"], "B-zero"), "B-zero", **over)
    with pytest.raises(fl.Level2Error, match=r"B-zero.*not finished"):
        build(world)


def test_the_command_refuses_a_bad_record_line_with_exit_2(world, capsys):
    path = arm_folder(world["runs"], "S1-avg") / "records.math.jsonl"
    path.write_text(path.read_text() + "not json\n")
    assert fl.main(cli_args(world)) == 2
    assert "records.math.jsonl line 5" in capsys.readouterr().err


# ---- A0.24: pooled sign tests, the 75% block, the selection share, memory ---------------------------------------


@pytest.mark.parametrize(
    ("b", "c", "p"),
    [
        (0, 0, 1.0),  # no discordant item
        (5, 0, 2 / 32),  # n = 5: lower tail 1 of 32, twice
        (0, 5, 2 / 32),  # symmetric
        (3, 3, 1.0),  # the two tails overlap: capped at 1
        (5, 1, 14 / 64),  # n = 6: tail 1 + 6 = 7 of 64, twice
        (4, 0, 2 / 16),
        (10, 0, 2 / 1024),
        (2, 8, 2 * (1 + 10 + 45) / 1024),
    ],
)
def test_the_sign_test_is_the_two_sided_exact_binomial_on_the_discordant_items(b, c, p):
    assert fl.sign_test_p(b, c) == pytest.approx(p, abs=1e-12)


def test_the_sign_test_is_exact_for_a_large_number_of_discordant_items():
    assert fl.sign_test_p(125, 125) == 1.0
    assert 0 < fl.sign_test_p(0, 100) < 1e-28


def pooled(summary_: dict, first: str, second: str, block: str = "50") -> dict:
    rows = (summary_ if block == "50" else summary_["rate75"])["pooled"]
    (found,) = [p for p in rows if (p["first"], p["second"]) == (first, second)]
    return found


def test_the_pooled_line_adds_the_four_families_by_hand(world):
    p = pooled(build(world), "B-zero", "P-REAP")
    assert (p["items"], p["both_right"], p["only_first"], p["only_second"], p["both_wrong"]) == (13, 3, 5, 1, 4)
    assert p["difference_points"] == pytest.approx(100 * (5 - 1) / 13)
    assert p["sign_test_p"] == pytest.approx(14 / 64)
    q = pooled(build(world), "S1-avg", "S1-rep")
    assert (q["only_first"], q["only_second"], q["sign_test_p"]) == (0, 4, pytest.approx(2 / 16))


def test_every_pair_has_one_pooled_line_that_equals_the_sum_of_its_families(world):
    s = build(world)
    assert len(s["pooled"]) == len(fl.PAIRS) and len(s["rate75"]["pooled"]) == len(fl.PAIRS_75)
    for p in s["pooled"]:
        rows = [r for r in s["pairs"] if (r["first"], r["second"]) == (p["first"], p["second"])]
        for key in ("both_right", "only_first", "only_second", "both_wrong"):
            assert p[key] == sum(r[key] for r in rows)
        assert p["items"] == 13 and 0 < p["sign_test_p"] <= 1


def test_the_text_labels_the_pooled_lines_as_descriptive_and_not_a_test_of_the_protocol(world):
    text = fl.render_markdown(build(world))
    assert text.count("descriptive, exploratory, not a test of the protocol") == 2  # the 50% and the 75% block
    assert "| B-zero | P-REAP | 13 | +30.8 | 3 | 5 | 1 | 4 | 0.219 |" in text


def test_the_75_block_has_its_own_scores_and_kept_scores_against_the_same_full_run(world):
    b = build(world)["rate75"]
    assert b["rate_percent"] == 75 and b["arms"] == list(ARMS75)
    assert b["scores"]["Full"] == build(world)["scores"]["Full"]
    assert b["scores"]["P-REAP"]["math"]["score"] == 0.0
    assert b["scores"]["B-soup4"]["math"]["score"] == 75.0 and b["scores"]["B-soup4"]["math"]["kept"] == 100.0
    assert b["scores"]["P-REAP"]["classification"]["kept"] == pytest.approx(100 * (100 / 3) / 100)


def test_the_75_block_reads_against_p_reap_at_75_and_not_at_50(world):
    by = {(r["arm"], r["family"]): r for r in build(world)["rate75"]["readings"]}
    assert by[("P-REAP", "math")]["against_full"] == "collapses"
    assert by[("P-REAP", "math")]["against_p_reap"] == "reference"
    assert by[("B-soup4", "math")]["against_p_reap"] == "ahead by a wide margin"
    assert by[("B-soup4", "math")]["difference_vs_p_reap"] == pytest.approx(75.0)
    assert by[("B-soup4", "math")]["against_full"] == "holds"


def test_the_75_block_pairs_and_pooled_lines_by_hand(world):
    s = build(world)
    (math,) = [
        p for p in s["rate75"]["pairs"] if (p["first"], p["second"], p["family"]) == ("B-soup4", "P-REAP", "math")
    ]
    assert (math["both_right"], math["only_first"], math["only_second"], math["both_wrong"]) == (0, 3, 0, 1)
    p = pooled(s, "B-zero", "P-REAP", block="75")
    assert (p["both_right"], p["only_first"], p["only_second"], p["both_wrong"]) == (1, 4, 0, 8)
    assert p["sign_test_p"] == pytest.approx(2 / 16)


def test_the_75_checks_are_read_from_the_files_with_the_r75_suffix(world):
    b = build(world)["rate75"]
    assert set(b["checks"]) == {"P-REAP"} and b["checks"]["P-REAP"]["i7_summary"] == "ok P-REAP"
    (world["logs"] / "i7.P-REAP.r75.json").unlink()
    with pytest.raises(fl.Level2Error, match=r"i7\.P-REAP\.r75\.json"):
        build(world)


def test_a_record_of_rate_50_in_a_75_folder_is_refused(world):
    folder = arm_folder(world["runs"], "B-zero", 75)
    recs = [record("B-zero", "math", i, 0, rate=50) for i in IDS["math"]]
    write_records(folder, "math", recs)
    with pytest.raises(fl.Level2Error, match=r"r75.*records\.math\.jsonl.*rate 50"):
        build(world)


def test_a_missing_75_run_folder_is_refused_with_the_arm(world):
    import shutil

    shutil.rmtree(arm_folder(world["runs"], "B-soup4", 75))
    with pytest.raises(fl.Level2Error, match=r"arm B-soup4: run folder .*r75.*not found"):
        build(world)


def test_the_time_file_of_a_75_run_is_required(world):
    (world["logs"] / "run.B-soup4.r75.time").unlink()
    with pytest.raises(fl.Level2Error, match=r"run\.B-soup4\.r75\.time"):
        build(world)


def test_the_75_runs_must_use_the_same_token_limits_file(world):
    write_meta(arm_folder(world["runs"], "B-zero", 75), "B-zero", rate=75, limits={**LIMITS_MAIN, "sha256": "other"})
    with pytest.raises(fl.Level2Error, match=r"token limits"):
        build(world)


def test_the_75_block_is_in_the_text_with_its_own_tables(world):
    text = fl.render_markdown(build(world))
    assert "## 75% removed (64 experts kept)" in text
    assert "### Scores at 75%" in text and "### Pooled paired differences at 75%" in text
    assert (
        "- reading: B-soup4 at 75%, math: against Full: holds (+0.0); against P-REAP: ahead by a wide margin (+75.0)"
        in text
    )
    assert "- P-REAP at 75%: I7 PASS (ok P-REAP)" in text


def test_without_a_75_block_the_text_has_none(world):
    text = fl.render_markdown(summary(world, arms_75=()))
    assert "75% removed (64 experts kept)" not in text and "at 75%" not in text


def test_the_selection_share_entries_come_from_the_share_file(world):
    s = build(world)["selection_share"]
    assert set(s["stock"]) == {"S1-avg.r50", "S4-avg.r50"}
    assert set(s["redirect"]) == {"B-soup1.r50", "B-soup4.r50", "B-soup4.r75"}
    assert s["stock"]["S1-avg.r50"]["groups"][0]["share_new"] == 0.01
    assert s["redirect"]["B-soup4.r75"]["all_removed"]["share"] == 0.9
    text = fl.render_markdown(build(world))
    assert "## Selection share on the probe (A0.24)" in text and "#### S4-avg.r50" in text
    assert "#### B-soup4.r75" in text and "| all removed | 128 | 90.00% | 0.4000 | 3.000 |" in text
    assert "| 0 | 33 | 1.00% (0.00% to 5.00%) | 0.00100 | 110.0 | 70.00% | 0.2000 | 1.100 |" in text


def test_a_missing_share_entry_is_refused_with_the_file_and_the_entry(world):
    doc = json.loads(world["share"].read_text())
    del doc["redirect"]["B-soup1.r50"]
    world["share"].write_text(json.dumps(doc))
    with pytest.raises(fl.Level2Error, match=r"share\.json: no redirect entry B-soup1\.r50"):
        build(world)
    s = summary(world, arms=("Full", "P-REAP", "B-zero", "B-soup4"))  # B-soup1 not listed: not needed
    assert set(s["selection_share"]["redirect"]) == {"B-soup4.r50", "B-soup4.r75"}


def test_a_missing_stock_share_entry_is_refused_even_when_no_soup_arm_is_listed(world):
    doc = json.loads(world["share"].read_text())
    del doc["stock"]["S4-avg.r50"]
    world["share"].write_text(json.dumps(doc))
    with pytest.raises(fl.Level2Error, match=r"no stock entry S4-avg\.r50"):
        summary(world, arms=("Full", "P-REAP"), arms_75=())


def test_a_missing_share_file_is_refused(world):
    world["share"].unlink()
    with pytest.raises(fl.Level2Error, match=r"share\.json not found"):
        build(world)


def test_the_memory_section_compares_the_smoke_runs_and_the_runs_before_and_after(world):
    m = build(world)["memory"]
    assert m["smoke_before"]["peak_footprint_bytes"] == 25_000_000_000
    assert m["smoke_after"]["peak_footprint_bytes"] == 20_000_000_000
    assert m["smoke_outputs_identical"] is True
    before, after = m["runs_before_change"], m["runs_after_change"]
    assert set(before["names"]) == set(fl.PRE_CHANGE_RUNS)
    assert set(after["names"]) == {"run.B-soup1", "run.B-soup4", "run.P-REAP.r75", "run.B-zero.r75", "run.B-soup4.r75"}
    assert max(before["peak_footprint_bytes"]) == 3_000_000_000 and max(after["peak_footprint_bytes"]) == 3_000_000_000
    assert min(after["peak_footprint_bytes"]) == 1_000_000_000
    text = fl.render_markdown(build(world))
    assert "## Memory (A0.24)" in text
    assert "| 20 items before the change | 70.0 | 23.3 | 0.9 |" in text
    assert "| 20 items after the change | 66.0 | 18.6 | 0.9 |" in text
    assert "identical, `soup_eval same`" in text


def test_a_smoke_check_whose_outputs_differ_is_shown_as_not_a_result(world):
    (world["logs"] / "memtest.same.out").write_text("differ math: 3\n")
    m = build(world)["memory"]
    assert m["smoke_outputs_identical"] is False
    assert "DIFFERENT: this is not a result" in fl.render_markdown(build(world))


@pytest.mark.parametrize("name", ["memtest.before.time", "memtest.after.time", "memtest.same.out"])
def test_the_memory_check_files_are_required(world, name):
    (world["logs"] / name).unlink()
    with pytest.raises(fl.Level2Error, match=name.replace(".", r"\.")):
        build(world)


def test_the_command_with_no_75_arms_writes_no_75_block(world):
    assert fl.main([*cli_args(world), "--arms-75"]) == 0
    assert json.loads((world["tmp"] / "level2.json").read_text())["rate75"] is None


def test_the_peaks_before_and_after_the_change_list_one_value_per_run(world):
    m = build(world)["memory"]
    assert sorted(m["runs_after_change"]["peak_footprint_bytes"]) == [1_000_000_000] * 3 + [3_000_000_000] * 2
    assert sorted(m["runs_before_change"]["peak_footprint_bytes"]) == [2_000_000_000] * 3 + [3_000_000_000] * 5
