"""Tests of tools/item_provenance.py on small synthetic trees. No model, no dataset, no network."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import item_provenance as ip

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
needs_numpy = pytest.mark.skipif(
    not HAVE_NUMPY, reason="RNG replay needs numpy: run with `uvx --with numpy pytest`"
)

# --------------------------------------------------------------------------------------
# fixtures


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def suite_rows(start: int, n: int = 2) -> list[dict]:
    return [
        {"task": t, "i": i, "out": "x", "ref": None}
        for t in ("summarize", "qa", "classify", "rewrite")
        for i in range(start, start + n)
    ]


def build_working(root: Path) -> Path:
    """A miniature moe-segment-routing folder."""
    res = root / "results"
    write_jsonl(res / "gemma_short_n300_k0_s32.jsonl", suite_rows(0, 3))
    write_jsonl(res / "gemma_d300_short_n300_k16_s32.jsonl", suite_rows(300))
    write_jsonl(
        res / "gemma_short_k0_s32.jsonl", suite_rows(0)
    )  # legacy n=100 layout, no _n
    write_jsonl(
        res / "gemma_gsm8k_k0_s32.jsonl", [{"i": i, "ok": True} for i in range(5)]
    )
    write_jsonl(
        res / "qwen36_c2_gsm8k_f0.125_s32.jsonl",
        [{"task": "gsm8k", "i": i, "kl": 0.1} for i in range(3)],
    )
    write_jsonl(
        res / "clsprobe_gemma_k0.jsonl",
        [{"i": i, "ref": "World"} for i in range(300, 303)],
    )
    write_jsonl(
        res / "clsprobe_emotion_qwen36_k0.jsonl",
        [{"i": i, "ref": "joy"} for i in range(3)],
    )
    write_jsonl(
        res / "clsprobe_emotion_qwen36_k0_d600.jsonl",
        [{"i": i, "ref": "joy"} for i in range(3)],
    )
    write_jsonl(
        res / "clsprobe_gemma_k12_stop12_ends_rot_d600.jsonl",
        [{"i": i, "ref": "World"} for i in range(600, 602)],
    )
    write_jsonl(
        res / "sum_xsum_gemma_d0_k0.jsonl",
        [{"task": "summarize", "i": i} for i in range(3)],
    )
    write_jsonl(
        res / "sum_cnn_gemma_d600_k48.jsonl",
        [{"task": "summarize", "i": i} for i in (600, 601)],
    )
    write_jsonl(
        res / "frontier_gemma_k48.jsonl",
        [{"task": "summarize", "i": i} for i in (300, 301)],
    )
    write_jsonl(
        res / "arith_gemma_short_off_k24.jsonl",
        [{"i": i, "ok": True} for i in range(3)],
    )
    write_jsonl(
        res / "arith_gemma_long_off_k24.jsonl", [{"i": i, "ok": True} for i in range(2)]
    )
    write_jsonl(
        res / "gemma_pl_pad_short_n200_k0_s32.jsonl",
        [{"task": "classify", "i": i} for i in range(3)],
    )
    write_jsonl(
        res / "gemma_pl_rep_short_n200_k0_s32.jsonl",
        [{"task": "classify", "i": i} for i in range(3)],
    )
    write_jsonl(
        res / "jury" / "items.jsonl",
        [{"cell": "a", "i": i, "id": n} for n, i in enumerate((300, 301))],
    )
    write_jsonl(
        res / "jury_d" / "items.jsonl",
        [{"cell": "a", "i": i, "id": n} for n, i in enumerate((600, 601))],
    )
    write_jsonl(
        res / "panel_xsum" / "items.jsonl",
        [{"cell": "a", "i": i, "id": i} for i in (0, 1)],
    )
    write_jsonl(
        res / "humanref" / "items.jsonl",
        [
            {"id": 0, "set": "summeval", "i": 3, "src": 1, "human": True},
            {"id": 1, "set": "summeval", "i": 5, "src": 2, "human": False},
            {"id": 2, "set": "xsum", "i": 100_000 + 77, "src": "Gold", "human": True},
        ],
    )
    (res / "human_check").mkdir(parents=True, exist_ok=True)
    (res / "human_check" / "key.json").write_text(
        json.dumps([{"n": 1, "id": 3, "cell": "g", "i": 650}])
    )
    (res / "gemma_short_n300_scores.json").write_text(
        "{}"
    )  # derived, not a record file
    (res / "gemma_short_n300_k0_s32.jsonl.meta.json").write_text("{}")
    write_jsonl(res / "mystery_run.jsonl", [{"i": 1}])
    # router logs and traces
    meta = [
        {"i": j, "kind": "math" if j < 80 else "code" if j < 120 else "open_qa"}
        for j in range(200)
    ]
    write_jsonl(root / "runs" / "gemma" / "meta.jsonl", meta)
    (root / "runs" / "short_trace").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(root / "runs" / "short_trace" / "gemma.npz", "w") as z:
        for name in (
            "summarize:0:ids.npy",
            "rewrite:2:ids.npy",
            "classify:5:ids.npy",
            "qa:1:meta.npy",
        ):
            z.writestr(name, b"")
    # teacher data and training runs
    base = [{"i": i, "task": "summarize", "answer": [1, 2, 3]} for i in (0, 999)]
    base += [{"i": i, "task": "rewrite", "answer": [1, 2, 3]} for i in (1000, 1999)]
    base += [{"i": i, "task": "qa", "answer": [1, 2, 3]} for i in (2000, 2999)]
    base += [{"i": i, "task": "classify", "answer": [1]} for i in (3000, 3999)]
    write_jsonl(root / "distill_data" / "gemma_c3b_teacher.jsonl", base)
    write_jsonl(root / "distill_data" / "nemotron_c3b_teacher.jsonl", base)
    known = [r for r in base if r["task"] != "classify"]
    known += [
        {"i": i, "task": "classify", "answer": [1, 2]}
        for i in (100_000, 100_499, 100_500, 100_999)
    ]
    write_jsonl(root / "distill_data" / "qwen36_c3b_teacher_known.jsonl", known)
    zero = [r for r in base if r["task"] != "classify"]
    zero += [
        {"i": i, "task": "classify", "answer": [1, 2]}
        for i in (100_000, 100_333, 100_334, 100_666, 100_667, 100_999)
    ]
    write_jsonl(root / "distill_data" / "qwen36_c3b_teacher_zero.jsonl", zero)
    dbrand = [r for r in base if r["task"] != "classify"]
    dbrand += [
        {"i": i, "task": "classify", "answer": [1, 2]} for i in (100_000, 100_999)
    ]
    write_jsonl(root / "distill_data" / "qwen36_c3b_teacher_dbrand.jsonl", dbrand)
    mixed = [{"kind": "math", "prompt": [1], "answer": [0] * 10} for _ in range(6)]
    mixed += [{"kind": "code", "prompt": [1], "answer": [0] * 10} for _ in range(3)]
    mixed += [{"kind": "dolly", "prompt": [1], "answer": [0] * 10} for _ in range(4)]
    write_jsonl(root / "distill_data" / "gemma_teacher.jsonl", mixed)
    ck = root / "distill_ckpt"
    write_jsonl(
        ck / "gemma_c3b_k12_s32_mu0.01_ends64_stop" / "train.jsonl",
        [{"step": s} for s in (1, 2, 3)],
    )
    write_jsonl(
        ck
        / "qwen36_c3b_k12_s32_mu0.01_ends64_stop_known_seed2_chunked"
        / "train.jsonl",
        [{"step": 1}],
    )
    write_jsonl(
        ck / "qwen36_c3b_k16_s64_mu0.01" / "train.jsonl", []
    )  # aborted: no step
    # an aborted run whose teacher file exists: it must not mark the file as trained on
    write_jsonl(ck / "nemotron_c3b_k24_s64_mu0.01" / "train.jsonl", [])
    write_jsonl(ck / "gemma_k16_s32_lam0.1" / "train.jsonl", [{"step": 1}])
    return root


def build_released(root: Path, source_style: bool = True) -> Path:
    res = root / "results"
    write_jsonl(res / "gemma_short_n300_k0_s32.jsonl", suite_rows(0, 2))
    write_jsonl(
        res / "jury" / "items.jsonl",
        [
            {
                "cell": "a",
                "i": 300,
                "id": 0,
                "source": {
                    "dataset": "abisee/cnn_dailymail",
                    "split": "test",
                    "index": 300,
                },
            },
            {
                "cell": "a",
                "i": 301,
                "id": 1,
                "source": {
                    "dataset": "abisee/cnn_dailymail",
                    "split": "test",
                    "index": 999,
                },
            },
        ],
    )
    return root


def scan(root: Path, label: str = "working folder"):
    return ip.scan_source(root, label)


def uses(scan_result, dataset: str, role: str) -> set[int]:
    out: set[int] = set()
    for f in scan_result.files:
        out |= f.uses.get((dataset, role), set())
    return out


# --------------------------------------------------------------------------------------
# ranges


def test_to_ranges_sorts_and_merges_adjacent() -> None:
    assert ip.to_ranges([5, 3, 4, 10, 1, 1]) == [[1, 1], [3, 5], [10, 10]]
    assert ip.to_ranges([]) == []


def test_range_count_and_complement() -> None:
    r = ip.to_ranges(range(10)) + ip.to_ranges(range(20, 25))
    assert ip.range_count(r) == 15
    assert ip.complement(r, 30) == [[10, 19], [25, 29]]
    assert ip.complement([], 5) == [[0, 4]]
    assert ip.complement([[0, 4]], 5) == []


def test_format_ranges_is_compact_and_readable() -> None:
    assert ip.format_ranges([[0, 899], [1000, 1899]]) == "0-899, 1000-1899"
    assert ip.format_ranges([[7, 7]]) == "7"
    assert ip.format_ranges([]) == "none"
    many = [[i * 3, i * 3] for i in range(40)]
    assert "40 ids in 40 ranges" in ip.format_ranges(many)


# --------------------------------------------------------------------------------------
# record families


def test_suite_file_maps_each_task_to_its_dataset(tmp_path: Path) -> None:
    s = scan(build_working(tmp_path))
    assert {0, 1, 2} <= uses(s, ip.CNN_TEST, "scored")  # summarize i
    assert {1000, 1001, 1002} <= uses(s, ip.CNN_TEST, "scored")  # rewrite i + 1000
    assert {0, 1, 2} <= uses(s, ip.SQUAD_VAL, "scored")
    assert {0, 1, 2} <= uses(s, ip.AG_TEST, "scored")
    assert {300, 301} <= uses(s, ip.SQUAD_VAL, "scored")  # d300 file


def test_legacy_n100_file_reads_rewrite_from_cnn_row_500(tmp_path: Path) -> None:
    s = scan(build_working(tmp_path))
    legacy = next(f for f in s.files if f.path.endswith("gemma_short_k0_s32.jsonl"))
    assert legacy.family == "short suite, legacy n=100 layout"
    assert {500, 501} <= legacy.uses[(ip.CNN_TEST, "scored")]
    assert 1000 not in legacy.uses[(ip.CNN_TEST, "scored")]
    assert any("500" in n and "1000" in n for n in legacy.notes)


def test_gsm8k_files_and_c2_files_map_to_gsm8k_test(tmp_path: Path) -> None:
    s = scan(build_working(tmp_path))
    assert uses(s, ip.GSM8K_TEST, "scored") == {0, 1, 2, 3, 4}


def test_clsprobe_ag_news_ids_are_absolute_and_emotion_ids_are_windowed(
    tmp_path: Path,
) -> None:
    s = scan(build_working(tmp_path))
    assert {300, 301, 302, 600, 601} <= uses(s, ip.AG_TEST, "scored")
    # emotion: i is relative; no suffix = shuffled rows 0..299, _d600 = rows 300..599
    assert uses(s, ip.EMOTION_TEST, "scored") == {0, 1, 2, 300, 301, 302}
    d600 = next(
        f for f in s.files if f.path.endswith("clsprobe_emotion_qwen36_k0_d600.jsonl")
    )
    assert any("relative" in n for n in d600.notes)


def test_sum_files_frontier_and_xsum(tmp_path: Path) -> None:
    s = scan(build_working(tmp_path))
    assert {600, 601} <= uses(s, ip.CNN_TEST, "scored")
    assert {300, 301} <= uses(s, ip.CNN_TEST, "scored")
    assert uses(s, ip.XSUM_TEST, "scored") == {0, 1, 2}


def test_padded_arms_mark_cnn_fillers_but_repeat_arm_does_not(tmp_path: Path) -> None:
    s = scan(build_working(tmp_path))
    assert uses(s, ip.CNN_TEST, "prompt_filler") == {1000, 1001, 1002}
    rep = next(f for f in s.files if "_pl_rep_" in f.path)
    assert (ip.CNN_TEST, "prompt_filler") not in rep.uses


def test_arithmetic_is_synthetic_and_keyed_by_length(tmp_path: Path) -> None:
    s = scan(build_working(tmp_path))
    assert uses(s, ip.ARITH_SHORT, "scored") == {0, 1, 2}
    assert uses(s, ip.ARITH_LONG, "scored") == {0, 1}


def test_jury_dirs_human_check_and_humanref(tmp_path: Path) -> None:
    s = scan(build_working(tmp_path))
    assert {300, 301, 600, 601, 650} <= uses(s, ip.CNN_TEST, "scored")
    assert {0, 1} <= uses(s, ip.XSUM_TEST, "scored")  # panel_xsum
    assert uses(s, ip.SUMMEVAL, "juror_validation") == {3, 5}
    assert uses(s, ip.XSUM_TEST_BBC, "juror_validation") == {77}


def test_released_jury_items_prefer_source_index_and_flag_disagreement(
    tmp_path: Path,
) -> None:
    s = scan(build_released(tmp_path), "TR 2026-02")
    assert uses(s, ip.CNN_TEST, "scored") >= {300, 999}
    jury = next(f for f in s.files if f.path.endswith("jury/items.jsonl"))
    assert any("source.index" in n for n in jury.notes)


def test_derived_json_logs_and_meta_files_are_not_record_files(tmp_path: Path) -> None:
    s = scan(build_working(tmp_path))
    paths = [f.path for f in s.files]
    assert not any(p.endswith(("_scores.json", ".meta.json")) for p in paths)


def test_unclassified_jsonl_is_reported_not_guessed(tmp_path: Path) -> None:
    s = scan(build_working(tmp_path))
    assert "results/mystery_run.jsonl" in s.unclassified


def test_torn_last_line_and_duplicate_ids_are_handled(tmp_path: Path) -> None:
    p = tmp_path / "results" / "gemma_gsm8k_k0_s32.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text('{"i": 0}\n{"i": 1}\n{"i": 1}\n{"i": 2')  # duplicate 1, torn tail
    f = ip.scan_source(tmp_path, "w").files[0]
    assert f.uses[(ip.GSM8K_TEST, "scored")] == {0, 1}
    assert f.n_records == 3
    assert f.duplicates == 1
    assert f.bad_lines == 1


def test_short_trace_members_are_read_from_the_zip_directory(tmp_path: Path) -> None:
    s = scan(build_working(tmp_path))
    f = next(f for f in s.files if "short_trace" in f.path)
    assert f.uses[(ip.CNN_TEST, "analysis_only")] == {
        0,
        1002,
    }  # summarize 0, rewrite 2 + 1000
    assert f.uses[(ip.AG_TEST, "analysis_only")] == {5}
    assert (
        ip.SQUAD_VAL,
        "analysis_only",
    ) not in f.uses  # a meta member alone is not an item


# --------------------------------------------------------------------------------------
# teacher data and training


def test_base_teacher_file_maps_to_xsum_mrqa_and_dbpedia(tmp_path: Path) -> None:
    s = scan(build_working(tmp_path))
    assert uses(s, ip.XSUM_TRAIN, "teacher_data") >= {0, 999, 1000, 1999}
    assert uses(s, ip.DBPEDIA_TRAIN, "teacher_data") >= {0, 999}
    f = next(f for f in s.files if f.path.endswith("gemma_c3b_teacher.jsonl"))
    assert (
        f.counts_only[(ip.MRQA_TRAIN, "teacher_data")] == 2
    )  # ids cannot be recovered


def test_recipe_teacher_files_map_classify_rows_to_their_sources(
    tmp_path: Path,
) -> None:
    s = scan(build_working(tmp_path))
    by = {Path(f.path).name: f for f in s.files}
    known = by["qwen36_c3b_teacher_known.jsonl"].uses
    assert known[(ip.AG_TRAIN, "teacher_data")] == {0, 499}
    zero = by["qwen36_c3b_teacher_zero.jsonl"]
    assert zero.uses[(ip.AMAZON_TRAIN, "teacher_data")] == {0, 332}
    assert (
        zero.counts_only[(ip.NEWSGROUPS_TRAIN, "teacher_data")] == 2
    )  # rows 100_334 and 100_666; ids unrecoverable
    assert by["qwen36_c3b_teacher_dbrand.jsonl"].uses[
        (ip.DBPEDIA_TRAIN, "teacher_data")
    ] >= {0, 999}


def test_trained_on_needs_a_training_run_with_a_step(tmp_path: Path) -> None:
    s = scan(build_working(tmp_path))
    by = {Path(f.path).name: f for f in s.files}
    assert (ip.XSUM_TRAIN, "trained_on") in by["gemma_c3b_teacher.jsonl"].uses
    assert (ip.XSUM_TRAIN, "trained_on") not in by[
        "nemotron_c3b_teacher.jsonl"
    ].uses  # no run for it
    assert (ip.AG_TRAIN, "trained_on") in by["qwen36_c3b_teacher_known.jsonl"].uses
    assert (ip.NEWSGROUPS_TRAIN, "trained_on") not in by[
        "qwen36_c3b_teacher_zero.jsonl"
    ].counts_only  # no run folder
    assert (
        by["qwen36_c3b_teacher_known.jsonl"].counts_only.get(
            (ip.MRQA_TRAIN, "trained_on")
        )
        == 2
    )


def test_checkpoint_names_are_parsed_into_model_recipe_seed(tmp_path: Path) -> None:
    c = ip.parse_checkpoint_name(
        "qwen36_c3b_k12_s32_mu0.01_ends64_stop_known_seed2_chunked"
    )
    assert (c.model, c.recipe, c.seed, c.stop, c.teacher) == (
        "qwen36",
        "known",
        2,
        True,
        "qwen36_c3b_teacher_known.jsonl",
    )
    c = ip.parse_checkpoint_name("gemma_c3b_k16_s64_mu0.01")
    assert (c.recipe, c.seed, c.stop, c.teacher) == (
        "",
        0,
        False,
        "gemma_c3b_teacher.jsonl",
    )
    c = ip.parse_checkpoint_name("gemma_k16_s32_lam0.1")
    assert (c.kind, c.teacher) == ("distill", "gemma_teacher.jsonl")
    assert ip.parse_checkpoint_name("something_else") is None


def test_training_runs_are_listed_with_steps_and_rows(tmp_path: Path) -> None:
    s = scan(build_working(tmp_path))
    runs = {r["name"]: r for r in s.training_runs}
    assert runs["gemma_c3b_k12_s32_mu0.01_ends64_stop"]["steps"] == 3
    assert runs["gemma_c3b_k12_s32_mu0.01_ends64_stop"]["rows_used"] == 24
    assert runs["qwen36_c3b_k16_s64_mu0.01"]["steps"] == 0
    # expected steps come from the teacher file: 8 rows at accumulation 8 is 1 step, not the 3 that were logged
    assert runs["gemma_c3b_k12_s32_mu0.01_ends64_stop"]["expected_steps"] == 1
    assert runs["gemma_c3b_k12_s32_mu0.01_ends64_stop"]["steps_match"] is False
    known = runs["qwen36_c3b_k12_s32_mu0.01_ends64_stop_known_seed2_chunked"]
    assert known["expected_steps"] == 1 and known["steps_match"] is True


# --------------------------------------------------------------------------------------
# replay (needs numpy)


@needs_numpy
def test_shuffle_native_rows_matches_numpy_permutation() -> None:
    import numpy as np

    perm = np.random.default_rng(0).permutation(50)
    assert ip.shuffle_native_rows(0, 50, [0, 1, 7]) == [
        int(perm[0]),
        int(perm[1]),
        int(perm[7]),
    ]


@needs_numpy
def test_replay_router_log_follows_the_sequential_draws_of_one_generator() -> None:
    import numpy as np

    got = ip.replay_router_log(counts=(5, 3, 4), sizes=(100, 20, 60), seed=0)
    rng = np.random.default_rng(0)
    assert got["gsm8k_train"] == [int(x) for x in rng.choice(100, 5, replace=False)]
    assert got["humaneval_test"] == [int(x) for x in rng.choice(20, 3, replace=False)]
    assert got["dolly_routerlog"] == [int(x) for x in rng.choice(60, 4, replace=False)]
    assert len(set(got["gsm8k_train"])) == 5


@needs_numpy
def test_replay_distill_skips_held_gsm8k_ids_and_bounds_dolly() -> None:
    import numpy as np

    perm = np.random.default_rng(1).permutation(30)
    held = {
        int(perm[0]),
        int(perm[1]),
        int(perm[2]),
    }  # the first draws are the held ones: they must be skipped
    got = ip.replay_distill(
        n_gsm=10,
        n_code=3,
        n_dolly=5,
        held_gsm=held,
        sizes=(30, 12, 40),
        seed=1,
        n_held_dolly=2,
    )
    assert got["gsm8k_train"].ids == [int(x) for x in perm[3:13]]
    assert got["gsm8k_train"].exact
    assert len(got["mbpp_all"].ids) == 3 and got["mbpp_all"].exact
    assert (
        len(got["dolly_distill"].ids) == 7 and not got["dolly_distill"].exact
    )  # n_dolly + n_held_dolly


@needs_numpy
def test_router_log_meta_becomes_calibration_ids_and_distill_teacher_uses_replay(
    tmp_path: Path,
) -> None:
    s = scan(build_working(tmp_path))
    cal = uses(s, ip.GSM8K_TRAIN, "calibration")
    assert len(cal) == 80 and max(cal) < 7473
    assert len(uses(s, ip.HUMANEVAL_TEST, "calibration")) == 40
    assert len(uses(s, ip.DOLLY_ROUTERLOG, "calibration")) == 80
    # distill teacher: 6 math rows, 3 code rows; the held router-log ids are excluded from the math ids
    teach = uses(s, ip.GSM8K_TRAIN, "teacher_data")
    assert len(teach) == 6 and teach.isdisjoint(cal)
    assert len(uses(s, ip.MBPP_ALL, "teacher_data")) == 3
    assert (ip.GSM8K_TRAIN, "trained_on") in next(
        f for f in s.files if f.path.endswith("gemma_teacher.jsonl")
    ).uses


# --------------------------------------------------------------------------------------
# report


def make_report(tmp_path: Path) -> dict:
    scans = {
        ip.SRC_WORKING: scan(build_working(tmp_path / "w"), ip.SRC_WORKING),
        ip.SRC_R2: scan(build_released(tmp_path / "r2"), ip.SRC_R2),
    }
    return ip.build_report(scans, numpy_ok=HAVE_NUMPY)


def test_report_gives_scored_touched_and_clean_ranges(tmp_path: Path) -> None:
    r = make_report(tmp_path)
    cnn = r["datasets"][ip.CNN_TEST]
    assert cnn["total"] == 11490
    scored = cnn["roles"]["scored"]["ranges"]
    assert ip.expand(scored) >= {0, 1, 2, 1000, 1001, 1002}
    clean = cnn["clean"]["ranges"]
    assert clean[0][0] == 3 and clean[-1][1] == 11489
    touched = ip.expand(cnn["touched"]["ranges"])
    assert touched.isdisjoint(ip.expand(clean))
    assert cnn["clean"]["count"] + cnn["touched"]["count"] == 11490


def test_report_attributes_ids_to_each_source_and_lists_files(tmp_path: Path) -> None:
    r = make_report(tmp_path)
    by = r["datasets"][ip.CNN_TEST]["roles"]["scored"]["by_source"]
    assert by[ip.SRC_R2]["count"] < by[ip.SRC_WORKING]["count"]
    assert 999 in {i for lo, hi in by[ip.SRC_R2]["ranges"] for i in range(lo, hi + 1)}
    fam = r["datasets"][ip.CNN_TEST]["roles"]["scored"]["families"]
    assert any(v["files"] >= 1 for v in fam.values())
    assert any(f["path"].endswith("gemma_short_n300_k0_s32.jsonl") for f in r["files"])


@needs_numpy
def test_report_native_rows_for_shuffled_datasets(tmp_path: Path) -> None:
    import numpy as np

    r = make_report(tmp_path)
    sq = r["datasets"][ip.SQUAD_VAL]
    perm = np.random.default_rng(0).permutation(10570)
    native = {
        i
        for lo, hi in sq["roles"]["scored"]["native_ranges"]
        for i in range(lo, hi + 1)
    }
    assert native == {int(perm[p]) for p in (0, 1, 2, 300, 301)}
    assert sq["clean"]["native_count"] == 10570 - 5


@needs_numpy
def test_report_marks_inexact_sets(tmp_path: Path) -> None:
    r = make_report(tmp_path)
    assert r["datasets"][ip.DOLLY_DISTILL]["roles"]["teacher_data"]["exact"] is False
    assert r["datasets"][ip.XSUM_TRAIN]["roles"]["teacher_data"]["exact"] is True
    assert r["datasets"][ip.MRQA_TRAIN]["roles"]["teacher_data"]["count_only"] == 2


def test_declared_roles_are_checked_against_records(tmp_path: Path) -> None:
    r = make_report(tmp_path)
    assert r["declared_roles"], "the documented roles must be listed"
    # the fixture holds only a few ids, so the documented development range is not fully scored
    dev = next(
        d for d in r["declared_roles"] if d["dataset"] == ip.CNN_TEST and d["lo"] == 0
    )
    assert (
        dev["role"] == "selection" and dev["consistent"] is False and dev["missing"] > 0
    )
    assert dev["citation"]


def test_scan_with_replay_off_notes_that_calibration_ids_were_not_computed(
    tmp_path: Path,
) -> None:
    s = ip.scan_source(build_working(tmp_path), "w", replay=False)
    meta = next(f for f in s.files if f.path == "runs/gemma/meta.jsonl")
    assert not meta.uses and any("replay" in n for n in meta.notes)
    assert meta.counts_only[(ip.GSM8K_TRAIN, "calibration")] == 80


def test_report_without_numpy_still_reports_positions(tmp_path: Path) -> None:
    scans = {ip.SRC_WORKING: scan(build_working(tmp_path), ip.SRC_WORKING)}
    r = ip.build_report(scans, numpy_ok=False)
    assert "native_ranges" not in r["datasets"][ip.SQUAD_VAL]["roles"]["scored"]
    assert r["numpy"] is None


def test_released_training_logs_attribute_runs_and_teacher_data_to_that_report(
    tmp_path: Path,
) -> None:
    name = "qwen36_c3b_k12_s32_mu0.01_ends64_stop_known_seed2_chunked"
    r3 = tmp_path / "r3"
    write_jsonl(
        r3 / "results" / "training" / name / "train.jsonl", [{"step": 1}, {"step": 2}]
    )
    scans = {
        ip.SRC_WORKING: scan(build_working(tmp_path / "w"), ip.SRC_WORKING),
        ip.SRC_R3: scan(r3, ip.SRC_R3),
    }
    rep = ip.build_report(scans, numpy_ok=False)
    run = next(r for r in rep["training_runs"] if r["name"] == name)
    assert run["sources"] == [ip.SRC_WORKING, ip.SRC_R3]
    assert (
        run["steps_agree_across_folders"] is False
    )  # 1 step in the working fixture, 2 in the release
    ag = rep["datasets"][ip.AG_TRAIN]["roles"]["teacher_data"]
    assert ag["reports"] == [ip.SRC_WORKING, ip.SRC_R3]
    zero = rep["datasets"][ip.AMAZON_TRAIN]["roles"]["teacher_data"]
    assert ip.SRC_R3 not in zero["reports"]  # the zero recipe has no run in the release


def test_clean_is_unknown_without_ids_and_bounded_when_a_bound_is_known(
    tmp_path: Path,
) -> None:
    rep = make_report(tmp_path)
    mrqa = rep["datasets"][ip.MRQA_TRAIN]
    assert "clean" not in mrqa and "clean_unknown" in mrqa
    ng = rep["datasets"][ip.NEWSGROUPS_TRAIN]
    assert ng["clean"]["ranges"][0][0] == 347
    assert "touched_bound" in ng


def test_calibration_role_carries_the_documented_report(tmp_path: Path) -> None:
    rep = make_report(tmp_path)
    cal = (
        rep["datasets"][ip.HUMANEVAL_TEST]["roles"]["calibration"]
        if HAVE_NUMPY
        else None
    )
    if cal is not None:
        assert ip.SRC_R2 in cal["reports_documented"]


# --------------------------------------------------------------------------------------
# markdown and command line


def test_markdown_has_the_requested_sections_and_one_row_per_dataset(
    tmp_path: Path,
) -> None:
    md = ip.render_markdown(make_report(tmp_path))
    for heading in (
        "## Summary",
        "## Clean ranges",
        "## How items are identified",
        "## Could not determine",
    ):
        assert heading in md
    assert md.count("| abisee/cnn_dailymail") >= 1
    assert (
        "mystery_run.jsonl" in md
    )  # unclassified files are listed under "Could not determine"
    assert "—" not in md and "…" not in md  # house register: no em dash, no ellipsis


def test_markdown_tables_keep_one_column_count_per_table(tmp_path: Path) -> None:
    lines = ip.render_markdown(make_report(tmp_path)).splitlines()
    tables: list[list[str]] = []
    for line in lines:
        if line.startswith("|"):
            if not tables or tables[-1][-1] is None:
                tables.append([])
            tables[-1].append(line)
        elif tables and tables[-1]:
            tables[-1].append(None)  # type: ignore[arg-type]
    assert tables
    for t in tables:
        rows = [r for r in t if r]
        widths = {r.count("|") for r in rows}
        assert len(widths) == 1, rows[:3]


def test_cli_writes_json_and_markdown_and_tolerates_a_missing_third_folder(
    tmp_path: Path,
) -> None:
    w, r2 = build_working(tmp_path / "w"), build_released(tmp_path / "r2")
    out_md, out_json = tmp_path / "out" / "p.md", tmp_path / "out" / "p.json"
    rc = ip.main(
        [
            "--segment-routing", str(w),
            "--short-lists", str(r2),
            "--router-delta", str(tmp_path / "does-not-exist"),
            "--out-md", str(out_md),
            "--out-json", str(out_json),
        ]
    )  # fmt: skip
    assert rc == 0
    data = json.loads(out_json.read_text())
    assert data["sources"][ip.SRC_R3]["found"] is False
    assert ip.CNN_TEST in data["datasets"]
    assert out_md.read_text().startswith("# ")


def test_source_folders_are_never_modified(tmp_path: Path) -> None:
    w = build_working(tmp_path / "w")
    before = sorted(
        (p.relative_to(w).as_posix(), p.stat().st_mtime_ns, p.stat().st_size)
        for p in w.rglob("*")
        if p.is_file()
    )
    ip.main(
        [
            "--segment-routing",
            str(w),
            "--out-md",
            str(tmp_path / "a.md"),
            "--out-json",
            str(tmp_path / "a.json"),
        ]
    )
    after = sorted(
        (p.relative_to(w).as_posix(), p.stat().st_mtime_ns, p.stat().st_size)
        for p in w.rglob("*")
        if p.is_file()
    )
    assert before == after


def test_tool_source_has_no_hard_coded_user_path() -> None:
    src = Path(ip.__file__).read_text()
    assert not re.search(r"/Users/[A-Za-z]", src)
