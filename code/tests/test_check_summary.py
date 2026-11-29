"""The second check of `level2.json` (`feasibility/level2/check_summary.py`) on the closing round of A0.26.

A synthetic world: record files of the closing arms, a `pairs.json` written by the real step 1 on the tiny model, a
Level 1 file with the same distributions. The summary is written by the command, then checked from the raw files.
The check must find nothing in it, and it must find each fault put into the JSON or into the pairs file."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from test_feas_level2 import cli_args  # noqa: E402
from test_feas_level2_closing import base_world  # noqa: E402, F401
from test_feas_level2_closing import world as closing_world  # noqa: E402, F401
from test_feas_pairs import analyze, level1_like  # noqa: E402

from expert_soup import feas_pairs as fp  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[2] / "measurements" / "feasibility" / "level2" / "check_summary.py"


def load_script():
    spec = importlib.util.spec_from_file_location("check_summary", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_summary = load_script()


STOCK_GROUP = {
    "members": 33.0, "share_new": 0.01, "gate_new": 0.001, "mean_rank_among_kept": 110.0,
    "max_margin_over_8th_kept": -0.5, "share_members": 0.7, "gate_members": 0.2, "slots_members": 1.1,
}  # fmt: skip
REDIRECT_GROUP = {"members": 64.0, "share": 0.8, "gate": 0.3, "slots": 2.5}
REDIRECT_ALL = {"members": 128.0, "share": 0.9, "gate": 0.4, "slots": 3.0}


def write_coherent_share(path: Path) -> None:
    """A share file whose means are those of its 40 layers, which is what the check recomputes."""
    stock = {
        "top_k": 8,
        "layers": [{"layer": i, "groups": [dict(STOCK_GROUP)]} for i in range(40)],
        "mean": {"groups": [{**STOCK_GROUP, "share_new_min": 0.01, "share_new_max": 0.01}]},
    }
    redirect = {
        "top_k": 8,
        "layers": [
            {"layer": i, "groups": [dict(REDIRECT_GROUP)], "all_removed": dict(REDIRECT_ALL)} for i in range(40)
        ],
        "mean": {
            "groups": [{**REDIRECT_GROUP, "share_min": 0.8, "share_max": 0.8}],
            "all_removed": dict(REDIRECT_ALL),
        },
    }
    path.write_text(
        json.dumps(
            {
                "stock": dict.fromkeys(("S1-avg.r50", "S4-avg.r50"), stock),
                "redirect": dict.fromkeys(("B-soup1.r50", "B-soup4.r50", "B-soup4.r75"), redirect),
            }
        )
    )


@pytest.fixture
def written(closing_world, calibrated, tmp_path):  # noqa: F811
    """The summary written by the command from a coherent pairs file, and the files the check reads."""
    world = closing_world
    results = [analyze(calibrated, 0, min_coselected=5), analyze(calibrated, 1, min_coselected=5)]
    level1 = level1_like(calibrated)
    doc = fp.build_document(results, inputs={"draw": 1}, n_keep=4, level1=level1)
    world["pairs"].write_text(fp.dumps(doc))
    write_coherent_share(world["share"])
    world["level1"] = tmp_path / "level1.json"
    world["level1"].write_text(json.dumps({"layers": level1}))
    assert fl_main(world) == 0
    return world


def fl_main(world: dict[str, Path]) -> int:
    from expert_soup import feas_level2 as fl

    return fl.main([*cli_args(world), "--closing", "--pairs", str(world["pairs"])])


def check(world: dict[str, Path], capsys, edit=None, with_files: bool = True):
    out_json = world["tmp"] / "level2.json"
    if edit is not None:
        doc = json.loads(out_json.read_text())
        edit(doc)
        out_json.write_text(json.dumps(doc))
    extra = [world["pairs"], world["level1"]] if with_files else []
    code = check_summary.main(world["runs"], world["runs512"], out_json, world["share"], *extra)
    return code, capsys.readouterr().out


def test_the_check_finds_nothing_in_the_summary_the_command_wrote(written, capsys):
    code, out = check(written, capsys)
    assert code == 0 and "0 mismatch(es)" in out


def checked(text: str) -> int:
    """The number of values the last line of the check says it compared."""
    return int(text.strip().splitlines()[-1].split(" in ")[1].split(" values")[0])


def test_the_check_counts_more_values_with_the_closing_round_than_without(written, capsys):
    _, with_closing = check(written, capsys)
    out_json = written["tmp"] / "level2.json"
    doc = json.loads(out_json.read_text())
    doc["closing"] = None
    out_json.write_text(json.dumps(doc))
    _, without = check(written, capsys, with_files=False)
    assert checked(with_closing) > checked(without) + 100


@pytest.mark.parametrize(
    ("label", "edit"),
    [
        ("stop rule met", lambda d: d["closing"]["stop_rule"].__setitem__("met", True)),
        (
            "stop rule B-soup4-TIES r50 math ahead",
            lambda d: d["closing"]["stop_rule"]["lines"][0].__setitem__("ahead", False),
        ),
        (
            "stop rule B-soup4-align r75 code difference",
            lambda d: d["closing"]["stop_rule"]["lines"][13].__setitem__("difference_points", 1.0),
        ),
        ("stop rule threshold", lambda d: d["closing"]["stop_rule"].__setitem__("threshold_points", 7.0)),
        ("stop rule lines", lambda d: d["closing"]["stop_rule"]["lines"].pop()),
        (
            "closing r50 B-soup4-TIES math correct",
            lambda d: d["closing"]["rates"]["50"]["scores"]["B-soup4-TIES"]["math"].__setitem__("correct", 0),
        ),
        (
            "closing r75 B-soup4-align code kept",
            lambda d: d["closing"]["rates"]["75"]["scores"]["B-soup4-align"]["code"].__setitem__("kept", 1.0),
        ),
        (
            "closing r75 pair B-soup4-TIES B-zero math only_first",
            lambda d: next(
                p
                for p in d["closing"]["rates"]["75"]["pairs"]
                if (p["first"], p["second"], p["family"]) == ("B-soup4-TIES", "B-zero", "math")
            ).__setitem__("only_first", 9),
        ),
        (
            "closing r50 pooled B-soup4-align P-REAP sign test p",
            lambda d: next(
                p
                for p in d["closing"]["rates"]["50"]["pooled"]
                if (p["first"], p["second"]) == ("B-soup4-align", "P-REAP")
            ).__setitem__("sign_test_p", 0.001),
        ),
        ("pairs sha256", lambda d: d["closing"].__setitem__("pairs_sha256", "0" * 64)),
        (
            "step 1 pooled is the pooled of the file",
            lambda d: d["closing"]["step1"]["pooled"]["all"].__setitem__("max", 0.9),
        ),
        ("step 1 settings", lambda d: d["closing"]["step1"]["settings"].__setitem__("top_pairs", 3)),
        (
            "level 1 q50 mean here",
            lambda d: d["closing"]["step1"]["level1_agreement"]["keys"]["q50"].__setitem__(
                "mean_over_layers_here", 0.5
            ),
        ),
    ],
)
def test_the_check_finds_each_fault_put_into_the_summary(written, capsys, label, edit):
    code, out = check(written, capsys, edit)
    assert code == 1 and "MISMATCH" in out and label in out


def test_the_check_finds_a_pairs_file_that_changed_after_the_summary(written, capsys):
    doc = json.loads(written["pairs"].read_text())
    doc["layers"][0]["all"]["max"] += 0.25
    doc["layers"][1]["all"]["ge_0.5"] += 3
    written["pairs"].write_text(json.dumps(doc))
    code, out = check(written, capsys)
    assert code == 1 and "pairs sha256" in out and "pooled all pairs max" in out and "similar pairs, all" in out


def test_the_check_compares_the_pairs_file_with_level_1(written, capsys):
    data = json.loads(written["level1"].read_text())
    data["layers"]["0"]["pairs"]["all"]["q95"] += 0.1
    written["level1"].write_text(json.dumps(data))
    code, out = check(written, capsys)
    assert code == 1 and "level 1 q95 largest difference" in out and "level 1 q95 mean in Level 1" in out


def test_the_check_needs_the_pairs_file_and_the_level_1_file_when_the_summary_has_a_closing_round(written, capsys):
    with pytest.raises(SystemExit, match=r"pairs\.json"):
        check(written, capsys, with_files=False)


def test_the_stop_rule_is_decided_on_exact_fractions_not_on_floats(written, capsys):
    """8 points as a count of items: 4 of 50 and 8 of 100 are exactly 8, and a float round-off must not move them."""
    values = [(100 * (20 + k)) / n - (100 * 20) / n for n, k in ((100, 8), (50, 4))]
    assert values == [8.0, 8.0] and np.isclose(values, 8.0).all()
    assert check_summary.Fraction(100 * 28, 100) - check_summary.Fraction(100 * 20, 100) >= 8


# ---- the stop rule at its boundary, with the family sizes of the design items ---------------------------------------


SIZES = {"math": 100, "code": 50, "short_qa": 50, "classification": 50}


def write_scores(runs: Path, arm: str, rate: int, correct: dict[str, int]) -> None:
    folder = runs / "design" / arm / f"r{rate}" / "D1"
    folder.mkdir(parents=True, exist_ok=True)
    for family, n in SIZES.items():
        rows = [{"item_id": i, "score": 1 if i < correct[family] else 0} for i in range(n)]
        (folder / f"records.{family}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def stop_rule_case(tmp_path: Path, new_correct: dict[str, int], zero_correct: dict[str, int]) -> dict:
    """A stop rule section for one new arm at both rates, with the same scores at 50% and 75%."""
    runs = tmp_path / "runs"
    for rate in (50, 75):
        write_scores(runs, "B-zero", rate, zero_correct)
        write_scores(runs, "B-soup4-TIES", rate, new_correct)
    lines = []
    met = True
    for rate in (50, 75):
        for family, n in SIZES.items():
            diff = 100.0 * new_correct[family] / n - 100.0 * zero_correct[family] / n
            ahead = diff >= 8.0
            met &= not ahead
            lines.append(
                {
                    "arm": "B-soup4-TIES",
                    "rate_percent": rate,
                    "family": family,
                    "difference_points": diff,
                    "ahead": ahead,
                }
            )
    return {
        "arms": ["B-soup4-TIES"],
        "stop_rule": {"threshold_points": 8.0, "reference": "B-zero", "lines": lines, "met": met},
    } | {"runs": runs}


def run_stop_rule(case: dict) -> list[str]:
    problems: list[str] = []

    def same(label: str, got: object, want: object) -> None:
        if got != want and not (isinstance(want, float) and abs(got - want) < 1e-9):
            problems.append(f"{label}: json {got!r}, recomputed {want!r}")

    check_summary.check_stop_rule({k: v for k, v in case.items() if k != "runs"}, case["runs"], same)
    return problems


def test_eight_points_is_ahead_in_every_family_size_and_seven_is_not(tmp_path):
    """8 points is 8 items of 100 or 4 items of 50: exactly 8, so 'ahead'. One item less is not."""
    zero = {"math": 40, "code": 20, "short_qa": 20, "classification": 20}
    exactly = {"math": 48, "code": 24, "short_qa": 24, "classification": 24}
    case = stop_rule_case(tmp_path, exactly, zero)
    assert all(line["ahead"] for line in case["stop_rule"]["lines"]) and not case["stop_rule"]["met"]
    assert run_stop_rule(case) == []


def test_one_item_below_eight_points_is_not_ahead_and_the_rule_is_met(tmp_path):
    zero = {"math": 40, "code": 20, "short_qa": 20, "classification": 20}
    just_below = {"math": 47, "code": 23, "short_qa": 23, "classification": 23}
    case = stop_rule_case(tmp_path, just_below, zero)
    assert not any(line["ahead"] for line in case["stop_rule"]["lines"]) and case["stop_rule"]["met"]
    assert run_stop_rule(case) == []


def test_the_check_disagrees_with_a_json_that_calls_the_boundary_difference_not_ahead(tmp_path):
    zero = {"math": 40, "code": 20, "short_qa": 20, "classification": 20}
    exactly = {"math": 48, "code": 24, "short_qa": 24, "classification": 24}
    case = stop_rule_case(tmp_path, exactly, zero)
    for line in case["stop_rule"]["lines"]:
        line["ahead"] = False  # what a strict "more than 8" would write
    case["stop_rule"]["met"] = True
    problems = run_stop_rule(case)
    assert any("B-soup4-TIES r50 math ahead" in p for p in problems) and any("stop rule met" in p for p in problems)
