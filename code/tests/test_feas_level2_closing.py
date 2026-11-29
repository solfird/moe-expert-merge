"""The closing-round section of the Level 2 summary (A0.26): B-soup4-TIES and B-soup4-align at 50% and 75% removed,
next to Full, P-REAP, B-zero and B-soup4; the paired differences; the step 1 table; the stop rule.

Synthetic record files only (13 design items), no model, no network. Every figure of the section is checked against a
count done by hand in this file."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_feas_level2 import (
    ARMS,
    ARMS75,
    FAMILIES,
    LIMITS_MAIN,
    SCORES,
    SCORES75,
    cli_args,
    write_arm,
    write_meta,
    write_time,
)
from test_feas_level2 import world as base_world  # noqa: F401  (the fixture of the Level 2 tests, under its own name)

from expert_soup import feas_level2 as fl

NEW = ("B-soup4-TIES", "B-soup4-align")

# right (1) or wrong (0) per item in the order of IDS (4 math, 3 code, 3 short_qa, 3 classification)
CLOSING_SCORES = {
    ("B-soup4-TIES", 50): {
        "math": [1, 1, 1, 1], "code": [1, 0, 0], "short_qa": [0, 0, 1], "classification": [1, 1, 1],
    },
    ("B-soup4-align", 50): {
        "math": [1, 1, 0, 0], "code": [1, 1, 0], "short_qa": [1, 0, 1], "classification": [1, 1, 0],
    },
    ("B-soup4-TIES", 75): {
        "math": [1, 0, 0, 0], "code": [1, 0, 0], "short_qa": [0, 0, 1], "classification": [1, 1, 0],
    },
    ("B-soup4-align", 75): {
        "math": [0, 0, 0, 0], "code": [1, 1, 1], "short_qa": [0, 0, 1], "classification": [1, 1, 0],
    },
}  # fmt: skip


def level_scores(arm: str, rate: int) -> dict[str, list[int]]:
    return SCORES[arm] if rate == 50 else SCORES75[arm]


def pairs_doc() -> dict:
    """What `expert_soup.feas_pairs` writes, with the keys the summary reads."""
    member = {"expert": 3, "frequency_rank": 12, "calibration_selections": 40, "reap_at_50": "removed"}
    row = {
        "layer": 7, "first": 3, "second": 9, "cosine": 0.1234, "probe_coselected_tokens": 31,
        "calibration_coselected_tokens": 410, "members": [member, {**member, "expert": 9, "reap_at_50": "kept"}],
    }  # fmt: skip
    summary = {"n": 1305600, "max": 0.2468, "p99": 0.03, "p99_9": 0.05, "ge_0.1": 5, "ge_0.2": 1, "ge_0.5": 0}
    return {
        "settings": {"experts": 256, "pairs_per_layer": 32640, "probe_tokens": 2048, "min_coselected_tokens": 20},
        "inputs": {"calibration_meta_sha256": "a" * 64},
        "pooled": {
            "layers": 40,
            "pairs": 1305600,
            "all": summary,
            "coselected": {"eligible_pairs": 900, **{**summary, "n": 900, "max": 0.31, "ge_0.5": 0}},
            "similar_pairs": {"all": 0, "coselected": 0},
            "layers_with_a_similar_pair": {"all": 0, "coselected": 0},
            "top_pairs": [row, {**row, "layer": 8, "cosine": 0.1}],
            "coselected_top_pairs": [{**row, "cosine": 0.31, "cosine_all_tokens": 0.12}],
        },
        "level1_agreement": {
            "layers": 40,
            "keys": {
                k: {
                    "max_abs_difference": 1e-9,
                    "mean_over_layers_here": 0.003,
                    "mean_over_layers_level_1": 0.003,
                    "mean_over_layers_here_3_decimals": "0.003",
                    "mean_over_layers_level_1_3_decimals": "0.003",
                }
                for k in ("q05", "q25", "q50", "q75", "q95", "mean")
            },
        },
    }


def write_closing(world: dict[str, Path], scores: dict | None = None) -> dict[str, Path]:
    for (arm, rate), arm_scores in (scores or CLOSING_SCORES).items():
        folder = write_arm(world["runs"], arm, arm_scores, rate=rate)
        write_meta(folder, arm, rate=rate, limits=LIMITS_MAIN)
        write_time(world["logs"] / (f"run.{arm}.time" if rate == 50 else f"run.{arm}.r75.time"), real="25,00")
    world["pairs"] = world["tmp"] / "pairs.json"
    world["pairs"].write_text(json.dumps(pairs_doc()))
    return world


@pytest.fixture
def world(base_world):  # noqa: F811
    return write_closing(base_world)


def closing(world: dict[str, Path], **over: object) -> dict:
    kwargs: dict = {
        "runs_512": world["runs512"], "share": world["share"], "arms": ARMS, "arms_75": ARMS75,
        "closing": True, "pairs": world["pairs"],
    }  # fmt: skip
    kwargs.update(over)
    return fl.build_summary(world["runs"], world["items"], world["logs"], world["cal"], **kwargs)


def points(scores: list[int]) -> float:
    return 100.0 * sum(scores) / len(scores)


# ---- the constants of A0.26 --------------------------------------------------------------------------------------


def test_the_stop_rule_constants_are_those_of_a0_26():
    assert fl.CLOSING_ARMS == NEW and fl.STOP_RULE_POINTS == 8.0 and fl.STOP_REFERENCE == "B-zero"
    assert fl.CLOSING_REFERENCES == ("B-zero", "B-soup4", "P-REAP")


@pytest.mark.parametrize(
    ("score", "reference", "ahead"),
    [(60.0, 52.0, True), (59.99, 52.0, False), (52.0, 52.0, False), (100.0, 0.0, True), (51.0, 60.0, False)],
)
def test_ahead_of_the_reference_means_at_least_8_points_of_the_family_score(score, reference, ahead):
    assert fl.ahead_by_the_stop_rule(score, reference) is ahead


def test_8_points_of_each_family_is_exactly_8_when_the_score_is_a_share_of_the_items():
    for n, k in ((100, 8), (50, 4)):  # the family sizes of the design items, and 8 points as a count of items
        assert 100.0 * (20 + k) / n - 100.0 * 20 / n == fl.STOP_RULE_POINTS
        assert fl.ahead_by_the_stop_rule(100.0 * (20 + k) / n, 100.0 * 20 / n)


# ---- scores ------------------------------------------------------------------------------------------------------


def test_the_scores_of_the_two_new_arms_are_shares_of_correct_items_at_each_rate(world):
    s = closing(world)
    c = s["closing"]
    for rate in (50, 75):
        scores = c["rates"][str(rate)]["scores"]
        assert list(scores) == ["Full", "P-REAP", "B-zero", "B-soup4", *NEW]
        for arm in NEW:
            for f in FAMILIES:
                cell = scores[arm][f]
                assert cell["score"] == points(CLOSING_SCORES[(arm, rate)][f])
                assert cell["correct"] == sum(CLOSING_SCORES[(arm, rate)][f]) and cell["n"] == len(
                    CLOSING_SCORES[(arm, rate)][f]
                )
                full = scores["Full"][f]["score"]
                assert cell["kept"] == pytest.approx(100.0 * cell["score"] / full)
        for arm in ("Full", "P-REAP", "B-zero", "B-soup4"):  # the reference arms are the ones of the earlier blocks
            assert scores[arm] == (s["scores"] if rate == 50 else s["rate75"]["scores"])[arm]


def test_format_counts_of_the_new_arms_are_counted_like_the_others(world):
    special = {("code", 1): {"flags": {"cut": True}}, ("math", 5): {"flags": {"unparseable": True}}}
    folder = write_arm(world["runs"], "B-soup4-TIES", CLOSING_SCORES[("B-soup4-TIES", 50)], special, rate=50)
    write_meta(folder, "B-soup4-TIES", rate=50, limits=LIMITS_MAIN)
    cell = closing(world)["closing"]["rates"]["50"]["scores"]["B-soup4-TIES"]
    assert cell["code"]["format"]["cut"] == 1 and cell["code"]["cut_or_repeat"] == 1
    assert cell["code"]["cut_or_repeat_correct"] == 1 and cell["math"]["format"]["unparseable"] == 1


# ---- paired differences ------------------------------------------------------------------------------------------


def by_hand(first: list[int], second: list[int]) -> tuple[int, int, int, int]:
    return (
        sum(a and b for a, b in zip(first, second, strict=True)),
        sum(a and not b for a, b in zip(first, second, strict=True)),
        sum(b and not a for a, b in zip(first, second, strict=True)),
        sum(not a and not b for a, b in zip(first, second, strict=True)),
    )


def test_each_new_arm_is_paired_with_b_zero_b_soup4_and_p_reap_at_the_same_rate_in_each_family(world):
    c = closing(world)["closing"]
    for rate in (50, 75):
        block = c["rates"][str(rate)]
        got = {(p["first"], p["second"], p["family"]): p for p in block["pairs"]}
        assert len(got) == len(NEW) * 3 * len(FAMILIES) == len(block["pairs"])
        for arm in NEW:
            for ref in fl.CLOSING_REFERENCES:
                for f in FAMILIES:
                    p = got[(arm, ref, f)]
                    first = CLOSING_SCORES[(arm, rate)][f]
                    second = level_scores(ref, rate)[f]
                    want = by_hand(first, second)
                    assert (p["both_right"], p["only_first"], p["only_second"], p["both_wrong"]) == want
                    assert p["difference_points"] == pytest.approx(points(first) - points(second))


def test_the_pooled_lines_add_the_four_families_and_carry_the_sign_test(world):
    c = closing(world)["closing"]
    for rate in (50, 75):
        pooled = {(p["first"], p["second"]): p for p in c["rates"][str(rate)]["pooled"]}
        assert len(pooled) == 6
        for arm in NEW:
            for ref in fl.CLOSING_REFERENCES:
                total = [0, 0, 0, 0]
                for f in FAMILIES:
                    cells = by_hand(CLOSING_SCORES[(arm, rate)][f], level_scores(ref, rate)[f])
                    total = [t + x for t, x in zip(total, cells, strict=True)]
                p = pooled[(arm, ref)]
                assert (p["both_right"], p["only_first"], p["only_second"], p["both_wrong"]) == tuple(total)
                assert p["items"] == 13 and p["difference_points"] == pytest.approx(100 * (total[1] - total[2]) / 13)
                assert 0 < p["sign_test_p"] <= 1


# ---- the stop rule -----------------------------------------------------------------------------------------------


def test_one_stop_rule_line_per_arm_rate_and_family_with_the_signed_difference(world):
    lines = closing(world)["closing"]["stop_rule"]["lines"]
    assert len(lines) == len(NEW) * 2 * len(FAMILIES)
    assert [(ln["arm"], ln["rate_percent"], ln["family"]) for ln in lines] == [
        (arm, rate, f) for rate in (50, 75) for arm in NEW for f in FAMILIES
    ]
    for ln in lines:
        zero = level_scores("B-zero", ln["rate_percent"])[ln["family"]]
        own = CLOSING_SCORES[(ln["arm"], ln["rate_percent"])][ln["family"]]
        assert ln["reference"] == "B-zero"
        assert ln["difference_points"] == pytest.approx(points(own) - points(zero))
        assert ln["ahead"] is (points(own) - points(zero) >= 8.0)


def test_the_stop_rule_is_not_met_when_one_arm_is_ahead_by_8_points_or_more_in_a_family(world):
    rule = closing(world)["closing"]["stop_rule"]
    ahead = [(ln["arm"], ln["rate_percent"], ln["family"]) for ln in rule["lines"] if ln["ahead"]]
    assert ahead == [("B-soup4-TIES", 50, "math"), ("B-soup4-align", 50, "code"), ("B-soup4-align", 75, "code")]
    assert rule["met"] is False and rule["threshold_points"] == 8.0


def test_the_stop_rule_is_met_when_neither_arm_is_ahead_in_any_family_at_any_rate(world):
    same = {(arm, rate): SCORES["B-zero"] if rate == 50 else SCORES75["B-zero"] for arm in NEW for rate in (50, 75)}
    write_closing(world, same)
    rule = closing(world)["closing"]["stop_rule"]
    assert rule["met"] is True and not any(ln["ahead"] for ln in rule["lines"])
    assert all(ln["difference_points"] == 0.0 for ln in rule["lines"])


def test_a_difference_of_just_under_8_points_does_not_count_and_the_comparison_is_per_rate(world):
    """B-soup4-TIES is far ahead of B-zero at 50% in math: that counts at 50% and says nothing about 75%."""
    rule = closing(world)["closing"]["stop_rule"]
    (math50,) = [x for x in rule["lines"] if (x["arm"], x["rate_percent"], x["family"]) == ("B-soup4-TIES", 50, "math")]
    (math75,) = [x for x in rule["lines"] if (x["arm"], x["rate_percent"], x["family"]) == ("B-soup4-TIES", 75, "math")]
    assert math50["ahead"] and math50["difference_points"] == pytest.approx(50.0)
    assert not math75["ahead"] and math75["difference_points"] == 0.0


# ---- the text ----------------------------------------------------------------------------------------------------


def section(text: str) -> str:
    head = "## Closing round (A0.26)"
    start = text.index(head)
    rest = text[start + len(head) :]
    end = rest.find("\n## ")
    return text[start : start + len(head) + (len(rest) if end < 0 else end)]


def test_the_text_has_the_closing_section_with_one_stop_rule_line_per_arm_rate_and_family(world):
    text = fl.render_markdown(closing(world))
    body = section(text)
    lines = [ln for ln in body.splitlines() if ln.startswith("- stop rule, ")]
    assert len(lines) == 16
    assert "- stop rule, B-soup4-TIES, 50% removed, math: ahead of B-zero by 8 points or more: yes (+50.0)" in lines
    assert "- stop rule, B-soup4-TIES, 50% removed, code: ahead of B-zero by 8 points or more: no (+0.0)" in lines
    assert "- stop rule, B-soup4-align, 75% removed, code: ahead of B-zero by 8 points or more: yes (+66.7)" in lines
    assert (
        "- stop rule, B-soup4-align, 50% removed, classification: ahead of B-zero by 8 points or more: no (-33.3)"
        in lines
    )
    for line in lines:
        assert " by 8 points or more: yes (" in line or " by 8 points or more: no (" in line


def test_the_last_line_of_the_section_is_the_stop_rule(world):
    body = section(fl.render_markdown(closing(world)))
    assert body.rstrip("\n").splitlines()[-1] == "stop rule: not met"
    same = {(arm, rate): SCORES["B-zero"] if rate == 50 else SCORES75["B-zero"] for arm in NEW for rate in (50, 75)}
    write_closing(world, same)
    body = section(fl.render_markdown(closing(world)))
    assert body.rstrip("\n").splitlines()[-1] == "stop rule: met"
    assert sum(ln.startswith("stop rule:") for ln in body.splitlines()) == 1


def test_the_section_states_when_the_rule_is_met_without_interpreting(world):
    body = section(fl.render_markdown(closing(world)))
    assert "neither new arm is ahead of B-zero at the same rate by 8 points or more in at least one family" in body
    assert "the look ends" in body and "rebuilt from a second calibration draw" in body


def test_the_text_has_the_score_tables_the_format_table_and_the_paired_tables_of_the_section(world):
    s = closing(world)
    body = section(fl.render_markdown(s))
    for title in (
        "### Scores at 50% removed",
        "### Scores at 75% removed",
        "### Items, format failures, cut or repeated answers",
        "### Paired item-level differences",
        "### Pooled paired differences",
        "### Step 1: do similar experts exist?",
        "### Stop rule",
    ):
        assert title in body
    assert "| B-soup4-TIES | 100.0 (133.3) |" in body  # math 4 of 4 against Full's 3 of 4
    assert body.count("| B-soup4-align | math |") == 2  # the format table: one row per rate and family
    for arm in NEW:
        for ref in fl.CLOSING_REFERENCES:
            assert f"| {arm} | {ref} |" in body


def test_the_step_1_table_shows_the_pooled_numbers_of_the_pairs_file(world):
    body = section(fl.render_markdown(closing(world)))
    assert "| all pairs, pooled | 1305600 | 0.2468 | 0.0300 | 0.0500 | 5 | 1 | 0 |" in body
    assert "| co-selected pairs, pooled (at least 20 tokens) | 900 | 0.3100 |" in body
    assert "similar pairs (cosine at or above 0.5): 0 of 1305600 pairs on all probe tokens" in body
    assert "| 1 | 7 | 3, 9 | 0.1234 | 12 (removed) | 12 (kept) |" in body
    assert "| q50 | 1.000e-09 | 0.003 | 0.003 |" in body


def test_the_json_keeps_the_hash_of_the_pairs_file_and_its_step_1_values(world):
    c = closing(world)["closing"]
    import hashlib

    assert c["pairs_sha256"] == hashlib.sha256(world["pairs"].read_bytes()).hexdigest()
    assert c["step1"]["pooled"]["all"]["max"] == 0.2468 and c["step1"]["level1_agreement"]["layers"] == 40


def test_the_text_has_no_em_dash_and_no_ellipsis_in_the_closing_section(world):
    body = section(fl.render_markdown(closing(world)))
    assert "—" not in body and "…" not in body and "..." not in body


def test_without_the_closing_round_the_summary_is_what_it_was(world):
    s = closing(world, closing=False, pairs=None)
    assert s["closing"] is None and "Closing round" not in fl.render_markdown(s)


def test_json_and_text_are_the_same_bytes_on_a_second_build(world):
    a, b = closing(world), closing(world)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert fl.render_markdown(a) == fl.render_markdown(b)


def test_the_runs_table_lists_the_four_closing_runs_with_their_tokens(world):
    s = closing(world)
    by = {r["name"]: r for r in s["runs"]}
    for name in ("run.B-soup4-TIES", "run.B-soup4-align", "run.B-soup4-TIES.r75", "run.B-soup4-align.r75"):
        assert by[name]["wall_seconds"] == 25.0 and by[name]["gen_tokens"] == 13 * 5


# ---- refusals ----------------------------------------------------------------------------------------------------


def test_a_missing_closing_run_is_refused_with_the_arm_and_the_rate(world):
    import shutil

    shutil.rmtree(world["runs"] / "design" / "B-soup4-align" / "r75")
    with pytest.raises(fl.Level2Error, match=r"B-soup4-align.*r75"):
        closing(world)


def test_a_missing_pairs_file_or_entry_is_refused_with_its_name(world):
    with pytest.raises(fl.Level2Error, match=r"no_pairs\.json"):
        closing(world, pairs=world["tmp"] / "no_pairs.json")
    with pytest.raises(fl.Level2Error, match=r"--pairs"):
        closing(world, pairs=None)
    doc = pairs_doc()
    del doc["pooled"]["top_pairs"]
    world["pairs"].write_text(json.dumps(doc))
    with pytest.raises(fl.Level2Error, match=r"pairs\.json.*pooled\.top_pairs"):
        closing(world)
    doc = pairs_doc()
    doc["level1_agreement"] = None
    world["pairs"].write_text(json.dumps(doc))
    with pytest.raises(fl.Level2Error, match=r"pairs\.json.*level1_agreement"):
        closing(world)


def test_the_closing_round_needs_the_reference_arms_at_both_rates(world):
    with pytest.raises(fl.Level2Error, match=r"B-zero.*closing"):
        closing(world, arms=("Full", "P-REAP", "B-soup4"))
    with pytest.raises(fl.Level2Error, match=r"B-soup4.*closing"):
        closing(world, arms_75=("Full", "P-REAP", "B-zero"))
    with pytest.raises(fl.Level2Error, match=r"75%.*closing"):
        closing(world, arms_75=())


def test_a_closing_run_with_another_token_limits_file_is_refused(world):
    folder = write_arm(world["runs"], "B-soup4-TIES", CLOSING_SCORES[("B-soup4-TIES", 75)], rate=75)
    write_meta(folder, "B-soup4-TIES", rate=75, limits={**LIMITS_MAIN, "sha256": "other"})
    with pytest.raises(fl.Level2Error, match=r"token limits"):
        closing(world)


def test_the_time_file_of_a_closing_run_is_required(world):
    (world["logs"] / "run.B-soup4-align.r75.time").unlink()
    with pytest.raises(fl.Level2Error, match=r"run\.B-soup4-align\.r75\.time"):
        closing(world)


def test_a_closing_record_of_another_cell_is_refused(world):
    folder = write_arm(world["runs"], "B-soup4-TIES", CLOSING_SCORES[("B-soup4-TIES", 50)], rate=75)
    target = world["runs"] / "design" / "B-soup4-TIES" / "r50" / "D1"
    for path in folder.glob("records.*.jsonl"):
        (target / path.name).write_text(path.read_text())  # records that say rate 75 in the folder of rate 50
    with pytest.raises(fl.Level2Error, match=r"rate"):
        closing(world)


# ---- the command line --------------------------------------------------------------------------------------------


def test_the_command_writes_the_closing_section_when_asked_and_takes_the_pairs_file(world):
    args = [*cli_args(world), "--closing", "--pairs", str(world["pairs"])]
    assert fl.main(args) == 0
    text = (world["tmp"] / "level2.md").read_text()
    assert "## Closing round (A0.26)" in text and section(text).rstrip("\n").endswith("stop rule: not met")
    assert json.loads((world["tmp"] / "level2.json").read_text())["closing"]["stop_rule"]["met"] is False


def test_the_command_leaves_the_closing_round_out_unless_asked_and_refuses_it_without_a_pairs_file(world, capsys):
    args = cli_args(world)
    assert fl.main(args) == 0
    assert "Closing round" not in (world["tmp"] / "level2.md").read_text()
    assert json.loads((world["tmp"] / "level2.json").read_text())["closing"] is None
    (world["tmp"] / "level2.md").unlink()
    (world["tmp"] / "level2.json").unlink()
    assert fl.main([*args, "--closing"]) == 2 and "--pairs" in capsys.readouterr().err
    assert not (world["tmp"] / "level2.md").exists()


# ---- a timing that includes sleep ---------------------------------------------------------------------------------


def write_invalid_timing(world: dict[str, Path], text: str) -> None:
    (world["logs"] / fl.INVALID_TIMING_FILE).write_text(text)


def test_a_step_whose_wall_time_includes_sleep_is_marked_and_left_out_of_the_total(world):
    plain = closing(world)
    write_invalid_timing(world, "run.B-soup4-TIES.r75 the laptop slept during this step\n")
    s = closing(world)
    by = {r["name"]: r for r in s["runs"]}
    assert by["run.B-soup4-TIES.r75"]["timing_valid"] is False
    assert by["run.B-soup4-TIES.r75"]["timing_note"] == "the laptop slept during this step"
    assert by["run.B-soup4-TIES"]["timing_valid"] is True and "timing_note" not in by["run.B-soup4-TIES"]
    assert s["total_seconds"] == pytest.approx(plain["total_seconds"] - by["run.B-soup4-TIES.r75"]["wall_seconds"])
    assert s["timing_excluded"] == ["run.B-soup4-TIES.r75"]


def test_the_text_marks_the_invalid_timing_and_says_what_the_total_leaves_out(world):
    write_invalid_timing(world, "run.B-soup4-TIES.r75 the laptop slept during this step\n")
    text = fl.render_markdown(closing(world))
    assert "| run.B-soup4-TIES.r75 | 25.0 (not valid: the laptop slept during this step) |" in text
    assert "leaves out 1 step whose wall time includes sleep" in text


def test_without_the_file_every_timing_counts_and_the_text_does_not_mention_it(world):
    s = closing(world)
    assert all(r["timing_valid"] for r in s["runs"]) and s["timing_excluded"] == []
    assert "includes sleep" not in fl.render_markdown(s)


def test_a_name_in_the_invalid_timing_file_that_has_no_time_file_is_refused(world):
    write_invalid_timing(world, "run.B-soup4-nothing the laptop slept\n")
    with pytest.raises(fl.Level2Error, match=r"timing_invalid\.txt.*run\.B-soup4-nothing"):
        closing(world)
    write_invalid_timing(world, "run.B-soup4-TIES.r75\n")  # a name with no reason is refused too
    with pytest.raises(fl.Level2Error, match=r"timing_invalid\.txt.*reason"):
        closing(world)
