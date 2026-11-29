"""Tests of check_numbers.py: extraction of the numbers of a draft, the hand map, the match rules and the exit code."""

from pathlib import Path

import check_numbers as cn
import paper_numbers as pn
import pytest
import tree

NUMBERS = {
    "a.count": 87,
    "a.other": 39,
    "a.near": 88,
    "a.float": 0.0459,
    "a.big": 1305600,
    "a.sci": 1e-5,
    "a.thousands": 2048,
    "b.part_share": 0.8830,
    "b.tiny_share": 0.000459,
    "b.zero_share": 0.0,
    "b.two_share": 0.0079,
    "c.points": 14.0,
}


def run(draft: str, mapping: str = "", numbers: dict[str, float] | None = None) -> cn.Report:
    return cn.check(draft, cn.parse_map(mapping), NUMBERS if numbers is None else numbers)


def one(report: cn.Report, printed: str) -> cn.Row:
    rows = [r for r in report.rows if r.printed == printed]
    assert len(rows) == 1, [r.printed for r in report.rows]
    return rows[0]


# ---- extraction ------------------------------------------------------------------------------------------------


def test_extracts_integers_decimals_percents_thousands_and_scientific() -> None:
    tokens = cn.extract("It scored 87 and 0.05% and 12% and 2,048 and 1e-5 and 1.3 million items.")
    assert [(t.text, t.value, t.decimals, t.percent) for t in tokens] == [
        ("87", 87.0, 0, False),
        ("0.05%", 0.05, 2, True),
        ("12%", 12.0, 0, True),
        ("2,048", 2048.0, 0, False),
        ("1e-5", 1e-5, 0, False),
        ("1.3 million", 1.3e6, 1, False),
    ]


def test_digits_glued_to_letters_are_part_of_a_name() -> None:
    assert [t.text for t in cn.extract("Qwen3.5-35B-A3B and Gemma 4 26B A4B and 30B")] == ["4"]


def test_a_sentence_end_does_not_belong_to_the_number() -> None:
    assert [t.text for t in cn.extract("It reaches 0.2. Then 31, 32.")] == ["0.2", "31", "32"]


def test_line_and_column_are_reported() -> None:
    tokens = cn.extract("first\nsecond 12 here")
    assert (tokens[0].line, tokens[0].start, tokens[0].end) == (2, 7, 9)


# ---- the map ---------------------------------------------------------------------------------------------------


def test_mapped_number_matches_within_its_printed_precision() -> None:
    report = run("It scored 87 of 100.", '[[map]]\ncontext = "scored {87} of 100"\nnames = ["a.count"]\n')
    row = one(report, "87")
    assert (row.status, row.name) == ("MATCH", "a.count")


def test_a_wrong_number_is_a_mismatch_with_the_closest_other_value() -> None:
    report = run("It scored 88 of 100.", '[[map]]\ncontext = "scored {88} of 100"\nnames = ["a.count"]\n')
    row = one(report, "88")
    assert row.status == "MISMATCH"
    assert row.name == "a.count" and row.value == 87
    assert "a.near" in row.note  # the closest other name of the same family holds 88


def test_the_closest_value_is_of_the_same_kind() -> None:
    nums = {"g.max_points": 30.0, "g.bzero.max_points": 14.0, "g.a_items": 14}
    report = run("moved by 14 points", '[[map]]\ncontext = "by {14} points"\nnames = ["g.max_points"]\n', nums)
    row = one(report, "14")
    assert row.status == "MISMATCH"
    assert "g.bzero.max_points" in row.note and "g.a_items" not in row.note


def test_precision_decides_the_match() -> None:
    ok = run("Pairs: 0.05% here.", '[[map]]\ncontext = "Pairs: {0.05%} here"\nnames = ["b.tiny_share"]\n')
    assert one(ok, "0.05%").status == "MATCH"
    bad = run("Pairs: 0.04% here.", '[[map]]\ncontext = "Pairs: {0.04%} here"\nnames = ["b.tiny_share"]\n')
    assert one(bad, "0.04%").status == "MISMATCH"


def test_rounding_is_half_up_on_the_printed_digit() -> None:
    nums = {"x.val": 0.285}
    report = run("Error 0.29.", '[[map]]\ncontext = "Error {0.29}"\nnames = ["x.val"]\n', nums)
    assert one(report, "0.29").status == "MATCH"


def test_a_printed_percent_needs_a_share_name() -> None:
    report = run("It is 88% here.", '[[map]]\ncontext = "is {88%} here"\nnames = ["a.near"]\n')
    row = one(report, "88%")
    assert row.status == "MISMATCH" and "share" in row.note


def test_a_share_name_needs_a_printed_percent() -> None:
    # 0.88 printed as a plain number would fit the value of a share of 0.88; the unit rule refuses it
    report = run(
        "The ratio is 0.88 here.",
        '[[map]]\ncontext = "is {0.88} here"\nnames = ["s.val_share"]\n',
        {"s.val_share": 0.88},
    )
    row = one(report, "0.88")
    assert row.status == "MISMATCH" and "is a share" in row.note


def test_a_share_is_compared_as_a_percent() -> None:
    report = run("It is 88% here.", '[[map]]\ncontext = "is {88%} here"\nnames = ["b.part_share"]\n')
    assert one(report, "88%").status == "MATCH"


def test_million_scale() -> None:
    report = run("One in 1.3 million.", '[[map]]\ncontext = "in {1.3 million}"\nnames = ["a.big"]\n')
    assert one(report, "1.3 million").status == "MATCH"


def test_thousands_and_scientific() -> None:
    mapping = '[[map]]\ncontext = "tokens {2,048} and {1e-5}"\nnames = ["a.thousands", "a.sci"]\n'
    report = run("tokens 2,048 and 1e-5", mapping)
    assert [r.status for r in report.rows] == ["MATCH", "MATCH"]


def test_one_context_binds_several_numbers_in_order() -> None:
    report = run(
        "scored 87, 39 and 88.",
        '[[map]]\ncontext = "scored {87}, {39} and {88}"\nnames = ["a.count", "a.other", "a.near"]\n',
    )
    assert [(r.printed, r.name, r.status) for r in report.rows] == [
        ("87", "a.count", "MATCH"),
        ("39", "a.other", "MATCH"),
        ("88", "a.near", "MATCH"),
    ]


@pytest.mark.parametrize(
    ("rel", "printed", "expected"),
    [
        ("lt", "1", "MATCH"),  # 0.79 < 1
        ("lt", "0.5", "MISMATCH"),
        ("le", "1", "MATCH"),
        ("gt", "0.5", "MATCH"),
        ("gt", "1", "MISMATCH"),
        ("ge", "0.79", "MATCH"),
    ],
)
def test_bounds(rel: str, printed: str, expected: str) -> None:
    mapping = f'[[map]]\ncontext = "under {{{printed}%}} of it"\nnames = [{{ name = "b.two_share", rel = "{rel}" }}]\n'
    report = run(f"under {printed}% of it", mapping)
    assert one(report, f"{printed}%").status == expected


def test_also_checks_the_same_printed_number_against_several_names() -> None:
    nums = {"p.one": 0.002, "p.two": 0.0024, "p.far": 0.5}
    mapping = '[[map]]\ncontext = "is {0.002} here"\nnames = [{ name = "p.one", also = ["p.two"] }]\n'
    ok = run("is 0.002 here", mapping, nums)
    assert (one(ok, "0.002").status, one(ok, "0.002").name) == ("MATCH", "p.one, p.two")
    bad = run("is 0.002 here", mapping.replace("p.two", "p.far"), nums)
    row = one(bad, "0.002")
    assert row.status == "MISMATCH" and "p.far" in row.note


@pytest.mark.parametrize(
    ("rel", "expected"), [("lt", "MISMATCH"), ("gt", "MISMATCH"), ("le", "MATCH"), ("ge", "MATCH")]
)
def test_a_bound_that_equals_the_value_is_strict_for_lt_and_gt(rel: str, expected: str) -> None:
    mapping = f'[[map]]\ncontext = "is {{1%}} here"\nnames = [{{ name = "x.one_share", rel = "{rel}" }}]\n'
    assert one(run("is 1% here", mapping, {"x.one_share": 0.01}), "1%").status == expected


def test_unknown_relation_is_refused() -> None:
    mapping = '[[map]]\ncontext = "under {1%} of it"\nnames = [{ name = "b.two_share", rel = "about" }]\n'
    with pytest.raises(cn.CheckError, match=r"rel.*about"):
        run("under 1% of it", mapping)


def test_none_declares_a_number_with_no_source() -> None:
    mapping = (
        '[[map]]\ncontext = "leads in {16} of {20} cells"\nnone = "literature value, not a result of this study"\n'
    )
    report = run("leads in 16 of 20 cells", mapping)
    assert [(r.status, r.name) for r in report.rows] == [("UNMATCHED", ""), ("UNMATCHED", "")]
    assert "literature" in report.rows[0].note


# ---- unmapped numbers --------------------------------------------------------------------------------------------


def test_an_unmapped_number_with_a_candidate_is_unconfirmed() -> None:
    report = run("It scored 87.")
    row = one(report, "87")
    assert row.status == "UNCONFIRMED" and "a.count" in row.note


def test_an_unmapped_number_with_no_candidate_is_unmatched() -> None:
    row = one(run("It scored 51."), "51")
    assert row.status == "UNMATCHED" and "not in the map" in row.note


# ---- ignore rules ----------------------------------------------------------------------------------------------


def test_ignore_rule_skips_a_pattern_and_names_the_reason() -> None:
    mapping = '[[ignore]]\npattern = "Gemma 4"\nreason = "model name"\n'
    report = run("On Gemma 4 it scored 87.", mapping)
    assert [(r.printed, r.status) for r in report.rows if r.status == "IGNORED"] == [("4", "IGNORED")]
    assert one(report, "4").note == "model name"


def test_ignore_rule_that_matches_nothing_is_refused() -> None:
    with pytest.raises(cn.CheckError, match=r"ignore.*Gemma 5.*matches nothing"):
        run("On Gemma 4 it scored 87.", '[[ignore]]\npattern = "Gemma 5"\nreason = "model name"\n')


def test_ignore_rule_needs_a_reason() -> None:
    with pytest.raises(cn.CheckError, match=r"ignore.*reason"):
        run("x 1", '[[ignore]]\npattern = "x"\n')


def test_a_number_cannot_be_ignored_and_mapped() -> None:
    mapping = '[[ignore]]\npattern = "scored 87"\nreason = "r"\n[[map]]\ncontext = "scored {87}"\nnames = ["a.count"]\n'
    with pytest.raises(cn.CheckError, match=r"87.*ignored and mapped"):
        run("It scored 87.", mapping)


# ---- guards of the map -----------------------------------------------------------------------------------------


def test_context_not_in_the_draft_is_refused() -> None:
    with pytest.raises(cn.CheckError, match=r"context.*scored \{86\}.*not found"):
        run("It scored 87.", '[[map]]\ncontext = "scored {86}"\nnames = ["a.count"]\n')


def test_context_found_twice_is_refused() -> None:
    with pytest.raises(cn.CheckError, match=r"context.*found 2 times"):
        run("scored 87. Later, scored 87.", '[[map]]\ncontext = "scored {87}"\nnames = ["a.count"]\n')


def test_brace_around_a_non_number_is_refused() -> None:
    with pytest.raises(cn.CheckError, match=r"not a number"):
        run("It scored 87.", '[[map]]\ncontext = "{scored} 87"\nnames = ["a.count"]\n')


def test_brace_must_cover_the_whole_token() -> None:
    with pytest.raises(cn.CheckError, match=r"not a number"):
        run("It is 88% here.", '[[map]]\ncontext = "is {88}% here"\nnames = ["b.part_share"]\n')


def test_number_of_names_must_equal_number_of_braces() -> None:
    with pytest.raises(cn.CheckError, match=r"2 numbers.*1 names"):
        run("scored 87 and 39", '[[map]]\ncontext = "scored {87} and {39}"\nnames = ["a.count"]\n')


def test_context_without_a_brace_is_refused() -> None:
    with pytest.raises(cn.CheckError, match=r"no \{"):
        run("scored 87", '[[map]]\ncontext = "scored 87"\nnames = ["a.count"]\n')


def test_a_number_mapped_twice_is_refused() -> None:
    mapping = (
        '[[map]]\ncontext = "scored {87} of"\nnames = ["a.count"]\n'
        '[[map]]\ncontext = "It scored {87}"\nnames = ["a.count"]\n'
    )
    with pytest.raises(cn.CheckError, match=r"87.*mapped twice"):
        run("It scored 87 of 100", mapping)


def test_unknown_name_is_refused() -> None:
    with pytest.raises(cn.CheckError, match=r"a\.nothing.*not in numbers"):
        run("scored 87", '[[map]]\ncontext = "scored {87}"\nnames = ["a.nothing"]\n')


def test_entry_needs_names_or_none_but_not_both() -> None:
    with pytest.raises(cn.CheckError, match=r"names or none"):
        run("scored 87", '[[map]]\ncontext = "scored {87}"\n')
    with pytest.raises(cn.CheckError, match=r"names or none"):
        run("scored 87", '[[map]]\ncontext = "scored {87}"\nnames = ["a.count"]\nnone = "x"\n')


def test_unknown_key_in_an_entry_is_refused() -> None:
    with pytest.raises(cn.CheckError, match=r"unknown key.*name\b"):
        run("scored 87", '[[map]]\ncontext = "scored {87}"\nname = "a.count"\n')


def test_a_map_that_is_not_toml_is_refused() -> None:
    with pytest.raises(cn.CheckError, match=r"not valid TOML"):
        cn.parse_map("[[map")


def test_ignore_rule_needs_a_pattern() -> None:
    with pytest.raises(cn.CheckError, match=r"ignore.*pattern"):
        cn.parse_map('[[ignore]]\nreason = "x"\n')


def test_word_entry_needs_a_context_and_names() -> None:
    with pytest.raises(cn.CheckError, match=r"word.*names"):
        cn.parse_map('[[word]]\ncontext = "{x}"\n')


def test_a_name_table_with_a_typo_is_refused() -> None:
    with pytest.raises(cn.CheckError, match=r"name entry takes"):
        run("scored 87", '[[map]]\ncontext = "scored {87}"\nnames = [{ nam = "a.count" }]\n')


def test_unknown_table_in_the_map_is_refused() -> None:
    with pytest.raises(cn.CheckError, match=r"unknown table.*maps"):
        cn.parse_map('[[maps]]\ncontext = "x"\n')


# ---- words -----------------------------------------------------------------------------------------------------


def test_word_claims_are_listed_with_their_values_and_never_judged() -> None:
    mapping = '[[word]]\ncontext = "{A quarter} of the pairs"\nnames = ["b.part_share"]\n'
    report = run("A quarter of the pairs", mapping)
    assert [(w.phrase, w.names, w.values) for w in report.words] == [("A quarter", ["b.part_share"], [0.8830])]
    assert report.exit_code() == 0


def test_word_context_not_found_is_refused() -> None:
    with pytest.raises(cn.CheckError, match=r"word context.*not found"):
        run("nothing", '[[word]]\ncontext = "{A quarter} of"\nnames = ["b.part_share"]\n')


def test_word_with_unknown_name_is_refused() -> None:
    with pytest.raises(cn.CheckError, match=r"zzz.*not in numbers"):
        run("A quarter of", '[[word]]\ncontext = "{A quarter} of"\nnames = ["zzz"]\n')


# ---- exit code and report ----------------------------------------------------------------------------------------


MAP_OK = '[[map]]\ncontext = "scored {87}"\nnames = ["a.count"]\n'


def test_exit_code_is_zero_when_every_number_matches() -> None:
    assert run("It scored 87.", MAP_OK).exit_code() == 0


def test_exit_code_is_one_on_a_mismatch() -> None:
    report = run("It scored 88.", '[[map]]\ncontext = "scored {88}"\nnames = ["a.count"]\n')
    assert report.exit_code() == 1


def test_exit_code_is_one_on_an_unconfirmed_number() -> None:
    assert run("It scored 87.").exit_code() == 1


def test_exit_code_is_one_on_an_unmapped_unmatched_number() -> None:
    assert run("It scored 51.").exit_code() == 1


def test_declared_unmatched_passes_unless_strict() -> None:
    mapping = '[[map]]\ncontext = "scored {51}"\nnone = "no source"\n'
    report = run("It scored 51.", mapping)
    assert report.exit_code() == 0
    assert report.exit_code(strict=True) == 1


def test_report_lists_every_number_and_the_problems_first() -> None:
    mapping = (
        MAP_OK
        + '[[map]]\ncontext = "and {88}"\nnames = ["a.count"]\n[[ignore]]\npattern = "Gemma 4"\nreason = "model name"\n'
    )
    text = run("Gemma 4 scored 87 and 88 and 51.", mapping).markdown()
    assert text.index("MISMATCH") < text.index("| 87 |")
    for needle in ("| 87 |", "| 88 |", "| 51 |", "IGNORED", "model name", "a.count"):
        assert needle in text


def test_the_table_follows_the_order_of_the_draft() -> None:
    draft = "z" * 40 + " has 87 here and then " + "a" * 40 + " has 39 here"
    mapping = (
        '[[map]]\ncontext = "has {87} here"\nnames = ["a.count"]\n'
        '[[map]]\ncontext = "has {39} here"\nnames = ["a.other"]\n'
    )
    table = run(draft, mapping).markdown().split("## Every number of the draft")[1]
    assert table.index("| 87 |") < table.index("| 39 |")


def test_report_is_deterministic() -> None:
    a = run("It scored 87 and 51.", MAP_OK).markdown()
    b = run("It scored 87 and 51.", MAP_OK).markdown()
    assert a == b


# ---- the command line ------------------------------------------------------------------------------------------


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    tree.build_tree(tmp_path / "repo")
    paper = tmp_path / "paper"
    paper.mkdir()
    pn.write(tmp_path / "repo", paper / "numbers.json")
    (paper / "draft.md").write_text("# T\n\nThe design has 10 items.\n")
    (paper / "number_map.toml").write_text('[[map]]\ncontext = "has {10} items"\nnames = ["design.items.total"]\n')
    return tmp_path


def cli(workspace: Path, *extra: str) -> int:
    paper = workspace / "paper"
    return cn.main(
        [
            "--root", str(workspace / "repo"),
            "--draft", str(paper / "draft.md"),
            "--map", str(paper / "number_map.toml"),
            "--numbers", str(paper / "numbers.json"),
            "--out", str(paper / "number_check.md"),
            *extra,
        ]
    )  # fmt: skip


def test_main_writes_the_report_and_returns_zero(workspace: Path) -> None:
    assert cli(workspace) == 0
    assert "design.items.total" in (workspace / "paper/number_check.md").read_text()


def test_main_refuses_a_stale_numbers_file(workspace: Path) -> None:
    pairs = workspace / "repo/feasibility/level2/pairs.json"
    pairs.write_text(pairs.read_text().replace('"probe_tokens": 2048', '"probe_tokens": 4096'))
    assert cli(workspace) == 1
    assert not (workspace / "paper/number_check.md").exists()


def test_main_refuses_a_missing_numbers_file(workspace: Path) -> None:
    (workspace / "paper/numbers.json").unlink()
    assert cli(workspace) == 1


def test_main_returns_one_on_a_mismatch(workspace: Path) -> None:
    (workspace / "paper/draft.md").write_text("# T\n\nThe design has 11 items.\n")
    (workspace / "paper/number_map.toml").write_text(
        '[[map]]\ncontext = "has {11} items"\nnames = ["design.items.total"]\n'
    )
    assert cli(workspace) == 1
    assert "MISMATCH" in (workspace / "paper/number_check.md").read_text()


def test_main_returns_one_on_a_broken_map(workspace: Path) -> None:
    (workspace / "paper/number_map.toml").write_text(
        '[[map]]\ncontext = "has {12} items"\nnames = ["design.items.total"]\n'
    )
    assert cli(workspace) == 1


def test_main_passes_strict_through(workspace: Path) -> None:
    (workspace / "paper/draft.md").write_text("# T\n\nThe design has 51 items.\n")
    (workspace / "paper/number_map.toml").write_text('[[map]]\ncontext = "has {51} items"\nnone = "no source"\n')
    assert cli(workspace) == 0
    assert cli(workspace, "--strict") == 1


def test_main_refuses_a_broken_numbers_rebuild(workspace: Path) -> None:
    (workspace / "repo/feasibility/level1.json").unlink()
    assert cli(workspace) == 1


def test_main_refuses_a_missing_draft(workspace: Path) -> None:
    (workspace / "paper/draft.md").unlink()
    assert cli(workspace) == 1


def test_main_refuses_a_missing_map(workspace: Path) -> None:
    (workspace / "paper/number_map.toml").unlink()
    assert cli(workspace) == 1
