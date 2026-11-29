"""Tests of tables_gen.py on the numbers of the synthetic results tree."""

from pathlib import Path

import paper_numbers as pn
import pytest
import tables_gen as tg
import tree


@pytest.fixture
def numbers(tmp_path: Path) -> dict[str, float]:
    tree.build_tree(tmp_path)
    return pn.collect(tmp_path)


def rows_of(table: tg.Table) -> list[list[str]]:
    return [list(r) for r in table.rows]


def find(table: tg.Table, *first: str) -> list[str]:
    hits = [r for r in rows_of(table) if tuple(r[: len(first)]) == first]
    assert len(hits) == 1, (first, hits)
    return hits[0]


# ---- Qwen table ------------------------------------------------------------------------------------------------


def test_qwen_table_columns_and_rows(numbers: dict[str, float]) -> None:
    table = tg.qwen_table(numbers)
    assert table.header == ["Removed", "Arm", "math (of 4)", "code (of 2)", "short QA (of 2)", "classification (of 2)"]
    arms = [r[1] for r in rows_of(table) if r[0] == "50%"]
    assert arms == [
        "Full model",
        "Standard pruning",
        "Answer nothing",
        "One soup",
        "Four soups",
        "Four aligned soups",
        "TIES",
    ]


def test_qwen_table_counts_come_from_the_numbers(numbers: dict[str, float]) -> None:
    row = find(tg.qwen_table(numbers), "50%", "Standard pruning")
    # P-REAP (3, 1, 1, 2) against answer nothing (3, 2, 1, 1): code is 50 points behind, classification 50 ahead
    assert row[2:] == ["3", "1 \u25bc", "1", "2 \u25b2"]


def test_marks_follow_the_resolution_rule_against_answer_nothing(numbers: dict[str, float]) -> None:
    table = tg.qwen_table(numbers)
    # synthetic items: one math item is 25 points, one item of the others is 50 points, the rule is 8 points
    align = find(table, "50%", "Four aligned soups")  # (4, 2, 1, 1) against B-zero (3, 2, 1, 1)
    assert align[2] == "4 ▲"
    assert align[3] == "2"
    ties = find(table, "50%", "TIES")  # (0, 0, 0, 0) against (3, 2, 1, 1)
    assert ties[2:] == ["0 ▼", "0 ▼", "0 ▼", "0 ▼"]
    zero = find(table, "50%", "Answer nothing")
    assert "▲" not in "".join(zero) and "▼" not in "".join(zero)
    full = find(table, "50%", "Full model")
    assert "▲" not in "".join(full) and "▼" not in "".join(full)


def test_a_difference_under_the_resolution_has_no_mark(numbers: dict[str, float]) -> None:
    numbers = dict(numbers)
    numbers["protocol.resolution_points"] = 60.0
    row = find(tg.qwen_table(numbers), "50%", "Four aligned soups")
    assert row[2] == "4"  # 25 points, under 60


def test_an_arm_that_was_not_run_is_shown_as_such(numbers: dict[str, float]) -> None:
    row = find(tg.qwen_table(numbers), "75%", "One soup")
    assert row[2:] == ["not run"] * 4


def test_a_missing_name_that_is_not_declared_optional_is_refused(numbers: dict[str, float]) -> None:
    del numbers["qwen.r50.bsoup4.math_correct"]
    with pytest.raises(tg.TablesError, match=r"qwen\.r50\.bsoup4\.math_correct"):
        tg.qwen_table(numbers)


def test_the_caption_states_the_key(numbers: dict[str, float]) -> None:
    caption = tg.qwen_table(numbers).caption
    assert "▲" in caption and "▼" in caption and "8 points" in caption


# ---- Nemotron table --------------------------------------------------------------------------------------------


def test_nemotron_table_columns_and_rows(numbers: dict[str, float]) -> None:
    table = tg.nemotron_table(numbers)
    assert table.title == "nemotron"
    assert table.header == ["Removed", "Arm", "math (of 4)", "code (of 2)", "short QA (of 2)", "classification (of 2)"]
    for rate in ("50%", "75%"):
        arms = [r[1] for r in rows_of(table) if r[0] == rate]
        assert arms == ["Full model", "Standard pruning", "Answer nothing", "One soup", "Four aligned soups"]
    assert len(rows_of(table)) == 10


def test_nemotron_table_counts_and_marks_come_from_the_numbers(numbers: dict[str, float]) -> None:
    table = tg.nemotron_table(numbers)
    # P-REAP (3, 1, 1, 2) against answer nothing (3, 2, 1, 1): code 50 points behind, classification 50 ahead
    assert find(table, "50%", "Standard pruning")[2:] == ["3", "1 \u25bc", "1", "2 \u25b2"]
    # four aligned soups (4, 2, 2, 1): math 25 points and short QA 50 points ahead, the rest equal
    assert find(table, "50%", "Four aligned soups")[2:] == ["4 \u25b2", "2", "2 \u25b2", "1"]
    # one soup at 75% (0, 1, 0, 1) against answer nothing (2, 1, 0, 1): math 50 points behind
    assert find(table, "75%", "One soup")[2:] == ["0 \u25bc", "1", "0", "1"]
    zero = find(table, "75%", "Answer nothing")
    assert "\u25b2" not in "".join(zero) and "\u25bc" not in "".join(zero)
    assert find(table, "75%", "Full model")[2:] == ["4", "2", "2", "2"]  # the full model, no mark


def test_nemotron_marks_follow_the_resolution_of_the_numbers(numbers: dict[str, float]) -> None:
    numbers = dict(numbers)
    numbers["protocol.resolution_points"] = 60.0
    assert find(tg.nemotron_table(numbers), "50%", "Four aligned soups")[2] == "4"  # 25 points, under 60


def test_nemotron_table_refuses_a_missing_name(numbers: dict[str, float]) -> None:
    del numbers["nemotron.r75.bsoup1.code_correct"]
    with pytest.raises(tg.TablesError, match=r"nemotron\.r75\.bsoup1\.code_correct"):
        tg.nemotron_table(numbers)


def test_nemotron_caption_names_the_model_the_baseline_and_the_key(numbers: dict[str, float]) -> None:
    caption = tg.nemotron_table(numbers).caption
    assert caption.startswith(
        "Nemotron 3.5 Lightning 30B A3B, correct items per task, one build per arm, 10 design items."
    )
    assert tg.TASKS_REF in caption
    assert "\u25b2" in caption and "\u25bc" in caption and "8 points" in caption


def test_nemotron_table_is_placed_where_it_is_input_and_has_its_label(
    numbers: dict[str, float], tmp_path: Path
) -> None:
    assert "nemotron" in tg.HERE_TABLES
    assert tg.LATEX_LABELS["nemotron"] == "tab:nemotron"
    tg.write_latex(numbers, tmp_path)
    text = (tmp_path / "tab_nemotron.tex").read_text()
    assert r"\begin{table}[H]" in text and r"\label{tab:nemotron}" in text
    assert r"Table~\ref{tab:tasks}" in text


# ---- Gemma table -----------------------------------------------------------------------------------------------


def test_gemma_table_has_one_row_per_arm_and_draw(numbers: dict[str, float]) -> None:
    table = tg.gemma_table(numbers)
    assert table.header == [
        "Removed",
        "Arm",
        "Draw",
        "math (of 4)",
        "code (of 2)",
        "short QA (of 2)",
        "classification (of 2)",
    ]
    zero = [r for r in rows_of(table) if r[1] == "Answer nothing" and r[0] == "50%"]
    assert [r[2] for r in zero] == ["1", "2"]
    assert [r[2] for r in rows_of(table) if r[1] == "Standard pruning" and r[0] == "50%"] == ["1", "2"]
    assert find(table, "none", "Full model")[2] == "-"


def test_gemma_marks_compare_with_answer_nothing_of_the_same_draw(numbers: dict[str, float]) -> None:
    table = tg.gemma_table(numbers)
    d1 = next(r for r in rows_of(table) if r[:3] == ["50%", "Four aligned soups", "1"])
    d2 = next(r for r in rows_of(table) if r[:3] == ["50%", "Four aligned soups", "2"])
    # D1: aligned (4, 2, 1, 2) against zero (3, 1, 0, 1); D2: (4, 1, 1, 2) against (4, 1, 0, 2)
    assert d1[3:] == ["4 ▲", "2 ▲", "1 ▲", "2 ▲"]
    assert d2[3:] == ["4", "1", "1 ▲", "2"]


def test_gemma_75_rows(numbers: dict[str, float]) -> None:
    arms = [r[1] for r in rows_of(tg.gemma_table(numbers)) if r[0] == "75%" and r[2] == "1"]
    assert arms == ["Standard pruning", "Answer nothing", "One soup", "Four aligned soups"]


# ---- the three ways to handle the weight -----------------------------------------------------------------------


def test_weight_table_rows_and_labels(numbers: dict[str, float]) -> None:
    table = tg.weight_table(numbers)
    assert [r[0] for r in rows_of(table)] == ["Answer nothing", "Zero expert behind the new row", "Standard pruning"]
    assert [r[1] for r in rows_of(table)] == [
        "dropped",
        "sent to an empty slot",
        "shared out over the kept experts",
    ]
    assert rows_of(table)[0][2:] == ["3", "1", "0", "1"]  # B-zero, Gemma, first draw
    assert "58.6%" in table.caption  # the removed experts' share of the gate weight at 50%, from the numbers


# ---- the summary table -----------------------------------------------------------------------------------------


def test_summary_table_columns_evidence_and_sections(numbers: dict[str, float]) -> None:
    table = tg.summary_table(numbers)
    assert table.header == ["Question", "Result", "Evidence", "Section"]
    assert {r[2] for r in rows_of(table)} <= {
        "measured",
        "design items, one build",
        "design items, two draws",
        "intervention",
    }
    assert [r[3] for r in rows_of(table)] == sorted(r[3] for r in rows_of(table))
    assert all(r[1] for r in rows_of(table))


def test_summary_results_are_built_from_the_numbers(numbers: dict[str, float]) -> None:
    results = " ".join(r[1] for r in tg.summary_table(numbers).rows)
    assert f"{numbers['gemma.draw_noise.max_points']:.0f} points" in results
    assert f"{100 * numbers['selection.gemma.s1avg.new_row_share']:.1f}%" in results


def test_summary_soup_row_covers_qwen_and_nemotron_with_one_number_each(numbers: dict[str, float]) -> None:
    row = next(r for r in tg.summary_table(numbers).rows if r[0].startswith("Does a soup that receives tokens"))
    assert row[0] == "Does a soup that receives tokens help on Qwen and Nemotron?"
    assert row[1] == (
        "No. At 50% removed no soup is more than "
        f"{numbers['qwen.r50.claim.max_abs_points_soups_vs_bzero']:.0f} points from answer nothing in any family on "
        f"Qwen, and {numbers['nemotron.r50.claim.max_abs_points_soups_vs_bzero']:.0f} on Nemotron."
    )
    assert (row[2], row[3]) == ("design items, one build", "5")
    assert (
        numbers["qwen.r50.claim.max_abs_points_soups_vs_bzero"]
        != numbers["nemotron.r50.claim.max_abs_points_soups_vs_bzero"]
    )


def test_summary_table_keeps_its_other_rows(numbers: dict[str, float]) -> None:
    questions = [r[0] for r in tg.summary_table(numbers).rows]
    assert len(questions) == 9
    assert "Does it matter where the removed experts' gate weight goes, on Gemma?" in questions
    assert "Does a soup that receives tokens help on Qwen?" not in questions
    assert "Do aligned soups lead answer nothing or standard pruning on Gemma?" in questions


# ---- output ----------------------------------------------------------------------------------------------------


def test_markdown_escapes_pipes_and_has_a_separator_row() -> None:
    table = tg.Table("T", "cap", ["a", "b"], [["x|y", "z"]])
    lines = tg.markdown(table).splitlines()
    assert "| a | b |" in lines and "|---|---|" in lines
    assert "| x\\|y | z |" in lines


def test_write_is_deterministic_and_names_the_draft_markers(numbers: dict[str, float], tmp_path: Path) -> None:
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    tg.write(numbers, a)
    tg.write(numbers, b)
    assert a.read_bytes() == b.read_bytes()
    text = a.read_text()
    for marker in (
        "[Summary table",
        "[Table: correct items per task",
        "[Table: Gemma scores",
        "[Table: Nemotron scores",
        "[Table: the three ways",
    ):
        assert marker in text


def test_main_reads_numbers_json_and_refuses_a_missing_file(tmp_path: Path) -> None:
    assert tg.main(["--numbers", str(tmp_path / "none.json"), "--out", str(tmp_path / "t.md")]) == 1


# ---- LaTeX output ----------------------------------------------------------------------------------------------


def test_latex_cell_turns_a_mark_into_the_shaded_macro() -> None:
    assert tg.latex_cell("87 ▲") == r"\ab{87}"
    assert tg.latex_cell("0 ▼") == r"\ub{0}"
    assert tg.latex_cell("40") == "40"


def test_latex_escape_covers_the_special_characters_of_the_captions() -> None:
    assert tg.latex_escape("50% & a_b #1") == r"50\% \& a\_b \#1"
    assert tg.latex_escape("▲ ahead") == r"$\blacktriangle$ ahead"


def test_latex_cell_keeps_raw_cells_as_they_are() -> None:
    assert tg.latex_cell(tg.Raw(r"\ref{sec:a}")) == r"\ref{sec:a}"


def test_latex_table_has_caption_label_and_one_row_per_row() -> None:
    table = tg.Table("demo", "Caption with 8%.", ["A", "B"], [["x", "1 ▲"], ["y", "2"]])
    text = tg.latex_table(table, "lr")
    assert r"\caption{Caption with 8\%.}\label{tab:demo}" in text
    assert text.count(r"\\") == 3  # header and two rows
    assert r"x & \ab{1} \\" in text


def test_latex_long_table_repeats_the_header_and_breaks_over_pages() -> None:
    table = tg.Table("demo", "C.", ["A"], [["x"]])
    text = tg.latex_table(table, "l", longtable=True)
    assert r"\begin{longtable}{l}" in text
    assert text.count("A \\\\") == 2 and r"\endhead" in text


def test_write_latex_writes_every_table_with_section_references(numbers: dict[str, float], tmp_path: Path) -> None:
    paths = tg.write_latex(numbers, tmp_path)
    assert sorted(p.name for p in paths) == [
        "tab_alike.tex",
        "tab_gemma.tex",
        "tab_models.tex",
        "tab_nemotron.tex",
        "tab_qwen.tex",
        "tab_row.tex",
        "tab_summary.tex",
        "tab_tasks.tex",
        "tab_weight.tex",
    ]
    summary = (tmp_path / "tab_summary.tex").read_text()
    assert r"\ref{sec:alike}" in summary and r"\label{tab:summary}" in summary
    assert r"\ab{" in (tmp_path / "tab_qwen.tex").read_text() or r"\ub{" in (tmp_path / "tab_qwen.tex").read_text()


def test_latex_header_with_a_count_is_set_on_two_lines() -> None:
    table = tg.Table("demo", "C.", ["Arm", "math (of 100)"], [["x", "1"]])
    text = tg.latex_table(table, "lr")
    assert r"\begin{tabular}[b]{@{}r@{}}math\\(of 100)\end{tabular}" in text


# ---- the tables of the setup and of steps 1 and 2 ----------------------------------------------------------------


def test_models_table_reads_layers_experts_and_top_k(numbers: dict[str, float]) -> None:
    table = tg.models_table(numbers)
    qwen = find(table, "Qwen3.5-35B-A3B")
    assert qwen[1:4] == [
        str(int(numbers["model.qwen.moe_layers"])),
        str(int(numbers["model.qwen.experts"])),
        str(int(numbers["model.qwen.top_k"])),
    ]
    nemotron = find(table, "Nemotron 3.5 Lightning 30B A3B")
    assert (
        nemotron[1]
        == f"{int(numbers['model.nemotron.moe_layers'])} of {int(numbers['model.nemotron.total_layers'])} layers"
    )
    assert nemotron[5] == "sigmoid plus a bias"


def test_tasks_table_counts_come_from_the_design_items(numbers: dict[str, float]) -> None:
    table = tg.tasks_table(numbers)
    assert [r[1] for r in rows_of(table)] == [
        str(int(numbers[f"design.items.{f}"])) for f in ("math", "code", "short_qa", "classification", "total")
    ]
    assert find(table, "Python tasks")[2] == "the code runs against tests in a sandbox"


def test_alike_table_has_one_row_per_model_with_counts_and_shares(numbers: dict[str, float]) -> None:
    table = tg.alike_table(numbers)
    assert [r[0] for r in rows_of(table)] == ["Qwen", "Nemotron", "Gemma 4", "Qwen, 4-bit weights"]
    gemma = find(table, "Gemma 4")
    assert gemma[1] == f"{numbers['weights.gemma.cosine']:.3f}"
    assert gemma[2] == f"{100 * numbers['shared.gemma.norm_share']:.1f}%"
    assert gemma[3].startswith(f"{int(numbers['pairs.gemma.raw.ge02_count']):,} (")
    assert gemma[4].startswith(f"{int(numbers['pairs.gemma.centered.ge02_count']):,} (")
    assert gemma[6].startswith(f"{int(numbers['pairs.gemma.centered.ge05_count']):,} (")


def test_share_of_pairs_never_prints_a_small_nonzero_share_as_zero() -> None:
    assert tg._share(0) == "0%"
    assert tg._share(1e-7) == "<0.01%"
    assert tg._share(0.2723) == "27.23%"


def test_row_table_gives_the_two_shares_per_model(numbers: dict[str, float]) -> None:
    table = tg.row_table(numbers)
    assert [r[0] for r in rows_of(table)] == ["Qwen", "Nemotron", "Gemma 4"]
    assert find(table, "Gemma 4")[1] == f"{100 * numbers['selection.gemma.s1avg.new_row_share']:.2f}%"
    assert find(table, "Gemma 4")[2] == f"{100 * numbers['selection.gemma.s1avg.members_share']:.2f}%"


def test_every_table_has_a_marker_a_label_and_a_latex_form(numbers: dict[str, float], tmp_path: Path) -> None:
    for table in tg.tables(numbers):
        assert table.title in tg.MARKERS and table.title in tg.LATEX_LABELS and table.title in tg.LATEX_COLSPEC
    assert len(tg.write_latex(numbers, tmp_path)) == len(tg.tables(numbers))


def test_tasks_table_has_the_no_model_baseline_column(numbers: dict[str, float]) -> None:
    table = tg.tasks_table(numbers)
    assert table.header[-1] == "No-model baseline"
    assert [r[3] for r in rows_of(table)][:4] == [str(int(numbers[f"baseline.{f}_correct"])) for f in tg.FAMILIES]
    assert "most common label" in table.caption


def test_score_tables_point_to_the_baseline_and_latex_resolves_the_reference(
    numbers: dict[str, float], tmp_path: Path
) -> None:
    assert tg.TASKS_REF in tg.qwen_table(numbers).caption and tg.TASKS_REF in tg.gemma_table(numbers).caption
    assert tg.TASKS_REF not in tg.render(numbers)
    tg.write_latex(numbers, tmp_path)
    assert r"Table~\ref{tab:tasks}" in (tmp_path / "tab_qwen.tex").read_text()


def test_weight_table_says_gate_weight_in_header_and_caption(numbers: dict[str, float]) -> None:
    table = tg.weight_table(numbers)
    assert table.header[1] == "The removed experts' gate weight is"
    assert "that share goes" in table.caption and "gate weight" in table.caption
