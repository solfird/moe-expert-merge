"""Tests of check_tex_numbers.py on small TeX sources."""

import check_tex_numbers as ct

MAP = """
[[ignore]]
pattern = '^Draft \\d+, \\d{4}-\\d{2}-\\d{2}\\.'
reason = "header"

[[ignore]]
pattern = '[Ss]tep \\d+'
reason = "step number"
"""
DRAFT = "Draft 1, 2026-11-21. Working text.\nStep 2 has 256 experts and 0.05% of pairs, 1e-5 and 2,048 probe tokens.\n"


def run(
    tex: str, generated: str = "", draft: str = DRAFT, sources: tuple[str, ...] = (), extra: tuple[str, ...] = ()
) -> ct.Result:
    return ct.check(
        {"paper.tex": "\\begin{document}\n" + tex},
        {"tab.tex": generated} if generated else {},
        draft,
        MAP,
        list(sources),
        list(extra),
        {"a.b": 0.285},
    )


def test_strip_tex_keeps_text_and_drops_commands_labels_and_references() -> None:
    src = (
        "\\documentclass{article}\\newcommand{\\x}{99}\n\\begin{document}\n"
        "\\section{Step 2: a}\\label{sec:a99}\nSee \\cref{tab:t12} and \\citep{k77}; 50\\% of~8 \\textbf{256} experts. % 31 hidden\n"  # noqa: E501
        "\\includegraphics[width=0.5\\linewidth]{fig13.pdf}\n"
    )
    out = ct.strip_tex(src)
    assert "99" not in out and "12" not in out and "77" not in out and "13" not in out and "31" not in out
    assert "50% of 8" in out and "256" in out and "Step 2" in out
    assert out.count("\n") == src.count("\n") - src.count("% 31 hidden") * 0  # line structure is kept


def test_strip_tex_drops_the_arguments_of_tabular_and_minipage() -> None:
    out = ct.strip_tex(
        "\\begin{tabular}{@{}p{0.4\\linewidth}r@{}}\n87 \\\\\n\\end{tabular}\\begin{minipage}[t]{0.49\\linewidth}x\\end{minipage}"  # noqa: E501
    )
    assert "0.4" not in out and "0.49" not in out and "87" in out


def test_a_number_of_the_draft_passes() -> None:
    result = run("There are 256 experts and 2,048 tokens, and Step 2 is 1e-5. Also 0.05\\% of 256. Step 2 again. 2026.")
    assert result.ok, (result.unknown, result.missing)


def test_a_number_that_is_in_no_source_is_reported_with_its_line() -> None:
    result = run("There are 256 experts and 2,048 tokens.\nIt scores 77.\n")
    assert [(f.line, f.printed) for f in result.unknown] == [(3, "77")]
    assert not result.ok


def test_a_number_of_the_draft_missing_from_the_tex_is_reported() -> None:
    result = run("There are 256 experts and 0.05\\% of pairs and 1e-5.")
    assert [(f.line, f.printed) for f in result.missing] == [(2, "2,048")]


def test_ignored_numbers_of_the_draft_need_not_occur() -> None:
    result = run("There are 256 experts and 0.05\\% of pairs, 1e-5 and 2,048.")
    assert result.ok  # the header, 2026-11-21 and Step 2 are ignored by the map


def test_a_value_of_numbers_json_matches_at_the_printed_precision() -> None:
    result = run("256 0.05\\% 1e-5 2,048 and a layer error of 0.285.")
    assert result.ok
    bad = run("256 0.05\\% 1e-5 2,048 and a layer error of 0.286.")
    assert [f.printed for f in bad.unknown] == ["0.286"]


def test_generated_files_accept_their_declared_sources_and_prose_does_not() -> None:
    ok = run("256 0.05\\% 1e-5 2,048", generated="A0.30 & 7777 \\\\", extra=("seven 7777",))
    assert ok.ok
    bad = run("256 0.05\\% 1e-5 2,048 7777", extra=("seven 7777",))
    assert [f.printed for f in bad.unknown] == ["7777"]


def test_report_lists_both_directions() -> None:
    text = ct.render(run("256 and 99."))
    assert "not in any source" in text and "99" in text and "2,048" in text
