"""Tests of appendix_tables.py: the parsers on small synthetic files, and the declared guard on the real protocol."""

import json
from pathlib import Path

import appendix_tables as at
import paper_numbers as pn
import pytest
import tree

PROTOCOL = """### A0, 2026-11-19: answers to the review

**A0.1 Words.** Text.

**A0.11 Item draw, 2026-11-19.**

**A0.23 Rule for token limits, 2026-11-19 (Julien: "pick the size").**

**A0.35 Correction of A0.34, 2026-11-21.** Found by a script.

**A0.10 Amendments to come.**
"""


def test_amendment_dates_count_the_dated_headings_and_give_the_date_range() -> None:
    assert at.amendment_dates(PROTOCOL) == (4, "2026-11-19", "2026-11-21")


def test_amendment_dates_stop_on_a_protocol_without_a_dated_heading() -> None:
    with pytest.raises(at.SourceError):
        at.amendment_dates("**A0.1 Words.** Text.")


def test_list_protocol_names_neither_an_amendment_number_nor_a_label() -> None:
    sentence = at.list_protocol(PROTOCOL)
    assert "4 dated amendments, from 2026-11-19 to 2026-11-21" in sentence
    assert "A0" not in sentence


def test_recheck_result_reads_the_last_line() -> None:
    text = "MISMATCH layer 1\n7 mismatch(es) in 1136 values checked from the raw weights\n"
    assert at.recheck_result(text) == (7, 1136, "weights")
    with pytest.raises(at.SourceError):
        at.recheck_result("nothing here")


def test_card_license_reads_a_scalar_a_list_and_a_name() -> None:
    assert at.card_license("---\nlicense: apache-2.0\n---\ntext") == "apache-2.0"
    assert at.card_license("---\nlicense:\n- mit\nlanguage: en\n---\n") == "mit"
    assert at.card_license("---\nlicense: other\nlicense_name: openmdw-1.1\n---\n") == "other (openmdw-1.1)"
    with pytest.raises(at.SourceError):
        at.card_license("no front matter")


def test_missing_number_stops_with_its_name() -> None:
    with pytest.raises(at.SourceError, match=r"x.y"):
        at.n({}, "x.y")


def test_parity_row_counts_ties_from_the_summary() -> None:
    data = {
        "passed": True,
        "rows": [{"layer": 27}, {"layer": 1}],
        "summary": "except 2 tokens where the sets differ only at an exact tie (3 tokens have an exact tie at place k)",
    }
    assert at._parity_row("m", "a", "50%", "1", data) == ["m", "a", "50%", "1", "1, 27", "passed", "2 of 3"]


def _write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def _parity_tree(root: Path) -> None:
    full = {"passed": True, "rows": [{"layer": 3}, {"layer": 1}], "summary": ""}
    _write(root / "checks/parity.json", {"passed": True, "details": {"rows": [{"layer": 0}]}})
    _write(root / "feasibility/models/gemma4/parity.json", full)
    _write(root / "feasibility/models/nemotron/parity.json", full)
    tie = "except 2 tokens where the sets differ only at an exact tie (3 tokens have an exact tie at place k)"
    spec = {"passed": True, "rows": [{"layer": 27}, {"layer": 1}, {"layer": 51}], "summary": tie}
    _write(root / "feasibility/models/gemma4/tier3/specs/B-zero.r50.parity.json", {**spec, "arm": "B-zero", "rate": 50})
    for arm, rate in (("P-REAP", 50), ("B-soup4-align", 75)):
        data = {
            **spec,
            "arm": arm,
            "rate": rate,
            "summary": "except 0 tokens where the sets differ only at an exact tie (1 tokens have an exact tie)",
        }
        _write(root / f"feasibility/models/nemotron/tier3/specs/{arm}.r{rate}.parity.json", data)
    _write(
        root / "feasibility/models/nemotron/tier3/specs/B-zero.r50.parity.json", {**spec, "arm": "B-zero", "rate": 50}
    )


def test_parity_table_lists_the_nemotron_arms_after_the_gemma_ones(tmp_path: Path) -> None:
    _parity_tree(tmp_path)
    rows = at.parity_table(tmp_path).rows
    nemotron = [r for r in rows if r[0] == "Nemotron"]
    assert nemotron[0][1:3] == ["Full model", "-"]
    assert nemotron[1:] == [
        ["Nemotron", "Four aligned soups", "75%", "1", "1, 27, 51", "passed", "0 of 1"],
        ["Nemotron", "Answer nothing", "50%", "1", "1, 27, 51", "passed", "2 of 3"],
        ["Nemotron", "Standard pruning", "50%", "1", "1, 27, 51", "passed", "0 of 1"],
    ]
    models = [r[0] for r in rows]
    assert models == ["Qwen", "Gemma", "Nemotron", "Gemma", "Nemotron", "Nemotron", "Nemotron"]


def test_parity_table_shows_a_nemotron_spec_that_did_not_pass(tmp_path: Path) -> None:
    _parity_tree(tmp_path)
    path = tmp_path / "feasibility/models/nemotron/tier3/specs/B-zero.r50.parity.json"
    path.write_text(path.read_text().replace('"passed": true', '"passed": false'))
    rows = at.parity_table(tmp_path).rows
    assert [r[5] for r in rows if r[1:3] == ["Answer nothing", "50%"] and r[0] == "Nemotron"] == ["not passed"]


def test_parity_table_refuses_an_unknown_nemotron_arm(tmp_path: Path) -> None:
    _parity_tree(tmp_path)
    path = tmp_path / "feasibility/models/nemotron/tier3/specs/B-zero.r50.parity.json"
    path.write_text(path.read_text().replace('"arm": "B-zero"', '"arm": "X-arm"'))
    with pytest.raises(at.SourceError, match=r"X-arm"):
        at.parity_table(tmp_path)


def test_the_checks_row_of_the_behind_table_states_the_nemotron_parity_and_rescore(tmp_path: Path) -> None:
    tree.build_tree(tmp_path)
    numbers = pn.collect(tmp_path)
    row = next(r for r in at.behind_table(numbers).rows if r[0] == "Checks, section 2")
    assert "Parity on 3 layers of Gemma for 17 specifications" in row[1]
    assert "3 layers of Nemotron for 8 specifications" in row[1]
    assert "18 Nemotron records" in row[1] and "Qwen records" in row[1] and "Gemma records" in row[1]
    assert "0 mismatches" in row[1]


def test_kept_table_reads_the_i7_files(tmp_path: Path) -> None:
    logs = tmp_path / "feasibility/level2/logs"
    logs.mkdir(parents=True)
    (logs / "i7.P-REAP.r75.json").write_text(
        json.dumps({"details": {"arm": "P-REAP", "layers": 40, "compared": 1234, "mismatches": []}})
    )
    table = at.kept_table(tmp_path)
    assert table.rows == [["Standard pruning", "75%", "40", "1,234", "0"]]


def test_write_all_writes_every_table_and_list_on_the_real_results(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    root = repo / "measurements"
    if not (root / "feasibility/models/gemma4/tier3/specs").is_dir():
        pytest.skip("result files are not on this machine")
    numbers = json.loads((repo / "results/numbers.json").read_text())
    paths = at.write_all(root, numbers, tmp_path)
    names = {p.name for p in paths}
    assert {"tab_parity.tex", "tab_recipe.tex", "list_environment.tex", "list_protocol.tex"} <= names
    assert "list_models.tex" not in names  # the model and data lists need a Hugging Face cache (`hub=`)
    assert "tab_qwen4bit.tex" in names
    assert "560" in (tmp_path / "tab_qwen4bit.tex").read_text() and "599" in (tmp_path / "tab_qwen4bit.tex").read_text()


def test_spec_check_row_reads_the_gap_and_the_limit_from_the_file() -> None:
    text = "B-soup4-TIES layer 20: forward on 48 probe tokens: largest gap 2.384e-07, limit 4.822e-06\n0 problem(s)\n"
    row = at.spec_check_row("spec_check.B-soup4-TIES.r75.out", text)
    assert row == ["TIES", "75%", "20", "48", "0", "2.384e-07", "4.822e-06"]
    with pytest.raises(at.SourceError):
        at.spec_check_row("spec_check.x.out", "nothing")


def test_the_appendix_has_no_table_of_defects(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    root = repo / "measurements"
    if not (root / "feasibility/models/gemma4/tier3/specs").is_dir():
        pytest.skip("result files are not on this machine")
    numbers = json.loads((repo / "results/numbers.json").read_text())
    names = {p.name for p in at.write_all(root, numbers, tmp_path)}
    assert "tab_defects.tex" not in names
    assert "tab_protocol.tex" not in names
    for path in tmp_path.glob("*.tex"):
        text = path.read_text()
        for word in ("after the fix", "stored-score", "number check", "A0."):
            assert word not in text, (path.name, word)


def test_float32_limit_sentence_reads_its_figures_from_the_protocol() -> None:
    text = "... differs from a float64 one by up to 1.2e-5 on a cosine near 0.55 (two values in Gemma layer 4)."
    sentence = at.float32_limit(text)
    assert "1.2e-5" in sentence and "cosine near 0.55" in sentence
    with pytest.raises(at.SourceError):
        at.float32_limit("nothing")


def test_checks_document_gives_every_table_with_its_caption_as_markdown() -> None:
    a = at.Table("parity", "Parity of each arm.", ["Model", "Result"], [["Qwen", "passed"]])
    b = at.Table("behind", "Numbers behind statements.", ["Statement", "Numbers"], [["x|y", "1"]])
    text = at.checks_document([a, b])
    assert text.startswith("# ")
    assert "Parity of each arm." in text and "Numbers behind statements." in text
    assert "| Model | Result |" in text and "| Qwen | passed |" in text
    assert "x\\|y" in text
    assert text.index("Parity of each arm.") < text.index("Numbers behind statements.")


def test_write_all_writes_the_checks_document_when_asked(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    root = repo / "measurements"
    if not (root / "feasibility/models/gemma4/tier3/specs").is_dir():
        pytest.skip("result files are not on this machine")
    numbers = json.loads((repo / "results/numbers.json").read_text())
    md = tmp_path / "CHECKS.md"
    at.write_all(root, numbers, tmp_path / "gen", checks_md=md)
    text = md.read_text()
    for caption_start in ("Does each arm compute", "Numbers behind statements", "Qwen3.5-35B-A3B, full-precision"):
        assert caption_start in text
