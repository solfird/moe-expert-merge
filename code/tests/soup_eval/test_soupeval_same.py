"""`soup_eval same`: two record sets, item by item, on `output`. For I1 (Identity against Full) and I2 (Full twice)."""

from __future__ import annotations

from pathlib import Path

import pytest

from soup_eval import cli, compare, records, schema

FLAGS = {"empty": False, "cut": False, "repeat": False, "unparseable": False}


def rec(item_id: int, output: str, family: str = "math") -> dict:
    return {
        "arm": "Full", "rate": 0, "draw": 0, "role": "design", "family": family, "item_id": item_id, "output": output,
        "score": 1 if family != "summary" else None, "aux": {} if family != "short_qa" else {"em": 1, "f1": 1.0},
        "format": dict(FLAGS), "n_prompt": 10, "n_gen": 5,
    }  # fmt: skip


def write(folder: Path, *recs: dict) -> Path:
    for r in recs:
        records.append_record(schema.records_path(folder, r["family"]), r)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def test_identical_outputs(tmp_path: Path) -> None:
    a = write(tmp_path / "a", rec(1, "x"), rec(2, "y"))
    b = write(tmp_path / "b", rec(2, "y"), rec(1, "x"))  # the order does not matter
    report = compare.compare_runs(a, b)
    assert report.identical and report.compared == {"math": 2}


def test_a_different_output_is_listed_by_item_id(tmp_path: Path) -> None:
    a = write(tmp_path / "a", rec(1, "x"), rec(2, "y"), rec(3, "z"))
    b = write(tmp_path / "b", rec(1, "x"), rec(2, "Y"), rec(3, "z "))
    report = compare.compare_runs(a, b)
    assert not report.identical and report.differing == {"math": [2, 3]}


def test_only_the_output_is_compared(tmp_path: Path) -> None:
    other = rec(1, "x")
    other.update(score=0, n_gen=99, n_prompt=1)
    assert compare.compare_runs(write(tmp_path / "a", rec(1, "x")), write(tmp_path / "b", other)).identical


def test_an_item_in_one_side_only_is_a_difference(tmp_path: Path) -> None:
    a = write(tmp_path / "a", rec(1, "x"), rec(2, "y"))
    b = write(tmp_path / "b", rec(1, "x"), rec(3, "y"))
    report = compare.compare_runs(a, b)
    assert not report.identical
    assert report.only_a == {"math": [2]} and report.only_b == {"math": [3]} and report.differing == {}


def test_every_family_of_either_folder_is_compared(tmp_path: Path) -> None:
    a = write(tmp_path / "a", rec(1, "x"), rec(5, "s", "summary"))
    b = write(tmp_path / "b", rec(1, "x"))
    report = compare.compare_runs(a, b)
    assert report.only_a == {"summary": [5]} and report.compared == {"math": 1, "summary": 0}


def test_families_can_be_chosen(tmp_path: Path) -> None:
    a = write(tmp_path / "a", rec(1, "x"), rec(5, "s", "summary"))
    b = write(tmp_path / "b", rec(1, "x"))
    assert compare.compare_runs(a, b, families=["math"]).identical


def test_nothing_to_compare_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with pytest.raises(compare.CompareError, match="nothing to compare"):
        compare.compare_runs(tmp_path / "a", tmp_path / "b")
    with pytest.raises(compare.CompareError, match="not a folder"):
        compare.compare_runs(tmp_path / "a", tmp_path / "missing")


def test_a_broken_record_file_is_an_error_not_a_skip(tmp_path: Path) -> None:
    a = write(tmp_path / "a", rec(1, "x"))
    b = write(tmp_path / "b", rec(1, "x"))
    schema.records_path(b, "math").write_text("garbage\n")
    with pytest.raises(records.RecordFileError):
        compare.compare_runs(a, b)


# ---- the command ----------------------------------------------------------------------------------------------------


def test_the_command_exits_0_when_identical(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = write(tmp_path / "a", rec(1, "x"))
    b = write(tmp_path / "b", rec(1, "x"))
    assert cli.main(["same", "--a", str(a), "--b", str(b)]) == 0
    assert "identical" in capsys.readouterr().out


def test_the_command_exits_1_and_names_the_differing_items(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = write(tmp_path / "a", rec(1, "x"), rec(2, "y"), rec(7, "z"))
    b = write(tmp_path / "b", rec(1, "x"), rec(2, "Y"), rec(7, "Z"))
    assert cli.main(["same", "--a", str(a), "--b", str(b)]) == 1
    out = capsys.readouterr().out
    assert "differ math: 2, 7" in out


def test_the_command_names_items_present_on_one_side(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = write(tmp_path / "a", rec(1, "x"), rec(2, "y"))
    b = write(tmp_path / "b", rec(1, "x"))
    assert cli.main(["same", "--a", str(a), "--b", str(b)]) == 1
    assert "only in a math: 2" in capsys.readouterr().out


def test_the_command_exits_2_on_a_usage_problem(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "a").mkdir()
    assert cli.main(["same", "--a", str(tmp_path / "a"), "--b", str(tmp_path / "nope")]) == 2
    assert "not a folder" in capsys.readouterr().err
    assert cli.main(["same", "--a", str(tmp_path / "a")]) == 2


def test_a_repeat_folder_sits_inside_its_run_folder_and_is_compared_with_it(tmp_path: Path) -> None:
    main_folder = schema.run_dir(tmp_path, "design", "Full", 0, 0)
    repeat_folder = schema.run_dir(tmp_path, "design", "Full", 0, 0, repeat=1)
    write(main_folder, rec(1, "x"))
    write(repeat_folder, rec(1, "x"))
    assert repeat_folder == main_folder / "repeat1"
    assert compare.compare_runs(main_folder, repeat_folder).identical
