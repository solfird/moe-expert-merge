"""Record files: appended one complete line at a time, resumable, a torn tail repaired, one writer at a time."""

from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path

import pytest

from soup_eval import records, schema

FLAGS = {"empty": False, "cut": False, "repeat": False, "unparseable": False}


def rec(item_id: int, **over: object) -> dict:
    base = {
        "arm": "Full", "rate": 0, "draw": 0, "role": "design", "family": "math", "item_id": item_id,
        "output": f"The answer is {item_id}.", "score": 1, "aux": {}, "format": dict(FLAGS), "n_prompt": 10, "n_gen": 5,
    }  # fmt: skip
    base.update(over)
    return base


def test_append_and_read_back(tmp_path: Path) -> None:
    path = tmp_path / "records.math.jsonl"
    records.append_record(path, rec(1))
    records.append_record(path, rec(2))
    assert [r["item_id"] for r in records.read_records(path)] == [1, 2]
    assert path.read_text().count("\n") == 2


def test_a_record_is_one_line_in_the_contract_order(tmp_path: Path) -> None:
    path = tmp_path / "records.math.jsonl"
    records.append_record(path, rec(1, output="line one\nline two" + chr(0x2028) + "x"))
    text = path.read_text()
    assert text.count("\n") == 1 and chr(0x2028) not in text
    assert list(json.loads(text)) == list(schema.RECORD_KEYS)


def test_a_bad_record_is_refused_and_nothing_is_written(tmp_path: Path) -> None:
    path = tmp_path / "records.math.jsonl"
    with pytest.raises(schema.SchemaError):
        records.append_record(path, rec(1, score=7))
    assert not path.exists()


def test_the_file_family_must_match_the_record(tmp_path: Path) -> None:
    with pytest.raises(schema.SchemaError, match="family"):
        records.append_record(tmp_path / "records.code.jsonl", rec(1))


def test_a_duplicate_item_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "records.math.jsonl"
    records.append_record(path, rec(1))
    with pytest.raises(records.DuplicateRecord):
        records.append_record(path, rec(1, output="other"))
    assert len(records.read_records(path)) == 1


def test_done_ids(tmp_path: Path) -> None:
    path = tmp_path / "records.math.jsonl"
    assert records.done_ids(path) == set()
    records.append_record(path, rec(4))
    records.append_record(path, rec(9))
    assert records.done_ids(path) == {4, 9}


def test_a_torn_last_line_is_cut_before_the_resume(tmp_path: Path) -> None:
    path = tmp_path / "records.math.jsonl"
    records.append_record(path, rec(1))
    good = path.read_bytes()
    with path.open("ab") as f:
        f.write(b'{"arm": "Full", "rate": 0, "dra')  # a crash in the middle of a write
    assert records.repair_tail(path) is True
    assert path.read_bytes() == good
    assert records.repair_tail(path) is False
    records.append_record(path, rec(2))
    assert [r["item_id"] for r in records.read_records(path)] == [1, 2]


def test_a_complete_last_line_without_newline_is_kept_if_valid_else_cut(tmp_path: Path) -> None:
    path = tmp_path / "records.math.jsonl"
    path.write_text(json.dumps(rec(1)))  # valid JSON record, newline missing
    assert records.repair_tail(path) is True  # the record is complete: only the newline is added
    assert [r["item_id"] for r in records.read_records(path)] == [1]
    path.write_text(json.dumps(rec(1)) + "\n" + json.dumps(rec(2))[:-5])
    assert records.repair_tail(path) is True
    assert [r["item_id"] for r in records.read_records(path)] == [1]


def test_a_broken_line_in_the_middle_is_an_error_not_a_silent_skip(tmp_path: Path) -> None:
    path = tmp_path / "records.math.jsonl"
    path.write_text(json.dumps(rec(1)) + "\nGARBAGE\n" + json.dumps(rec(2)) + "\n")
    with pytest.raises(records.RecordFileError, match="line 2"):
        records.read_records(path)


def test_a_record_that_breaks_the_schema_in_the_file_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "records.math.jsonl"
    bad = rec(1)
    del bad["aux"]
    path.write_text(json.dumps(bad) + "\n")
    with pytest.raises(records.RecordFileError, match="line 1"):
        records.read_records(path)


def test_rewrite_replaces_the_file_atomically(tmp_path: Path) -> None:
    path = tmp_path / "records.math.jsonl"
    records.append_record(path, rec(1, score=0))
    records.rewrite_records(path, [rec(1, score=1), rec(2)])
    assert [(r["item_id"], r["score"]) for r in records.read_records(path)] == [(1, 1), (2, 1)]
    assert [p.name for p in tmp_path.iterdir()] == ["records.math.jsonl"]


def test_rewrite_refuses_duplicates_and_keeps_the_old_file(tmp_path: Path) -> None:
    path = tmp_path / "records.math.jsonl"
    records.append_record(path, rec(1))
    with pytest.raises(records.DuplicateRecord):
        records.rewrite_records(path, [rec(1), rec(1)])
    assert [r["item_id"] for r in records.read_records(path)] == [1]
    assert [p.name for p in tmp_path.iterdir()] == ["records.math.jsonl"]


def test_a_second_writer_cannot_take_the_lock(tmp_path: Path) -> None:
    with records.run_lock(tmp_path), pytest.raises(records.RunLocked), records.run_lock(tmp_path):
        pass
    with records.run_lock(tmp_path):  # released
        pass


def _hold(folder: str, ready: multiprocessing.synchronize.Event, release: multiprocessing.synchronize.Event) -> None:
    with records.run_lock(Path(folder)):
        ready.set()
        release.wait(20)


def test_the_lock_holds_across_processes(tmp_path: Path) -> None:
    ctx = multiprocessing.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    proc = ctx.Process(target=_hold, args=(str(tmp_path), ready, release))
    proc.start()
    try:
        assert ready.wait(30)
        with pytest.raises(records.RunLocked), records.run_lock(tmp_path):
            pass
    finally:
        release.set()
        proc.join(30)
    assert os.path.exists(tmp_path)
