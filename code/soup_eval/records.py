"""Record files: `records.<family>.jsonl`, one JSON line per item.

A record is appended only when it is complete: it is built after generation and scoring, validated against the
schema, and written with one `write` call followed by `fsync`. A crash can leave at most a torn last line, which
`repair_tail` cuts before a resume. One writer at a time per run folder (`run_lock`).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from soup_eval import schema


class RecordFileError(ValueError):
    """A record file with a line that is not a valid record."""


class DuplicateRecord(ValueError):
    """An item that already has a record in the file."""


class RunLocked(RuntimeError):
    """Another process is writing this run folder."""


def encode_record(rec: Mapping[str, Any]) -> bytes:
    """One validated record as one line of ASCII JSON in the order of the contract."""
    schema.validate_record(rec)
    ordered = {key: rec[key] for key in schema.RECORD_KEYS}
    return (json.dumps(ordered, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def _family_of(path: Path) -> str:
    name = path.name
    if not (name.startswith("records.") and name.endswith(".jsonl")):
        raise schema.SchemaError(f"{name} is not a record file name (records.<family>.jsonl)")
    return name[len("records.") : -len(".jsonl")]


def _check_family(path: Path, rec: Mapping[str, Any]) -> None:
    if rec.get("family") != _family_of(path):
        raise schema.SchemaError(f"record family {rec.get('family')!r} does not match the file {path.name}")


def read_records(path: Path) -> list[dict[str, Any]]:
    """Every record of a file, each checked against the schema. A bad line is an error, never skipped."""
    if not path.exists():
        return []
    out = []
    for number, line in enumerate(path.read_bytes().decode("utf-8").split("\n"), 1):
        if not line:
            continue
        try:
            rec = json.loads(line)
            schema.validate_record(rec)
            _check_family(path, rec)
        except (json.JSONDecodeError, schema.SchemaError) as error:
            raise RecordFileError(f"{path.name} line {number}: {error}") from error
        out.append(rec)
    return out


def done_ids(path: Path) -> set[int]:
    return {int(r["item_id"]) for r in read_records(path)}


def append_record(path: Path, rec: Mapping[str, Any]) -> None:
    """Append one complete record. Refuses a record that breaks the schema, or an item that is already there."""
    _check_family(path, rec)
    data = encode_record(rec)
    if int(rec["item_id"]) in done_ids(path):
        raise DuplicateRecord(f"{path.name}: item {rec['item_id']} already has a record")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        written = os.write(fd, data)
        if written != len(data):
            raise OSError(f"short write to {path}: {written} of {len(data)} bytes")
        os.fsync(fd)
    finally:
        os.close(fd)


def repair_tail(path: Path) -> bool:
    """Make the file end with a complete line. Returns True if it changed the file.

    A last line without a newline is kept (and given its newline) when it is a valid record, and cut otherwise.
    """
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    cut = data.rfind(b"\n") + 1
    tail = data[cut:]
    try:
        rec = json.loads(tail.decode("utf-8"))
        schema.validate_record(rec)
        _check_family(path, rec)
        keep = data + b"\n"
    except (json.JSONDecodeError, UnicodeDecodeError, schema.SchemaError):
        keep = data[:cut]
    with path.open("r+b") as f:
        f.truncate(0)
        f.write(keep)
        f.flush()
        os.fsync(f.fileno())
    return True


def rewrite_records(path: Path, recs: Sequence[Mapping[str, Any]]) -> None:
    """Replace the file by `recs`, all validated, all different items, through a temporary file and a rename."""
    lines = []
    seen: set[int] = set()
    for rec in recs:
        _check_family(path, rec)
        lines.append(encode_record(rec))
        item = int(rec["item_id"])
        if item in seen:
            raise DuplicateRecord(f"{path.name}: item {item} twice")
        seen.add(item)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".rewrite-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(b"".join(lines))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


@contextlib.contextmanager
def run_lock(folder: Path) -> Iterator[None]:
    """An exclusive lock on a run folder; a second process that asks for it gets `RunLocked`."""
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(folder / ".lock", os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RunLocked(f"{folder} is being written by another process") from error
        yield
    finally:
        os.close(fd)
