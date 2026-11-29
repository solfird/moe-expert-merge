"""Load and validate the record files of one role.

Everything that can be wrong is reported at once, with the file, the line or the item ids, and nothing is returned
when anything is wrong. In particular a score is never dropped: a null score outside Summary, a pending or missing
jury verdict, a duplicated or missing item id are errors.

Checks, per expected run of the plan (arm, rate, draw):
- the run folder, `meta.json` (a JSON object) and `records.<family>.jsonl` for every family of the plan exist;
- every line has the keys of the record schema with the right types, and `arm`, `rate`, `draw`, `role`, `family`
  equal what the folder and the file name say;
- the item ids of the file equal the ids of `items/<family>.<role>.json`: same set, none duplicated;
- a non-summary score is 0 or 1 (an integer); a summary score is the jury verdict of
  `runs/<role>/jury/verdicts.jsonl` (key `<arm>|<rate>|<draw>|<item_id>`); the record's own summary score may be null,
  and if it is not null it must equal the verdict. A null `accepted` is a pending verdict and an error.
Full is part of every plan (see `StudyPlan`), so a missing Full run is reported like any other missing run.
Runs on disk that are not in the plan are ignored.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .data import FormatCounts, RoleData
from .schema import FORMAT_FLAGS, ROLES, StudyPlan

_SHOWN = 20
_RECORD_KEYS = (
    "arm",
    "rate",
    "draw",
    "role",
    "family",
    "item_id",
    "output",
    "score",
    "aux",
    "format",
    "n_prompt",
    "n_gen",
)


class LoadError(Exception):
    """One or more problems with the files of a role. `problems` lists every one of them, one line each."""

    def __init__(self, problems: Sequence[str], role: str = "?") -> None:
        self.problems = list(problems)
        self.role = role
        super().__init__(self._text())

    def _text(self) -> str:
        n = len(self.problems)
        lines = [f"{n} problem{'s' if n != 1 else ''} while loading role {self.role!r}:"]
        lines += [f"  - {p}" for p in self.problems]
        return "\n".join(lines)


def _shown(values: Sequence[Any]) -> str:
    cut = list(values)[:_SHOWN]
    text = repr(cut)
    if len(values) > _SHOWN:
        text += f" ({len(values)} in all, first {_SHOWN} shown)"
    return text


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _read_json_lines(path: Path, problems: list[str]) -> tuple[list[tuple[int, dict[str, Any]]], bytes]:
    raw = path.read_bytes()
    rows: list[tuple[int, dict[str, Any]]] = []
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        problems.append(f"{path}: not valid UTF-8")
        return rows, raw
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as error:
            problems.append(f"{path}:{number}: invalid JSON ({error.msg})")
            continue
        if not isinstance(parsed, dict):
            problems.append(f"{path}:{number}: line is not a JSON object")
            continue
        rows.append((number, parsed))
    return rows, raw


def load_item_ids(items_dir: Path | str, family: str, role: str) -> tuple[int, ...]:
    """Ids of the committed item file `<items_dir>/<family>.<role>.json`, in file order. Raises LoadError."""
    ids, problem, _ = _read_item_file(Path(items_dir) / f"{family}.{role}.json")
    if ids is None:
        raise LoadError([problem or "unreadable item file"], role)
    return ids


def _read_item_file(path: Path) -> tuple[tuple[int, ...] | None, str | None, bytes]:
    if not path.is_file():
        return None, f"missing item file: {path}", b""
    raw = path.read_bytes()
    try:
        ids = json.loads(raw)["ids"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None, f"invalid item file (no 'ids' list): {path}", raw
    if not isinstance(ids, list) or not all(_is_int(i) for i in ids):
        return None, f"invalid item file ('ids' must be a list of integers): {path}", raw
    if len(set(ids)) != len(ids):
        duplicated = sorted({i for i in ids if ids.count(i) > 1})
        return None, f"item file has duplicate ids {_shown(duplicated)}: {path}", raw
    return tuple(ids), None, raw


# ---- verdicts -------------------------------------------------------------------------------------------------


def _read_verdicts(path: Path, problems: list[str]) -> dict[tuple[str, int, int], dict[int, bool | None]]:
    verdicts: dict[tuple[str, int, int], dict[int, bool | None]] = {}
    rows, _ = _read_json_lines(path, problems)
    seen: set[str] = set()
    for number, row in rows:
        missing = [k for k in ("key", "accepted", "votes") if k not in row]
        if missing:
            problems.append(f"{path}:{number}: missing keys {missing}")
            continue
        key, accepted = row["key"], row["accepted"]
        parts = key.split("|") if isinstance(key, str) else []
        if len(parts) != 4 or not (
            parts[1].lstrip("-").isdigit() and parts[2].lstrip("-").isdigit() and parts[3].lstrip("-").isdigit()
        ):
            problems.append(
                f"{path}:{number}: malformed jury verdict key {key!r}, expected '<arm>|<rate>|<draw>|<item_id>'"
            )
            continue
        if accepted is not None and not isinstance(accepted, bool):
            problems.append(f"{path}:{number}: accepted must be true, false or null, got {accepted!r}")
            continue
        if key in seen:
            problems.append(f"{path}:{number}: duplicated jury verdict key {key!r}")
            continue
        seen.add(key)
        verdicts.setdefault((parts[0], int(parts[1]), int(parts[2])), {})[int(parts[3])] = accepted
    return verdicts


# ---- records ----------------------------------------------------------------------------------------------------


class _RunFile:
    """What one `records.<family>.jsonl` gave: scores by item id, format flags by item id, outputs by item id."""

    def __init__(self) -> None:
        self.scores: dict[int, int] = {}
        self.flags: dict[int, tuple[bool, ...]] = {}
        self.outputs: dict[int, str] = {}


def _check_row(row: dict[str, Any], where: str, expected: dict[str, Any], family: str, problems: list[str]) -> bool:
    """Schema checks of one line, except the score. Returns False when the item id cannot be used."""
    missing = [k for k in _RECORD_KEYS if k not in row]
    if missing:
        problems.append(f"{where}: missing keys {missing}")
        return False
    usable = True
    for field, want in expected.items():
        if row[field] != want or type(row[field]) is not type(want):
            problems.append(f"{where}: {field!r} is {row[field]!r}, expected {want!r}")
    if not _is_int(row["item_id"]):
        problems.append(f"{where}: item_id must be an integer, got {row['item_id']!r}")
        usable = False
    if not isinstance(row["output"], str):
        problems.append(f"{where}: output must be a string, got {type(row['output']).__name__}")
    for field in ("n_prompt", "n_gen"):
        if not _is_int(row[field]) or row[field] < 0:
            problems.append(f"{where}: {field} must be a non-negative integer, got {row[field]!r}")
    fmt = row["format"]
    if not isinstance(fmt, dict) or set(fmt) != set(FORMAT_FLAGS) or not all(isinstance(v, bool) for v in fmt.values()):
        problems.append(f"{where}: format must have exactly four booleans {FORMAT_FLAGS}, got {fmt!r}")
    aux = row["aux"]
    if family == "short_qa":
        ok = (
            isinstance(aux, dict)
            and set(aux) == {"em", "f1"}
            and _is_int(aux["em"])
            and aux["em"] in (0, 1)
            and isinstance(aux["f1"], int | float)
            and not isinstance(aux["f1"], bool)
            and 0 <= aux["f1"] <= 1
        )
        if not ok:
            problems.append(
                f'{where}: aux must be {{"em": 0 or 1, "f1": a number from 0 to 1}} for short_qa, got {aux!r}'
            )
    elif aux != {}:
        problems.append(f"{where}: aux must be {{}} outside short_qa, got {aux!r}")
    return usable


def _read_run_file(
    path: Path,
    *,
    family: str,
    expected: dict[str, Any],
    expected_ids: tuple[int, ...],
    verdicts: dict[int, bool | None],
    problems: list[str],
    item_file: Path,
    sources: dict[str, str],
    root: Path,
) -> _RunFile | None:
    local: list[str] = []
    rows, raw = _read_json_lines(path, local)
    sources[_relative(path, root)] = _sha256(raw)
    result = _RunFile()
    seen: list[int] = []
    bad_score: list[int] = []
    pending: list[int] = []
    verdict_missing: list[int] = []
    verdict_pending: list[int] = []
    contradicts: list[int] = []
    for number, row in rows:
        usable = _check_row(row, f"{path}:{number}", expected, family, local)
        if not usable:
            continue
        item_id, score = row["item_id"], row["score"]
        seen.append(item_id)
        result.outputs[item_id] = row["output"]
        fmt = row["format"]
        if isinstance(fmt, dict) and set(fmt) == set(FORMAT_FLAGS):
            result.flags[item_id] = tuple(bool(fmt[f]) for f in FORMAT_FLAGS)
        if family == "summary":
            if score is not None and not (type(score) is int and score in (0, 1)):
                bad_score.append(item_id)
                continue
            if item_id not in verdicts:
                verdict_missing.append(item_id)
            elif verdicts[item_id] is None:
                verdict_pending.append(item_id)
            else:
                verdict = int(verdicts[item_id])  # type: ignore[arg-type]
                if score is not None and score != verdict:
                    contradicts.append(item_id)
                result.scores[item_id] = verdict
        elif score is None:
            pending.append(item_id)
        elif type(score) is not int or score not in (0, 1):
            bad_score.append(item_id)
        else:
            result.scores[item_id] = score
    expected_set, seen_set = set(expected_ids), set(seen)
    parts = []
    if expected_set - seen_set:
        parts.append(f"missing item ids {_shown(sorted(expected_set - seen_set))}")
    if seen_set - expected_set:
        parts.append(f"unexpected item ids {_shown(sorted(seen_set - expected_set))}")
    duplicated = sorted({i for i in seen if seen.count(i) > 1}) if len(seen) != len(seen_set) else []
    if duplicated:
        parts.append(f"duplicated item ids {_shown(duplicated)}")
    if parts:
        local.append(f"{path}: item ids differ from {item_file}: " + "; ".join(parts))
    if pending:
        local.append(f"{path}: pending score (null) for item ids {_shown(sorted(pending))}")
    if bad_score:
        local.append(f"{path}: score must be 0 or 1 (an integer) for item ids {_shown(sorted(bad_score))}")
    if verdict_missing:
        local.append(f"missing jury verdicts: {path.parent}: item ids {_shown(sorted(verdict_missing))}")
    if verdict_pending:
        keys = [f"{expected['arm']}|{expected['rate']}|{expected['draw']}|{i}" for i in sorted(verdict_pending)]
        local.append(f"pending jury verdict (accepted is null): {path.parent}: keys {_shown(keys)}")
    if contradicts:
        local.append(f"{path}: score contradicts the jury verdict for item ids {_shown(sorted(contradicts))}")
    problems.extend(local)
    return None if local else result


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def load_role(runs_dir: Path | str, items_dir: Path | str, role: str, plan: StudyPlan | None = None) -> RoleData:
    """Load every run of `plan` for `role`, validated against the committed item files. Raises LoadError."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}, expected one of {ROLES}")
    plan = plan or StudyPlan.default()
    runs_dir, items_dir = Path(runs_dir), Path(items_dir)
    problems: list[str] = []
    sources: dict[str, str] = {}

    item_ids: dict[str, tuple[int, ...]] = {}
    item_files: dict[str, Path] = {}
    for family in plan.families:
        item_files[family] = items_dir / f"{family}.{role}.json"
        ids, problem, raw = _read_item_file(item_files[family])
        if ids is None:
            problems.append(problem or f"unreadable item file: {item_files[family]}")
            continue
        item_ids[family] = ids
        sources[_relative(item_files[family], items_dir.parent)] = _sha256(raw)

    verdict_path = runs_dir / role / "jury" / "verdicts.jsonl"
    verdicts: dict[tuple[str, int, int], dict[int, bool | None]] = {}
    if "summary" in plan.families:
        if verdict_path.is_file():
            verdicts = _read_verdicts(verdict_path, problems)
            sources[_relative(verdict_path, runs_dir.parent)] = _sha256(verdict_path.read_bytes())
        else:
            problems.append(f"missing jury verdict file: {verdict_path}")

    vectors: dict[tuple[str, int], dict[str, dict[int, np.ndarray]]] = {}
    format_counts: dict[tuple[str, int, int, str], FormatCounts] = {}
    full_identity_outputs: dict[str, dict[str, dict[int, str]]] = {}
    for arm, rate, draw in plan.expected_runs():
        folder = runs_dir / role / arm / f"r{rate}" / f"D{draw}"
        if not folder.is_dir():
            problems.append(f"missing run folder: {folder}")
            continue
        meta = folder / "meta.json"
        if not meta.is_file():
            problems.append(f"missing meta.json: {meta}")
        else:
            raw_meta = meta.read_bytes()
            sources[_relative(meta, runs_dir.parent)] = _sha256(raw_meta)
            try:
                if not isinstance(json.loads(raw_meta), dict):
                    problems.append(f"meta.json is not a JSON object: {meta}")
            except json.JSONDecodeError as error:
                problems.append(f"invalid meta.json ({error.msg}): {meta}")
        for family in plan.families:
            path = folder / f"records.{family}.jsonl"
            if not path.is_file():
                problems.append(f"missing records file: {path}")
                continue
            if family not in item_ids:
                continue  # the item file problem is already listed
            parsed = _read_run_file(
                path,
                family=family,
                expected={"arm": arm, "rate": rate, "draw": draw, "role": role, "family": family},
                expected_ids=item_ids[family],
                verdicts=verdicts.get((arm, rate, draw), {}),
                problems=problems,
                item_file=item_files[family],
                sources=sources,
                root=runs_dir.parent,
            )
            if parsed is None:
                continue
            vectors.setdefault((arm, rate), {}).setdefault(family, {})[draw] = np.array(
                [parsed.scores[i] for i in item_ids[family]], dtype=np.uint8
            )
            flags = np.array([parsed.flags[i] for i in item_ids[family]], dtype=bool).reshape(-1, len(FORMAT_FLAGS))
            correct = np.array([parsed.scores[i] for i in item_ids[family]], dtype=bool)
            any_flag = flags.any(axis=1)
            format_counts[(arm, rate, draw, family)] = FormatCounts(
                n_items=len(item_ids[family]),
                flags={f: int(flags[:, k].sum()) for k, f in enumerate(FORMAT_FLAGS)},
                any_flag=int(any_flag.sum()),
                cut_or_repeat_scored_correct=int(((flags[:, 1] | flags[:, 2]) & correct).sum()),
                empty_or_unparseable_scored_correct=int(((flags[:, 0] | flags[:, 3]) & correct).sum()),
            )
            if arm in ("Full", "Identity"):
                full_identity_outputs.setdefault(arm, {})[family] = parsed.outputs

    if problems:
        raise LoadError(problems, role)

    scores: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for key, per_family in vectors.items():
        scores[key] = {f: np.stack([per_family[f][d] for d in sorted(per_family[f])]) for f in plan.families}
    identity_differences: dict[str, int] = {}
    if "Full" in full_identity_outputs and "Identity" in full_identity_outputs:
        for family in plan.families:
            full_out = full_identity_outputs["Full"][family]
            identity_out = full_identity_outputs["Identity"][family]
            identity_differences[family] = sum(1 for i in item_ids[family] if full_out[i] != identity_out[i])
    return RoleData(
        role=role,
        item_ids=item_ids,
        scores=scores,
        format_counts=format_counts,
        identity_differences=identity_differences,
        sources=sources,
    )
