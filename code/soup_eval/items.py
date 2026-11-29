"""Item files and item texts.

An item file (`items/<family>.<role>.json`) lists ids and the SHA-256 of each item's normalized text. The texts come
from the datasets at the revisions pinned in the item files, read with `load_table` of `tools/draw_items.py` (imported,
not copied), and every text is checked against its hash. The hub is never asked for a newer revision.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from soup_eval.schema import FAMILIES, ROLES

CODE_ROOT = Path(__file__).resolve().parents[1]  # code/
REPO_ROOT = CODE_ROOT.parent / "measurements"  # the study root: items/, runs/, feasibility/
DEFAULT_ITEMS = REPO_ROOT / "items"

# The columns each family needs: the text that is hashed, the text the prompt uses, the reference for the score.
FAMILY_COLUMNS: dict[str, tuple[str, ...]] = {
    "summary": ("article",),
    "math": ("question", "answer"),
    "code": ("task_id", "text", "code", "test_list", "test_setup_code"),
    "short_qa": ("context", "question", "answers"),
    "classification": ("text", "label"),
}


class ItemError(ValueError):
    """An item file or an item text that does not match what the draw recorded."""


def draw_items() -> ModuleType:
    """`tools/draw_items.py`, imported from the tools folder of the repository."""
    tools = str(CODE_ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import draw_items

    return draw_items


@dataclass(frozen=True)
class Item:
    family: str
    role: str
    item_id: int
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ItemFile:
    path: Path
    sha256: str
    family: str
    role: str
    dataset: str
    config: str | None
    split: str
    revision: str
    count: int
    ids: tuple[int, ...]
    entries: tuple[Mapping[str, Any], ...]


def load_item_file(items_dir: Path, family: str, role: str) -> ItemFile:
    if family not in FAMILIES:
        raise ItemError(f"family {family!r} is not one of {FAMILIES}")
    if role not in ROLES:
        raise ItemError(f"role {role!r} is not one of {ROLES}")
    path = Path(items_dir) / f"{family}.{role}.json"
    try:
        raw = path.read_bytes()
    except FileNotFoundError as error:
        raise ItemError(f"item file {path} not found") from error
    obj = json.loads(raw)
    if obj.get("family") != family:
        raise ItemError(f"{path.name}: family is {obj.get('family')!r}, expected {family!r}")
    if obj.get("role") != role:
        raise ItemError(f"{path.name}: role is {obj.get('role')!r}, expected {role!r}")
    entries = obj.get("items")
    ids = obj.get("ids")
    if not isinstance(entries, list) or not isinstance(ids, list):
        raise ItemError(f"{path.name}: no items or ids list")
    if [e.get("id") for e in entries] != ids:
        raise ItemError(f"{path.name}: the ids list and the ids of the items differ")
    if obj.get("count") != len(entries):
        raise ItemError(f"{path.name}: count {obj.get('count')} but {len(entries)} items")
    if not obj.get("revision"):
        raise ItemError(f"{path.name}: no dataset revision")
    return ItemFile(
        path, hashlib.sha256(raw).hexdigest(), family, role, obj["dataset"], obj.get("config"), obj["split"],
        obj["revision"], len(entries), tuple(ids), tuple(entries),
    )  # fmt: skip


def pinned_revisions(items_dir: Path, families: Sequence[str], roles: Sequence[str] = ROLES) -> dict[str, str]:
    """Dataset revision by repo, from the item files; every file of one dataset and the manifest must agree."""
    found: dict[str, str] = {}
    for family in families:
        for role in roles:
            if not (Path(items_dir) / f"{family}.{role}.json").exists():
                continue
            f = load_item_file(items_dir, family, role)
            if found.setdefault(f.dataset, f.revision) != f.revision:
                raise ItemError(f"{f.dataset}: item files carry two revisions ({found[f.dataset]}, {f.revision})")
    manifest_path = Path(items_dir) / "MANIFEST.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())["datasets"]
        for repo, revision in found.items():
            if manifest.get(repo, {}).get("revision") != revision:
                raise ItemError(f"{repo}: the revision of the item files differs from MANIFEST.json")
    return found


def pinned_source(revisions: Mapping[str, str]) -> Any:
    """A `HubSource` of `tools/draw_items.py` that reads each dataset at its pinned revision and never asks the hub."""
    base = draw_items().HubSource

    class PinnedSource(base):  # type: ignore[valid-type, misc]
        def __init__(self) -> None:
            super().__init__()
            self._revisions = dict(revisions)

        def revision(self, repo: str) -> str:
            if repo not in self._revisions:
                raise ItemError(f"{repo} is not pinned: refusing to read an unpinned revision")
            return self._revisions[repo]

    return PinnedSource()


def _row_of(spec: Any, entry: Mapping[str, Any], table: Mapping[str, Sequence[Any]], total: int, where: str) -> int:
    if spec.id_kind == "native":
        row = int(entry["id"])
    elif spec.id_kind == "shuffle":
        row = int(entry["native_row"])
    else:
        row = int(entry["position"])
    if not 0 <= row < total:
        raise ItemError(f"{where}: row {row} is outside the table of {total} rows")
    if spec.id_kind == "task_id" and int(table["task_id"][row]) != int(entry["id"]):
        raise ItemError(f"{where}: task_id at position {row} is {table['task_id'][row]}, the file says {entry['id']}")
    return row


def _fields(family: str, table: Mapping[str, Sequence[Any]], row: int) -> dict[str, Any]:
    if family == "short_qa":
        return {
            "context": table["context"][row],
            "question": table["question"][row],
            "answers": list(table["answers"][row]["text"]),
        }
    if family == "code":
        return {
            "text": table["text"][row],
            "code": table["code"][row],
            "test_list": list(table["test_list"][row]),
            "test_setup_code": table["test_setup_code"][row],
        }
    if family == "classification":
        return {"text": table["text"][row], "label": int(table["label"][row])}
    return {c: table[c][row] for c in FAMILY_COLUMNS[family]}


def load_items(items_dir: Path, family: str, role: str, source: Any, limit: int | None = None) -> list[Item]:
    """The items of one family and role, in the order of the item file, each text checked against its hash."""
    di = draw_items()
    file = load_item_file(items_dir, family, role)
    spec = next(s for s in di.PLAN if s.name == family)
    if source.revision(spec.repo) != file.revision:
        raise ItemError(f"{file.path.name}: the source reads {spec.repo} at another revision than the file pins")
    table = di.load_table(source, spec, list(FAMILY_COLUMNS[family]))
    total = len(table[FAMILY_COLUMNS[family][0]])
    chosen = file.entries if limit is None else file.entries[:limit]
    out = []
    for entry in chosen:
        where = f"{file.path.name} item {entry['id']}"
        row = _row_of(spec, entry, table, total, where)
        text = " ".join(str(table[c][row]) for c in spec.text_columns)
        if di.text_sha256(text) != entry["sha256"]:
            raise ItemError(f"{where}: the text does not match the recorded hash (wrong revision or row)")
        out.append(Item(family, role, int(entry["id"]), _fields(family, table, row)))
    return out
