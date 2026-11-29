# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "datasets==5.1.0",
#     "numpy==2.5.4",
# ]
# ///
"""Draw the evaluation and calibration items of PROTOCOL.md section 2 and write them to `items/`.

    uv run tools/draw_items.py [--provenance notes/item-provenance.json] [--items items] [--force]
    uv run tools/draw_items.py --check [--items items]

The draw follows PROTOCOL.md section 2 and amendment A0.5, nothing else. Seed 20261119. Per family, validation is
drawn first, then test, without replacement, from the clean pool of section 2.1. Design items come from the touched
ranges listed there. Five disjoint calibration draws of 128 prompts per source follow section 2.2.

Each file `items/<family>.<role>.json` and `items/calibration.D<n>.json` records the dataset, split, hub revision,
id convention, the ids (in draw order) and the SHA-256 of each item's normalized text. `items/MANIFEST.json` records
counts, seed, library versions and exclusion counts. A second run gives byte-identical files.

`--check` is invariant I5 of section 10: it fails when an item id, or a normalized text hash, appears in two roles.

Amendment A0.11: an item whose normalized text equals the text of any item touched by an earlier study is touched,
whatever its id. Such items are removed from every pool before the draw, and the count removed per pool is printed
and written to the manifest. The Code design set is the first 50 touched MBPP items in increasing task_id.

Amendment A0.12 (replacements). `tools/leakage_audit.py` lists the items that overlap another role. The draw replaces
each of them, in the same slot, by the next accepted item of the same seeded walk:

    uv run tools/draw_items.py --replace-from audits/leakage-<date>-round<N>.json

The command adds the items of the audit's `a0_12.replace` list to `items/replacements.json` as the next round, draws
again and rewrites the item files, the manifest and `replacements.json`. A plain `uv run tools/draw_items.py` reads
`items/replacements.json` and gives the same bytes. For validation and test, the replacement is the next accepted item
of the walk after the last test item (the passage rule, the article rule, A0.11 and the design keys apply). For a
calibration prompt it is the next unused item of the permutation after the last slice. The removed item's passage or
text stays blocked. No other id changes, so the number of changed ids equals the number of replacements. The file
records, for each replacement, the family, the role, the removed id, the replacement id, the round and the reason
(the pair and its measures). The manifest logs the same entries and the SHA-256 of the file. A recorded replacement id
must equal what the walk gives. Without `items/replacements.json` the draw is the plain draw of A0.11.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import re
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property, partial
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

import item_provenance as ip
import numpy as np

# The public datasets need no account. Keep a stored token out of the requests and out of telemetry.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

SEED = 20261119

_WORD = re.compile(r"[^\W_]+")


class ProvenanceError(ValueError):
    """The provenance file or a dataset does not match what the protocol relies on."""


# --------------------------------------------------------------------------------------
# normalized text (PROTOCOL A0.5: lowercase, no punctuation)


def normalize_text(text: str) -> str:
    """Lowercase, every run of letters and digits kept, all else removed, one space between words."""
    return " ".join(_WORD.findall(text.lower()))


def text_sha256(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# provenance


@dataclass(frozen=True)
class ProvenanceSets:
    total: int
    clean: frozenset[int]
    touched: frozenset[int]


def provenance_sets(prov: Mapping[str, Any], key: str) -> ProvenanceSets:
    """Clean and touched ids of one dataset key. They must partition [0, total)."""
    entry = prov["datasets"].get(key)
    if entry is None:
        raise ProvenanceError(f"dataset {key!r} is missing from the provenance file")
    clean = frozenset(ip.expand(entry["clean"]["ranges"]))
    touched = frozenset(ip.expand(entry["touched"]["ranges"]))
    total = int(entry["total"])
    for role, ids in (("clean", clean), ("touched", touched)):
        if len(ids) != entry[role]["count"]:
            raise ProvenanceError(
                f"{key}: {role} count {entry[role]['count']} differs from its ranges ({len(ids)})"
            )
    if clean & touched or (clean | touched) != frozenset(range(total)):
        raise ProvenanceError(
            f"{key}: clean and touched ids are not a partition of 0..{total - 1}"
        )
    return ProvenanceSets(total=total, clean=clean, touched=touched)


class PoolExhausted(RuntimeError):
    """The eligible pool has fewer items than the protocol asks for."""


# --------------------------------------------------------------------------------------
# the draw


@dataclass(frozen=True)
class FamilyDraw:
    validation: list[int]
    test: list[int]
    skipped_validation: int  # candidates passed over because they share a passage or article with a selected item
    skipped_test: int
    spare: list[int] = field(
        default_factory=list
    )  # the next accepted items of the walk, for replacements (A0.12)


def accepted_sequence(
    pool: Sequence[int], key: Callable[[int], str], seen: set[str], seed: int
) -> Iterator[tuple[int, int]]:
    """Walk one seeded permutation of the sorted pool and yield (item, skipped before it) for every accepted item.

    An item is accepted when its key (passage, article or text) is not yet in `seen`. `seen` is updated in place.
    The sequence continues past the test items, so the next item of the draw is always defined.
    """
    ordered = sorted(pool)
    skipped = 0
    for index in np.random.default_rng(seed).permutation(len(ordered)):
        item = ordered[int(index)]
        item_key = key(item)
        if item_key in seen:
            skipped += 1
            continue
        seen.add(item_key)
        yield item, skipped
        skipped = 0


def draw_family(
    pool: Sequence[int],
    key: Callable[[int], str],
    design_keys: set[str],
    n_validation: int,
    n_test: int,
    seed: int,
    spare: int = 0,
) -> FamilyDraw:
    """Validation first, then test, without replacement, from one permutation of the pool.

    An item that shares its key with a design item or with an item already selected is skipped for good.
    `spare` more accepted items are taken after the test items. They are the replacements of A0.12 and change
    nothing in the draw.
    """
    chosen: list[int] = []
    skipped = {"validation": 0, "test": 0}
    wanted = n_validation + n_test
    for item, skipped_before in accepted_sequence(pool, key, set(design_keys), seed):
        if len(chosen) < wanted:
            skipped["validation" if len(chosen) < n_validation else "test"] += (
                skipped_before
            )
        chosen.append(item)
        if len(chosen) == wanted + spare:
            break
    else:
        role = (
            "validation"
            if len(chosen) < n_validation
            else "test"
            if len(chosen) < wanted
            else "replacements"
        )
        raise PoolExhausted(
            f"pool of {len(pool)} is exhausted while filling {role}: {len(chosen)} of {wanted + spare}"
        )
    return FamilyDraw(
        chosen[:n_validation],
        chosen[n_validation:wanted],
        skipped["validation"],
        skipped["test"],
        chosen[wanted:],
    )


# --------------------------------------------------------------------------------------
# positions after Dataset.shuffle(seed=0) and the passage rule


def shuffled_rows(total: int, positions: Sequence[int]) -> list[int]:
    """Native rows behind positions of `Dataset.shuffle(seed=0)`: the numpy permutation (notes/item-provenance.md)."""
    return ip.shuffle_native_rows(0, total, positions)


def verify_shuffle_convention(native: Sequence[Any], shuffled: Sequence[Any]) -> None:
    """`Dataset.shuffle(seed=0)` must equal the numpy permutation on the whole split, as the provenance note states."""
    native = list(native)
    shuffled = list(shuffled)
    rows = shuffled_rows(len(native), range(len(native)))
    if len(shuffled) != len(native) or any(
        native[r] != s for r, s in zip(rows, shuffled, strict=True)
    ):
        raise ProvenanceError(
            "Dataset.shuffle(seed=0) does not equal the numpy permutation: positions would shift"
        )


def exclude_shared_with_touched(
    pool: Sequence[int], touched: Sequence[int] | set[int], key: Callable[[int], str]
) -> tuple[list[int], int]:
    """Drop the pool positions whose passage is also the passage of a touched position. Returns (kept, dropped)."""
    touched_keys = {key(p) for p in touched}
    kept = [p for p in sorted(pool) if key(p) not in touched_keys]
    return kept, len(pool) - len(kept)


# --------------------------------------------------------------------------------------
# what the protocol asks for, family by family

Range = tuple[int, int]  # inclusive


@dataclass(frozen=True)
class FamilySpec:
    """One row of the table of PROTOCOL.md section 2.1."""

    name: str
    repo: str
    config: str | None
    splits: tuple[str, ...]  # one split, or the splits joined in order
    prov_key: str  # key in notes/item-provenance.json
    id_kind: str  # native | shuffle | task_id
    text_columns: tuple[str, ...]  # joined, then normalized and hashed
    group_column: (
        str | None
    )  # the passage: items that share it are one passage. None: the item text is the passage
    pool: (
        tuple[Range, ...] | None
    )  # clean pool of the table. None: every clean id of the provenance
    design: (
        tuple[Range, ...] | None
    )  # touched ranges of the table. None: the protocol gives no range
    design_size: int
    n_validation: int
    n_test: int
    # A0.11: design set = the first N touched items in increasing task_id (Code). Used when `design` is None.
    design_first_n_by_task_id: int | None = None


@dataclass(frozen=True)
class CalibrationSource:
    """One source of the calibration mix, PROTOCOL.md section 2.2."""

    name: str
    repo: str
    config: str | None
    split: str
    prov_key: str | None  # None: every row is in the pool
    text_column: str
    keep_where: (
        tuple[str, str] | None
    )  # (column, value): keep the rows where column == value, in dataset order
    report_column: str | None  # counts of this column are reported for each draw


@dataclass(frozen=True)
class TouchedSource:
    """Items of an earlier study that count as touched by their text, whatever their id space (A0.11)."""

    name: str
    repo: str
    config: str | None
    splits: tuple[str, ...]
    prov_key: str  # key in notes/item-provenance.json: its touched ids are the items
    id_kind: str  # native | shuffle (position after Dataset.shuffle(seed=0))
    text_columns: tuple[str, ...]  # joined like the text of the pools, then normalized
    where: tuple[
        tuple[str, tuple[str, ...]], ...
    ] = ()  # id space = rows where each column is in its values


@dataclass(frozen=True)
class TouchedTexts:
    by_source: Mapping[
        str, frozenset[str]
    ]  # normalized text hashes of the touched items of each source
    meta: Mapping[str, Mapping[str, Any]] = field(
        default_factory=dict
    )  # what the manifest records per source

    @cached_property
    def union(self) -> frozenset[str]:
        return frozenset().union(*self.by_source.values())


class Source(Protocol):
    """Where the rows come from: the hub in a real run, small tables in the tests."""

    def revision(self, repo: str) -> str: ...

    def load(
        self, repo: str, config: str | None, split: str, columns: Sequence[str]
    ) -> dict[str, list[Any]]: ...

    def shuffled(
        self, repo: str, config: str | None, split: str, column: str
    ) -> list[Any]: ...


def id_convention(kind: str, total: int) -> str:
    if kind == "native":
        return "row index in the split's native order, no shuffle"
    if kind == "shuffle":
        return (
            "position after Dataset.shuffle(seed=0); "
            f"native row = numpy.random.default_rng(0).permutation({total})[position]"
        )
    return "task_id of the MBPP row; position = index in the splits joined in the order train, validation, test, prompt"


def _ranges_to_ids(ranges: Sequence[Range]) -> list[int]:
    return sorted(ip.expand(ranges))


def _row_digest(column: Sequence[Any], rows: Sequence[int], position: int) -> str:
    return text_sha256(str(column[rows[position]]))


def load_table(
    source: Source, spec: FamilySpec, columns: Sequence[str]
) -> dict[str, list[Any]]:
    parts = [
        source.load(spec.repo, spec.config, split, columns) for split in spec.splits
    ]
    return {c: [v for part in parts for v in part[c]] for c in columns}


# --------------------------------------------------------------------------------------
# A0.11: a touched text is a touched item


def touched_texts(
    prov: Mapping[str, Any], source: Source, sources: Sequence[TouchedSource]
) -> TouchedTexts:
    """The normalized text hashes of every touched item of every source."""
    by_source: dict[str, frozenset[str]] = {}
    meta: dict[str, dict[str, Any]] = {}
    for src in sources:
        sets = provenance_sets(prov, src.prov_key)
        columns = list(
            dict.fromkeys([*src.text_columns, *(column for column, _ in src.where)])
        )
        parts = [
            source.load(src.repo, src.config, split, columns) for split in src.splits
        ]
        table = {c: [v for part in parts for v in part[c]] for c in columns}
        rows = [
            r
            for r in range(len(table[columns[0]]))
            if all(table[c][r] in values for c, values in src.where)
        ]
        if len(rows) != sets.total:
            raise ProvenanceError(
                f"{src.name}: {len(rows)} rows after the filter, the provenance file says {sets.total}"
            )
        positions = sorted(sets.touched)
        if src.id_kind == "shuffle":
            if src.where:
                raise ProvenanceError(
                    f"{src.name}: a shuffled id space with a filter is not supported"
                )
            for column in src.text_columns:
                verify_shuffle_convention(
                    table[column],
                    source.shuffled(src.repo, src.config, src.splits[0], column),
                )
            touched_rows = shuffled_rows(sets.total, positions)
        else:
            touched_rows = [rows[p] for p in positions]
        texts = frozenset(
            text_sha256(" ".join(str(table[c][r]) for c in src.text_columns))
            for r in touched_rows
        )
        by_source[src.name] = texts
        meta[src.name] = {
            "dataset": src.repo,
            "config": src.config,
            "splits": list(src.splits),
            "revision": source.revision(src.repo),
            "touched_items": len(positions),
            "distinct_texts": len(texts),
        }
    return TouchedTexts(by_source, meta)


def remove_touched(
    pool: Sequence[int], digest: Callable[[int], str], touched: TouchedTexts
) -> tuple[list[int], dict[str, Any]]:
    """Drop the pool items whose text is a touched text. The count is of items, and also listed per source."""
    union = touched.union
    by_source = dict.fromkeys(touched.by_source, 0)
    kept: list[int] = []
    removed = 0
    for item in pool:
        item_digest = digest(item)
        if item_digest not in union:
            kept.append(item)
            continue
        removed += 1
        for name, hashes in touched.by_source.items():
            by_source[name] += item_digest in hashes
    return kept, {"removed_touched_text": removed, "removed_by_source": by_source}


# --------------------------------------------------------------------------------------
# A0.12: replacements. The leakage audit removes an item from a role. The next accepted item of the same seeded
# draw takes its slot. No other id changes.

REPLACEMENTS_FILE = "replacements.json"
REPLACEMENTS_RULE = "PROTOCOL.md A0.12"
REPLACEABLE_ROLES = ("validation", "test", "calibration")
_DRAW_NAME = re.compile(r"D([1-9][0-9]*)")


@dataclass(frozen=True)
class Replacement:
    """One item removed by the audit, and the item that took its slot.

    `family` is the evaluation family, or the calibration source when `role` is "calibration". `removed` and
    `replacement` are ids of the item files. `replacement` is None until the draw has resolved it; when it is
    set, the draw checks that the walk gives the same id. `reason` holds the pairs and their measures.
    """

    family: str
    role: str
    removed: int
    draw: str | None = None  # D1..D5, calibration only
    replacement: int | None = None
    round: int = 1
    reason: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.role not in REPLACEABLE_ROLES:
            raise ProvenanceError(
                f"replacement of {self.family} {self.removed}: role must be one of "
                f"{', '.join(REPLACEABLE_ROLES)}, not {self.role}"
            )
        if (self.role == "calibration") != (self.draw is not None):
            raise ProvenanceError(
                f"replacement of {self.family} {self.removed}: a calibration item needs a draw, "
                "an evaluation item has none"
            )

    @classmethod
    def from_dict(cls, entry: Mapping[str, Any]) -> Replacement:
        return cls(
            family=entry["family"],
            role=entry["role"],
            removed=entry["removed"],
            draw=entry.get("draw"),
            replacement=entry.get("replacement"),
            round=entry.get("round", 1),
            reason=entry.get("reason", {}),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "family": self.family,
            "role": self.role,
            "draw": self.draw,
            "removed": self.removed,
            "replacement": self.replacement,
            "reason": dict(self.reason),
        }

    @property
    def key(self) -> tuple[str, str, str | None, int]:
        return (self.family, self.role, self.draw, self.removed)


def dump_replacements(entries: Sequence[Replacement]) -> bytes:
    return dump_json(
        {"rule": REPLACEMENTS_RULE, "replacements": [e.as_dict() for e in entries]}
    )


def load_replacements(path: Path) -> list[Replacement]:
    """The replacements of a committed file, in order. A missing file means none."""
    if not path.exists():
        return []
    return [
        Replacement.from_dict(e) for e in json.loads(path.read_text())["replacements"]
    ]


def replacements_from_audit(
    audit: Mapping[str, Any], existing: Sequence[Replacement]
) -> list[Replacement]:
    """The replacements that an audit file asks for (its `a0_12.replace` list), as the next round."""
    section = audit.get("a0_12")
    if not isinstance(section, Mapping) or "replace" not in section:
        raise ProvenanceError("the audit file has no a0_12.replace list")
    round_number = max((r.round for r in existing), default=0) + 1
    out: list[Replacement] = []
    for entry in section["replace"]:
        try:
            out.append(
                Replacement(
                    family=entry["group"],
                    role=entry["role"],
                    removed=entry["id"],
                    draw=entry.get("draw"),
                    round=round_number,
                    reason={
                        "rule": section.get("rule", REPLACEMENTS_RULE),
                        "audit": {
                            "date": audit.get("date"),
                            "round": audit.get("round"),
                        },
                        "pairs": entry["reasons"],
                    },
                )
            )
        except KeyError as error:
            raise ProvenanceError(
                f"an entry of the audit's a0_12.replace list has no {error.args[0]!r}: {entry}"
            ) from error
    return out


# --------------------------------------------------------------------------------------
# one evaluation family


def draw_eval_family(
    spec: FamilySpec,
    prov: Mapping[str, Any],
    source: Source,
    seed: int = SEED,
    touched: TouchedTexts | None = None,
    replacements: Sequence[Replacement] = (),
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Files by role (design, validation, test) and the exclusion counts of one family.

    `replacements` (A0.12): the validation and test items of this family that the audit removed. Each is replaced,
    in the same slot, by the next accepted item of the walk. The other ids do not change.
    """
    sets = provenance_sets(prov, spec.prov_key)
    columns = list(
        dict.fromkeys(
            [
                *spec.text_columns,
                *([spec.group_column] if spec.group_column else []),
                *(["task_id"] if spec.id_kind == "task_id" else []),
            ]
        )
    )
    table = load_table(source, spec, columns)
    total = len(table[columns[0]])
    if total != sets.total:
        raise ProvenanceError(
            f"{spec.name}: the dataset has {total} rows, the provenance file says {sets.total}"
        )

    if spec.id_kind == "shuffle":
        for column in spec.text_columns:
            verify_shuffle_convention(
                table[column],
                source.shuffled(spec.repo, spec.config, spec.splits[0], column),
            )
        rows = shuffled_rows(total, range(total))
    else:
        rows = list(range(total))

    def item_text(p: int) -> str:
        return " ".join(str(table[c][rows[p]]) for c in spec.text_columns)

    digests: dict[int, str] = {}

    def item_digest(p: int) -> str:
        if p not in digests:
            digests[p] = text_sha256(item_text(p))
        return digests[p]

    def passage(p: int) -> str:
        if spec.group_column:
            return text_sha256(str(table[spec.group_column][rows[p]]))
        return item_digest(p)

    pool = sorted(sets.clean) if spec.pool is None else _ranges_to_ids(spec.pool)
    if not set(pool) <= sets.clean:
        raise ProvenanceError(
            f"{spec.name}: the pool of the protocol table holds ids that are not clean"
        )
    stats: dict[str, Any] = {"pool": len(pool)}
    if touched is not None and touched.by_source:
        pool, removal = remove_touched(
            pool, item_digest, touched
        )  # A0.11, before the passage rule and the draw
    else:
        removal = {"removed_touched_text": 0, "removed_by_source": {}}
    stats.update(removal)
    if spec.group_column:
        eligible, excluded = exclude_shared_with_touched(pool, sets.touched, passage)
        stats["excluded_shared_passage_with_touched"] = excluded
    else:
        eligible = pool
    stats["eligible"] = len(eligible)

    roles: dict[str, list[int]] = {}
    design_keys: set[str] = set()
    if spec.design_first_n_by_task_id is not None:
        if spec.id_kind != "task_id":
            raise ProvenanceError(
                f"{spec.name}: a design set by task_id needs task_id ids"
            )
        wanted = spec.design_first_n_by_task_id
        by_task_id = sorted(sets.touched, key=lambda p: int(table["task_id"][rows[p]]))
        if len(by_task_id) < wanted:
            raise ProvenanceError(
                f"{spec.name}: {len(by_task_id)} touched items for a design set of {wanted}"
            )
        design = by_task_id[:wanted]
        roles["design"] = design
        design_keys = {passage(p) for p in design}
        first, last = (int(table["task_id"][rows[p]]) for p in (design[0], design[-1]))
        stats["design"] = (
            f"{wanted} items, the first touched ones by increasing task_id ({first}-{last})"
        )
    elif spec.design is None:
        stats["design"] = (
            f"not drawn: the protocol names {spec.design_size} touched ids but no rule to choose them"
        )
    else:
        design = _ranges_to_ids(spec.design)
        if not set(design) <= sets.touched:
            raise ProvenanceError(
                f"{spec.name}: the design ranges hold ids that are not touched"
            )
        roles["design"] = design
        design_keys = {passage(p) for p in design}
        stats["design"] = (
            f"{len(design)} items, touched {ip.format_ranges(ip.to_ranges(design))}"
        )
    mine = [
        r
        for r in replacements
        if r.family == spec.name and r.role in ("validation", "test")
    ]
    drawn = draw_family(
        eligible,
        passage,
        design_keys,
        spec.n_validation,
        spec.n_test,
        seed,
        spare=len(mine),
    )
    roles["validation"], roles["test"] = list(drawn.validation), list(drawn.test)

    def ident(p: int) -> int:
        return int(table["task_id"][rows[p]]) if spec.id_kind == "task_id" else p

    replaced_from: dict[int, int] = {}  # new position -> id it replaced
    resolved: list[dict[str, Any]] = []
    for r, new in zip(mine, drawn.spare, strict=True):
        current = [ident(p) for p in roles[r.role]]
        if r.removed not in current:
            raise ProvenanceError(
                f"{spec.name}: replacement removes {r.removed}, which is not in {r.role}"
            )
        if r.replacement is not None and r.replacement != ident(new):
            raise ProvenanceError(
                f"{spec.name}: the replacement of {r.removed} records {r.replacement}, "
                f"the walk gives {ident(new)}"
            )
        roles[r.role][current.index(r.removed)] = new
        replaced_from[new] = r.removed
        resolved.append(dataclasses.replace(r, replacement=ident(new)).as_dict())
    if mine:
        stats["replaced"] = {
            role: sum(1 for r in mine if r.role == role)
            for role in ("validation", "test")
        }
        stats["replacements"] = resolved
    stats["skipped_shared_passage_or_article"] = {
        "validation": drawn.skipped_validation,
        "test": drawn.skipped_test,
    }

    revision = source.revision(spec.repo)
    files: dict[str, dict[str, Any]] = {}
    for role, positions in roles.items():
        items = []
        for p in positions:
            item: dict[str, Any] = {
                "id": int(table["task_id"][rows[p]])
                if spec.id_kind == "task_id"
                else p,
                "sha256": item_digest(p),
            }
            if spec.id_kind == "shuffle":
                item["native_row"] = rows[p]
            if spec.id_kind == "task_id":
                item["position"] = p
            if spec.group_column:
                item["passage_sha256"] = passage(p)
            if p in replaced_from and role != "design":
                item["replaces"] = replaced_from[p]
            items.append(item)
        files[role] = {
            "family": spec.name,
            "role": role,
            "seed": seed,
            "dataset": spec.repo,
            "config": spec.config,
            "split": "+".join(spec.splits),
            "revision": revision,
            "id_convention": id_convention(spec.id_kind, total),
            "text": " + ".join(spec.text_columns) + ", normalized",
            "count": len(items),
            "ids": [it["id"] for it in items],
            "items": items,
        }
    return files, stats


# --------------------------------------------------------------------------------------
# calibration draws


def draw_calibration(
    prov: Mapping[str, Any],
    source: Source,
    sources: Sequence[CalibrationSource],
    seed: int = SEED,
    n_draws: int = 5,
    per_source: int = 128,
    touched: TouchedTexts | None = None,
    replacements: Sequence[Replacement] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """`n_draws` disjoint draws of `per_source` prompts from each source (PROTOCOL.md section 2.2).

    The pool loses every row whose text is a touched text (A0.11). For each source one seeded permutation of
    what is left is cut into consecutive slices: D1 is the first slice.

    `replacements` (A0.12): a prompt that the audit removed from a draw is replaced, in the same slot, by the next
    unused item of the permutation after the last slice. The other ids do not change.
    """
    draws: list[dict[str, Any]] = [
        {"role": "calibration", "draw": k + 1, "seed": seed, "count": 0, "sources": []}
        for k in range(n_draws)
    ]
    stats: dict[str, Any] = {}
    for src in sources:
        columns = list(
            dict.fromkeys(
                [
                    src.text_column,
                    *([src.keep_where[0]] if src.keep_where else []),
                    *([src.report_column] if src.report_column else []),
                ]
            )
        )
        table = source.load(src.repo, src.config, src.split, columns)
        n_rows = len(table[src.text_column])
        if src.keep_where:
            column, value = src.keep_where
            rows = [r for r, v in enumerate(table[column]) if v == value]
        else:
            rows = list(range(n_rows))
        if src.prov_key is None:
            pool = list(range(len(rows)))
        else:
            sets = provenance_sets(prov, src.prov_key)
            if sets.total != len(rows):
                raise ProvenanceError(
                    f"{src.name}: {len(rows)} rows after the filter, the provenance file says {sets.total}"
                )
            pool = sorted(sets.clean)
        pool_size = len(pool)
        if touched is not None and touched.by_source:
            pool, removal = remove_touched(
                pool, partial(_row_digest, table[src.text_column], rows), touched
            )
        else:
            removal = {"removed_touched_text": 0, "removed_by_source": {}}
        wanted = n_draws * per_source
        mine = [
            r for r in replacements if r.role == "calibration" and r.family == src.name
        ]
        if len(pool) < wanted:
            raise PoolExhausted(
                f"{src.name}: pool of {len(pool)} cannot fill {n_draws} draws of {per_source}"
            )
        if len(pool) < wanted + len(mine):
            raise PoolExhausted(
                f"{src.name}: pool of {len(pool)} has no unused item left for {len(mine)} replacements "
                f"after {n_draws} draws of {per_source}"
            )
        order = np.random.default_rng(seed).permutation(len(pool))[: wanted + len(mine)]
        picked = [pool[int(i)] for i in order]
        chosen, spare = picked[:wanted], picked[wanted:]
        replaced_from: dict[int, int] = {}  # index in `chosen` -> id it replaced
        resolved: list[dict[str, Any]] = []
        for r, new in zip(mine, spare, strict=True):
            match = _DRAW_NAME.fullmatch(r.draw or "")
            if match is None or not 1 <= int(match.group(1)) <= n_draws:
                raise ProvenanceError(
                    f"{src.name}: replacement of {r.removed} names draw {r.draw}, which does not exist"
                )
            k = int(match.group(1)) - 1
            slots = range(k * per_source, (k + 1) * per_source)
            slot = next((i for i in slots if chosen[i] == r.removed), None)
            if slot is None:
                raise ProvenanceError(
                    f"{src.name}: replacement removes {r.removed}, which is not in {r.draw}"
                )
            if r.replacement is not None and r.replacement != new:
                raise ProvenanceError(
                    f"{src.name}: the replacement of {r.removed} records {r.replacement}, "
                    f"the walk gives {new}"
                )
            chosen[slot] = new
            replaced_from[slot] = r.removed
            resolved.append(dataclasses.replace(r, replacement=new).as_dict())
        revision = source.revision(src.repo)
        convention = (
            id_convention("native", n_rows)
            if not src.keep_where
            else f"position in the split filtered by {src.keep_where[0]} == {src.keep_where[1]!r}, dataset order; "
            "row = index in the unfiltered split"
        )
        stats[src.name] = {"pool": pool_size, **removal, "eligible": len(pool)}
        if mine:
            stats[src.name]["replaced"] = len(mine)
            stats[src.name]["replacements"] = resolved
        for k, draw in enumerate(draws):
            items = []
            for j, p in enumerate(chosen[k * per_source : (k + 1) * per_source]):
                item: dict[str, Any] = {
                    "id": p,
                    "sha256": text_sha256(str(table[src.text_column][rows[p]])),
                }
                if src.keep_where:
                    item["row"] = rows[p]
                if k * per_source + j in replaced_from:
                    item["replaces"] = replaced_from[k * per_source + j]
                items.append(item)
            block: dict[str, Any] = {
                "name": src.name,
                "dataset": src.repo,
                "config": src.config,
                "split": src.split,
            }
            if src.keep_where:
                block["filter"] = f"{src.keep_where[0]} == {src.keep_where[1]!r}"
            block.update(
                revision=revision,
                id_convention=convention,
                text=f"{src.text_column}, normalized",
                count=len(items),
                ids=[it["id"] for it in items],
                items=items,
            )
            if src.report_column:
                counts: dict[str, int] = {}
                for it in items:
                    label = str(table[src.report_column][rows[it["id"]]])
                    counts[label] = counts.get(label, 0) + 1
                block["category_counts"] = dict(sorted(counts.items()))
            draw["sources"].append(block)
            draw["count"] += len(items)
    return draws, stats


# --------------------------------------------------------------------------------------
# files and manifest


class WouldOverwrite(FileExistsError):
    """An item file already exists with other content. The draw is committed before the first run: not replaced silently."""


PROCEDURE = {
    "rng": "numpy.random.default_rng(seed), a fresh generator for each family and for each calibration source",
    "evaluation": (
        "Pool = the clean ids of the table range. Items whose normalized text is a touched text are removed (A0.11), "
        "then, for SQuAD, the positions that share a passage with a touched position. One permutation of the sorted "
        "eligible pool. The walk takes items in that order. An item whose passage or article hash is taken by a design "
        "item or by an item already selected is skipped for good. The first n_validation accepted items are "
        "validation, the next n_test are test. Ids are listed in draw order."
    ),
    "calibration": (
        "Pool = all rows (Evol-CodeAlpaca) or the clean ids (GSM8K train, Dolly no-context). Items whose normalized "
        "text is a touched text are removed (A0.11). One permutation of the sorted pool of each source. D1 is the "
        "first slice of per_source items, D2 the next slice, and so on, so the draws are disjoint."
    ),
    "touched_text": (
        "A0.11: an item whose normalized text equals the text of any item touched by an earlier study is touched, "
        "whatever its id space. The touched items are the touched ids of the provenance file for the sources listed "
        "in touched_text_sources, read from the datasets at the recorded revisions."
    ),
    "code_design": "A0.11: the first 50 touched MBPP items in increasing task_id.",
    "text_normalization": (
        "Lowercase, runs of letters and digits kept, joined by one space (PROTOCOL A0.5). The hash is the SHA-256 of the "
        "UTF-8 bytes."
    ),
}


REPLACEMENT_PROCEDURE = (
    "A0.12: an item that the leakage audit removes from validation, test or a calibration draw is replaced, in "
    "the same slot, by the next accepted item of the same seeded walk (evaluation: the accepted items after the "
    "last test item; calibration: the unused items of the permutation after the last slice). The replacements are "
    "applied in the order of items/replacements.json. No other id changes. The file and its SHA-256 are recorded "
    "here."
)


def library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in ("datasets", "numpy", "huggingface_hub", "pyarrow"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def dump_json(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def draw_all(
    prov: Mapping[str, Any],
    source: Source,
    items_dir: Path,
    plan: Sequence[FamilySpec],
    calibration: Sequence[CalibrationSource],
    *,
    seed: int = SEED,
    n_draws: int = 5,
    per_source: int = 128,
    force: bool = False,
    libraries: Mapping[str, str] | None = None,
    provenance_sha256: str = "",
    touched_sources: Sequence[TouchedSource] = (),
    replacements: Sequence[Replacement] = (),
) -> dict[str, Any]:
    """Draw every family, then the calibration draws, and write the files and `MANIFEST.json`. Returns the manifest.

    `replacements` (A0.12) are applied after the draw. They are written to `replacements.json` with the ids the
    walk gave, and logged in the manifest. Without replacements the files are those of the plain draw.
    """
    contents: dict[str, dict[str, Any]] = {}
    counts: dict[str, int] = {}
    exclusions: dict[str, Any] = {}
    datasets: dict[str, dict[str, Any]] = {}

    def note_dataset(repo: str, config: str | None, splits: Sequence[str]) -> None:
        entry = datasets.setdefault(
            repo, {"revision": source.revision(repo), "config": config, "splits": []}
        )
        entry["splits"] += [s for s in splits if s not in entry["splits"]]

    touched = touched_texts(prov, source, touched_sources)
    for spec in plan:
        files, stats = draw_eval_family(spec, prov, source, seed, touched, replacements)
        exclusions[spec.name] = stats
        note_dataset(spec.repo, spec.config, spec.splits)
        for role, content in files.items():
            contents[f"{spec.name}.{role}.json"] = content
            counts[f"{spec.name}.{role}"] = content["count"]
    draws, pools = draw_calibration(
        prov, source, calibration, seed, n_draws, per_source, touched, replacements
    )
    resolved = {
        (d["family"], d["role"], d["draw"], d["removed"]): d
        for stats in (*exclusions.values(), *pools.values())
        for d in stats.get("replacements", [])
    }
    for r in replacements:
        if r.key not in resolved:
            raise ProvenanceError(
                f"replacement of {r.family} {r.role} {r.removed} matches nowhere in the draw"
            )
    logged = [resolved[r.key] for r in replacements]
    for src in calibration:
        note_dataset(src.repo, src.config, [src.split])
    for draw in draws:
        contents[f"calibration.D{draw['draw']}.json"] = draw
        counts[f"calibration.D{draw['draw']}"] = draw["count"]

    payload = {name: dump_json(content) for name, content in contents.items()}
    replacement_bytes = (
        dump_replacements([Replacement.from_dict(d) for d in logged])
        if logged
        else None
    )
    manifest = {
        "seed": seed,
        "protocol": "PROTOCOL.md section 2 and amendments A0.5 and A0.11"
        + (" and A0.12" if logged else ""),
        "procedure": PROCEDURE
        if not logged
        else {**PROCEDURE, "replacements": REPLACEMENT_PROCEDURE},
        "libraries": dict(libraries) if libraries is not None else library_versions(),
        "provenance_sha256": provenance_sha256,
        "datasets": datasets,
        "touched_text_sources": {
            name: dict(entry) for name, entry in touched.meta.items()
        },
        "counts": counts,
        "exclusions": exclusions,
        "calibration": pools,
        **(
            {
                "replacements": logged,
                "replacements_sha256": hashlib.sha256(replacement_bytes).hexdigest(),
            }
            if replacement_bytes is not None
            else {}
        ),
        "files": {
            name: hashlib.sha256(raw).hexdigest() for name, raw in payload.items()
        },
    }
    payload["MANIFEST.json"] = dump_json(manifest)
    if replacement_bytes is not None:
        payload[REPLACEMENTS_FILE] = replacement_bytes

    items_dir.mkdir(parents=True, exist_ok=True)
    differing = [
        name
        for name, raw in payload.items()
        if (items_dir / name).exists() and (items_dir / name).read_bytes() != raw
    ]
    if differing and not force:
        raise WouldOverwrite(
            f"{items_dir}: files exist with other content: {', '.join(sorted(differing))}; use --force"
        )
    for name, raw in payload.items():
        (items_dir / name).write_bytes(raw)
    return manifest


# --------------------------------------------------------------------------------------
# invariant I5 (PROTOCOL.md section 10) and the rules of section 2 that the files must still obey


@dataclass
class CheckResult:
    violations: list[str]
    notes: list[str]
    files: int
    items: int

    @property
    def ok(self) -> bool:
        return not self.violations


def _scope(block: Mapping[str, Any]) -> str:
    """Item ids only mean something inside one dataset, config, split and filter."""
    return "|".join(
        str(block.get(k) or "") for k in ("dataset", "config", "split", "filter")
    )


def _blocks(content: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    if "sources" in content:
        return [("calibration", block) for block in content["sources"]]
    return [(content["role"], content)]


def _label(name: str) -> str:
    return name.removesuffix(".json")


def _roles_text(holders: Mapping[str, str]) -> str:
    return " and ".join(f"{role} ({name})" for role, name in sorted(holders.items()))


def check_items(items_dir: Path) -> CheckResult:
    """Invariant I5: no item id and no normalized text hash in two roles. Also the format and the manifest."""
    violations: list[str] = []
    notes: list[str] = []
    paths = sorted(
        p
        for p in items_dir.glob("*.json")
        if p.name not in ("MANIFEST.json", REPLACEMENTS_FILE)
    )
    if not paths:
        return CheckResult(["no item files in " + items_dir.name], notes, 0, 0)

    by_id: dict[tuple[str, int], dict[str, str]] = {}
    by_hash: dict[str, dict[str, str]] = {}
    by_passage: dict[tuple[str, str], dict[str, str]] = {}
    calibration_ids: dict[tuple[str, int], list[str]] = {}
    calibration_hashes: dict[str, set[str]] = {}
    contents: dict[str, Mapping[str, Any]] = {}
    n_items = 0
    for path in paths:
        content = json.loads(path.read_text())
        contents[path.name] = content
        for role, block in _blocks(content):
            ids, items = block.get("ids"), block.get("items")
            if not (isinstance(ids, list) and isinstance(items, list)):
                violations.append(f"{path.name}: no ids or no items")
                continue
            if not (block.get("count") == len(ids) == len(items)):
                violations.append(
                    f"{path.name}: count {block.get('count')}, {len(ids)} ids and {len(items)} items differ"
                )
            if ids != [it.get("id") for it in items]:
                violations.append(f"{path.name}: ids do not match the ids of the items")
            for repeated in sorted({i for i in ids if ids.count(i) > 1}):
                violations.append(f"{path.name} repeats id {repeated}")
            scope = _scope(block)
            for it in items:
                n_items += 1
                by_id.setdefault((scope, it["id"]), {})[role] = path.name
                by_hash.setdefault(it["sha256"], {})[role] = path.name
                if "passage_sha256" in it:
                    by_passage.setdefault(
                        (str(content.get("family")), it["passage_sha256"]), {}
                    )[role] = path.name
                if role == "calibration":
                    calibration_ids.setdefault((scope, it["id"]), []).append(path.name)
                    calibration_hashes.setdefault(it["sha256"], set()).add(path.name)

    for (scope, item_id), holders in by_id.items():
        if len(holders) > 1:
            violations.append(
                f"I5: id {item_id} of {scope} is in {_roles_text(holders)}"
            )
    for digest, holders in by_hash.items():
        if len(holders) > 1:
            violations.append(
                f"I5: text hash {digest[:12]} is in {_roles_text(holders)}"
            )
    for (family, digest), holders in by_passage.items():
        if len(holders) > 1:
            violations.append(
                f"{family}: passage {digest[:12]} is in {_roles_text(holders)}"
            )
    for (scope, item_id), names in calibration_ids.items():
        if len(set(names)) > 1:
            draws = " and ".join(
                sorted(_label(n).removeprefix("calibration.") for n in set(names))
            )
            violations.append(
                f"calibration draws {draws} share id {item_id} of {scope}"
            )
    repeated_texts = sum(1 for names in calibration_hashes.values() if len(names) > 1)
    if repeated_texts:
        notes.append(
            f"{repeated_texts} normalized texts appear in more than one calibration draw "
            "(same role, different rows: not an I5 violation)"
        )

    violations += _check_manifest(items_dir, contents)
    violations += _check_replacements(items_dir, contents)
    return CheckResult(violations, notes, len(paths), n_items)


def _check_manifest(
    items_dir: Path, contents: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    path = items_dir / "MANIFEST.json"
    if not path.exists():
        return ["MANIFEST.json is missing"]
    manifest = json.loads(path.read_text())
    problems: list[str] = []
    listed = manifest.get("files", {})
    for name in sorted(set(contents) ^ set(listed)):
        problems.append(f"MANIFEST.json and the folder disagree on {name}")
    for name in sorted(set(contents) & set(listed)):
        if hashlib.sha256((items_dir / name).read_bytes()).hexdigest() != listed[name]:
            problems.append(f"MANIFEST.json: SHA-256 of {name} does not match the file")
        if manifest.get("counts", {}).get(_label(name)) != contents[name].get("count"):
            problems.append(f"MANIFEST.json: count of {name} does not match the file")
    return problems


def _check_replacements(
    items_dir: Path, contents: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    """A0.12: the file of replacements, the manifest and the item files must tell the same story."""
    manifest_path = items_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    path = items_dir / REPLACEMENTS_FILE
    logged = manifest.get("replacements", [])
    problems: list[str] = []
    if not path.exists():
        return (
            [f"MANIFEST.json logs replacements, {REPLACEMENTS_FILE} is missing"]
            if logged
            else []
        )
    raw = path.read_bytes()
    entries = [e.as_dict() for e in load_replacements(path)]
    if entries != logged:
        problems.append(
            f"{REPLACEMENTS_FILE} and MANIFEST.json log different replacements"
        )
    if manifest.get("replacements_sha256") != hashlib.sha256(raw).hexdigest():
        problems.append(
            f"MANIFEST.json: SHA-256 of {REPLACEMENTS_FILE} does not match the file"
        )

    def ids_of(entry: Mapping[str, Any]) -> list[int] | None:
        if entry["role"] == "calibration":
            content = contents.get(f"calibration.{entry['draw']}.json")
            block = next(
                (
                    b
                    for b in (content or {}).get("sources", [])
                    if b["name"] == entry["family"]
                ),
                None,
            )
            return None if block is None else list(block["ids"])
        content = contents.get(f"{entry['family']}.{entry['role']}.json")
        return None if content is None else list(content["ids"])

    removed_here = {
        tuple(e[k] for k in ("family", "role", "draw", "removed")) for e in entries
    }
    for e in entries:
        ids = ids_of(e)
        where = f"{e['family']} {e['draw'] or e['role']}"
        if ids is None:
            problems.append(f"{REPLACEMENTS_FILE}: {where} is not in the item files")
            continue
        if e["removed"] in ids:
            problems.append(
                f"{REPLACEMENTS_FILE}: {e['removed']} was removed from {where} but is still there"
            )
        chained = (e["family"], e["role"], e["draw"], e["replacement"]) in removed_here
        if e["replacement"] not in ids and not chained:
            problems.append(
                f"{REPLACEMENTS_FILE}: {e['replacement']} replaces {e['removed']} in {where} but is not there"
            )
    return problems


# --------------------------------------------------------------------------------------
# the plan of PROTOCOL.md sections 2.1 and 2.2

N_DRAWS = 5  # calibration draws D1..D5
PER_SOURCE = 128  # prompts per source and draw: 3 x 128 = 384

PLAN: tuple[FamilySpec, ...] = (
    FamilySpec(
        "summary",
        "abisee/cnn_dailymail",
        "3.0.0",
        ("test",),
        ip.CNN_TEST,
        "native",
        ("article",),
        None,
        pool=((1900, 11489),),
        design=((0, 49),),
        design_size=50,
        n_validation=100,
        n_test=150,
    ),
    FamilySpec(
        "math",
        "openai/gsm8k",
        "main",
        ("test",),
        ip.GSM8K_TEST,
        "native",
        ("question",),
        None,
        pool=((200, 1318),),
        design=((0, 99),),
        design_size=100,
        n_validation=200,
        n_test=400,
    ),
    FamilySpec(
        "code",
        "google-research-datasets/mbpp",
        "full",
        ("train", "validation", "test", "prompt"),
        ip.MBPP_ALL,
        "task_id",
        ("text",),
        None,
        pool=None,
        design=None,
        design_size=50,
        n_validation=150,
        n_test=250,
        design_first_n_by_task_id=50,
    ),
    FamilySpec(
        "short_qa",
        "rajpurkar/squad",
        None,
        ("validation",),
        ip.SQUAD_VAL,
        "shuffle",
        ("context", "question"),
        "context",
        pool=((900, 10569),),
        design=((0, 49),),
        design_size=50,
        n_validation=100,
        n_test=200,
    ),
    FamilySpec(
        "classification",
        "fancyzhx/ag_news",
        None,
        ("test",),
        ip.AG_TEST,
        "shuffle",
        ("text",),
        None,
        pool=((900, 7599),),
        design=((0, 49),),
        design_size=50,
        n_validation=100,
        n_test=200,
    ),
)

DOLLY_FOUR_CATEGORIES = (
    "open_qa",
    "creative_writing",
    "brainstorming",
    "general_qa",
)  # router-log filter
_NATIVE = "native"
_MBPP_SPLITS = ("train", "validation", "test", "prompt")

# Every earlier-study item whose text a pool item must not repeat (A0.11). Item ids are the touched ids of the
# provenance file. Not listed: XSum, emotion, DBpedia, 20 Newsgroups, Amazon polarity and MRQA, which share no text
# domain with a pool and whose rows do not need to be read for the draw.
TOUCHED: tuple[TouchedSource, ...] = (
    TouchedSource(
        "cnn_dailymail_test",
        "abisee/cnn_dailymail",
        "3.0.0",
        ("test",),
        ip.CNN_TEST,
        _NATIVE,
        ("article",),
    ),
    TouchedSource(
        "summeval", "mteb/summeval", None, ("test",), ip.SUMMEVAL, _NATIVE, ("text",)
    ),
    TouchedSource(
        "gsm8k_test",
        "openai/gsm8k",
        "main",
        ("test",),
        ip.GSM8K_TEST,
        _NATIVE,
        ("question",),
    ),
    TouchedSource(
        "gsm8k_train",
        "openai/gsm8k",
        "main",
        ("train",),
        ip.GSM8K_TRAIN,
        _NATIVE,
        ("question",),
    ),
    TouchedSource(
        "mbpp",
        "google-research-datasets/mbpp",
        "full",
        _MBPP_SPLITS,
        ip.MBPP_ALL,
        _NATIVE,
        ("text",),
    ),
    TouchedSource(
        "humaneval",
        "openai/openai_humaneval",
        None,
        ("test",),
        ip.HUMANEVAL_TEST,
        _NATIVE,
        ("prompt",),
    ),
    TouchedSource(
        "squad_validation",
        "rajpurkar/squad",
        None,
        ("validation",),
        ip.SQUAD_VAL,
        "shuffle",
        ("context", "question"),
    ),
    TouchedSource(
        "ag_news_test",
        "fancyzhx/ag_news",
        None,
        ("test",),
        ip.AG_TEST,
        "shuffle",
        ("text",),
    ),
    TouchedSource(
        "ag_news_train",
        "fancyzhx/ag_news",
        None,
        ("train",),
        ip.AG_TRAIN,
        "shuffle",
        ("text",),
    ),
    TouchedSource(
        "dolly_no_context",
        "databricks/databricks-dolly-15k",
        None,
        ("train",),
        ip.DOLLY_DISTILL,
        _NATIVE,
        ("instruction",),
        where=(("context", ("",)),),
    ),
    TouchedSource(
        "dolly_router_log",
        "databricks/databricks-dolly-15k",
        None,
        ("train",),
        ip.DOLLY_ROUTERLOG,
        _NATIVE,
        ("instruction",),
        where=(("context", ("",)), ("category", DOLLY_FOUR_CATEGORIES)),
    ),
)

CALIBRATION: tuple[CalibrationSource, ...] = (
    CalibrationSource(
        "code",
        "theblackcat102/evol-codealpaca-v1",
        None,
        "train",
        None,
        "instruction",
        None,
        None,
    ),
    CalibrationSource(
        "math", "openai/gsm8k", "main", "train", ip.GSM8K_TRAIN, "question", None, None
    ),
    CalibrationSource(
        "general",
        "databricks/databricks-dolly-15k",
        None,
        "train",
        ip.DOLLY_DISTILL,
        "instruction",
        ("context", ""),
        "category",
    ),
)


# --------------------------------------------------------------------------------------
# the hub


class HubSource:
    """Public datasets from the Hugging Face hub, each pinned to the commit the hub reports when the draw starts."""

    def __init__(self) -> None:
        self._revisions: dict[str, str] = {}
        self._datasets: dict[tuple[str, str | None, str], Any] = {}

    def revision(self, repo: str) -> str:
        if repo not in self._revisions:
            from huggingface_hub import HfApi

            sha = HfApi().dataset_info(repo).sha
            if not sha:
                raise ProvenanceError(f"the hub gave no revision for {repo}")
            self._revisions[repo] = sha
        return self._revisions[repo]

    def _dataset(self, repo: str, config: str | None, split: str) -> Any:
        key = (repo, config, split)
        if key not in self._datasets:
            from datasets import load_dataset

            self._datasets[key] = load_dataset(
                repo, config, split=split, revision=self.revision(repo)
            )
        return self._datasets[key]

    def load(
        self, repo: str, config: str | None, split: str, columns: Sequence[str]
    ) -> dict[str, list[Any]]:
        dataset = self._dataset(repo, config, split)
        return {c: list(dataset[c]) for c in columns}

    def shuffled(
        self, repo: str, config: str | None, split: str, column: str
    ) -> list[Any]:
        return list(self._dataset(repo, config, split).shuffle(seed=0)[column])


# --------------------------------------------------------------------------------------
# command line

REPO_ROOT = Path(__file__).resolve().parents[2] / "measurements"  # the study root: items/, runs/, feasibility/


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--provenance", type=Path, default=REPO_ROOT / "notes" / "item-provenance.json"
    )
    parser.add_argument(
        "--items",
        type=Path,
        default=REPO_ROOT / "items",
        help="folder of the item files",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="invariant I5 on the item files; no draw, no network",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite item files whose content would change",
    )
    parser.add_argument(
        "--replace-from",
        type=Path,
        default=None,
        metavar="AUDIT_JSON",
        help=(
            "A0.12: add the items listed in the `a0_12.replace` list of a leakage audit file to "
            f"<items>/{REPLACEMENTS_FILE} as the next round, and draw again (implies --force)"
        ),
    )
    return parser


def _report_check(result: CheckResult) -> None:
    for note in result.notes:
        print(f"note: {note}")
    if result.ok:
        print(
            f"I5 holds: no item id and no normalized text hash in two roles ({result.files} files, {result.items} items)"
        )
    for violation in result.violations:
        print(f"FAIL {violation}")


def main(
    argv: Sequence[str] | None = None,
    *,
    source: Source | None = None,
    plan: Sequence[FamilySpec] = PLAN,
    calibration: Sequence[CalibrationSource] = CALIBRATION,
    touched_sources: Sequence[TouchedSource] = TOUCHED,
    n_draws: int = N_DRAWS,
    per_source: int = PER_SOURCE,
) -> int:
    args = build_parser().parse_args(argv)
    if args.check:
        result = check_items(args.items)
        _report_check(result)
        return 0 if result.ok else 1
    raw = args.provenance.read_bytes()
    try:
        replacements = load_replacements(args.items / REPLACEMENTS_FILE)
        added: list[Replacement] = []
        if args.replace_from is not None:
            added = replacements_from_audit(
                json.loads(args.replace_from.read_text()), replacements
            )
            replacements = replacements + added
        manifest = draw_all(
            json.loads(raw),
            source if source is not None else HubSource(),
            args.items,
            plan,
            calibration,
            n_draws=n_draws,
            per_source=per_source,
            force=args.force or args.replace_from is not None,
            provenance_sha256=hashlib.sha256(raw).hexdigest(),
            touched_sources=touched_sources,
            replacements=replacements,
        )
    except (ProvenanceError, PoolExhausted, WouldOverwrite) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for name, count in manifest["counts"].items():
        print(f"{name:<28}{count:>5}")
    print(
        json.dumps(
            {
                "families": manifest["exclusions"],
                "calibration": manifest["calibration"],
            },
            indent=2,
        )
    )
    if replacements:
        print(
            f"{len(added)} replacement{'s' if len(added) != 1 else ''} added, "
            f"{len(replacements)} in {REPLACEMENTS_FILE} (A0.12)"
        )
        for entry in manifest["replacements"]:
            where = entry["draw"] or entry["role"]
            print(
                f"  round {entry['round']}: {entry['family']} {where} "
                f"{entry['removed']} -> {entry['replacement']}"
            )
    print("removed as touched text, per pool (A0.11)")
    for name, stats in manifest["exclusions"].items():
        print(f"  {name:<28}{stats['removed_touched_text']:>5}")
    for name, stats in manifest["calibration"].items():
        print(f"  {'calibration.' + name:<28}{stats['removed_touched_text']:>5}")
    result = check_items(args.items)
    _report_check(result)
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
