# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "datasets==5.1.0",
#     "numpy==2.5.4",
# ]
# ///
"""Leakage audit of PROTOCOL.md section 8 and amendments A0.5 and A0.12.

    uv run tools/leakage_audit.py [--items items] [--calibration-dir calibration] [--out-dir audits]
                                  [--date YYYY-MM-DD] [--round N] [--top-matches N] [--top-pairs N]

The audit reads every committed item file: the five calibration draws D1 to D5, and the design, validation and test
files of the five families. The rows come from the datasets at the revisions the item files record. The hash of each
row's text must equal the hash that `draw_items.py` recorded, or the audit stops. The texts are the raw dataset
columns, so no prompt template and no instruction is ever in them. The audit removes and replaces no item.

Texts compared (the problem text first, then the reference answer, code and tests)
    summary         article, highlights                  CNN/DailyMail
    math            question, answer                     GSM8K test
    code            text, code, test_list                MBPP, one text per assertion
    short_qa        context, question, answers           SQuAD, one text per answer
    classification  text                                 AG News
    calibration     code: instruction, output            Evol-CodeAlpaca
                    math: question, answer               GSM8K train
                    general: instruction, response       Dolly, no-context rows
                    and, for each of them, the generated completion when the file below exists.

Pairs compared: a calibration item against every design, validation and test item (any family, A0.5 adds design),
and two evaluation items of the same family and of different roles. Nothing inside one role.

Check 1, word windows. The text is normalized as in `draw_items` (lowercase, letters and digits). A window is 10
consecutive words of one text and never spans two texts. A window is hashed (blake2b, 64 bits) and an inverted index
lists the items that hold each hash, so the cost is in the number of windows, not in the number of pairs. Every pair
of items that share a window is reported: counts per pair of roles, and for each pair the ids, the number of shared
windows, one shared window with 30 words of context on each side, and the longest shared run.

Check 2, near duplicates. The similarity of two items is the Jaccard similarity of their window sets (all texts of an
item together). The report gives the histogram of the highest similarity of each validation and test item and the 50
most similar pairs.

Check 3. The same two measures for the Evol-CodeAlpaca calibration prompts against the MBPP items of every role.

Boilerplate (A0.12). A window is boilerplate when more than 1% of the items of one role and one family or source (a
cell) hold it, and at least 2 of them. The report lists the most frequent shared windows and says which windows it
treated as boilerplate. Every count and every similarity is given twice: over all windows, and without these windows.

Overlapping pairs (A0.12). A pair of items of two roles overlaps when its similarity (all windows) is 0.20 or more, or
when it has 10 or more shared windows that are not boilerplate. The item to replace is the calibration prompt against
any evaluation role, the validation or test item against design, the validation item against test. The JSON file
holds the pairs and, in `a0_12.replace`, the items to replace with the pairs that condemn them. `draw_items.py
--replace-from <this json>` reads that list. Exit code 1 while any pair overlaps, 0 when none does, 2 when an input
cannot be read as recorded. `--round N` puts the round of the audit and replacement loop in the title and file names.

Completions file (it does not exist yet). `calibration/completions.D<n>.jsonl`, one JSON object per line and per
prompt of the draw D<n>:

    {"source": "code", "id": 110389, "text": "<the text the full model generated for this prompt>"}

`source` is `code`, `math` or `general`, `id` is the id of the prompt in `items/calibration.D<n>.json` (the three
sources number their prompts independently, so the id alone is not enough), `text` is the generated text. A prompt
may have no line. A line for a prompt that is not in the draw, or two lines for one prompt, stop the audit.

Output: `<out-dir>/leakage-<date>[-round<N>].md` (human-readable) and `.json` (all pairs). The same inputs give the
same bytes.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any

import draw_items as di

WINDOW = 10  # words per window (PROTOCOL.md section 8)
ROLES = (
    "calibration",
    "design",
    "validation",
    "test",
)  # the order puts the earlier role first in a pair
BOILERPLATE_SHARE = (
    0.01  # A0.12: boilerplate is a window held by more than this share of a cell
)
SIMILARITY_THRESHOLD = 0.20  # A0.12: a pair overlaps at this Jaccard similarity or more
MIN_SHARED_WINDOWS = (
    10  # A0.12: or at this many shared windows that are not boilerplate
)


def words(text: str) -> list[str]:
    """The normalized words of a text: the normalization of `draw_items` (A0.5), split on its single spaces."""
    return di.normalize_text(text).split()


def window_hash(window: Sequence[str]) -> int:
    """A 64-bit hash of one window. blake2b, so the value is the same in every run (the built-in hash is salted)."""
    return int.from_bytes(
        hashlib.blake2b(" ".join(window).encode("utf-8"), digest_size=8).digest(), "big"
    )


def window_hashes(text_words: Sequence[str], size: int = WINDOW) -> list[int]:
    """The hash of every window of `size` consecutive words, in text order. Empty when the text is shorter."""
    return [
        window_hash(text_words[i : i + size]) for i in range(len(text_words) - size + 1)
    ]


# --------------------------------------------------------------------------------------
# items and their windows


@dataclass(frozen=True)
class Item:
    """One item of one role, with every text that is compared (raw dataset text, no prompt template).

    `texts` holds (field, text) pairs. A list-valued column (MBPP `test_list`, SQuAD `answers`) gives one pair per
    element, so a window never runs across two elements.
    """

    label: str  # "<family>.<role>#<id>" or "<draw>.<source>#<id>"
    role: str  # calibration | design | validation | test
    group: str  # the family of an evaluation item, the source of a calibration item
    item_id: int  # the id of the item file
    row: (
        int | None
    )  # the row of the dataset split (the id convention of the item file resolved)
    draw: str | None  # D1..D5 for a calibration item
    texts: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Unit:
    """One text of an item: its field, its normalized words and the hash of each of its windows."""

    field: str
    words: tuple[str, ...]
    hashes: tuple[int, ...]


@dataclass(frozen=True)
class Doc:
    """An item with its windows. `windows` is the set of window hashes over all of its texts."""

    item: Item
    units: tuple[Unit, ...]
    windows: frozenset[int]


def prepare(items: Sequence[Item], window: int = WINDOW) -> list[Doc]:
    docs: list[Doc] = []
    for item in items:
        units = []
        for field, text in item.texts:
            text_words = words(text)
            units.append(
                Unit(field, tuple(text_words), tuple(window_hashes(text_words, window)))
            )
        docs.append(
            Doc(item, tuple(units), frozenset(h for u in units for h in u.hashes))
        )
    return docs


# --------------------------------------------------------------------------------------
# which pairs are compared, the inverted index and the shared windows of every pair


def eligible(a: Item, b: Item) -> bool:
    """The pairs of roles the audit compares.

    A calibration item against any item of the other three roles (A0.5: design too). Two evaluation items of the same
    family and of different roles. Nothing within one role, and nothing across two evaluation families.
    """
    if a.role == b.role:
        return False
    if "calibration" in (a.role, b.role):
        return True
    return a.group == b.group


def build_index(docs: Sequence[Doc]) -> dict[int, tuple[int, ...]]:
    """Window hash -> indexes of the items that hold it, for the windows held by two items or more."""
    holders: dict[int, list[int]] = defaultdict(list)
    for n, doc in enumerate(docs):
        for h in doc.windows:
            holders[h].append(n)
    return {h: tuple(owners) for h, owners in holders.items() if len(owners) > 1}


@dataclass
class PairCount:
    """The windows two items share: all of them, and those that are not boilerplate."""

    shared: int = 0
    shared_clean: int = 0


def count_pairs(
    docs: Sequence[Doc], index: dict[int, tuple[int, ...]], boilerplate: Collection[int]
) -> dict[tuple[int, int], PairCount]:
    """The shared windows of every eligible pair of items. The key is (earlier role, later role) in `ROLES` order."""
    rank = [ROLES.index(doc.item.role) for doc in docs]
    counts: dict[tuple[int, int], PairCount] = {}
    for h, owners in index.items():
        clean = h not in boilerplate
        for x, i in enumerate(owners):
            for j in owners[x + 1 :]:
                if not eligible(docs[i].item, docs[j].item):
                    continue
                key = (i, j) if rank[i] < rank[j] else (j, i)
                pair = counts.setdefault(key, PairCount())
                pair.shared += 1
                pair.shared_clean += clean
    return counts


# --------------------------------------------------------------------------------------
# boilerplate (A0.12): a window that more than 1% of the items of one role and one family or source hold. That
# group is a cell. A shared window needs at least CELL_MIN_ITEMS items of the cell: without that floor, one item of
# a 50-item cell is already 2%.
CELL_MIN_ITEMS = 2


def cell_label(item: Item) -> str:
    return f"{item.role}/{item.group}"


def cell_counts(
    docs: Sequence[Doc], index: Mapping[int, tuple[int, ...]]
) -> dict[int, dict[str, int]]:
    """For each indexed window, the number of items of each cell ("role/family") that hold it."""
    return {
        h: dict(Counter(cell_label(docs[n].item) for n in owners))
        for h, owners in index.items()
    }


def find_boilerplate_in_cells(
    docs: Sequence[Doc],
    counts: Mapping[int, Mapping[str, int]],
    share: float = BOILERPLATE_SHARE,
    min_items: int = CELL_MIN_ITEMS,
) -> frozenset[int]:
    """The windows held by more than `share` of the items of at least one cell, and by `min_items` items or more."""
    limit = Fraction(share).limit_denominator(10**6)
    size = Counter(cell_label(doc.item) for doc in docs)
    return frozenset(
        h
        for h, per_cell in counts.items()
        if any(
            n >= min_items and n > limit * size[cell] for cell, n in per_cell.items()
        )
    )


# --------------------------------------------------------------------------------------
# similarity: Jaccard of the window sets


@dataclass(frozen=True)
class PairRecord:
    """Two items that share at least one window. `a` is the item of the earlier role. Indexes into the docs."""

    a: int
    b: int
    shared: int
    shared_clean: int  # shared windows that are not boilerplate
    jaccard: float  # over all windows
    jaccard_clean: float  # over the windows that are not boilerplate


def jaccard(shared: int, size_a: int, size_b: int) -> float:
    """|A and B| over |A or B| for two window sets of the given sizes. Two empty sets: 0, there is no window to match."""
    union = size_a + size_b - shared
    return shared / union if union else 0.0


def pair_records(
    docs: Sequence[Doc],
    counts: Mapping[tuple[int, int], PairCount],
    boilerplate: Collection[int],
) -> list[PairRecord]:
    """One record per pair, ranked by shared windows (most first), then by the labels of the two items."""
    clean_size = [len(doc.windows - boilerplate) for doc in docs]
    records = [
        PairRecord(
            a,
            b,
            pair.shared,
            pair.shared_clean,
            jaccard(pair.shared, len(docs[a].windows), len(docs[b].windows)),
            jaccard(pair.shared_clean, clean_size[a], clean_size[b]),
        )
        for (a, b), pair in counts.items()
    ]
    return sorted(
        records,
        key=lambda r: (-r.shared, docs[r.a].item.label, docs[r.b].item.label),
    )


BIN_EDGES = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def bin_labels(edges: Sequence[float] = BIN_EDGES) -> list[str]:
    """The label "0" for exact zero, then "(low, high]" for each pair of edges."""
    return ["0"] + [f"({lo:g}, {hi:g}]" for lo, hi in pairwise(edges)]


def histogram(values: Sequence[float], edges: Sequence[float] = BIN_EDGES) -> list[int]:
    """Counts per bin of `bin_labels`: exact zero first, then the bins closed on the right."""
    counts = [0] * len(edges)
    for value in values:
        if value <= 0:
            counts[0] += 1
            continue
        k = next(k for k in range(1, len(edges)) if value <= edges[k])
        counts[k] += 1
    return counts


def max_similarity(
    docs: Sequence[Doc],
    records: Sequence[PairRecord],
    measure: str,
    roles: Collection[str] = ("validation", "test"),
    group: str | None = None,
) -> dict[int, float]:
    """For each item of the given roles (and group), the highest similarity to an item in `records`.

    `measure` is "jaccard" or "jaccard_clean". An item that shares no window with anything scores 0.
    """
    best = {
        n: 0.0
        for n, doc in enumerate(docs)
        if doc.item.role in roles and group in (None, doc.item.group)
    }
    for record in records:
        value = getattr(record, measure)
        for n in (record.a, record.b):
            if n in best and value > best[n]:
                best[n] = value
    return best


# --------------------------------------------------------------------------------------
# what a match is: the shared window with its context, the fields, the longest run

CONTEXT_WORDS = 30  # words of context on each side of the shared window in a report


def _longest_run(unit: Unit, wanted: Collection[int]) -> tuple[int, int]:
    """(windows in the longest run of consecutive windows of `unit` that are in `wanted`, its first position)."""
    best = (0, 0)
    start = length = 0
    for position, h in enumerate(unit.hashes):
        if h in wanted:
            if length == 0:
                start = position
            length += 1
            if length > best[0]:
                best = (length, start)
        else:
            length = 0
    return best


def _excerpt(unit: Unit, position: int, window: int, context: int) -> dict[str, str]:
    return {
        "field": unit.field,
        "before": " ".join(unit.words[max(0, position - context) : position]),
        "after": " ".join(unit.words[position + window : position + window + context]),
    }


def pair_detail(
    a: Doc,
    b: Doc,
    boilerplate: Collection[int],
    window: int = WINDOW,
    context: int = CONTEXT_WORDS,
) -> dict[str, object]:
    """What two items share, for a report.

    `fields`: the windows shared by each pair of fields. `longest_run_words`: the longest stretch of consecutive
    shared windows in `a`, boilerplate included, in words. `example`: the shared window that starts the longest run of
    shared windows that are not boilerplate (of boilerplate windows when nothing else is shared; the earliest on a tie),
    with `context` words on each side in each item.
    """
    shared = a.windows & b.windows
    clean = shared - set(boilerplate)

    def by_field(doc: Doc) -> dict[str, set[int]]:
        out: dict[str, set[int]] = defaultdict(set)
        for unit in doc.units:
            out[unit.field].update(unit.hashes)
        return out

    fa, fb = by_field(a), by_field(b)
    fields = [
        {"a": f, "b": g, "windows": len(fa[f] & fb[g])}
        for f in fa
        for g in fb
        if fa[f] & fb[g]
    ]
    fields.sort(key=lambda x: (-int(x["windows"]), str(x["a"]), str(x["b"])))
    runs = [_longest_run(unit, shared)[0] for unit in a.units]
    detail: dict[str, object] = {
        "shared": len(shared),
        "shared_clean": len(clean),
        "fields": fields,
        "longest_run_words": max(runs, default=0) + window - 1 if shared else 0,
        "example": None,
    }
    if not shared:
        return detail
    wanted = clean or shared
    best_length, best_unit, best_position = 0, 0, 0
    for n, unit in enumerate(a.units):
        length, position = _longest_run(unit, wanted)
        if length > best_length:
            best_length, best_unit, best_position = length, n, position
    h = a.units[best_unit].hashes[best_position]
    b_unit, b_position = next(
        (n, unit.hashes.index(h)) for n, unit in enumerate(b.units) if h in unit.hashes
    )
    detail["example"] = {
        "window": " ".join(
            a.units[best_unit].words[best_position : best_position + window]
        ),
        "boilerplate": h in boilerplate,
        "a": _excerpt(a.units[best_unit], best_position, window, context),
        "b": _excerpt(b.units[b_unit], b_position, window, context),
    }
    return detail


# --------------------------------------------------------------------------------------
# loading the committed items: texts by id, checked against the recorded hashes


class AuditError(RuntimeError):
    """The committed items cannot be read as recorded, or a file of the audit is malformed."""


EVAL_ROLES = ("design", "validation", "test")

# The columns compared, per family: the problem text first, then the reference answer, code and tests
# (PROTOCOL.md A0.5). Raw dataset columns: no prompt template is ever added, so none has to be removed.
EVAL_FIELDS: Mapping[str, tuple[str, ...]] = {
    "summary": ("article", "highlights"),
    "math": ("question", "answer"),
    "code": ("text", "code", "test_list"),
    "short_qa": ("context", "question", "answers"),
    "classification": ("text",),
}

# The same for the calibration sources: the prompt, then the dataset's own reference output.
CALIBRATION_FIELDS: Mapping[str, tuple[str, ...]] = {
    "code": ("instruction", "output"),
    "math": ("question", "answer"),
    "general": ("instruction", "response"),
}


def flatten(value: Any) -> list[str]:
    """The texts of one cell: a string is one text, a list gives one per element, SQuAD `answers` gives its `text`."""
    if isinstance(value, Mapping):
        value = value.get("text", [])
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _read_item_file(items_dir: Path, name: str) -> dict[str, Any]:
    path = items_dir / name
    if not path.exists():
        raise AuditError(f"{name} is missing from {items_dir.name}/")
    return json.loads(path.read_text())


def _check_source(
    name: str, content: Mapping[str, Any], spec: di.FamilySpec, source: di.Source
) -> None:
    where = (content.get("dataset"), content.get("config"), content.get("split"))
    if where != (spec.repo, spec.config, "+".join(spec.splits)):
        raise AuditError(f"{name}: records {where}, the plan reads {spec.repo}")
    pinned = source.revision(spec.repo)
    if content.get("revision") != pinned:
        raise AuditError(
            f"{name}: dataset revision {content.get('revision')} recorded, "
            f"{pinned} read for {spec.repo}"
        )


def load_eval_items(
    items_dir: Path, source: di.Source, plan: Sequence[di.FamilySpec] = di.PLAN
) -> list[Item]:
    """Every item of the design, validation and test files of every family, with the texts of `EVAL_FIELDS`.

    The rows are read at the revision the file records. The hash of each row's text must equal the hash the draw
    recorded, or the audit would compare texts that are not the items.
    """
    items: list[Item] = []
    for spec in plan:
        fields = EVAL_FIELDS[spec.name]
        columns = list(
            dict.fromkeys(
                [
                    *spec.text_columns,
                    *fields,
                    *(["task_id"] if spec.id_kind == "task_id" else []),
                ]
            )
        )
        table = di.load_table(source, spec, columns)
        total = len(table[columns[0]])
        for role in EVAL_ROLES:
            name = f"{spec.name}.{role}.json"
            content = _read_item_file(items_dir, name)
            _check_source(name, content, spec, source)
            for entry in content["items"]:
                label = f"{spec.name}.{role}#{entry['id']}"
                row = {
                    "native": entry["id"],
                    "shuffle": entry.get("native_row"),
                    "task_id": entry.get("position"),
                }[spec.id_kind]
                if not isinstance(row, int) or not 0 <= row < total:
                    raise AuditError(f"{label}: row {row} is not in the dataset")
                if spec.id_kind == "task_id" and table["task_id"][row] != entry["id"]:
                    raise AuditError(f"{label}: position {row} holds another task_id")
                digest = di.text_sha256(
                    " ".join(str(table[c][row]) for c in spec.text_columns)
                )
                if digest != entry["sha256"]:
                    raise AuditError(
                        f"{label}: the text of row {row} has hash {digest[:12]}, "
                        f"which differs from the recorded hash {entry['sha256'][:12]}"
                    )
                items.append(
                    Item(
                        label,
                        role,
                        spec.name,
                        entry["id"],
                        row,
                        None,
                        tuple((f, t) for f in fields for t in flatten(table[f][row])),
                    )
                )
    return items


def read_completions(path: Path) -> dict[tuple[str, int], str]:
    """The generated texts of one calibration draw, by (source, id).

    Format of `calibration/completions.D<n>.jsonl`: one JSON object per line and per prompt,
    `{"source": "code" | "math" | "general", "id": <id of the prompt in items/calibration.D<n>.json>, "text": "<the
    generated text>"}`. The id alone is not enough: the three sources number their prompts independently.
    """
    out: dict[tuple[str, int], str] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path.name} line {n}"
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise AuditError(f"{where}: not JSON ({error.msg})") from error
        if not isinstance(record, dict):
            raise AuditError(f"{where}: not a JSON object")
        source, item_id, text = (record.get(k) for k in ("source", "id", "text"))
        if source not in CALIBRATION_FIELDS:
            raise AuditError(
                f"{where}: source must be one of {', '.join(CALIBRATION_FIELDS)}"
            )
        if not isinstance(item_id, int) or isinstance(item_id, bool):
            raise AuditError(f"{where}: id must be an integer")
        if not isinstance(text, str):
            raise AuditError(f"{where}: text must be a string")
        if (source, item_id) in out:
            raise AuditError(f"{where}: {source} id {item_id} appears twice")
        out[(source, item_id)] = text
    return out


def load_calibration_items(
    items_dir: Path,
    source: di.Source,
    calibration: Sequence[di.CalibrationSource] = di.CALIBRATION,
    completions_dir: Path | None = None,
    n_draws: int = di.N_DRAWS,
) -> tuple[list[Item], dict[str, dict[str, Any]]]:
    """Every prompt of the draws D1..D<n_draws> with its reference output and, when a file exists, its completion.

    Returns the items and, for each draw that has a completions file, how many of its prompts have a completion.
    """
    tables: dict[str, tuple[dict[str, list[Any]], list[int]]] = {}
    for src in calibration:
        fields = CALIBRATION_FIELDS[src.name]
        columns = list(
            dict.fromkeys(
                [
                    src.text_column,
                    *([src.keep_where[0]] if src.keep_where else []),
                    *fields,
                ]
            )
        )
        table = source.load(src.repo, src.config, src.split, columns)
        if src.keep_where:
            column, value = src.keep_where
            rows = [r for r, v in enumerate(table[column]) if v == value]
        else:
            rows = list(range(len(table[src.text_column])))
        tables[src.name] = (table, rows)
    by_name = {src.name: src for src in calibration}

    items: list[Item] = []
    info: dict[str, dict[str, Any]] = {}
    for k in range(1, n_draws + 1):
        draw = f"D{k}"
        content = _read_item_file(items_dir, f"calibration.{draw}.json")
        generated: dict[tuple[str, int], str] = {}
        if completions_dir is not None:
            path = completions_dir / f"completions.{draw}.jsonl"
            if path.exists():
                generated = read_completions(path)
        keys: set[tuple[str, int]] = set()
        for block in content["sources"]:
            src = by_name[block["name"]]
            table, rows = tables[src.name]
            where = (block.get("dataset"), block.get("config"), block.get("split"))
            if where != (src.repo, src.config, src.split):
                raise AuditError(
                    f"calibration.{draw}.json: {src.name} records {where}, the plan reads {src.repo}"
                )
            if block.get("revision") != source.revision(src.repo):
                raise AuditError(
                    f"calibration.{draw}.json: {src.name} dataset revision {block.get('revision')} recorded, "
                    f"{source.revision(src.repo)} read for {src.repo}"
                )
            for entry in block["items"]:
                label = f"{draw}.{src.name}#{entry['id']}"
                if not 0 <= entry["id"] < len(rows):
                    raise AuditError(
                        f"{label}: position {entry['id']} is not in the dataset"
                    )
                row = rows[entry["id"]]
                if src.keep_where and entry.get("row") != row:
                    raise AuditError(
                        f"{label}: position {entry['id']} is row {row}, the file records {entry.get('row')}"
                    )
                digest = di.text_sha256(str(table[src.text_column][row]))
                if digest != entry["sha256"]:
                    raise AuditError(
                        f"{label}: the text of row {row} has hash {digest[:12]}, "
                        f"which differs from the recorded hash {entry['sha256'][:12]}"
                    )
                texts = [
                    (f, t)
                    for f in CALIBRATION_FIELDS[src.name]
                    for t in flatten(table[f][row])
                ]
                if (src.name, entry["id"]) in generated:
                    texts.append(("completion", generated[(src.name, entry["id"])]))
                keys.add((src.name, entry["id"]))
                items.append(
                    Item(
                        label,
                        "calibration",
                        src.name,
                        entry["id"],
                        row,
                        draw,
                        tuple(texts),
                    )
                )
        for name, item_id in sorted(generated):
            if (name, item_id) not in keys:
                raise AuditError(
                    f"completions.{draw}.jsonl: {name} id {item_id} is not in {draw}"
                )
        if (
            completions_dir is not None
            and (completions_dir / f"completions.{draw}.jsonl").exists()
        ):
            info[draw] = {
                "file": f"completions.{draw}.jsonl",
                "prompts": len(keys),
                "completions": len(generated),
            }
    return items, info


def collect_pins(items_dir: Path) -> dict[str, str]:
    """The dataset revision recorded by the draw, per dataset. The item files and `MANIFEST.json` must agree."""
    pins: dict[str, str] = {}
    for path in sorted(items_dir.glob("*.json")):
        if path.name in ("MANIFEST.json", di.REPLACEMENTS_FILE):
            continue
        content = json.loads(path.read_text())
        for block in content.get("sources", [content]):
            repo, revision = block["dataset"], block["revision"]
            if pins.setdefault(repo, revision) != revision:
                raise AuditError(
                    f"{repo}: the item files record two revisions, {pins[repo]} and {revision}"
                )
    manifest = json.loads((items_dir / "MANIFEST.json").read_text())
    for repo, revision in pins.items():
        recorded = manifest.get("datasets", {}).get(repo, {}).get("revision")
        if recorded != revision:
            raise AuditError(
                f"MANIFEST.json records revision {recorded} for {repo}, the item files record {revision}"
            )
    return pins


class PinnedSource(di.HubSource):
    """The hub, read at the revisions the draw recorded. It never asks the hub for the latest revision."""

    def __init__(self, pins: Mapping[str, str]) -> None:
        super().__init__()
        self._revisions.update(pins)

    def revision(self, repo: str) -> str:
        if repo not in self._revisions:
            raise AuditError(f"no recorded revision for {repo}")
        return self._revisions[repo]


@dataclass(frozen=True)
class Loaded:
    items: list[Item]
    completions: dict[
        str, dict[str, Any]
    ]  # draw -> {"file", "prompts", "completions"}, draws with a file only


def load_all(
    items_dir: Path,
    source: di.Source,
    plan: Sequence[di.FamilySpec] = di.PLAN,
    calibration: Sequence[di.CalibrationSource] = di.CALIBRATION,
    completions_dir: Path | None = None,
) -> Loaded:
    """Every committed item of every role: calibration D1..D5, design, validation and test of the five families."""
    calibration_items, completions = load_calibration_items(
        items_dir, source, calibration, completions_dir
    )
    return Loaded(
        calibration_items + load_eval_items(items_dir, source, plan), completions
    )


# --------------------------------------------------------------------------------------
# the report: counts per pair of roles

ROLE_PAIRS = tuple((a, b) for n, a in enumerate(ROLES) for b in ROLES[n + 1 :])


def role_pair_name(a: str, b: str) -> str:
    return f"{a}-{b}"


ROLE_PAIR_NAMES = tuple(role_pair_name(a, b) for a, b in ROLE_PAIRS)


def _roles_of(docs: Sequence[Doc], record: PairRecord) -> str:
    return role_pair_name(docs[record.a].item.role, docs[record.b].item.role)


def _count_row(records: Sequence[PairRecord], **labels: Any) -> dict[str, Any]:
    """The counts of one table row: item pairs, shared windows, items on each side; raw and without boilerplate."""
    clean = [r for r in records if r.shared_clean]
    return {
        **labels,
        "item_pairs": len(records),
        "item_pairs_clean": len(clean),
        "boilerplate_only_pairs": len(records) - len(clean),
        "shared_windows": sum(r.shared for r in records),
        "shared_windows_clean": sum(r.shared_clean for r in records),
        "items_a": len({r.a for r in records}),
        "items_b": len({r.b for r in records}),
        "items_a_clean": len({r.a for r in clean}),
        "items_b_clean": len({r.b for r in clean}),
    }


def item_table(docs: Sequence[Doc]) -> list[dict[str, Any]]:
    """Items per role and group, and how many of them hold no window at all (every text shorter than a window)."""
    cells: dict[tuple[str, str], list[int]] = {}
    for doc in docs:
        cell = cells.setdefault((doc.item.role, doc.item.group), [0, 0])
        cell[0] += 1
        cell[1] += not doc.windows
    return [
        {"role": role, "group": group, "items": n, "without_window": empty}
        for (role, group), (n, empty) in sorted(
            cells.items(), key=lambda kv: (ROLES.index(kv[0][0]), kv[0][1])
        )
    ]


def count_table(
    docs: Sequence[Doc], records: Sequence[PairRecord]
) -> list[dict[str, Any]]:
    by_roles: dict[str, list[PairRecord]] = defaultdict(list)
    for record in records:
        by_roles[_roles_of(docs, record)].append(record)
    return [
        _count_row(by_roles[name], roles=name)
        for name in (role_pair_name(a, b) for a, b in ROLE_PAIRS)
    ]


def count_table_by_group(
    docs: Sequence[Doc], records: Sequence[PairRecord]
) -> list[dict[str, Any]]:
    cells: dict[tuple[str, str, str], list[PairRecord]] = defaultdict(list)
    for record in records:
        cells[
            (
                _roles_of(docs, record),
                docs[record.a].item.group,
                docs[record.b].item.group,
            )
        ].append(record)
    order = [role_pair_name(a, b) for a, b in ROLE_PAIRS]
    return [
        _count_row(cell, roles=roles, a_group=a_group, b_group=b_group)
        for (roles, a_group, b_group), cell in sorted(
            cells.items(), key=lambda kv: (order.index(kv[0][0]), kv[0][1], kv[0][2])
        )
    ]


def count_table_by_draw(
    docs: Sequence[Doc], records: Sequence[PairRecord]
) -> list[dict[str, Any]]:
    """Each calibration draw against design, validation and test: one build uses one draw."""
    draws = sorted({d.item.draw for d in docs if d.item.draw})
    names = [role_pair_name("calibration", r) for r in ROLES[1:]]
    return [
        _count_row(
            [
                r
                for r in records
                if docs[r.a].item.draw == draw and _roles_of(docs, r) == name
            ],
            draw=draw,
            roles=name,
        )
        for draw in draws
        for name in names
    ]


def _item_ref(item: Item) -> dict[str, Any]:
    return {
        "label": item.label,
        "role": item.role,
        "group": item.group,
        "draw": item.draw,
        "id": item.item_id,
        "row": item.row,
    }


def pair_entries(
    docs: Sequence[Doc],
    records: Sequence[PairRecord],
    boilerplate: frozenset[int],
    window: int,
    context: int,
) -> list[dict[str, Any]]:
    """Every pair that shares a window, with the fields, the longest run and the example of `pair_detail`.

    Ordered by pair of roles, then shared windows (most first), then the labels.
    """
    entries = []
    for record in records:
        a, b = docs[record.a], docs[record.b]
        detail = pair_detail(a, b, boilerplate, window, context)
        entries.append(
            {
                "roles": _roles_of(docs, record),
                "a": _item_ref(a.item),
                "b": _item_ref(b.item),
                "shared": record.shared,
                "shared_clean": record.shared_clean,
                "boilerplate_only": record.shared_clean == 0,
                "jaccard": round(record.jaccard, 6),
                "jaccard_clean": round(record.jaccard_clean, 6),
                "fields": detail["fields"],
                "longest_run_words": detail["longest_run_words"],
                "example": detail["example"],
            }
        )
    return sorted(entries, key=lambda e: ROLE_PAIR_NAMES.index(e["roles"]))


# --------------------------------------------------------------------------------------
# the report: the similarity distribution and the top pairs

MEASURES = ("jaccard", "jaccard_clean")


def _compact(docs: Sequence[Doc], record: PairRecord) -> dict[str, Any]:
    return {
        "a": docs[record.a].item.label,
        "b": docs[record.b].item.label,
        "roles": _roles_of(docs, record),
        "shared": record.shared,
        "shared_clean": record.shared_clean,
        "jaccard": round(record.jaccard, 6),
        "jaccard_clean": round(record.jaccard_clean, 6),
    }


def ranked(
    docs: Sequence[Doc], records: Sequence[PairRecord], measure: str
) -> list[PairRecord]:
    """Pairs by similarity (highest first), then by the matching shared-window count, then by the labels."""
    shared = "shared" if measure == "jaccard" else "shared_clean"
    return sorted(
        records,
        key=lambda r: (
            -getattr(r, measure),
            -getattr(r, shared),
            docs[r.a].item.label,
            docs[r.b].item.label,
        ),
    )


def similarity_section(
    docs: Sequence[Doc],
    records: Sequence[PairRecord],
    top_pairs: int,
) -> dict[str, Any]:
    rows = []
    for measure in MEASURES:
        best = max_similarity(docs, records, measure)
        groups = sorted({docs[n].item.group for n in best})
        for group in [*groups, "all"]:
            for role in ("validation", "test"):
                values = [
                    v
                    for n, v in best.items()
                    if docs[n].item.role == role
                    and group in (docs[n].item.group, "all")
                ]
                if values:
                    rows.append(
                        {
                            "measure": measure,
                            "group": group,
                            "role": role,
                            "items": len(values),
                            "histogram": histogram(values),
                        }
                    )
    return {
        "bins": bin_labels(),
        "max_per_item": rows,
        "top_pairs": {
            m: [_compact(docs, r) for r in ranked(docs, records, m)[:top_pairs]]
            for m in MEASURES
        },
    }


# --------------------------------------------------------------------------------------
# the report: boilerplate and the most frequent windows


def window_text(doc: Doc, h: int, window: int) -> str:
    unit = next(u for u in doc.units if h in u.hashes)
    start = unit.hashes.index(h)
    return " ".join(unit.words[start : start + window])


def boilerplate_section(
    docs: Sequence[Doc],
    index: Mapping[int, tuple[int, ...]],
    counts: Mapping[int, Mapping[str, int]],
    boilerplate: frozenset[int],
    share: float,
    window: int,
    top_frequent: int,
) -> dict[str, Any]:
    """The rule, the windows it treated as boilerplate, and the most frequent shared windows whatever the rule says."""
    limit = Fraction(share).limit_denominator(10**6)
    sizes = Counter(cell_label(doc.item) for doc in docs)

    def entry(h: int) -> dict[str, Any]:
        return {
            "window": window_text(docs[index[h][0]], h, window),
            "items": len(index[h]),
            "by_cell": dict(counts[h]),
        }

    treated = sorted(
        (entry(h) for h in boilerplate), key=lambda e: (-e["items"], e["window"])
    )
    by_holders = sorted(index, key=lambda h: -len(index[h]))
    cutoff = (
        len(index[by_holders[top_frequent - 1]])
        if 0 < top_frequent <= len(by_holders)
        else 0
    )
    frequent = sorted(
        (
            {**entry(h), "boilerplate": h in boilerplate}
            for h in by_holders
            if len(index[h]) >= cutoff
        ),
        key=lambda e: (-e["items"], e["window"]),
    )[:top_frequent]
    return {
        "share": share,
        "cell_sizes": dict(sizes),
        "min_items": {
            cell: max(CELL_MIN_ITEMS, int(limit * n) + 1) for cell, n in sizes.items()
        },
        "treated": treated,
        "most_frequent": frequent,
    }


# --------------------------------------------------------------------------------------
# A0.12: overlapping pairs and the items to replace

A0_12_RULE = (
    "PROTOCOL.md A0.12. An overlapping pair is a pair of items of two roles with a Jaccard similarity of the "
    "window sets of at least {similarity} (all windows, all texts of an item), or with at least {windows} shared "
    "windows that are not boilerplate. Calibration against any evaluation role: the calibration prompt is "
    "replaced. Design against validation or test: the validation or test item is replaced. Validation against "
    "test: the validation item is replaced."
)


def replacement_target(a: Item, b: Item) -> Item:
    """The item of an overlapping pair that A0.12 replaces. `a` is the item of the earlier role."""
    if a.role == "calibration":
        return a
    if a.role == "design":
        return b
    return a


def overlap_basis(
    record: PairRecord, similarity_threshold: float, min_shared_windows: int
) -> str | None:
    """Why a pair overlaps under A0.12, or None. The similarity counts all windows; the shared windows do not."""
    by_similarity = record.jaccard >= similarity_threshold
    by_windows = record.shared_clean >= min_shared_windows
    if by_similarity and by_windows:
        return "similarity and shared windows"
    if by_similarity:
        return "similarity"
    if by_windows:
        return "shared windows"
    return None


def a0_12_section(
    docs: Sequence[Doc],
    records: Sequence[PairRecord],
    entries: Sequence[Mapping[str, Any]],
    similarity_threshold: float,
    min_shared_windows: int,
) -> dict[str, Any]:
    """The overlapping pairs and, machine-readable, the items to replace (`replace`)."""
    by_labels = {(e["a"]["label"], e["b"]["label"]): e for e in entries}
    pairs: list[dict[str, Any]] = []
    condemned: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        basis = overlap_basis(record, similarity_threshold, min_shared_windows)
        if basis is None:
            continue
        a, b = docs[record.a], docs[record.b]
        target = replacement_target(a.item, b.item)
        entry = by_labels[(a.item.label, b.item.label)]
        pairs.append({**entry, "overlap": basis, "replace": target.label})
        other = b if target is a.item else a
        condemned[record.a if target is a.item else record.b].append(
            {
                "pair": f"{a.item.label} against {b.item.label}",
                "against": other.item.label,
                "against_role": other.item.role,
                "similarity": round(record.jaccard, 6),
                "shared_windows": record.shared,
                "shared_windows_clean": record.shared_clean,
                "overlap": basis,
            }
        )
    pairs.sort(key=lambda e: ROLE_PAIR_NAMES.index(e["roles"]))
    replace = []
    for n, reasons in condemned.items():
        item = docs[n].item
        replace.append(
            {
                "label": item.label,
                "role": item.role,
                "group": item.group,
                "draw": item.draw,
                "id": item.item_id,
                "row": item.row,
                "reasons": sorted(
                    reasons, key=lambda r: (-r["similarity"], r["against"])
                ),
            }
        )
    replace.sort(
        key=lambda e: (ROLES.index(e["role"]), e["group"], e["draw"] or "", e["id"])
    )
    return {
        "rule": A0_12_RULE.format(
            similarity=f"{similarity_threshold:g}", windows=min_shared_windows
        ),
        "similarity_threshold": similarity_threshold,
        "min_shared_windows": min_shared_windows,
        "counts": {"overlapping_pairs": len(pairs), "items_to_replace": len(replace)},
        "pairs": pairs,
        "replace": replace,
    }


# --------------------------------------------------------------------------------------
# the report: what the windows cannot see


def coverage_section(docs: Sequence[Doc], window: int) -> dict[str, Any]:
    """For each field, how many texts have fewer words than a window and so cannot hold one."""
    cells: dict[tuple[str, str, str], list[int]] = {}
    for doc in docs:
        kind = "calibration" if doc.item.role == "calibration" else "evaluation"
        for unit in doc.units:
            cell = cells.setdefault((kind, doc.item.group, unit.field), [0, 0])
            cell[0] += 1
            cell[1] += len(unit.words) < window
    return {
        "short_texts": [
            {
                "set": kind,
                "group": group,
                "field": field,
                "texts": n,
                "shorter_than_window": short,
            }
            for (kind, group, field), (n, short) in sorted(cells.items())
        ]
    }


# --------------------------------------------------------------------------------------
# the report: Evol-CodeAlpaca calibration rows against the MBPP items (check 3)

CHECK3 = (
    "code",
    "code",
)  # (calibration source, evaluation family): both are code instructions (PROTOCOL.md section 8)


def check3_section(
    docs: Sequence[Doc], records: Sequence[PairRecord], top_pairs: int
) -> dict[str, Any]:
    source, family = CHECK3
    mine = [
        r
        for r in records
        if docs[r.a].item.role == "calibration"
        and docs[r.a].item.group == source
        and docs[r.b].item.group == family
    ]
    eval_roles = ROLES[1:]
    in_role = Counter(
        d.item.role
        for d in docs
        if d.item.role != "calibration" and d.item.group == family
    )
    prompts = sum(
        1 for d in docs if d.item.role == "calibration" and d.item.group == source
    )
    names = [role_pair_name("calibration", r) for r in eval_roles]
    counts = [
        _count_row(
            [r for r in mine if _roles_of(docs, r) == name],
            roles=name,
            calibration_prompts=prompts,
            items_in_role=in_role[role],
        )
        for name, role in zip(names, eval_roles, strict=True)
    ]
    rows = []
    for measure in MEASURES:
        for role in eval_roles:
            best = max_similarity(docs, mine, measure, roles=(role,), group=family)
            rows.append(
                {
                    "measure": measure,
                    "role": role,
                    "items": len(best),
                    "histogram": histogram(list(best.values())),
                }
            )
    return {
        "calibration_source": source,
        "family": family,
        "counts": counts,
        "similarity": {
            "bins": bin_labels(),
            "max_per_item": rows,
            "top_pairs": {
                m: [_compact(docs, r) for r in ranked(docs, mine, m)[:top_pairs]]
                for m in MEASURES
            },
        },
        "pairs": [_compact(docs, r) for r in ranked(docs, mine, "jaccard")],
    }


def _replacements_info(items_dir: Path) -> dict[str, Any]:
    path = items_dir / di.REPLACEMENTS_FILE
    if not path.exists():
        return {"count": 0}
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "count": len(di.load_replacements(path)),
    }


def describe_inputs(items_dir: Path, completions: Mapping[str, Any]) -> dict[str, Any]:
    """What the report says about the draw it audits: manifest hash, seed, revisions, the check of `draw_items`."""
    raw = (items_dir / "MANIFEST.json").read_bytes()
    manifest = json.loads(raw)
    check = di.check_items(items_dir)
    return {
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "seed": manifest["seed"],
        "item_files": dict(manifest["files"]),
        "datasets": {
            repo: entry["revision"] for repo, entry in manifest["datasets"].items()
        },
        "draw_items_check": {"ok": check.ok, "violations": list(check.violations)},
        "completions": dict(completions),
        "replacements": _replacements_info(items_dir),
    }


def build_report(
    items: Sequence[Item],
    *,
    window: int = WINDOW,
    share: float = BOILERPLATE_SHARE,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    min_shared_windows: int = MIN_SHARED_WINDOWS,
    context: int = CONTEXT_WORDS,
    inputs: Mapping[str, Any] | None = None,
    date: str = "",
    round: int | None = None,
    top_pairs: int = 50,
    top_frequent: int = 30,
) -> dict[str, Any]:
    """Everything the audit finds, as plain data. `render_markdown` writes the human version of it."""
    docs = prepare(items, window)
    index = build_index(docs)
    counts = cell_counts(docs, index)
    boilerplate = find_boilerplate_in_cells(docs, counts, share)
    pairs = count_pairs(docs, index, boilerplate)
    records = pair_records(docs, pairs, boilerplate)
    entries = pair_entries(docs, records, boilerplate, window, context)
    return {
        "date": date,
        "round": round,
        "parameters": {
            "window_words": window,
            "boilerplate_share": share,
            "boilerplate_min_items": CELL_MIN_ITEMS,
            "similarity_threshold": similarity_threshold,
            "min_shared_windows": min_shared_windows,
            "context_words": context,
            "texts_compared": {
                "evaluation": {k: list(v) for k, v in EVAL_FIELDS.items()},
                "calibration": {
                    k: [*v, "completion"] for k, v in CALIBRATION_FIELDS.items()
                },
            },
        },
        "inputs": dict(inputs or {}),
        "items": item_table(docs),
        "a0_12": a0_12_section(
            docs, records, entries, similarity_threshold, min_shared_windows
        ),
        "counts": count_table(docs, records),
        "counts_by_group": count_table_by_group(docs, records),
        "per_draw": count_table_by_draw(docs, records),
        "similarity": similarity_section(docs, records, top_pairs),
        "check3": check3_section(docs, records, top_pairs),
        "boilerplate": boilerplate_section(
            docs, index, counts, boilerplate, share, window, top_frequent
        ),
        "coverage": coverage_section(docs, window),
        "pairs": entries,
    }


# --------------------------------------------------------------------------------------
# the human-readable report


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def _count_cells(row: Mapping[str, Any]) -> list[Any]:
    return [
        row["item_pairs"],
        row["item_pairs_clean"],
        row["boilerplate_only_pairs"],
        row["shared_windows"],
        row["shared_windows_clean"],
        row["items_b"],
        row["items_b_clean"],
    ]


COUNT_HEADERS = (
    "Item pairs",
    "Without boilerplate",
    "Boilerplate only",
    "Shared windows",
    "Without boilerplate",
    "Later-role items",
    "Without boilerplate",
)


def _histogram_rows(
    rows: Sequence[Mapping[str, Any]], measure: str, label: Any
) -> list[list[Any]]:
    return [
        [label(r), r["items"], *r["histogram"]] for r in rows if r["measure"] == measure
    ]


def _pair_rows(pairs: Sequence[Mapping[str, Any]]) -> list[list[Any]]:
    return [
        [
            f"{p['a']} against {p['b']}",
            p["roles"],
            p["shared"],
            p["shared_clean"],
            f"{p['jaccard']:.3f}",
            f"{p['jaccard_clean']:.3f}",
        ]
        for p in pairs
    ]


def _pair_headers(caption: str) -> list[str]:
    return [
        caption,
        "Roles",
        "Shared windows",
        "Without boilerplate",
        "Jaccard",
        "Jaccard without boilerplate",
    ]


def _entry_lines(entry: Mapping[str, Any]) -> list[str]:
    a, b = entry["a"], entry["b"]
    example = entry["example"]
    fields = ", ".join(
        f"{f['a']} with {f['b']} ({f['windows']})" for f in entry["fields"]
    )
    lines = [
        (
            f"**{a['label']} against {b['label']}**: {entry['shared']} shared windows "
            f"({entry['shared_clean']} without boilerplate), longest shared run {entry['longest_run_words']} words, "
            f"Jaccard {entry['jaccard']:.3f} ({entry['jaccard_clean']:.3f} without boilerplate)."
        ),
        "",
        (
            f"- Items: {a['label']} ({a['role']}, {a['group']}, row {a['row']}) and "
            f"{b['label']} ({b['role']}, {b['group']}, row {b['row']})."
        ),
        f"- Fields that share windows: {fields}.",
        f"- Shared window: `{example['window']}`"
        + (" (boilerplate)" if example["boilerplate"] else ""),
    ]
    for ref, side in ((a, example["a"]), (b, example["b"])):
        parts = [side["before"], f"**{example['window']}**", side["after"]]
        lines.append(
            f"- {ref['label']}, {side['field']}: " + " ".join(x for x in parts if x)
        )
    return lines + [""]


def _inputs_lines(report: Mapping[str, Any]) -> list[str]:
    inputs, params = report["inputs"], report["parameters"]
    out = ["## Inputs", ""]
    if inputs:
        check = inputs["draw_items_check"]
        out += [
            (
                f"- `items/MANIFEST.json` SHA-256 `{inputs['manifest_sha256']}`, seed {inputs['seed']}, "
                f"{len(inputs['item_files'])} item files."
            ),
            "- `tools/draw_items.py --check` (invariant I5 and the manifest hashes): "
            + (
                "holds."
                if check["ok"]
                else f"{len(check['violations'])} violations: "
                + "; ".join(check["violations"])
            ),
        ]
    out += [
        (
            f"- Window: {params['window_words']} words of the normalized text of `draw_items` "
            "(lowercase, letters and digits only). A window never runs across two texts."
        ),
        "- Similarity: Jaccard of the window sets. One set per item, over all of its texts together.",
        (
            f"- Boilerplate (A0.12): a window held by more than {params['boilerplate_share']:.0%} of the items of "
            f"one role and one family or source, and by at least {params['boilerplate_min_items']} of them. "
            "Every count appears with and without these windows."
        ),
        (
            f"- Overlapping pair (A0.12): a similarity of {params['similarity_threshold']:g} or more, or "
            f"{params['min_shared_windows']} or more shared windows that are not boilerplate."
        ),
        f"- Context in the matches: {params['context_words']} words on each side.",
        (
            "- Pairs compared: calibration against design, validation and test (any family); design, validation and "
            "test against each other inside one family. Nothing inside one role."
        ),
        "",
        "Texts compared (raw dataset text, no prompt template):",
        "",
    ]
    texts = params["texts_compared"]
    out += md_table(
        ["Set", "Group", "Texts"],
        [
            [kind, group, ", ".join(fields)]
            for kind in ("evaluation", "calibration")
            for group, fields in texts[kind].items()
        ],
    )
    if inputs:
        out += ["", "Dataset revisions:", ""]
        out += md_table(
            ["Dataset", "Revision"],
            [[repo, f"`{rev}`"] for repo, rev in sorted(inputs["datasets"].items())],
        )
        replaced = inputs.get("replacements", {"count": 0})
        out += [
            "",
            f"Replacements in effect (A0.12): {replaced['count']}"
            + (
                f", `items/{replaced['file']}` SHA-256 `{replaced['sha256']}`."
                if replaced["count"]
                else "."
            ),
        ]
        out += ["", "Calibration completions:", ""]
        if inputs["completions"]:
            out += md_table(
                ["Draw", "File", "Prompts", "With a completion"],
                [
                    [draw, f"`calibration/{c['file']}`", c["prompts"], c["completions"]]
                    for draw, c in sorted(inputs["completions"].items())
                ],
            )
        else:
            out += [
                "None. No file `calibration/completions.D<n>.jsonl` exists yet. The generated text is not compared."
            ]
    out += ["", "Items compared:", ""]
    out += md_table(
        ["Role", "Group", "Items", "Without any window"],
        [
            [r["role"], r["group"], r["items"], r["without_window"]]
            for r in report["items"]
        ],
    )
    return out + [""]


def _overlap_lines(report: Mapping[str, Any]) -> list[str]:
    section = report["a0_12"]
    pairs, replace = section["pairs"], section["replace"]
    out = [
        "## 2. Overlapping pairs under A0.12",
        "",
        (
            f"A pair overlaps when its similarity is {section['similarity_threshold']:g} or more, or when it shares "
            f"{section['min_shared_windows']} or more windows that are not boilerplate. The similarity counts all "
            "windows. The item to replace follows the rule of the protocol: a calibration prompt against any "
            "evaluation role, the validation or test item against design, the validation item against test."
        ),
        "",
    ]
    if not pairs:
        return out + ["No overlapping pair.", ""]
    out += [
        f"{len(pairs)} overlapping pairs, {len(replace)} items to replace.",
        "",
    ]
    out += md_table(
        [
            "Overlapping pair",
            "Roles",
            "Similarity",
            "Shared windows",
            "Without boilerplate",
            "Overlap because",
            "Item to replace",
        ],
        [
            [
                f"{p['a']['label']} against {p['b']['label']}",
                p["roles"],
                f"{p['jaccard']:.3f}",
                p["shared"],
                p["shared_clean"],
                p["overlap"],
                p["replace"],
            ]
            for p in pairs
        ],
    )
    out += ["", "Items to replace:", ""]
    out += md_table(
        ["Item to replace", "Role", "Family or source", "Pairs"],
        [
            [
                e["label"],
                e["role"],
                e["group"],
                "; ".join(
                    f"{r['against']} ({r['similarity']:.3f}, {r['shared_windows_clean']} windows)"
                    for r in e["reasons"]
                ),
            ]
            for e in replace
        ],
    )
    out += ["", "The pairs with their shared windows:", ""]
    for p in pairs:
        out += _entry_lines(p)
    return out


def _matches_lines(report: Mapping[str, Any], top_matches: int) -> list[str]:
    out = [
        "## 4. Matches",
        "",
        (
            "Every pair of items that shares at least one window, by pair of roles, ranked by shared windows. "
            f"The {top_matches} best of each pair of roles are shown in full. The rest are in the table below them. "
            "`audits/leakage-<date>.json` holds every pair."
        ),
        "",
    ]
    for name in ROLE_PAIR_NAMES:
        entries = [e for e in report["pairs"] if e["roles"] == name]
        out += [
            f"### {name}",
            "",
            f"{len(entries)} {'pair' if len(entries) == 1 else 'pairs'}.",
            "",
        ]
        for entry in entries[:top_matches]:
            out += _entry_lines(entry)
        rest = entries[top_matches:]
        if rest:
            out += md_table(
                [
                    "Other pairs",
                    "Shared windows",
                    "Without boilerplate",
                    "Jaccard",
                    "Window",
                ],
                [
                    [
                        f"{e['a']['label']} against {e['b']['label']}",
                        e["shared"],
                        e["shared_clean"],
                        f"{e['jaccard']:.3f}",
                        f"`{e['example']['window']}`",
                    ]
                    for e in rest
                ],
            )
            out += [""]
    return out


def _similarity_lines(report: Mapping[str, Any]) -> list[str]:
    sim = report["similarity"]
    out = ["## 5. Near duplicates", ""]
    out += [
        (
            "Highest Jaccard similarity of each validation and test item to an item of another role, counted in bins. "
            "A bin is closed on the right. The first bin is exact zero. Section 2 applies the threshold of A0.12."
        ),
        "",
    ]
    for measure, caption in (
        ("jaccard", "all windows"),
        ("jaccard_clean", "without boilerplate"),
    ):
        out += [f"Highest similarity per item, {caption}:", ""]
        out += md_table(
            ["Family and role", "Items", *sim["bins"]],
            _histogram_rows(
                sim["max_per_item"],
                measure,
                lambda r: (
                    f"{'all families' if r['group'] == 'all' else r['group']}, {r['role']}"
                ),
            ),
        )
        out += [""]
    for measure, caption in (
        ("jaccard", "all windows"),
        ("jaccard_clean", "without boilerplate"),
    ):
        out += [
            f"The {len(sim['top_pairs'][measure])} most similar pairs, ranked by Jaccard, {caption}:",
            "",
        ]
        out += md_table(
            _pair_headers(f"Pair, {caption}"), _pair_rows(sim["top_pairs"][measure])
        )
        out += [""]
    return out


def _check3_lines(report: Mapping[str, Any]) -> list[str]:
    check = report["check3"]
    out = [
        "## 6. Evol-CodeAlpaca against MBPP",
        "",
        (
            f"Calibration source `{check['calibration_source']}` (Evol-CodeAlpaca prompts, reference outputs and completions) "
            f"against the `{check['family']}` family (MBPP text, code and tests), in all three evaluation roles. "
            "Both are code instructions. The same two measures as above."
        ),
        "",
    ]
    out += md_table(
        ["Roles", *COUNT_HEADERS, "MBPP items in role", "Evol prompts"],
        [
            [r["roles"], *_count_cells(r), r["items_in_role"], r["calibration_prompts"]]
            for r in check["counts"]
        ],
    )
    sim = check["similarity"]
    for measure, caption in (
        ("jaccard", "all windows"),
        ("jaccard_clean", "without boilerplate"),
    ):
        out += [
            "",
            f"Highest similarity of each MBPP item to an Evol-CodeAlpaca prompt, {caption}:",
            "",
        ]
        out += md_table(
            ["Role", "Items", *sim["bins"]],
            _histogram_rows(sim["max_per_item"], measure, lambda r: r["role"]),
        )
    out += ["", f"All {len(check['pairs'])} pairs, ranked by Jaccard:", ""]
    out += md_table(_pair_headers("Pair, all windows"), _pair_rows(check["pairs"]))
    return out + [""]


def _boilerplate_lines(report: Mapping[str, Any], listed: int = 50) -> list[str]:
    b = report["boilerplate"]
    out = [
        "## 1. Boilerplate",
        "",
        (
            "The windows shared by the most items come first, whatever the rule says. Overlapping windows of one "
            "phrase are listed apart. The column before the last gives the largest share of one cell (the items "
            "of one role and one family or source) that holds the window."
        ),
        "",
    ]
    sizes = b["cell_sizes"]
    out += md_table(
        [
            "Most frequent shared windows",
            "Items",
            "By role and family",
            "Largest share of a cell",
            "Boilerplate",
        ],
        [
            [
                w["window"],
                w["items"],
                _counts_text(w["by_cell"]),
                _largest_share(w["by_cell"], sizes),
                "yes" if w["boilerplate"] else "no",
            ]
            for w in b["most_frequent"]
        ],
    )
    out += [
        "",
        (
            f"Rule (PROTOCOL.md A0.12): a window is boilerplate when more than {b['share']:.0%} of the items of "
            f"one role and one family or source hold it, and at least {CELL_MIN_ITEMS} of them hold it."
        ),
        "",
    ]
    out += md_table(
        ["Role and family", "Items", "A window is boilerplate from"],
        [
            [cell, sizes[cell], f"{b['min_items'][cell]} items"]
            for cell in sorted(sizes, key=lambda c: (ROLES.index(c.split("/")[0]), c))
        ],
    )
    out += [""]
    treated = b["treated"]
    if treated:
        out += [
            f"{len(treated)} windows were treated as boilerplate (first {min(listed, len(treated))} shown):",
            "",
        ]
        out += md_table(
            ["Treated as boilerplate", "Items", "By role and family"],
            [
                [t["window"], t["items"], _counts_text(t["by_cell"])]
                for t in treated[:listed]
            ],
        )
    else:
        out += [
            "No window was treated as boilerplate. The counts with and without boilerplate are equal."
        ]
    return out + [""]


def _counts_text(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))


def _largest_share(by_cell: Mapping[str, int], sizes: Mapping[str, int]) -> str:
    cell, n = max(by_cell.items(), key=lambda kv: (kv[1] / sizes[kv[0]], kv[0]))
    return f"{n / sizes[cell]:.1%} of {cell}"


def _coverage_lines(report: Mapping[str, Any]) -> list[str]:
    out = [
        "## 7. What the windows cannot see",
        "",
        "A text with fewer words than a window holds no window and cannot match. Short texts per field:",
        "",
    ]
    out += md_table(
        ["Set", "Group", "Field", "Texts", "Shorter than window"],
        [
            [r["set"], r["group"], r["field"], r["texts"], r["shorter_than_window"]]
            for r in report["coverage"]["short_texts"]
        ],
    )
    out += [
        "",
        "Limits:",
        "",
        (
            "- An item whose texts are all shorter than a window is never matched. The table of items under Inputs "
            "counts them."
        ),
        (
            "- A paraphrase is not found (amendment A0.5). The pretraining data of the model cannot be audited "
            "(section 8)."
        ),
        (
            "- The Jaccard similarity covers all texts of an item together, so a near duplicate of the problem with a "
            "different reference answer scores lower. The JSON file gives the shared windows per pair of fields."
        ),
        "- Exact duplicates of a whole prompt across roles are also excluded by invariant I5 of `draw_items.py --check`.",
        "- The audit removes and replaces nothing.",
        "",
    ]
    return out


def render_markdown(report: Mapping[str, Any], top_matches: int = 15) -> str:
    """The human-readable audit: inputs, boilerplate, overlapping pairs, counts, matches, similarity, check 3, limits."""
    title = f"# Leakage audit, {report['date']}"
    if report.get("round") is not None:
        title += f", round {report['round']}"
    out = [
        title,
        "",
        (
            "Made by `tools/leakage_audit.py` under PROTOCOL.md section 8 and amendments A0.5 and A0.12. "
            "It reports. It removes and replaces no item: `tools/draw_items.py --replace-from` does that."
        ),
        "",
    ]
    out += _inputs_lines(report)
    out += _boilerplate_lines(report)
    out += _overlap_lines(report)
    out += ["## 3. Counts per pair of roles", ""]
    out += [
        (
            "An item pair is two items that share at least one window. The later-role items column counts the "
            "distinct items on the later side of the pairs. Without boilerplate leaves out the windows of section 1."
        ),
        "",
    ]
    out += md_table(
        ["Roles", *COUNT_HEADERS],
        [[r["roles"], *_count_cells(r)] for r in report["counts"]],
    )
    out += ["", "By family and source:", ""]
    out += md_table(
        ["Roles", "Earlier group", "Later group", *COUNT_HEADERS],
        [
            [r["roles"], r["a_group"], r["b_group"], *_count_cells(r)]
            for r in report["counts_by_group"]
        ],
    )
    out += ["", "By calibration draw (one build uses one draw):", ""]
    out += md_table(
        ["Draw", "Roles", *COUNT_HEADERS],
        [[r["draw"], r["roles"], *_count_cells(r)] for r in report["per_draw"]],
    )
    out += [""]
    out += _matches_lines(report, top_matches)
    out += _similarity_lines(report)
    out += _check3_lines(report)
    out += _coverage_lines(report)
    return "\n".join(out).rstrip("\n") + "\n"


# --------------------------------------------------------------------------------------
# files and command line

REPO_ROOT = Path(__file__).resolve().parents[2] / "measurements"  # the study root: items/, runs/, feasibility/


def dump_json(report: Mapping[str, Any]) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False) + "\n"


def write_report(
    report: Mapping[str, Any], out_dir: Path, top_matches: int = 15
) -> tuple[Path, Path]:
    """`leakage-<date>[-round<n>].md` and `.json` in `out_dir`. The same report gives the same bytes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"leakage-{report['date']}"
    if report.get("round") is not None:
        stem += f"-round{report['round']}"
    md_path, json_path = out_dir / f"{stem}.md", out_dir / f"{stem}.json"
    md_path.write_text(render_markdown(report, top_matches), encoding="utf-8")
    json_path.write_text(dump_json(report), encoding="utf-8")
    return md_path, json_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").split("\n\n")[0],
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--items",
        type=Path,
        default=REPO_ROOT / "items",
        help="folder of the item files",
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=REPO_ROOT / "calibration",
        help="folder of the optional completions.D<n>.jsonl files",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "audits",
        help="folder of the report",
    )
    parser.add_argument(
        "--date",
        default=datetime.date.today().isoformat(),
        help="date in the file names and the title (default: today)",
    )
    parser.add_argument(
        "--round",
        type=int,
        default=None,
        help="round of the audit and replacement loop of A0.12: written in the title and the file names",
    )
    parser.add_argument(
        "--top-matches",
        type=int,
        default=15,
        help="matches shown in full per pair of roles in the markdown",
    )
    parser.add_argument(
        "--top-pairs",
        type=int,
        default=50,
        help="pairs in the ranking by similarity",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    source: di.Source | None = None,
    plan: Sequence[di.FamilySpec] = di.PLAN,
    calibration: Sequence[di.CalibrationSource] = di.CALIBRATION,
) -> int:
    args = build_parser().parse_args(argv)
    try:
        if source is None:
            source = PinnedSource(collect_pins(args.items))
        loaded = load_all(args.items, source, plan, calibration, args.calibration_dir)
        report = build_report(
            loaded.items,
            inputs=describe_inputs(args.items, loaded.completions),
            date=args.date,
            round=args.round,
            top_pairs=args.top_pairs,
        )
    except AuditError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    md_path, json_path = write_report(report, args.out_dir, args.top_matches)
    print(f"wrote {md_path.name} and {json_path.name} in {args.out_dir.name}/")
    print(f"{'roles':<26}{'pairs':>7}{'clean':>7}{'windows':>9}{'clean':>7}")
    for row in report["counts"]:
        print(
            f"{row['roles']:<26}{row['item_pairs']:>7}{row['item_pairs_clean']:>7}"
            f"{row['shared_windows']:>9}{row['shared_windows_clean']:>7}"
        )
    found = report["a0_12"]["counts"]
    print(
        f"overlapping pairs: {found['overlapping_pairs']}, items to replace: {found['items_to_replace']}"
    )
    return 1 if found["overlapping_pairs"] else 0


if __name__ == "__main__":
    sys.exit(main())
