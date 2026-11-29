"""Item provenance of the mixture-of-experts series: which items did earlier runs score, train on or log.

    python tools/item_provenance.py --segment-routing DIR --short-lists DIR [--router-delta DIR]
                                    [--out-md notes/item-provenance.md] [--out-json notes/item-provenance.json]

The three folders are read only. The tool streams every record file (results, router logs, teacher data, training
logs), maps each record to a source dataset, split and item, and writes the full sets of ids per dataset and role.

Roles
    scored            a model output on the item was scored (metric or jury)
    trained_on        the item's teacher row went into a completed router training run
    teacher_data      the unmasked model generated an answer for the item (training target)
    calibration       the unmasked router was logged on the item (choice of K' and S, cache simulation)
    prompt_filler     the item's text was placed inside another item's prompt, not scored on its own
    analysis_only     read by an analysis script (router trace); its ids lie inside scored ranges
    juror_validation  judged by the jurors against human labels, not by a mixture-of-experts run

Item ids are positional: a row of the split in its native order, a position after `Dataset.shuffle(seed=0)`, or an index
into a seeded generator. `numpy` is optional. With it, the tool replays the seeded draws (router-log prompts, distill
teacher prompts) and converts shuffled positions to native rows. Without it, those sets are reported as counts only.

Standard library only otherwise.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------------------
# sources, roles, dataset keys

SRC_WORKING = "working folder (moe-segment-routing)"
SRC_R2 = "TR 2026-02 (moe-short-lists)"
SRC_R3 = "TR 2026-03 (moe-router-delta)"
SOURCES = (SRC_WORKING, SRC_R2, SRC_R3)

ROLES = (
    "scored",
    "trained_on",
    "teacher_data",
    "calibration",
    "prompt_filler",
    "analysis_only",
    "juror_validation",
)

CNN_TEST = "abisee/cnn_dailymail:3.0.0|test"
SQUAD_VAL = "rajpurkar/squad|validation"
AG_TEST = "fancyzhx/ag_news|test"
EMOTION_TEST = "SetFit/emotion|test"
XSUM_TEST = "EdinburghNLP/xsum|test"
XSUM_TEST_BBC = "EdinburghNLP/xsum|test#bbcid"
GSM8K_TEST = "openai/gsm8k:main|test"
SUMMEVAL = "mteb/summeval|test"
ARITH_SHORT = "synthetic:arith_short"
ARITH_MID = "synthetic:arith_mid"
ARITH_LONG = "synthetic:arith_long"
XSUM_TRAIN = "EdinburghNLP/xsum|train"
MRQA_TRAIN = "mrqa-workshop/mrqa|train"
DBPEDIA_TRAIN = "fancyzhx/dbpedia_14|train"
AG_TRAIN = "fancyzhx/ag_news|train"
NEWSGROUPS_TRAIN = "SetFit/20_newsgroups|train"
AMAZON_TRAIN = "fancyzhx/amazon_polarity|train"
GSM8K_TRAIN = "openai/gsm8k:main|train"
HUMANEVAL_TEST = "openai/openai_humaneval|test"
DOLLY_ROUTERLOG = "databricks/databricks-dolly-15k|train#no-context-4-categories"
DOLLY_DISTILL = "databricks/databricks-dolly-15k|train#no-context"
MBPP_ALL = "google-research-datasets/mbpp:full|train+validation+test+prompt"

ACCUM = 8  # gradient accumulation of c3b.py and distill.py (default of both `train` commands)
RECIPE_BASE = 100_000  # c3b.py cmd_teach_cls writes classify rows of a recipe as i = 100000 + position
TASK_LIMITS = {"summarize": 120, "qa": 32, "classify": 8, "rewrite": 160}  # short.MAX
DISTILL_MIN_ANSWER = 8  # distill.cmd_train keeps rows with at least 8 answer tokens
C3B_MIN_ANSWER = 2  # c3b.cmd_train keeps rows with at least 2 answer tokens

ROUTERLOG_SIZES = (
    7473,
    164,
    8408,
)  # gsm8k train, humaneval test, dolly filtered by no-context and four categories
DISTILL_SIZES = (
    7473,
    974,
    10544,
)  # gsm8k train, mbpp full (four splits joined), dolly filtered by no-context
DISTILL_HELD_DOLLY = (
    80  # router-log dolly prompts excluded from the distill teacher prompts
)

RECIPE_PLAN: dict[str, tuple[tuple[str, int], ...]] = {  # c3b.RECIPES, in source order
    "known": ((DBPEDIA_TRAIN, 500), (AG_TRAIN, 500)),
    "zero": ((DBPEDIA_TRAIN, 334), (NEWSGROUPS_TRAIN, 333), (AMAZON_TRAIN, 333)),
    "dbrand": ((DBPEDIA_TRAIN, 1000),),
}

CACHE = "local Hugging Face cache, read offline, checked 2026-11-19"

# Rows whose ids the records cannot give, but whose position range was bounded once offline from the cache.
TOUCHED_BOUNDS: dict[str, tuple[int, int]] = {NEWSGROUPS_TRAIN: (0, 346)}
BOUND_NOTES = {
    NEWSGROUPS_TRAIN: "the 333 rows of recipe zero lie inside shuffled positions 0..346 (computed offline from the local "
    "cache; the whole range is treated as touched)"
}
# Documented, not derivable from the records: the router logs feed the first report's router statistics.
CALIBRATION_REPORTS = {
    SRC_R2: "moe-short-lists/README.md, 'Router logs': router_flatness.csv and router_kept.csv come from them"
}


@dataclass(frozen=True)
class DatasetInfo:
    key: str
    total: int | None
    total_source: str
    group: str  # test | train | synthetic
    id_kind: str  # native | shuffle | replay | synthetic | bbcid
    seed: int | None
    identification: str
    verified: str


def _d(
    key: str,
    total: int | None,
    group: str,
    kind: str,
    ident: str,
    verified: str,
    seed: int | None = None,
) -> DatasetInfo:
    src = CACHE if total is not None else "not available offline"
    return DatasetInfo(key, total, src, group, kind, seed, ident, verified)


REGISTRY: dict[str, DatasetInfo] = {
    d.key: d
    for d in (
        _d(
            CNN_TEST,
            11490,
            "test",
            "native",
            "Row index in the split's native order, no shuffle. Summarize: the record's i is the row. Rewrite: i is not the "
            "row; the article is row 1000 + i in every run with n >= 200 and row 500 + i in the legacy n = 100 runs of "
            "2026-10-26 (git 105865c; the working-tree short.py says 1000 + i). Padding arms: the unrelated article placed "
            "before a classify item is row 1000 + i. Jury items: i is the row (released copies also carry source.index).",
            "Summarize references equal the highlights of row i on 3 windows of 300 items and on the 100 legacy items. "
            "Rewrite offsets checked by tokenized prompt length against the stored n_prompt: row 1000 + i matches 60 of 60 "
            "in a n = 300 run, row 500 + i matches 60 of 60 in the legacy run, the other offset 2 of 60 or less.",
        ),
        _d(
            SQUAD_VAL,
            10570,
            "test",
            "shuffle",
            "Position after `Dataset.shuffle(seed=0)`; short.items() takes `.select(range(start, start + n))` and writes "
            "the position as i. Native row = numpy.random.default_rng(0).permutation(10570)[i]. A SQuAD context carries "
            "several questions: a clean position can share a passage with a scored one.",
            "Stored answer lists equal the validation answers at the replayed row for 900 of 900 qa records.",
            seed=0,
        ),
        _d(
            AG_TEST,
            7600,
            "test",
            "shuffle",
            "Position after `Dataset.shuffle(seed=0)`; the classify record's i is the position. Label-probe files "
            "(clsprobe_*.jsonl without `emotion`) keep the absolute position. Native row = "
            "numpy.random.default_rng(0).permutation(7600)[i].",
            "Stored labels equal the test labels at the replayed row for 900 of 900 classify records (a shift by one gives "
            "72 of 300). `Dataset.shuffle(seed=0)` equals the numpy permutation on the whole split.",
            seed=0,
        ),
        _d(
            EMOTION_TEST,
            2000,
            "test",
            "shuffle",
            "Position after `Dataset.shuffle(seed=0)`, but the record's i is relative to the window of the run: files "
            "without a suffix read shuffled rows 0 to 299, files ending `_d600` read rows 300 to 599 (clsprobe.emotion_window). "
            "Both windows write i = 0..299.",
            "Stored labels equal the test labels at row i + 0 and i + 300 respectively for 300 of 300 records in each "
            "window (the other window matches 71 of 300).",
            seed=0,
        ),
        _d(
            XSUM_TEST,
            11334,
            "test",
            "native",
            "Row index in the split's native order (`select(range(start, start + n))`, no shuffle); i is the row.",
            "Stored references equal the summaries of row i for 200 of 200 records.",
        ),
        _d(
            XSUM_TEST_BBC,
            None,
            "test",
            "bbcid",
            "BBC id of an XSum document (the `id` field), written as 100000 + id by humanref.py. Not a row index: "
            "its rows are unknown without the dataset.",
            "Not checked offline.",
        ),
        _d(
            GSM8K_TEST,
            1319,
            "test",
            "native",
            "Row index in the split's native order (`select(range(n))`); i is the row. Records without a task field.",
            "Stored gold answers equal the test answers of row i for 200 of 200 records.",
        ),
        _d(
            SUMMEVAL,
            100,
            "test",
            "native",
            "Article index in mteb/summeval (`i`); the 16 machine summaries of an article are numbered `src`.",
            "Size only.",
        ),
        _d(
            ARITH_SHORT,
            None,
            "synthetic",
            "synthetic",
            "Generator index: curriculum.arith_short(300), random.Random(0). Same seed regenerates the same items.",
            "Not applicable (no dataset).",
        ),
        _d(
            ARITH_MID,
            None,
            "synthetic",
            "synthetic",
            "Generator index: curriculum.arith_long(100, 8), random.Random(1).",
            "Not applicable (no dataset).",
        ),
        _d(
            ARITH_LONG,
            None,
            "synthetic",
            "synthetic",
            "Generator index: curriculum.arith_long(100, 24), random.Random(1).",
            "Not applicable (no dataset).",
        ),
        _d(
            XSUM_TRAIN,
            204045,
            "train",
            "shuffle",
            "Position after `Dataset.shuffle(seed=0)`. c3b.training_items(): positions 0..999 are the summarize "
            "prompts, 1000..1999 the rewrite prompts. The teacher row's i equals the position.",
            "Tokenized teacher prompts equal the dataset text at positions 0..299 (summarize) and 1000..1299 (rewrite) "
            "for 300 of 300 rows each with the Gemma tokenizer, and the first 200 summarize rows with the Qwen tokenizer (200 of 200).",
            seed=0,
        ),
        _d(
            MRQA_TRAIN,
            None,
            "train",
            "shuffle",
            "First 1000 rows that are not SQuAD in a streaming shuffle (seed 0, buffer 10,000). Teacher files store token "
            "ids, not row ids: only the count is known.",
            "Dataset not loadable offline; not checked.",
            seed=0,
        ),
        _d(
            DBPEDIA_TRAIN,
            560000,
            "train",
            "shuffle",
            "Position after `Dataset.shuffle(seed=0)`. Base teacher: classify positions 0..999 (teacher i = 3000 + position). "
            "Recipes: positions 0..499 (known), 0..333 (zero), 0..999 (dbrand).",
            "Tokenized teacher prompts equal the dataset text at positions 0..299 (Gemma, 300 of 300) and in the known and "
            "dbrand recipes (Qwen, 1000 of 1000 each); the zero recipe matches 1000 of 1000.",
            seed=0,
        ),
        _d(
            AG_TRAIN,
            120000,
            "train",
            "shuffle",
            "Position after `Dataset.shuffle(seed=0)`; recipe `known` uses positions 0..499.",
            "The known recipe's 1000 tokenized prompts match (1000 of 1000).",
            seed=0,
        ),
        _d(
            NEWSGROUPS_TRAIN,
            11314,
            "train",
            "shuffle",
            "First 333 rows of `Dataset.shuffle(seed=0)` whose text is longer than 40 characters (recipe `zero`). The tool "
            "reports the count only; the filter needs the text.",
            "Computed offline from the cache: the 333 rows lie at shuffled positions 0..346. The zero recipe's tokenized "
            "prompts match (1000 of 1000).",
            seed=0,
        ),
        _d(
            AMAZON_TRAIN,
            3600000,
            "train",
            "shuffle",
            "Position after `Dataset.shuffle(seed=0)`; recipe `zero` uses positions 0..332.",
            "The zero recipe's tokenized prompts match (1000 of 1000).",
            seed=0,
        ),
        _d(
            GSM8K_TRAIN,
            7473,
            "train",
            "replay",
            "Router logs: `numpy.random.default_rng(0).choice(7473, 80, replace=False)` (segroute.prompts). Distill "
            "teacher: `default_rng(1).permutation(7473)` without the 80 logged ids, first 2000 (distill.mixed_prompts).",
            "The 200 replayed router-log prompts tokenize to the stored n_prompt for 200 of 200 on the Gemma and on the "
            "Qwen tokenizer. The 2000 distill math prompts, tokenized, equal the tool's replay for 2000 of 2000 (Gemma tokenizer). GSM8K train has 7473 distinct questions, so removing held questions by text equals by id.",
            seed=0,
        ),
        _d(
            HUMANEVAL_TEST,
            164,
            "train",
            "replay",
            "Router logs: the 40 ids drawn after the GSM8K ids from the same generator (`choice(164, 40, replace=False)`).",
            "Same 200 of 200 prompt-length match as the GSM8K train replay.",
            seed=0,
        ),
        _d(
            DOLLY_ROUTERLOG,
            8408,
            "train",
            "replay",
            "Position in Dolly filtered by `no context and category in (open_qa, creative_writing, brainstorming, "
            "general_qa)`, dataset order; the 80 ids are drawn after the HumanEval ids. A different id space from the "
            "distill filter below.",
            "Same 200 of 200 prompt-length match.",
            seed=0,
        ),
        _d(
            DOLLY_DISTILL,
            10544,
            "train",
            "replay",
            "Position in Dolly filtered by `no context` only, dataset order; distill.mixed_prompts takes the third "
            "permutation of `default_rng(1)` and skips prompts whose text is in the router-log set. The tool lists a "
            "superset: the first 1500 + 80 positions of that permutation.",
            "Offline with the data: the 1500 teacher prompts match the replayed order with held prompts skipped "
            "(1500 of 1500); they lie inside the first 1518 permutation positions.",
            seed=1,
        ),
        _d(
            MBPP_ALL,
            974,
            "train",
            "replay",
            "Position in the four MBPP splits joined in the order train, validation, test, prompt; the second "
            "permutation of `default_rng(1)`, first 500 (distill.mixed_prompts).",
            "The 500 teacher prompts match the replayed order (500 of 500), which also fixes the generator state "
            "left by the first permutation.",
            seed=1,
        ),
    )
}

# Roles the documentation gives to item ranges. They cannot be read from the records.
HYP = "HYPOTHESES.md"
DECLARED_SOURCES = {
    "development": f"{HYP}:261 (H31, items 0 to 299 as the development set); {HYP}:565 (the rule was chosen on items 0 to 299)",
    "confirmation": f"{HYP}:278 (items 300 to 599 already read for the rule and the frontier); "
    f"{HYP}:590 (items 300 to 599 chose the recipe and its budget)",
    "gsm8k": "moe-short-lists/README.md, Limits (the first 200 GSM8K items are not held out); "
    f"{HYP}:418 (the budgets of H41 were read on them); {HYP}:81 (the S sweep ran on them)",
}
DECLARED: tuple[tuple[str, int, int, str, str], ...] = (
    (
        CNN_TEST,
        0,
        299,
        "development set: the both-ends rule and the budget frontier were chosen on it",
        "development",
    ),
    (
        CNN_TEST,
        300,
        599,
        "read for the rule and the frontier; chose the trained recipes and their budgets",
        "confirmation",
    ),
    (
        CNN_TEST,
        1000,
        1299,
        "rewrite articles of the development set (row 1000 + i)",
        "development",
    ),
    (
        CNN_TEST,
        1300,
        1599,
        "rewrite articles of the confirmation set (row 1000 + i)",
        "confirmation",
    ),
    (SQUAD_VAL, 0, 299, "development set (position)", "development"),
    (SQUAD_VAL, 300, 599, "confirmation set (position)", "confirmation"),
    (AG_TEST, 0, 299, "development set (position)", "development"),
    (AG_TEST, 300, 599, "confirmation set (position)", "confirmation"),
    (
        GSM8K_TEST,
        0,
        199,
        "first 200 problems: S sweep, math budgets; not held out",
        "gsm8k",
    ),
)

# --------------------------------------------------------------------------------------
# ranges (inclusive, JSON-friendly lists)


def to_ranges(ids: Iterable[int]) -> list[list[int]]:
    """Sorted, merged inclusive ranges of a set of ids."""
    out: list[list[int]] = []
    for i in sorted(set(ids)):
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def range_count(ranges: Sequence[Sequence[int]]) -> int:
    return sum(hi - lo + 1 for lo, hi in ranges)


def expand(ranges: Sequence[Sequence[int]]) -> set[int]:
    return {i for lo, hi in ranges for i in range(lo, hi + 1)}


def complement(ranges: Sequence[Sequence[int]], total: int) -> list[list[int]]:
    """Inclusive ranges of [0, total) not covered by the sorted, merged input ranges."""
    out: list[list[int]] = []
    cur = 0
    for lo, hi in ranges:
        if lo > cur:
            out.append([cur, min(lo, total) - 1])
        cur = max(cur, hi + 1)
        if cur >= total:
            return out
    if cur < total:
        out.append([cur, total - 1])
    return out


def format_ranges(ranges: Sequence[Sequence[int]], limit: int = 8) -> str:
    if not ranges:
        return "none"
    if len(ranges) > limit:
        return f"{range_count(ranges)} ids in {len(ranges)} ranges"
    return ", ".join(str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in ranges)


# --------------------------------------------------------------------------------------
# seeded replay (numpy optional)


def _numpy() -> Any:
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def have_numpy() -> bool:
    return _numpy() is not None


def shuffle_native_rows(seed: int, n: int, positions: Iterable[int]) -> list[int]:
    """Native rows behind positions of `Dataset.shuffle(seed=seed)`: the numpy permutation, as `datasets` draws it."""
    np = _numpy()
    perm = np.random.default_rng(seed).permutation(n)
    return [int(perm[p]) for p in positions]


def replay_router_log(
    counts: tuple[int, int, int] = (80, 40, 80),
    sizes: tuple[int, int, int] = ROUTERLOG_SIZES,
    seed: int = 0,
) -> dict[str, list[int]]:
    """Ids drawn by segroute.prompts(): three `choice(..., replace=False)` calls on one generator, in order."""
    np = _numpy()
    rng = np.random.default_rng(seed)
    return {
        "gsm8k_train": [int(i) for i in rng.choice(sizes[0], counts[0], replace=False)],
        "humaneval_test": [
            int(i) for i in rng.choice(sizes[1], counts[1], replace=False)
        ],
        "dolly_routerlog": [
            int(i) for i in rng.choice(sizes[2], counts[2], replace=False)
        ],
    }


@dataclass(frozen=True)
class Replay:
    ids: list[int]
    exact: bool


def replay_distill(
    n_gsm: int,
    n_code: int,
    n_dolly: int,
    held_gsm: set[int],
    sizes: tuple[int, int, int] = DISTILL_SIZES,
    seed: int = 1,
    n_held_dolly: int = DISTILL_HELD_DOLLY,
) -> dict[str, Replay]:
    """Ids behind distill.mixed_prompts(): three permutations of one generator; held prompts are skipped by text.

    GSM8K train questions are distinct, so skipping by id is exact. The Dolly router-log set is in another filter
    order, so its ids cannot be skipped without the data: the Dolly ids are the permutation prefix that is long enough
    for every possible skip, a superset.
    """
    np = _numpy()
    rng = np.random.default_rng(seed)
    gsm = [int(i) for i in rng.permutation(sizes[0]) if int(i) not in held_gsm][:n_gsm]
    mbpp = [int(i) for i in rng.permutation(sizes[1])[:n_code]]
    dolly = [int(i) for i in rng.permutation(sizes[2])[: n_dolly + n_held_dolly]]
    return {
        "gsm8k_train": Replay(gsm, True),
        "mbpp_all": Replay(mbpp, True),
        "dolly_distill": Replay(dolly, False),
    }


# --------------------------------------------------------------------------------------
# record files


@dataclass
class FileUse:
    path: str  # relative to the source folder, posix
    source: str
    family: str
    n_records: int = 0
    duplicates: int = 0
    bad_lines: int = 0
    uses: dict[tuple[str, str], set[int]] = field(default_factory=dict)
    counts_only: dict[tuple[str, str], int] = field(default_factory=dict)
    inexact: set[tuple[str, str]] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)

    def add(self, dataset: str, role: str, ids: Iterable[int]) -> None:
        self.uses.setdefault((dataset, role), set()).update(ids)


@dataclass
class ScanResult:
    source: str
    root: str
    files: list[FileUse] = field(default_factory=list)
    unclassified: list[str] = field(default_factory=list)
    training_runs: list[dict[str, Any]] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)
    notes: list[str] = field(default_factory=list)


TASK_MAP: dict[str, tuple[str, int]] = {
    "summarize": (CNN_TEST, 0),
    "qa": (SQUAD_VAL, 0),
    "classify": (AG_TEST, 0),
    "rewrite": (CNN_TEST, 1000),
    "gsm8k": (GSM8K_TEST, 0),
    "math": (GSM8K_TEST, 0),  # apple_private items
}
LEGACY_TASK_MAP = {**TASK_MAP, "rewrite": (CNN_TEST, 500)}
LEGACY_NOTE = (
    "legacy n = 100 layout (2026-10-26): rewrite records read as CNN row 500 + i (git 105865c, checked by prompt length); "
    "the working-tree short.py maps rewrite to row 1000 + i"
)


@dataclass(frozen=True)
class Family:
    name: str
    task_map: dict[str, tuple[str, int]] | None = None
    default: tuple[str, int] | None = None
    filler: bool = False
    notes: tuple[str, ...] = ()


_PAD = re.compile(r"_pl_(pad|sel|aft)_short_")
_EMOTION_START = re.compile(r"_d(\d+)\.jsonl$")
_ARITH = re.compile(r"^arith_[a-z0-9]+_(short|mid|long)_")
EMOTION_FIRST_START = (
    300  # clsprobe.START: the unsuffixed emotion files read shuffled rows 0..299
)


def classify_results_file(name: str) -> Family | None:
    """The record family of a flat `results/*.jsonl` file, from its name; None when no rule matches."""
    if not name.endswith(".jsonl"):
        return None
    if re.search(r"_short_n\d+_k\d+_s\d+\.jsonl$", name):
        return Family("short suite", TASK_MAP, filler=bool(_PAD.search(name)))
    if re.search(r"_short_k\d+_s\d+\.jsonl$", name):
        return Family(
            "short suite, legacy n=100 layout", LEGACY_TASK_MAP, notes=(LEGACY_NOTE,)
        )
    if "_c2_" in name and re.search(r"_c2_(summarize|gsm8k)_", name):
        return Family("C2 teacher-forced test", TASK_MAP)
    if "_gsm8k_" in name:
        return Family("GSM8K free-running", default=(GSM8K_TEST, 0))
    if name.startswith("clsprobe_emotion_"):
        m = _EMOTION_START.search(name)
        offset = int(m.group(1)) - EMOTION_FIRST_START if m else 0
        note = f"emotion record i is relative to the window; shuffled rows are i + {offset}"
        return Family(
            "label probe, emotion", default=(EMOTION_TEST, offset), notes=(note,)
        )
    if name.startswith("clsprobe_"):
        return Family("label probe, AG News", default=(AG_TEST, 0))
    if name.startswith("sum_cnn_"):
        return Family("summaries, CNN/DailyMail", TASK_MAP)
    if name.startswith("sum_xsum_"):
        return Family("summaries, XSum", default=(XSUM_TEST, 0))
    if name.startswith("frontier_"):
        return Family("frontier summaries", TASK_MAP)
    m = _ARITH.match(name)
    if m:
        return Family(
            "arithmetic",
            default=(
                {"short": ARITH_SHORT, "mid": ARITH_MID, "long": ARITH_LONG}[
                    m.group(1)
                ],
                0,
            ),
        )
    return None


def iter_records(path: Path) -> Iterator[dict[str, Any] | None]:
    """Parsed lines of a jsonl file; None for a line that does not parse (a torn tail)."""
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                yield None
                continue
            yield rec if isinstance(rec, dict) else None


def scan_record_file(path: Path, rel: str, source: str, fam: Family) -> FileUse:
    use = FileUse(rel, source, fam.name, notes=list(fam.notes))
    seen: set[tuple[Any, Any]] = set()
    unknown: Counter[str] = Counter()
    for rec in iter_records(path):
        if rec is None:
            use.bad_lines += 1
            continue
        use.n_records += 1
        i, task = rec.get("i"), rec.get("task")
        if not isinstance(i, int):
            unknown["no integer i"] += 1
            continue
        if (task, i) in seen:
            use.duplicates += 1
        seen.add((task, i))
        if fam.task_map is not None:
            target = fam.task_map.get(task)
            if target is None:
                unknown[f"task {task!r}"] += 1
                continue
        else:
            assert fam.default is not None
            target = fam.default
        dataset, offset = target
        use.add(dataset, "scored", [i + offset])
        if fam.filler and task == "classify":
            use.add(CNN_TEST, "prompt_filler", [1000 + i])
    for what, n in unknown.items():
        use.notes.append(f"{n} records skipped: {what}")
    return use


SOURCE_DATASETS = {"abisee/cnn_dailymail": CNN_TEST, "EdinburghNLP/xsum": XSUM_TEST}
JURY_DIRS = {
    "jury": CNN_TEST,
    "jury_b": CNN_TEST,
    "jury_d": CNN_TEST,
    "jury_heldout": CNN_TEST,
    "panel_heldout": CNN_TEST,
    "panel_xsum": XSUM_TEST,
}


def scan_jury_items(
    path: Path, rel: str, source: str, dataset: str, family: str = "jury items"
) -> FileUse:
    use = FileUse(rel, source, family)
    disagree = 0
    for rec in iter_records(path):
        if rec is None:
            use.bad_lines += 1
            continue
        use.n_records += 1
        i = rec.get("i")
        src = rec.get("source")
        ds = dataset
        if isinstance(src, dict) and isinstance(src.get("index"), int):
            ds = SOURCE_DATASETS.get(str(src.get("dataset")), dataset)
            use.add(ds, "scored", [src["index"]])
            if isinstance(i, int) and i != src["index"]:
                disagree += 1
        if isinstance(i, int):
            use.add(ds, "scored", [i])
    if disagree:
        use.notes.append(
            f"source.index differs from i in {disagree} records; both ids are counted"
        )
    return use


def scan_humanref(path: Path, rel: str, source: str) -> FileUse:
    use = FileUse(rel, source, "juror check against human labels")
    for rec in iter_records(path):
        if rec is None:
            use.bad_lines += 1
            continue
        use.n_records += 1
        i = rec.get("i")
        if not isinstance(i, int):
            continue
        if rec.get("set") == "summeval":
            use.add(SUMMEVAL, "juror_validation", [i])
        elif rec.get("set") == "xsum":
            use.add(XSUM_TEST_BBC, "juror_validation", [i - 100_000])
        else:
            use.notes.append(f"unknown set {rec.get('set')!r}")
    return use


def scan_key_json(path: Path, rel: str, source: str) -> FileUse:
    use = FileUse(rel, source, "human check key")
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        use.notes.append("not valid json")
        return use
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and isinstance(row.get("i"), int):
            use.n_records += 1
            use.add(CNN_TEST, "scored", [row["i"]])
    return use


_TRACE_MEMBER = re.compile(r"^(?P<task>\w+):(?P<i>\d+):ids\.npy$")


def scan_short_trace(path: Path, rel: str, source: str) -> FileUse:
    use = FileUse(rel, source, "router trace of the short suite")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
    for name in names:
        m = _TRACE_MEMBER.match(name)
        if not m or m.group("task") not in TASK_MAP:
            continue
        use.n_records += 1
        dataset, offset = TASK_MAP[m.group("task")]
        use.add(dataset, "analysis_only", [int(m.group("i")) + offset])
    return use


def scan_router_log_meta(path: Path, rel: str, source: str, replay: bool) -> FileUse:
    """runs/<tag>/meta.jsonl: one line per logged prompt of segroute.prompts(); j indexes the draw order."""
    use = FileUse(rel, source, "router logs (segroute.py log)")
    kinds: dict[int, str] = {}
    for rec in iter_records(path):
        if rec is None:
            use.bad_lines += 1
            continue
        use.n_records += 1
        if isinstance(rec.get("i"), int) and isinstance(rec.get("kind"), str):
            kinds[rec["i"]] = rec["kind"]
    n_math = sum(k == "math" for k in kinds.values())
    n_code = sum(k == "code" for k in kinds.values())
    n_dolly = len(kinds) - n_math - n_code
    blocks = (
        (GSM8K_TRAIN, 0, n_math),
        (HUMANEVAL_TEST, n_math, n_code),
        (DOLLY_ROUTERLOG, n_math + n_code, n_dolly),
    )
    if any(kinds.get(j) != "math" for j in range(n_math)) or any(
        kinds.get(j) != "code" for j in range(n_math, n_math + n_code)
    ):
        use.notes.append(
            "kinds are not contiguous in draw order (math, code, then dolly categories): not replayed"
        )
        replay = False
    if replay and have_numpy():
        ids = replay_router_log((n_math, n_code, n_dolly))
        for (dataset, start, n), key in zip(
            blocks, ("gsm8k_train", "humaneval_test", "dolly_routerlog"), strict=True
        ):
            use.add(
                dataset,
                "calibration",
                [ids[key][j - start] for j in kinds if start <= j < start + n],
            )
    else:
        use.notes.append(
            "prompt ids not computed: seeded replay is off or numpy is missing; counts only"
        )
        for dataset, _, n in blocks:
            use.counts_only[(dataset, "calibration")] = n
    return use


# --------------------------------------------------------------------------------------
# teacher data and training runs


@dataclass(frozen=True)
class Checkpoint:
    name: str
    kind: str  # c3b | distill
    model: str
    recipe: str
    seed: int
    stop: bool
    teacher: str


_C3B_CKPT = re.compile(
    r"^(?P<model>[a-z0-9]+)_c3b_k\d+_s\d+_mu(?P<mu>\d+\.\d+)(?P<rest>(?:_.*)?)$"
)
_DISTILL_CKPT = re.compile(r"^(?P<model>[a-z0-9]+)_k\d+_s\d+_lam\d+\.\d+$")


def parse_checkpoint_name(name: str) -> Checkpoint | None:
    """Model, recipe, seed and stop flag from a distill_ckpt folder name (c3b.run_name, distill.cmd_train)."""
    m = _C3B_CKPT.match(name)
    if m:
        recipe, seed, stop = "", 0, False
        for tok in m.group("rest").split("_"):
            if tok in RECIPE_PLAN:
                recipe = tok
            elif tok == "stop":
                stop = True
            elif re.fullmatch(r"seed\d+", tok):
                seed = int(tok[4:])
        suffix = f"_{recipe}" if recipe else ""
        return Checkpoint(
            name,
            "c3b",
            m.group("model"),
            recipe,
            seed,
            stop,
            f"{m.group('model')}_c3b_teacher{suffix}.jsonl",
        )
    m = _DISTILL_CKPT.match(name)
    if m:
        return Checkpoint(
            name,
            "distill",
            m.group("model"),
            "",
            0,
            False,
            f"{m.group('model')}_teacher.jsonl",
        )
    return None


@dataclass
class TeacherRow:
    task: str
    dataset: str
    pos: int | None  # None: the id cannot be recovered
    answer_len: int


_C3B_TEACHER = re.compile(
    r"^(?P<model>[a-z0-9]+)_c3b_teacher(?:_(?P<recipe>known|zero|dbrand))?\.jsonl$"
)
_DISTILL_TEACHER = re.compile(r"^(?P<model>[a-z0-9]+)_teacher\.jsonl$")


def c3b_row_target(task: str, i: int, recipe: str) -> tuple[str, int | None]:
    """Source dataset and position of a c3b teacher row (c3b.training_items, c3b.recipe_prompts)."""
    if task in ("summarize", "rewrite"):
        return XSUM_TRAIN, i
    if task == "qa":
        return MRQA_TRAIN, None
    if task == "classify" and i >= RECIPE_BASE and recipe in RECIPE_PLAN:
        j = i - RECIPE_BASE
        for dataset, n in RECIPE_PLAN[recipe]:
            if j < n:
                return dataset, (None if dataset == NEWSGROUPS_TRAIN else j)
            j -= n
        raise ValueError(f"classify row {i} is past the {recipe} recipe")
    if task == "classify":
        return DBPEDIA_TRAIN, i - 3000
    raise ValueError(f"unknown task {task!r}")


def scan_teacher_file(
    path: Path, rel: str, source: str, replay: bool
) -> tuple[FileUse, list[TeacherRow]]:
    use = FileUse(rel, source, "teacher data")
    rows: list[TeacherRow] = []
    m = _C3B_TEACHER.match(path.name)
    if m:
        recipe = m.group("recipe") or ""
        for rec in iter_records(path):
            if rec is None:
                use.bad_lines += 1
                continue
            use.n_records += 1
            try:
                dataset, pos = c3b_row_target(rec["task"], rec["i"], recipe)
            except (KeyError, ValueError) as err:
                use.notes.append(f"row skipped: {err}")
                continue
            rows.append(
                TeacherRow(rec["task"], dataset, pos, len(rec.get("answer", [])))
            )
    else:
        rows = _distill_rows(path, use, replay)
    for row in rows:
        if row.pos is None:
            key = (row.dataset, "teacher_data")
            use.counts_only[key] = use.counts_only.get(key, 0) + 1
        elif row.pos >= 0:
            use.add(row.dataset, "teacher_data", [row.pos])
    return use, rows


def _distill_rows(path: Path, use: FileUse, replay: bool) -> list[TeacherRow]:
    recs = []
    for rec in iter_records(path):
        if rec is None:
            use.bad_lines += 1
            continue
        use.n_records += 1
        recs.append(rec)
    kind_dataset = {"math": GSM8K_TRAIN, "code": MBPP_ALL, "dolly": DOLLY_DISTILL}
    counts = Counter(r.get("kind") for r in recs)
    rows: list[TeacherRow] = []
    ids: dict[str, Replay] = {}
    if replay and have_numpy():
        held = set(replay_router_log()["gsm8k_train"])
        ids = replay_distill(counts["math"], counts["code"], counts["dolly"], held)
    else:
        use.notes.append(
            "teacher prompt ids not computed: seeded replay is off or numpy is missing; counts only"
        )
    order = {"math": "gsm8k_train", "code": "mbpp_all", "dolly": "dolly_distill"}
    seen: Counter[str] = Counter()
    for rec in recs:
        kind = rec.get("kind")
        if kind not in kind_dataset:
            use.notes.append(f"row skipped: unknown kind {kind!r}")
            continue
        pos = None
        replayed = ids.get(order[kind])
        if replayed is not None and kind != "dolly":
            pos = replayed.ids[seen[kind]]
        seen[kind] += 1
        rows.append(
            TeacherRow(kind, kind_dataset[kind], pos, len(rec.get("answer", [])))
        )
    if "dolly_distill" in ids:
        use.add(DOLLY_DISTILL, "teacher_data", ids["dolly_distill"].ids)
        use.inexact.add((DOLLY_DISTILL, "teacher_data"))
        use.notes.append(
            "dolly ids are a superset: the permutation prefix that covers every possible skip of held prompts"
        )
        for row in rows:
            if row.dataset == DOLLY_DISTILL:
                row.pos = -1  # counted through the superset, not individually
    return rows


def trainable(rows: list[TeacherRow], ck: Checkpoint) -> list[int]:
    """Indices of the rows a run keeps: the filters of c3b.cmd_train (with its stop option) and distill.cmd_train."""
    if ck.kind == "distill":
        return [k for k, r in enumerate(rows) if r.answer_len >= DISTILL_MIN_ANSWER]
    keep = []
    for k, r in enumerate(rows):
        n = r.answer_len + (
            1 if ck.stop and r.answer_len < TASK_LIMITS.get(r.task, 0) else 0
        )
        if n >= C3B_MIN_ANSWER:
            keep.append(k)
    return keep


def scan_checkpoints(root: Path) -> list[tuple[Checkpoint, int]]:
    """(checkpoint, optimizer steps) for every run folder: distill_ckpt (working folder) or results/training (released)."""
    out: list[tuple[Checkpoint, int]] = []
    for base in (root / "distill_ckpt", root / "results" / "training"):
        if not base.is_dir():
            continue
        for d in sorted(p for p in base.iterdir() if p.is_dir()):
            ck = parse_checkpoint_name(d.name)
            if ck is None:
                continue
            log = d / "train.jsonl"
            steps = 0
            if log.is_file():
                steps = sum(
                    1
                    for line in log.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
            out.append((ck, steps))
    return out


def link_training(
    teachers: dict[str, tuple[FileUse, list[TeacherRow]]],
    checkpoints: list[tuple[Checkpoint, int]],
) -> list[dict[str, Any]]:
    """Add the trained_on role to teacher files that have a run with steps; list every run."""
    runs: list[dict[str, Any]] = []
    for ck, steps in checkpoints:
        entry: dict[str, Any] = {
            "name": ck.name,
            "kind": ck.kind,
            "model": ck.model,
            "recipe": ck.recipe,
            "seed": ck.seed,
            "stop": ck.stop,
            "steps": steps,
            "rows_used": steps * ACCUM,
            "teacher": ck.teacher,
            "teacher_found": ck.teacher in teachers,
        }
        if ck.teacher in teachers:
            expected = len(trainable(teachers[ck.teacher][1], ck)) // ACCUM
            entry["expected_steps"] = expected
            entry["steps_match"] = (steps == expected) if steps else None
        runs.append(entry)
    for name, (use, rows) in teachers.items():
        done = [ck for ck, steps in checkpoints if ck.teacher == name and steps > 0]
        if not done:
            continue
        kept: set[int] = set()
        full = False
        for ck in done:
            idx = trainable(rows, ck)
            kept.update(idx)
            full = full or len(idx) % ACCUM == 0
        unknown: Counter[str] = Counter()
        for k in sorted(kept):
            row = rows[k]
            if row.pos is None:
                unknown[row.dataset] += 1
            elif row.pos >= 0:
                use.add(row.dataset, "trained_on", [row.pos])
        for dataset, n in unknown.items():
            use.counts_only[(dataset, "trained_on")] = n
        if (DOLLY_DISTILL, "teacher_data") in use.uses and any(
            rows[k].dataset == DOLLY_DISTILL for k in kept
        ):
            use.add(
                DOLLY_DISTILL, "trained_on", use.uses[(DOLLY_DISTILL, "teacher_data")]
            )
            use.inexact.add((DOLLY_DISTILL, "trained_on"))
        if not full:
            use.inexact.update(key for key in use.uses if key[1] == "trained_on")
            use.notes.append(
                f"trained_on: up to {ACCUM - 1} rows per run are dropped by the seeded order; ids may be a superset"
            )
    return runs


# --------------------------------------------------------------------------------------
# a whole source folder


def scan_source(root: Path, label: str, replay: bool = True) -> ScanResult:
    """Scan one folder (read only). Record files are found by their place and name; the rest is counted, not guessed."""
    root = Path(root)
    res = ScanResult(label, root.name)
    results = root / "results"
    if results.is_dir():
        _scan_results(results, res, label)
    runs = root / "runs"
    if runs.is_dir():
        for d in sorted(p for p in runs.iterdir() if p.is_dir()):
            if d.name == "short_trace":
                for f in sorted(d.glob("*.npz")):
                    res.files.append(
                        scan_short_trace(f, f"runs/short_trace/{f.name}", label)
                    )
            elif (d / "meta.jsonl").is_file():
                res.files.append(
                    scan_router_log_meta(
                        d / "meta.jsonl", f"runs/{d.name}/meta.jsonl", label, replay
                    )
                )
    data = root / "distill_data"
    teachers: dict[str, tuple[FileUse, list[TeacherRow]]] = {}
    if data.is_dir():
        for f in sorted(data.glob("*.jsonl")):
            if _C3B_TEACHER.match(f.name) or _DISTILL_TEACHER.match(f.name):
                use, rows = scan_teacher_file(
                    f, f"distill_data/{f.name}", label, replay
                )
                teachers[f.name] = (use, rows)
            else:
                res.unclassified.append(f"distill_data/{f.name}")
        res.files.extend(use for use, _ in teachers.values())
    res.training_runs = link_training(teachers, scan_checkpoints(root))
    apple = root / "apple_private"
    if apple.is_dir():
        for name in ("items.jsonl", "answers.jsonl"):
            if (apple / name).is_file():
                res.files.append(
                    scan_record_file(
                        apple / name,
                        f"apple_private/{name}",
                        label,
                        Family("Apple model items", TASK_MAP),
                    )
                )
        if (apple / "jury_c" / "items.jsonl").is_file():
            res.files.append(
                scan_jury_items(
                    apple / "jury_c" / "items.jsonl",
                    "apple_private/jury_c/items.jsonl",
                    label,
                    CNN_TEST,
                )
            )
    return res


def _scan_results(results: Path, res: ScanResult, label: str) -> None:
    for p in sorted(results.iterdir()):
        rel = f"results/{p.name}"
        if p.is_dir():
            items = p / "items.jsonl"
            if p.name == "humanref" and items.is_file():
                res.files.append(scan_humanref(items, f"{rel}/items.jsonl", label))
            elif p.name in JURY_DIRS and items.is_file():
                res.files.append(
                    scan_jury_items(
                        items, f"{rel}/items.jsonl", label, JURY_DIRS[p.name]
                    )
                )
            elif p.name == "human_check" and (p / "key.json").is_file():
                res.files.append(
                    scan_key_json(p / "key.json", f"{rel}/key.json", label)
                )
            elif (
                p.name != "training"
            ):  # results/training holds the logs read by scan_checkpoints
                res.skipped[f"folder {p.name}"] += sum(
                    1 for _ in p.rglob("*") if _.is_file()
                )
            continue
        if p.name.endswith((".lock", ".meta.json")) or ".meta." in p.name:
            res.skipped["lock and provenance files"] += 1
            continue
        if not p.name.endswith(".jsonl"):
            res.skipped["derived files (json, csv, md, npy, txt, log)"] += 1
            continue
        fam = classify_results_file(p.name)
        if fam is None:
            res.unclassified.append(rel)
            continue
        res.files.append(scan_record_file(p, rel, label, fam))


# --------------------------------------------------------------------------------------
# report


def _info(key: str) -> DatasetInfo:
    return REGISTRY.get(key) or DatasetInfo(
        key, None, "not registered", "test", "native", None, "Not registered.", ""
    )


def _entry(ids: set[int], limit: int = 5000) -> dict[str, Any]:
    ranges = to_ranges(ids)
    out: dict[str, Any] = {"count": len(ids), "ranges": ranges}
    if len(ids) <= limit:
        out["ids"] = sorted(ids)
    return out


@dataclass
class Tally:
    """Everything the scans say, summed over files and folders."""

    ids: dict[tuple[str, str], set[int]] = field(
        default_factory=lambda: defaultdict(set)
    )
    by_source: dict[tuple[str, str, str], set[int]] = field(
        default_factory=lambda: defaultdict(set)
    )
    families: dict[tuple[str, str], dict[str, dict[str, Any]]] = field(
        default_factory=lambda: defaultdict(dict)
    )
    counts_only: dict[tuple[str, str], int] = field(
        default_factory=lambda: defaultdict(int)
    )
    sources_of: dict[tuple[str, str], set[str]] = field(
        default_factory=lambda: defaultdict(set)
    )
    inexact: set[tuple[str, str]] = field(default_factory=set)
    reports_of: dict[tuple[str, str], set[str]] = field(
        default_factory=lambda: defaultdict(set)
    )
    files: list[dict[str, Any]] = field(default_factory=list)


def merge_training_runs(scans: dict[str, ScanResult]) -> list[dict[str, Any]]:
    """One entry per run name; `sources` lists the folders that hold its training log."""
    merged: dict[str, dict[str, Any]] = {}
    for label, scan in scans.items():
        for r in scan.training_runs:
            cur = merged.setdefault(
                r["name"], {**r, "sources": [], "steps_by_source": {}}
            )
            cur["sources"].append(label)
            cur["steps_by_source"][label] = r["steps"]
            if "expected_steps" in r and "expected_steps" not in cur:
                cur.update(
                    expected_steps=r["expected_steps"],
                    steps_match=r["steps_match"],
                    steps=r["steps"],
                )
    for cur in merged.values():
        cur["steps_agree_across_folders"] = (
            len(set(cur["steps_by_source"].values())) == 1
        )
    return list(merged.values())


def tally(scans: dict[str, ScanResult], runs: list[dict[str, Any]]) -> Tally:
    t = Tally()
    train_reports: dict[str, set[str]] = defaultdict(set)
    for r in runs:
        if r["steps"] > 0:
            train_reports[r["teacher"]].update(r["sources"])
    for label, scan in scans.items():
        for f in scan.files:
            t.files.append(
                {
                    "path": f"{scan.root}/{f.path}",
                    "source": label,
                    "family": f.family,
                    "records": f.n_records,
                    "duplicates": f.duplicates,
                    "bad_lines": f.bad_lines,
                    "uses": {
                        f"{ds}|{role}": to_ranges(v)
                        for (ds, role), v in sorted(f.uses.items())
                    },
                    "counts_only": {
                        f"{ds}|{role}": n
                        for (ds, role), n in sorted(f.counts_only.items())
                    },
                    "notes": f.notes,
                }
            )
            t.inexact |= f.inexact
            teacher = Path(f.path).name if f.family == "teacher data" else None
            for key in [*f.uses, *f.counts_only]:
                t.sources_of[key].add(label)
                if teacher and key[1] in ("teacher_data", "trained_on"):
                    t.reports_of[key] |= train_reports.get(teacher, set())
                else:
                    t.reports_of[key].add(label)
            for key, v in f.uses.items():
                t.ids[key] |= v
                t.by_source[(*key, label)] |= v
                fam = t.families[key].setdefault(
                    f.family, {"files": 0, "ids": set(), "examples": []}
                )
                fam["files"] += 1
                fam["ids"] |= v
                if len(fam["examples"]) < 3:
                    fam["examples"].append(f"{scan.root}/{f.path}")
            for key, n in f.counts_only.items():
                t.counts_only[key] = max(t.counts_only[key], n)
    return t


def _role_entry(
    t: Tally, info: DatasetInfo, key: str, role: str, scans: Iterable[str], native: bool
) -> dict[str, Any]:
    rid = t.ids.get((key, role), set())
    e = _entry(rid)
    e["exact"] = (key, role) not in t.inexact
    if t.counts_only.get((key, role)):
        e["count_only"] = t.counts_only[(key, role)]
    e["sources"] = [s for s in SOURCES if s in t.sources_of[(key, role)]]
    e["reports"] = [s for s in SOURCES if s in t.reports_of[(key, role)]]
    e["by_source"] = {
        label: _entry(v)
        for label in scans
        if (v := t.by_source.get((key, role, label)))
    }
    e["families"] = {
        name: {
            "files": v["files"],
            "count": len(v["ids"]),
            "ranges": to_ranges(v["ids"]),
            "examples": v["examples"],
        }
        for name, v in sorted(t.families.get((key, role), {}).items())
    }
    if role == "calibration":
        e["reports_documented"] = list(CALIBRATION_REPORTS)
    if native and info.id_kind == "shuffle" and info.total and rid:
        rows = shuffle_native_rows(
            info.seed or 0, info.total, [p for p in sorted(rid) if p < info.total]
        )
        e["native_ranges"] = to_ranges(rows)
    return e


def build_report(scans: dict[str, ScanResult], numpy_ok: bool) -> dict[str, Any]:
    native = numpy_ok and have_numpy()
    runs = merge_training_runs(scans)
    t = tally(scans, runs)
    datasets: dict[str, Any] = {}
    keys = sorted(
        {k[0] for k in [*t.ids, *t.counts_only]},
        key=lambda k: (list(REGISTRY).index(k) if k in REGISTRY else 99, k),
    )
    for key in keys:
        info = _info(key)
        roles = {
            role: _role_entry(t, info, key, role, scans, native)
            for role in ROLES
            if t.ids.get((key, role)) or t.counts_only.get((key, role))
        }
        touched: set[int] = set().union(
            *(t.ids.get((key, role), set()) for role in roles)
        )
        unknown_rows = any(
            r["count_only"]
            for r in roles.values()
            if "count_only" in r and not r["count"]
        )
        bound = TOUCHED_BOUNDS.get(key)
        if unknown_rows and bound:
            touched |= set(range(bound[0], bound[1] + 1))
        ds: dict[str, Any] = {
            "key": key,
            "total": info.total,
            "total_source": info.total_source,
            "group": info.group,
            "id_kind": info.id_kind,
            "identification": info.identification,
            "verified": info.verified,
            "roles": roles,
            "touched": _entry(touched),
            "declared": [
                {
                    "lo": lo,
                    "hi": hi,
                    "role": "selection",
                    "kind": cite,
                    "text": text,
                    "citation": DECLARED_SOURCES[cite],
                }
                for k, lo, hi, text, cite in DECLARED
                if k == key
            ],
        }
        if unknown_rows and bound:
            ds["touched_bound"] = {"range": list(bound), "note": BOUND_NOTES[key]}
        if unknown_rows and not bound:
            ds["clean_unknown"] = (
                "some touched rows have unrecoverable ids, so no clean range can be stated"
            )
        elif info.total is not None and info.id_kind != "bbcid":
            inside = {i for i in touched if i < info.total}
            ds["out_of_range"] = len(touched) - len(inside)
            clean = complement(to_ranges(inside), info.total)
            ds["touched"] = _entry(inside)
            ds["clean"] = {"count": range_count(clean), "ranges": clean}
            if native and info.id_kind == "shuffle":
                native_touched = set(
                    shuffle_native_rows(info.seed or 0, info.total, sorted(inside))
                )
                nclean = complement(to_ranges(native_touched), info.total)
                ds["clean"]["native_count"] = range_count(nclean)
                ds["clean"]["native_ranges"] = nclean
        datasets[key] = ds
    return {
        "generated": datetime.date.today().isoformat(),
        "numpy": _numpy().__version__ if native else None,
        "sources": {
            label: {
                "folder": scan.root,
                "found": True,
                "files": len(scan.files),
                "unclassified": scan.unclassified,
                "skipped": dict(scan.skipped),
            }
            for label, scan in scans.items()
        },
        "datasets": datasets,
        "declared_roles": _check_declared(t.ids),
        "training_runs": runs,
        "files": t.files,
    }


def _check_declared(ids: dict[tuple[str, str], set[int]]) -> list[dict[str, Any]]:
    out = []
    for key, lo, hi, text, cite in DECLARED:
        scored = ids.get((key, "scored"), set())
        present = sum(1 for i in range(lo, hi + 1) if i in scored)
        missing = hi - lo + 1 - present
        out.append(
            {
                "dataset": key,
                "lo": lo,
                "hi": hi,
                "role": "selection",
                "kind": cite,
                "text": text,
                "citation": DECLARED_SOURCES[cite],
                "scored_in_records": present,
                "missing": missing,
                "consistent": missing == 0,
            }
        )
    return out


# --------------------------------------------------------------------------------------
# markdown

UNDETERMINED = (
    (
        "**Items of SummEval and of the XSum faithfulness set.** SummEval's 100 articles come from CNN/DailyMail "
        "(HYPOTHESES.md:544) and the XSum faithfulness documents from XSum; their rows in the CNN and XSum test splits "
        "are not known without the data, so they are listed apart and are not subtracted from the clean ranges of "
        "those splits. They may lie inside the scored rows."
    ),
    (
        "**MRQA train, 1000 rows.** The teacher files hold token ids of the prompts, not row ids. The rows come from a "
        "streaming shuffle (seed 0, buffer 10,000) cut to the non-SQuAD part, which cannot be replayed without the data. "
        "The count (1000 per teacher file) is known, the ids are not. The dataset could not be loaded offline."
    ),
    (
        "**20 Newsgroups train, 333 rows.** The ids need the text filter (`len(text) > 40`). The tool gives the count. "
        "Computed once offline from the local cache: the rows lie at shuffled positions 0..346 and the recipe's tokenized "
        "prompts match."
    ),
    (
        "**Dolly in the distill teacher.** The ids are a superset (permutation positions 0..1579). Computed once offline from "
        "the cache with the held prompts skipped: the 1500 rows lie inside the first 1518 positions. Dolly has two id "
        "spaces (router logs: 8408 filtered rows; distill: 10544 filtered rows) that cannot be converted without the data."
    ),
    (
        "**Dataset revisions are not recorded.** The `.meta.json` files hold the model snapshot, library versions and git "
        "commit, but no dataset revision or file hash. Positions after `shuffle(seed=0)` hold only if the dataset files and the "
        "`datasets` shuffle are the same as in 2026-10/11. `pyproject.toml` pins `datasets==5.1.0` and `numpy==2.5.4`. Checked "
        "offline against the local cache for AG News, SQuAD, GSM8K and the others listed above."
    ),
    (
        "**Legacy n = 100 runs.** The working-tree `short.py` maps the rewrite task to CNN row 1000 + i. The runs of "
        "2026-10-26 (files without `_n` in the name) were made with the first version (git 105865c), which read row 500 + i. "
        "Both are reported: the tool counts the rewrite items of those files as rows 500..559; the tokenized prompt length "
        "agrees with 500 + i for 60 of 60 records."
    ),
    (
        "**Emotion item ids.** The records of the label-probe runs hold i = 0..299 for both windows. The window is in the "
        "file name (`_d600` = shuffled rows 300..599). A reader who takes i as the row would see shuffled rows 300..599 as untouched."
    ),
    (
        "**Shared passages.** SQuAD questions share contexts, and AG News and CNN/DailyMail may hold near duplicates. A clean "
        "position can share its passage or its text with a scored one. Not measured here (`overlap_audit.py` measured "
        "training against test text, not clean against scored)."
    ),
    (
        "**Not scanned.** Derived score files, juror verdict files (their items are the `items.jsonl` files, which are "
        "scanned), device runs (`device.py` default: CNN rows 600..619, inside the scored range), llama.cpp cache logs "
        "(replays of the first 200 router-log prompts), command logs, and checkpoints. Hand-typed check prompts in "
        "`distill.py check` and `check_sets.py` (one of them is a reworded copy of GSM8K train row 0) were never scored."
    ),
    (
        "**Runs that left no record.** Items scored on another machine, in a run whose files were deleted, or by the model "
        "vendors' hosted copies are invisible to this scan. Partial runs count as scored for the ids they wrote."
    ),
    (
        "**Training batch size.** `rows_used` assumes the default accumulation of 8 (`--accum`); the stored step counts "
        "agree with that for every run whose teacher file is present (see the training table)."
    ),
)


def _cell(ranges: Sequence[Sequence[int]], count: int | None = None) -> str:
    if not ranges:
        return "none"
    n = range_count(ranges) if count is None else count
    return f"{format_ranges(ranges)} ({n})"


def _role_cell(ds: dict[str, Any], role: str, source: str | None = None) -> str:
    r = ds["roles"].get(role)
    if r is None:
        return "none"
    if source is not None:
        s = r["by_source"].get(source)
        return _cell(s["ranges"], s["count"]) if s else "none"
    text = _cell(r["ranges"], r["count"]) if r["count"] else ""
    if r.get("count_only"):
        extra = f"{r['count_only']} rows, ids unknown"
        text = f"{text}; {extra}" if text else extra
    if r["count"] and not r["exact"]:
        text += " (superset)"
    return text or "none"


def short(label: str) -> str:
    return label.split(" (")[0]


def _declared_cell(ds: dict[str, Any]) -> str:
    by_kind: dict[str, list[str]] = defaultdict(list)
    for d in ds["declared"]:
        by_kind[d["kind"]].append(f"{d['lo']}-{d['hi']}")
    names = {
        "development": "development",
        "confirmation": "confirmation",
        "gsm8k": "first 200",
    }
    return "; ".join(f"{names[k]} {', '.join(v)}" for k, v in by_kind.items()) or "n/a"


def _reports_cell(ds: dict[str, Any]) -> str:
    names: set[str] = set()
    documented: set[str] = set()
    for r in ds["roles"].values():
        names.update(r["reports"])
        documented.update(r.get("reports_documented", []))
    parts = [short(s) for s in SOURCES if s in names]
    parts += [
        f"{short(s)} (documented)"
        for s in SOURCES
        if s in documented and s not in names
    ]
    return ", ".join(parts) or "none"


def display(key: str) -> str:
    """Dataset key for a Markdown table: no pipe, split in brackets."""
    name, _, split = key.partition("|")
    return f"{name} ({split})" if split else name


def _total(d: dict[str, Any]) -> str:
    return f"{d['total']:,}" if d["total"] else "n/a"


def _clean_cell(d: dict[str, Any]) -> str:
    if "clean" in d:
        return _cell(d["clean"]["ranges"], d["clean"]["count"])
    return "unknown" if "clean_unknown" in d else "n/a"


def render_markdown(report: dict[str, Any]) -> str:
    ds = report["datasets"]
    test = [d for d in ds.values() if d["group"] in ("test", "synthetic")]
    train = [d for d in ds.values() if d["group"] == "train"]
    out: list[str] = []
    w = out.append
    w("# Item provenance of the mixture-of-experts series")
    w("")
    w(
        f"Written by `tools/item_provenance.py` on {report['generated']}. It reads the record files of the three earlier "
        "folders (read only), maps every record to a dataset, split and item, and writes `item-provenance.json` with the "
        "full id sets. This is the input of PROTOCOL.md item 2: the new test set is drawn from the clean ranges below, "
        "and earlier-scored items may serve as design items only."
    )
    w("")
    srcs = report["sources"]
    found = [
        f"{k}: {v['files']} record files" if v["found"] else f"{k}: not found"
        for k, v in srcs.items()
    ]
    w("Sources: " + "; ".join(found) + ".")
    w("")
    w(
        "Roles: `scored` = a model output on the item was scored by a metric or a jury; `teacher_data` and `trained_on` = "
        "the item's teacher row (prompt plus the unmasked model's answer) was generated, and went into a router training "
        "run; `calibration` = the unmasked router was logged on it; `prompt_filler` = its text sat inside another prompt; "
        "`analysis_only` = read by an analysis script; `juror_validation` = judged against human labels. Counts are items. "
        "Ids are positional (see the identification section). A range `a-b` includes both ends."
    )
    w("")
    w(
        "Totals: the code states none. Each is the size of the split in the local Hugging Face cache, read offline "
        "(JSON field `total_source`); the MRQA total is n/a because that dataset could not be loaded offline. "
        "`item-provenance.json` holds every id set as ranges, and as an explicit list when it has at most 5000 ids."
    )
    w("")
    w("## Summary: evaluation splits")
    w("")
    w(
        "| Dataset (split) | Total | Scored, all folders | TR 2026-02 | TR 2026-03 | "
        "Chose a rule or recipe (documented) | Clean ranges |"
    )
    w("|---|---|---|---|---|---|---|")
    for d in test:
        w(
            f"| {display(d['key'])} | {_total(d)} | {_role_cell(d, 'scored')}{_roles_other(d)} | "
            f"{_role_cell(d, 'scored', SRC_R2)} | {_role_cell(d, 'scored', SRC_R3)} | {_declared_cell(d)} | {_clean_cell(d)} |"
        )
    w("")
    w("## Summary: training, teacher and calibration splits")
    w("")
    w(
        "| Dataset (split) | Total | Teacher data | Trained on | Calibration | Reports | Clean ranges |"
    )
    w("|---|---|---|---|---|---|---|")
    for d in train:
        w(
            f"| {display(d['key'])} | {_total(d)} | {_role_cell(d, 'teacher_data')} | {_role_cell(d, 'trained_on')} | "
            f"{_role_cell(d, 'calibration')} | {_reports_cell(d)} | {_clean_cell(d)} |"
        )
    w("")
    w("## Clean ranges")
    w("")
    w(
        "A clean id is one that no run touched in any role, fillers, analysis reads and calibration logs included. "
        "Positions are those of the identification section. For shuffled splits the native rows are in the JSON "
        "(`native_ranges`) when `numpy` was available, which was "
        + ("the case." if report["numpy"] else "not the case.")
    )
    w("")
    w(
        "To draw the new test set: take ids from the clean ranges only, with the new study's own seed. For a shuffled split, "
        "a clean position p reproduces the row `Dataset.shuffle(seed=0)` puts at p in `datasets` 5.1.0; the native rows "
        "are listed apart so that the draw does not depend on that shuffle."
    )
    w("")
    for d in [*test, *train]:
        if "clean" not in d and "clean_unknown" not in d:
            continue
        if "clean" not in d:
            w(f"- **{display(d['key'])}**: unknown; {d['clean_unknown']}.")
            continue
        line = f"- **{display(d['key'])}**: clean {_cell(d['clean']['ranges'], d['clean']['count'])}"
        if "native_count" in d["clean"]:
            line += f"; {d['clean']['native_count']:,} native rows"
        if d["touched"]["count"]:
            line += f"; touched {_cell(d['touched']['ranges'], d['touched']['count'])}"
        if "touched_bound" in d:
            line += f"; bound: {d['touched_bound']['note']}"
        w(line)
    w("")
    w("## How items are identified")
    w("")
    w(
        "Lines marked Check record one-off verifications made on 2026-11-19 against the local Hugging Face cache and the "
        "cached tokenizers, offline, with no model run. The tool does not repeat them. The item-selection code of the "
        "three folders is the same (the functions `short.items`, `clsprobe.emotion_window`, `c3b.training_items`, "
        "`c3b.RECIPES` and `segroute.prompts` have identical text in the working folder and the two released repositories)."
    )
    w("")
    for d in [*test, *train]:
        w(f"**{display(d['key'])}** ({d['id_kind']}). {d['identification']}")
        if d["verified"]:
            w(f"Check: {d['verified']}")
        w("")
    w("## Run families scanned")
    w("")
    fam: dict[str, dict[str, int]] = defaultdict(lambda: {"files": 0, "records": 0})
    for f in report["files"]:
        fam[f["family"]]["files"] += 1
        fam[f["family"]]["records"] += f["records"]
    w("| Family | Files | Records |")
    w("|---|---|---|")
    for name, v in sorted(fam.items()):
        w(f"| {name} | {v['files']} | {v['records']:,} |")
    w("")
    notes = Counter(n for f in report["files"] for n in f["notes"])
    if notes:
        w("File notes (count of files):")
        w("")
        for n, c in notes.most_common():
            w(f"- {n}: {c}")
        w("")
    dup = [f for f in report["files"] if f["duplicates"] or f["bad_lines"]]
    w(
        f"Files with a repeated id or an unparsable line: {len(dup)}."
        + (f" The first is `{dup[0]['path']}`." if dup else "")
    )
    w("")
    w("## Training runs")
    w("")
    runs = report["training_runs"]
    if runs:
        w(
            "The expected step count is computed from the teacher file with the filters of `c3b.py` and `distill.py`."
        )
        w("")
        w(
            "| Run | Teacher file | Steps | Rows used | Expected steps | Match | Logged in |"
        )
        w("|---|---|---|---|---|---|---|")
        for r in runs:
            where = ", ".join(short(x) for x in r["sources"])
            w(
                f"| {r['name']} | {r['teacher']} | {r['steps']} | {r['rows_used']} | "
                f"{r.get('expected_steps', 'n/a')} | {r.get('steps_match', 'n/a')} | {where} |"
            )
    else:
        w("No training log found, so no row is marked `trained_on`.")
    w("")
    w("## Documented roles checked against the records")
    w("")
    w(
        "The records cannot say which items chose a rule or a recipe. These roles come from the documentation. Each range "
        "is checked against the scored ids."
    )
    w("")
    w("| Dataset | Range | Role | Scored in records | Missing | Citation |")
    w("|---|---|---|---|---|---|")
    for r in report["declared_roles"]:
        w(
            f"| {display(r['dataset'])} | {r['lo']}-{r['hi']} | {r['text']} | {r['scored_in_records']} | "
            f"{r['missing']} | {r['citation']} |"
        )
    w("")
    w("## Could not determine")
    w("")
    for text in UNDETERMINED:
        w(f"- {text}")
    for label, v in srcs.items():
        if not v["found"]:
            w(f"- **{label}** was not found, so none of its files were scanned.")
        if v["unclassified"]:
            names = ", ".join(f"`{u}`" for u in v["unclassified"])
            w(
                f"- **Unclassified record files in {label}** (no rule matches the name, not guessed): {names}."
            )
    skipped: Counter[str] = Counter()
    for v in srcs.values():
        skipped.update(v["skipped"])
    if skipped:
        w(
            "- Files counted but not read: "
            + ", ".join(f"{n} {k}" for k, n in skipped.items())
            + "."
        )
    w("")
    return "\n".join(out).replace("\u2014", "-").replace("\u2026", "") + "\n"


def _roles_other(d: dict[str, Any]) -> str:
    extra = []
    for role, name in (
        ("prompt_filler", "filler"),
        ("analysis_only", "analysis"),
        ("juror_validation", "jurors vs humans"),
    ):
        r = d["roles"].get(role)
        if r and r["count"]:
            extra.append(f"{name}: {format_ranges(r['ranges'])}")
    return f"; {'; '.join(extra)}" if extra else ""


# --------------------------------------------------------------------------------------
# command line


def main(argv: Sequence[str] | None = None) -> int:
    here = Path(__file__).resolve().parents[1] / "notes"
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--segment-routing",
        type=Path,
        help="the working folder (results, runs, distill_data)",
    )
    p.add_argument("--short-lists", type=Path, help="released repository of TR 2026-02")
    p.add_argument(
        "--router-delta", type=Path, help="released repository of TR 2026-03"
    )
    p.add_argument("--out-md", type=Path, default=here / "item-provenance.md")
    p.add_argument("--out-json", type=Path, default=here / "item-provenance.json")
    p.add_argument(
        "--no-replay",
        action="store_true",
        help="do not replay seeded draws or convert positions",
    )
    a = p.parse_args(argv)
    replay = not a.no_replay
    scans: dict[str, ScanResult] = {}
    missing: list[str] = []
    for label, folder in zip(
        SOURCES, (a.segment_routing, a.short_lists, a.router_delta), strict=True
    ):
        if folder is not None and folder.is_dir():
            scans[label] = scan_source(folder, label, replay)
        else:
            missing.append(label)
    report = build_report(scans, numpy_ok=replay and have_numpy())
    for label in missing:
        report["sources"][label] = {
            "folder": None,
            "found": False,
            "files": 0,
            "unclassified": [],
            "skipped": {},
        }
    report["sources"] = {label: report["sources"][label] for label in SOURCES}
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    a.out_md.parent.mkdir(parents=True, exist_ok=True)
    a.out_md.write_text(render_markdown(report), encoding="utf-8")
    print(
        f"{a.out_json.name}: {len(report['datasets'])} datasets, {len(report['files'])} record files"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
