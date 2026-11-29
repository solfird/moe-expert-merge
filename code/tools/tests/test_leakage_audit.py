"""Tests of tools/leakage_audit.py on small synthetic data. No network, no model."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import draw_items as di
import item_provenance as ip
import leakage_audit as la

HOME_PREFIX = (
    "/" + "Users" + "/"
)  # built in two parts so that this file holds no such path either

# --------------------------------------------------------------------------------------
# words and window hashes (PROTOCOL A0.5: lowercase, no punctuation, windows of words)


def test_words_use_the_normalization_of_draw_items():
    assert la.words("Hello, WORLD! It's 2x_y.") == [
        "hello",
        "world",
        "it",
        "s",
        "2x",
        "y",
    ]


def test_window_size_of_the_protocol_is_ten_words():
    assert la.WINDOW == 10


def test_window_hashes_give_one_hash_per_start_position():
    assert len(la.window_hashes(list("abcdef"), 3)) == 4


def test_window_hashes_are_empty_for_a_text_shorter_than_one_window():
    assert la.window_hashes(list("ab"), 3) == []
    assert la.window_hashes([], 3) == []


def test_window_hash_is_a_blake2b_of_the_joined_words_so_it_is_stable_across_runs():
    expected = int.from_bytes(hashlib.blake2b(b"a b c", digest_size=8).digest(), "big")
    assert la.window_hashes(["a", "b", "c"], 3) == [expected]


def test_window_hashes_depend_on_the_words_and_their_order():
    a = la.window_hashes(list("abc"), 3)
    assert a != la.window_hashes(list("acb"), 3)
    assert a == la.window_hashes(list("abc"), 3)


# --------------------------------------------------------------------------------------
# items and their windows


def make_item(
    label: str,
    role: str,
    group: str,
    *texts: tuple[str, str],
    draw: str | None = None,
) -> la.Item:
    return la.Item(
        label=label,
        role=role,
        group=group,
        item_id=int(label.rsplit("#", 1)[1]) if "#" in label else 0,
        row=None,
        draw=draw,
        texts=tuple(texts),
    )


def test_prepare_gives_each_text_its_own_windows_that_never_span_two_texts():
    item = make_item(
        "math.test#1", "test", "math", ("question", "a b c d"), ("answer", "e f g h")
    )
    (doc,) = la.prepare([item], window=3)
    assert [u.field for u in doc.units] == ["question", "answer"]
    assert doc.windows == frozenset(
        la.window_hashes(list("abcd"), 3) + la.window_hashes(list("efgh"), 3)
    )
    assert len(doc.windows) == 4  # "d e f" and "c d e" do not exist


def test_prepare_keeps_every_element_of_a_list_valued_field_as_its_own_text():
    item = make_item(
        "code.test#2", "test", "code", ("test_list", "a b c"), ("test_list", "c d e")
    )
    (doc,) = la.prepare([item], window=3)
    assert [u.field for u in doc.units] == ["test_list", "test_list"]
    assert len(doc.windows) == 2


def test_prepare_normalizes_case_and_punctuation_before_windowing():
    a = make_item("x#1", "test", "g", ("t", "Hello, WORLD! again"))
    b = make_item("x#2", "test", "g", ("t", "hello world   again"))
    da, db = la.prepare([a, b], window=3)
    assert da.windows == db.windows and len(da.windows) == 1


def test_prepare_counts_a_window_once_per_item_however_often_it_repeats():
    item = make_item("x#1", "test", "g", ("t", "a b c a b c a b c"))
    (doc,) = la.prepare([item], window=3)
    assert len(doc.windows) == 3  # abc, bca, cab


def test_a_text_with_fewer_words_than_a_window_has_no_window():
    item = make_item("x#1", "test", "g", ("t", "one two"))
    (doc,) = la.prepare([item], window=3)
    assert doc.windows == frozenset()
    assert doc.units[0].words == ("one", "two")


# --------------------------------------------------------------------------------------
# which pairs are compared, and the inverted index of windows

TEXT = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"  # 12 words


def docs_of(*items: la.Item, window: int = 3) -> list[la.Doc]:
    return la.prepare(list(items), window=window)


def test_the_roles_are_ordered_calibration_design_validation_test():
    assert la.ROLES == ("calibration", "design", "validation", "test")


@pytest.mark.parametrize(
    ("role_a", "group_a", "role_b", "group_b", "expected"),
    [
        ("calibration", "code", "validation", "code", True),
        ("calibration", "code", "test", "math", True),  # calibration against any family
        ("calibration", "general", "design", "short_qa", True),  # A0.5: design too
        ("design", "math", "validation", "math", True),
        ("design", "math", "test", "math", True),
        ("validation", "math", "test", "math", True),
        ("validation", "math", "test", "code", False),  # two evaluation families
        ("test", "math", "test", "math", False),  # same role
        (
            "calibration",
            "code",
            "calibration",
            "math",
            False,
        ),  # D1 against D2: not asked
    ],
)
def test_eligible_pairs_are_the_cross_role_pairs_of_the_protocol(
    role_a, group_a, role_b, group_b, expected
):
    a = make_item("a#1", role_a, group_a)
    b = make_item("b#2", role_b, group_b)
    assert la.eligible(a, b) is expected
    assert la.eligible(b, a) is expected


def test_the_index_keeps_only_windows_held_by_two_items_or_more():
    docs = docs_of(
        make_item("a#1", "test", "g", ("t", "w x y z")),
        make_item("b#2", "validation", "g", ("t", "w x y q")),
        make_item("c#3", "design", "g", ("t", "u v t s")),
    )
    index = la.build_index(docs)
    assert list(index.values()) == [(0, 1)]
    assert next(iter(index)) == la.window_hashes(list("wxy"), 3)[0]


def test_the_index_lists_an_item_once_for_a_window_it_repeats():
    docs = docs_of(
        make_item("a#1", "test", "g", ("t", "w x y w x y")),
        make_item("b#2", "validation", "g", ("t", "w x y")),
    )
    assert la.build_index(docs)[la.window_hashes(list("wxy"), 3)[0]] == (0, 1)


def test_count_pairs_counts_the_windows_two_items_share():
    docs = docs_of(
        make_item("a#1", "validation", "math", ("t", TEXT)),
        make_item("b#2", "test", "math", ("t", TEXT.replace("kappa", "omega"))),
    )
    counts = la.count_pairs(docs, la.build_index(docs), frozenset())
    # windows of 3 words over 12 words: 10. Replacing word 10 breaks the windows that hold it (3 of 10).
    assert counts == {(0, 1): la.PairCount(shared=7, shared_clean=7)}


def test_count_pairs_has_the_earlier_role_first_whatever_the_order_of_the_items():
    docs = docs_of(
        make_item("t#1", "test", "math", ("t", TEXT)),
        make_item("c#2", "calibration", "math", ("t", TEXT)),
        make_item("v#3", "validation", "math", ("t", TEXT)),
    )
    counts = la.count_pairs(docs, la.build_index(docs), frozenset())
    assert sorted(counts) == [(1, 0), (1, 2), (2, 0)]


def test_count_pairs_skips_pairs_that_are_not_eligible():
    docs = docs_of(
        make_item("a#1", "test", "math", ("t", TEXT)),
        make_item("b#2", "test", "math", ("t", TEXT)),  # same role
        make_item("c#3", "validation", "code", ("t", TEXT)),  # other family
    )
    assert la.count_pairs(docs, la.build_index(docs), frozenset()) == {}


def test_count_pairs_separates_the_windows_that_are_boilerplate():
    docs = docs_of(
        make_item("a#1", "validation", "math", ("t", "p q r s t")),
        make_item("b#2", "test", "math", ("t", "p q r s t")),
    )
    boilerplate = frozenset(la.window_hashes(list("pqr"), 3))
    counts = la.count_pairs(docs, la.build_index(docs), boilerplate)
    assert counts == {(0, 1): la.PairCount(shared=3, shared_clean=2)}


def test_count_pairs_agrees_with_a_brute_force_comparison_of_window_strings():
    import itertools
    import random

    rng = random.Random(4)
    roles = ["calibration", "design", "validation", "test"]
    items = [
        make_item(
            f"i#{n}",
            rng.choice(roles),
            rng.choice(["math", "code"]),
            ("t", " ".join(rng.choice("abcd") for _ in range(rng.randint(2, 14)))),
        )
        for n in range(40)
    ]
    docs = docs_of(*items)
    strings = [
        {" ".join(u.words[i : i + 3]) for u in d.units for i in range(len(u.words) - 2)}
        for d in docs
    ]
    boilerplate_strings = {"a b c", "b c d", "d d d"}
    boilerplate = frozenset(la.window_hash(s.split()) for s in boilerplate_strings)
    expected = {}
    for i, j in itertools.permutations(range(len(docs)), 2):
        a, b = docs[i].item, docs[j].item
        if la.ROLES.index(a.role) >= la.ROLES.index(b.role) or not la.eligible(a, b):
            continue
        shared = strings[i] & strings[j]
        if shared:
            expected[(i, j)] = la.PairCount(
                len(shared), len(shared - boilerplate_strings)
            )
    assert expected  # the generator does produce overlaps
    assert la.count_pairs(docs, la.build_index(docs), boilerplate) == expected


# --------------------------------------------------------------------------------------
# boilerplate (A0.12): windows that more than 1% of the items of one role and family hold


def filler(n: int, role: str, with_text: str | None = None) -> list[la.Item]:
    """n items of one role whose texts share nothing, the first ones also holding `with_text`."""
    out = []
    for k in range(n):
        text = f"{role} unique{k} " + " ".join(f"{role}{k}x{m}" for m in range(5))
        out.append(
            make_item(f"{role[:1]}#{k}", role, "math", ("t", text))
            if with_text is None or k >= 2
            else make_item(
                f"{role[:1]}#{k}", role, "math", ("t", text), ("u", with_text)
            )
        )
    return out


def test_a_window_repeated_inside_one_item_counts_once():
    docs = docs_of(
        make_item("a#1", "test", "math", ("t", "p q r p q r p q r")),
        *filler(99, "test"),
    )
    counts = la.cell_counts(docs, la.build_index(docs))
    assert counts == {}  # held by one item only: not in the index


# --------------------------------------------------------------------------------------
# similarity: Jaccard of the window sets


def test_jaccard_is_the_shared_windows_over_the_union():
    assert la.jaccard(shared=3, size_a=5, size_b=4) == pytest.approx(3 / 6)
    assert la.jaccard(shared=0, size_a=5, size_b=4) == 0.0


def test_jaccard_of_two_items_without_a_window_is_zero_not_an_error():
    assert la.jaccard(shared=0, size_a=0, size_b=0) == 0.0


def test_jaccard_of_identical_window_sets_is_one():
    assert la.jaccard(shared=7, size_a=7, size_b=7) == 1.0


def test_pair_records_hold_the_jaccard_with_and_without_boilerplate():
    docs = docs_of(
        make_item("a#1", "validation", "math", ("t", "p q r s t u")),  # 4 windows
        make_item("b#2", "test", "math", ("t", "p q r s t v")),  # 4 windows, 3 shared
    )
    boilerplate = frozenset(la.window_hashes(list("pqr"), 3))  # one shared window
    counts = la.count_pairs(docs, la.build_index(docs), boilerplate)
    (record,) = la.pair_records(docs, counts, boilerplate)
    assert (record.a, record.b, record.shared, record.shared_clean) == (0, 1, 3, 2)
    assert record.jaccard == pytest.approx(3 / 5)
    # without the boilerplate window: 3 windows each, 2 shared
    assert record.jaccard_clean == pytest.approx(2 / 4)


def test_pair_records_are_ranked_by_shared_windows_then_by_labels():
    docs = docs_of(
        make_item("v#2", "validation", "math", ("t", "a b c d e")),
        make_item("t#9", "test", "math", ("t", "a b c d e")),  # 3 shared with v#2
        make_item("t#1", "test", "math", ("t", "a b c d z")),  # 2 shared with v#2
        make_item("t#0", "test", "math", ("t", "a b c y z")),  # 1 shared with v#2
        make_item(
            "d#5", "design", "math", ("t", "a b c d e")
        ),  # 3 with v#2, 3 with t#9
    )
    counts = la.count_pairs(docs, la.build_index(docs), frozenset())
    order = [
        (docs[r.a].item.label, docs[r.b].item.label)
        for r in la.pair_records(docs, counts, frozenset())
    ]
    assert order == [
        ("d#5", "t#9"),  # 3 windows
        ("d#5", "v#2"),
        ("v#2", "t#9"),
        ("d#5", "t#1"),  # 2 windows
        ("v#2", "t#1"),
        ("d#5", "t#0"),  # 1 window
        ("v#2", "t#0"),
    ]


def test_histogram_puts_exact_zero_in_its_own_bin_and_closes_each_bin_on_the_right():
    edges = (0.0, 0.1, 0.5, 1.0)
    assert la.bin_labels(edges) == ["0", "(0, 0.1]", "(0.1, 0.5]", "(0.5, 1]"]
    values = [0.0, 0.0, 0.05, 0.1, 0.1000001, 0.5, 0.9, 1.0]
    assert la.histogram(values, edges) == [2, 2, 2, 2]


def test_max_similarity_covers_every_validation_and_test_item_even_without_a_pair():
    docs = docs_of(
        make_item("c#1", "calibration", "math", ("t", "a b c d e f")),
        make_item("v#1", "validation", "math", ("t", "a b c d x y")),
        make_item("t#1", "test", "math", ("t", "m n o p q r")),
        make_item("d#1", "design", "math", ("t", "a b c d e f")),
    )
    counts = la.count_pairs(docs, la.build_index(docs), frozenset())
    records = la.pair_records(docs, counts, frozenset())
    best = la.max_similarity(docs, records, "jaccard")
    assert set(best) == {1, 2}  # validation and test items only
    assert best[2] == 0.0
    # v#1 shares "a b c", "b c d" with c#1 and d#1 (4 windows each): 2 / (4 + 4 - 2)
    assert best[1] == pytest.approx(2 / 6)


# --------------------------------------------------------------------------------------
# what a match is: the shared window with its context, the fields, the longest run


def detail(a_texts, b_texts, boilerplate=frozenset(), window=3, context=2):
    docs = docs_of(
        make_item("a#1", "validation", "math", *a_texts),
        make_item("b#2", "test", "math", *b_texts),
        window=window,
    )
    return la.pair_detail(docs[0], docs[1], boilerplate, window=window, context=context)


def test_pair_detail_shows_the_shared_window_with_context_on_both_sides():
    d = detail(
        [("question", "a1 a2 a3 a4 x y z b1 b2 b3 b4")],
        [("question", "c1 c2 c3 x y z c4 c5 c6")],
    )
    assert d["shared"] == 1
    assert d["example"]["window"] == "x y z"
    assert d["example"]["a"] == {
        "field": "question",
        "before": "a3 a4",
        "after": "b1 b2",
    }
    assert d["example"]["b"] == {
        "field": "question",
        "before": "c2 c3",
        "after": "c4 c5",
    }


def test_context_stops_at_the_edges_of_the_text():
    d = detail([("question", "x y z end")], [("question", "start x y z")], context=30)
    assert d["example"]["a"]["before"] == "" and d["example"]["a"]["after"] == "end"
    assert d["example"]["b"]["before"] == "start" and d["example"]["b"]["after"] == ""


def test_the_example_window_starts_the_longest_shared_run_and_is_not_boilerplate_if_possible():
    a = [("t", "p q r x1 x2 x3 x4 x5 y1 y2 y3")]
    b = [("t", "p q r s x1 x2 x3 x4 x5 y1 y2 y3")]
    boilerplate = frozenset(la.window_hashes(["x1", "x2", "x3"], 3))
    d = detail(a, b, boilerplate)
    # shared windows: pqr, x1x2x3 (boilerplate), x2x3x4, x3x4x5, x4x5y1, x5y1y2, y1y2y3
    assert d["shared"] == 7 and d["shared_clean"] == 6
    assert d["example"]["window"] == "x2 x3 x4"
    assert d["example"]["boilerplate"] is False
    assert d["longest_run_words"] == 8  # x1 x2 x3 x4 x5 y1 y2 y3, boilerplate included


def test_pair_detail_falls_back_to_a_boilerplate_window_when_nothing_else_is_shared():
    d = detail(
        [("t", "p q r")], [("t", "p q r")], frozenset(la.window_hashes(list("pqr"), 3))
    )
    assert d["example"]["window"] == "p q r"
    assert d["example"]["boilerplate"] is True
    assert d["shared_clean"] == 0


def test_pair_detail_tells_which_fields_share_windows():
    d = detail(
        [("question", "p q r s"), ("answer", "e f g h i")],
        [("answer", "p q r s"), ("question", "e f g h i")],
    )
    assert d["fields"] == [
        {"a": "answer", "b": "question", "windows": 3},
        {"a": "question", "b": "answer", "windows": 2},
    ]
    # the example starts the longest run of shared windows, here the 5 words of the answer
    assert d["example"]["window"] == "e f g"
    assert d["example"]["a"]["field"] == "answer"
    assert d["example"]["b"]["field"] == "question"


def test_pair_detail_longest_run_is_in_words():
    d = detail([("t", "a b c d e f g")], [("t", "a b c d e f g")])
    assert d["longest_run_words"] == 7
    d = detail([("t", "a b c x d e f")], [("t", "a b c y d e f")], window=3)
    assert d["longest_run_words"] == 3


# --------------------------------------------------------------------------------------
# a small synthetic world: the five families and the three calibration sources, drawn by draw_items


class FakeSource:
    """Stands in for the hub: in-memory tables, a fixed revision per repo, the numpy shuffle."""

    def __init__(self, tables: dict[tuple[str, str | None, str], dict[str, list]]):
        self.tables = tables
        self.revisions: dict[str, str] = {}

    def revision(self, repo: str) -> str:
        return self.revisions.get(repo, f"rev-{repo}")

    def load(self, repo, config, split, columns):
        table = self.tables[(repo, config, split)]
        return {c: list(table[c]) for c in columns}

    def shuffled(self, repo, config, split, column):
        values = self.tables[(repo, config, split)][column]
        rows = np.random.default_rng(0).permutation(len(values))
        return [values[int(r)] for r in rows]


def prov_entry(total: int, touched: list[int]) -> dict:
    touched_set = set(touched)
    clean = [i for i in range(total) if i not in touched_set]
    return {
        "total": total,
        "touched": {
            "count": len(touched_set),
            "ranges": ip.to_ranges(touched_set),
            "ids": sorted(touched_set),
        },
        "clean": {"count": len(clean), "ranges": ip.to_ranges(clean)},
    }


def sentence(tag: str, n: int = 14) -> str:
    """n words that no other tag shares: windows of two different tags never match."""
    return " ".join(f"{tag}w{k}" for k in range(n))


@dataclass
class World:
    source: FakeSource
    plan: tuple[di.FamilySpec, ...]
    calibration: tuple[di.CalibrationSource, ...]
    items_dir: Path
    tables: dict[tuple[str, str | None, str], dict[str, list]] = field(
        default_factory=dict
    )
    prov: dict = field(default_factory=dict)


def build_world(
    tmp_path: Path,
    *,
    plant: dict[tuple[str, str | None, str, str, int], str] | None = None,
    replacements: Sequence[di.Replacement] = (),
) -> World:
    """Tables for every family and source, the files of `draw_items` in `tmp_path / "items"`.

    `plant` maps (repo, config, split, column, row) to a text that replaces the generated one before the draw.
    """
    tables: dict[tuple[str, str | None, str], dict[str, list]] = {}
    prov: dict = {"datasets": {}}

    tables[("news/cnn", "3.0.0", "test")] = {
        "article": [f"Article {i} {sentence(f'art{i}', 16)}" for i in range(60)],
        "highlights": [f"Highlight {i} {sentence(f'hl{i}', 12)}" for i in range(60)],
    }
    prov["datasets"]["news|test"] = prov_entry(60, list(range(20)))

    tables[("math/gsm", "main", "test")] = {
        "question": [f"Problem {i} {sentence(f'q{i}', 12)}" for i in range(50)],
        "answer": [f"Work {i} {sentence(f'a{i}', 10)} #### {i}" for i in range(50)],
    }
    prov["datasets"]["gsm|test"] = prov_entry(50, list(range(12)))

    task_ids = [list(range(101, 109)), [51, 52, 53], list(range(11, 17)), [1, 2]]
    for split, ids in zip(
        ("train", "validation", "test", "prompt"), task_ids, strict=True
    ):
        tables[("code/mbpp", "full", split)] = {
            "task_id": ids,
            "text": [f"Task {t} {sentence(f'task{t}', 12)}" for t in ids],
            "code": [f"def f{t}(): return {sentence(f'code{t}', 11)}" for t in ids],
            "test_list": [
                [f"assert f{t}() == {sentence(f'ta{t}', 10)}", f"assert f{t}(1) == {t}"]
                for t in ids
            ],
        }
    prov["datasets"]["mbpp|all"] = prov_entry(19, [0, 2, 3, 8, 9, 12, 13, 18])

    tables[("qa/squad", None, "validation")] = {
        "context": [
            f"Passage {r // 3} {sentence(f'ctx{r // 3}', 20)}" for r in range(120)
        ],
        "question": [
            f"What is detail {r} {sentence(f'sq{r}', 11)}" for r in range(120)
        ],
        "answers": [
            {"text": [f"answer {r}", f"the answer {r}"], "answer_start": [1, 2]}
            for r in range(120)
        ],
    }
    prov["datasets"]["squad|validation"] = prov_entry(120, list(range(24)))

    tables[("cls/ag", None, "test")] = {
        "text": [f"Wire {i} {sentence(f'ag{i}', 18)}" for i in range(50)]
    }
    prov["datasets"]["ag|test"] = prov_entry(50, list(range(10)))

    plan = (
        di.FamilySpec(
            "summary",
            "news/cnn",
            "3.0.0",
            ("test",),
            "news|test",
            "native",
            ("article",),
            None,
            ((20, 59),),
            ((0, 4),),
            5,
            6,
            8,
        ),
        di.FamilySpec(
            "math",
            "math/gsm",
            "main",
            ("test",),
            "gsm|test",
            "native",
            ("question",),
            None,
            ((12, 49),),
            ((0, 5),),
            6,
            7,
            9,
        ),
        di.FamilySpec(
            "code",
            "code/mbpp",
            "full",
            ("train", "validation", "test", "prompt"),
            "mbpp|all",
            "task_id",
            ("text",),
            None,
            None,
            None,
            4,
            3,
            4,
            design_first_n_by_task_id=4,
        ),
        di.FamilySpec(
            "short_qa",
            "qa/squad",
            None,
            ("validation",),
            "squad|validation",
            "shuffle",
            ("context", "question"),
            "context",
            ((24, 119),),
            ((0, 4),),
            5,
            4,
            6,
        ),
        di.FamilySpec(
            "classification",
            "cls/ag",
            None,
            ("test",),
            "ag|test",
            "shuffle",
            ("text",),
            None,
            ((10, 49),),
            ((0, 4),),
            5,
            5,
            7,
        ),
    )

    tables[("cal/evol", None, "train")] = {
        "instruction": [f"Write code {i} {sentence(f'ev{i}', 12)}" for i in range(80)],
        "output": [f"def solve{i}(): {sentence(f'evo{i}', 14)}" for i in range(80)],
    }
    tables[("cal/gsm", "main", "train")] = {
        "question": [f"Train problem {i} {sentence(f'tq{i}', 12)}" for i in range(70)],
        "answer": [
            f"Train work {i} {sentence(f'ta{i}', 10)} #### {i}" for i in range(70)
        ],
    }
    prov["datasets"]["gsmtrain|train"] = prov_entry(70, list(range(0, 70, 5)))
    category = ["open_qa", "brainstorming", "classification"]
    dolly = {
        "instruction": [f"Dolly {i} {sentence(f'dl{i}', 12)}" for i in range(90)],
        "context": ["" if i % 3 else "some context" for i in range(90)],
        "category": [category[i % 3] for i in range(90)],
        "response": [f"Reply {i} {sentence(f'dr{i}', 15)}" for i in range(90)],
    }
    tables[("cal/dolly", None, "train")] = dolly
    n_no_context = sum(1 for c in dolly["context"] if c == "")
    prov["datasets"]["dolly|no-context"] = prov_entry(
        n_no_context, list(range(0, n_no_context, 6))
    )
    calibration = (
        di.CalibrationSource(
            "code", "cal/evol", None, "train", None, "instruction", None, None
        ),
        di.CalibrationSource(
            "math", "cal/gsm", "main", "train", "gsmtrain|train", "question", None, None
        ),
        di.CalibrationSource(
            "general",
            "cal/dolly",
            None,
            "train",
            "dolly|no-context",
            "instruction",
            ("context", ""),
            "category",
        ),
    )
    for (repo, config, split, column, row), text in (plant or {}).items():
        tables[(repo, config, split)][column][row] = text

    source = FakeSource(tables)
    items_dir = tmp_path / "items"
    di.draw_all(
        prov,
        source,
        items_dir,
        plan,
        calibration,
        n_draws=5,
        per_source=4,
        libraries={"python": "3.12.0"},
        provenance_sha256="p" * 64,
        replacements=replacements,
    )
    return World(source, plan, calibration, items_dir, tables, prov)


def read_items(world: World, name: str) -> dict[str, Any]:
    return json.loads((world.items_dir / name).read_text())


def test_the_world_is_drawn_by_draw_items_and_passes_its_own_check(tmp_path):
    world = build_world(tmp_path)
    assert di.check_items(world.items_dir).ok


# --------------------------------------------------------------------------------------
# loading the committed items: texts by id, checked against the recorded hashes


def eval_items(world: World) -> dict[str, la.Item]:
    return {
        i.label: i
        for i in la.load_eval_items(world.items_dir, world.source, world.plan)
    }


def test_every_evaluation_item_of_every_file_is_loaded_with_its_role_and_family(
    tmp_path,
):
    world = build_world(tmp_path)
    items = la.load_eval_items(world.items_dir, world.source, world.plan)
    counts: dict[tuple[str, str], int] = {}
    for item in items:
        counts[(item.group, item.role)] = counts.get((item.group, item.role), 0) + 1
    assert counts == {
        ("summary", "design"): 5, ("summary", "validation"): 6, ("summary", "test"): 8,
        ("math", "design"): 6, ("math", "validation"): 7, ("math", "test"): 9,
        ("code", "design"): 4, ("code", "validation"): 3, ("code", "test"): 4,
        ("short_qa", "design"): 5, ("short_qa", "validation"): 4, ("short_qa", "test"): 6,
        ("classification", "design"): 5, ("classification", "validation"): 5, ("classification", "test"): 7,
    }  # fmt: skip


def test_summary_and_math_items_hold_problem_and_reference_by_native_row(tmp_path):
    world = build_world(tmp_path)
    items = eval_items(world)
    cnn = world.tables[("news/cnn", "3.0.0", "test")]
    row = read_items(world, "summary.validation.json")["ids"][0]
    item = items[f"summary.validation#{row}"]
    assert item.texts == (
        ("article", cnn["article"][row]),
        ("highlights", cnn["highlights"][row]),
    )
    assert (item.item_id, item.row, item.draw) == (row, row, None)
    gsm = world.tables[("math/gsm", "main", "test")]
    row = read_items(world, "math.test.json")["ids"][0]
    assert items[f"math.test#{row}"].texts == (
        ("question", gsm["question"][row]),
        ("answer", gsm["answer"][row]),
    )


def test_code_items_are_found_by_position_and_hold_text_code_and_every_test(tmp_path):
    world = build_world(tmp_path)
    items = eval_items(world)
    file = read_items(world, "code.test.json")
    entry = file["items"][0]
    joined = {"text": [], "code": [], "test_list": []}
    for split in ("train", "validation", "test", "prompt"):
        for column in joined:
            joined[column] += world.tables[("code/mbpp", "full", split)][column]
    item = items[f"code.test#{entry['id']}"]
    p = entry["position"]
    assert item.row == p
    assert item.texts == (
        ("text", joined["text"][p]),
        ("code", joined["code"][p]),
        ("test_list", joined["test_list"][p][0]),
        ("test_list", joined["test_list"][p][1]),
    )


def test_short_qa_items_are_found_by_native_row_and_hold_context_question_and_answers(
    tmp_path,
):
    world = build_world(tmp_path)
    items = eval_items(world)
    entry = read_items(world, "short_qa.validation.json")["items"][0]
    table = world.tables[("qa/squad", None, "validation")]
    r = entry["native_row"]
    item = items[f"short_qa.validation#{entry['id']}"]
    assert item.row == r
    assert item.texts == (
        ("context", table["context"][r]),
        ("question", table["question"][r]),
        ("answers", f"answer {r}"),
        ("answers", f"the answer {r}"),
    )


def test_classification_items_hold_the_text_only(tmp_path):
    world = build_world(tmp_path)
    entry = read_items(world, "classification.test.json")["items"][0]
    item = eval_items(world)[f"classification.test#{entry['id']}"]
    assert item.texts == (
        ("text", world.tables[("cls/ag", None, "test")]["text"][entry["native_row"]]),
    )


def test_loading_refuses_a_row_whose_text_differs_from_the_recorded_hash(tmp_path):
    world = build_world(tmp_path)
    row = read_items(world, "math.validation.json")["ids"][0]
    world.tables[("math/gsm", "main", "test")]["question"][row] += " edited"
    with pytest.raises(la.AuditError, match=rf"math\.validation#{row}.*hash"):
        la.load_eval_items(world.items_dir, world.source, world.plan)


def test_loading_refuses_a_dataset_revision_that_is_not_the_recorded_one(tmp_path):
    world = build_world(tmp_path)
    world.source.revisions["math/gsm"] = "moved"
    with pytest.raises(la.AuditError, match="revision"):
        la.load_eval_items(world.items_dir, world.source, world.plan)


def test_loading_refuses_a_missing_item_file(tmp_path):
    world = build_world(tmp_path)
    (world.items_dir / "code.test.json").unlink()
    with pytest.raises(la.AuditError, match=r"code\.test\.json"):
        la.load_eval_items(world.items_dir, world.source, world.plan)


# --------------------------------------------------------------------------------------
# loading the calibration draws and their completions


def load_calibration(world: World, completions_dir: Path | None = None):
    return la.load_calibration_items(
        world.items_dir, world.source, world.calibration, completions_dir
    )


def test_every_calibration_prompt_of_the_five_draws_is_loaded(tmp_path):
    world = build_world(tmp_path)
    items, completions = load_calibration(world)
    assert len(items) == 5 * 3 * 4
    assert {i.draw for i in items} == {"D1", "D2", "D3", "D4", "D5"}
    assert {i.group for i in items} == {"code", "math", "general"}
    assert {i.role for i in items} == {"calibration"}
    assert completions == {}


def test_calibration_items_hold_the_prompt_and_the_dataset_reference_output(tmp_path):
    world = build_world(tmp_path)
    items, _ = load_calibration(world)
    by_label = {i.label: i for i in items}
    block = {b["name"]: b for b in read_items(world, "calibration.D1.json")["sources"]}
    evol = world.tables[("cal/evol", None, "train")]
    n = block["code"]["ids"][0]
    assert by_label[f"D1.code#{n}"].texts == (
        ("instruction", evol["instruction"][n]),
        ("output", evol["output"][n]),
    )
    gsm = world.tables[("cal/gsm", "main", "train")]
    n = block["math"]["ids"][0]
    assert by_label[f"D1.math#{n}"].texts == (
        ("question", gsm["question"][n]),
        ("answer", gsm["answer"][n]),
    )


def test_general_items_are_found_through_the_filtered_position(tmp_path):
    world = build_world(tmp_path)
    items, _ = load_calibration(world)
    block = {b["name"]: b for b in read_items(world, "calibration.D2.json")["sources"]}[
        "general"
    ]
    dolly = world.tables[("cal/dolly", None, "train")]
    entry = block["items"][0]
    item = next(i for i in items if i.label == f"D2.general#{entry['id']}")
    assert item.row == entry["row"]
    assert item.texts == (
        ("instruction", dolly["instruction"][entry["row"]]),
        ("response", dolly["response"][entry["row"]]),
    )
    assert dolly["context"][entry["row"]] == ""  # the no-context filter


def test_calibration_loading_refuses_a_row_whose_text_differs_from_the_recorded_hash(
    tmp_path,
):
    world = build_world(tmp_path)
    block = {b["name"]: b for b in read_items(world, "calibration.D3.json")["sources"]}[
        "math"
    ]
    n = block["ids"][1]
    world.tables[("cal/gsm", "main", "train")]["question"][n] += " edited"
    with pytest.raises(la.AuditError, match=rf"D3\.math#{n}.*hash"):
        load_calibration(world)


def test_calibration_loading_needs_all_five_draws(tmp_path):
    world = build_world(tmp_path)
    (world.items_dir / "calibration.D4.json").unlink()
    with pytest.raises(la.AuditError, match=r"calibration\.D4\.json"):
        load_calibration(world)


def write_completions(directory: Path, draw: str, lines: list[object]) -> None:
    directory.mkdir(exist_ok=True)
    (directory / f"completions.{draw}.jsonl").write_text(
        "".join((x if isinstance(x, str) else json.dumps(x)) + "\n" for x in lines)
    )


def test_completions_are_added_to_the_item_as_one_more_text(tmp_path):
    world = build_world(tmp_path)
    block = {b["name"]: b for b in read_items(world, "calibration.D1.json")["sources"]}
    code_id, math_id = block["code"]["ids"][0], block["math"]["ids"][0]
    directory = tmp_path / "calibration"
    write_completions(
        directory,
        "D1",
        [
            {"source": "code", "id": code_id, "text": "def generated(): pass"},
            {"source": "math", "id": math_id, "text": "The answer is 4."},
        ],
    )
    items, completions = load_calibration(world, directory)
    by_label = {i.label: i for i in items}
    assert by_label[f"D1.code#{code_id}"].texts[-1] == (
        "completion",
        "def generated(): pass",
    )
    assert by_label[f"D1.math#{math_id}"].texts[-1] == (
        "completion",
        "The answer is 4.",
    )
    other = next(
        i
        for i in items
        if i.draw == "D1"
        and i.label not in {f"D1.code#{code_id}", f"D1.math#{math_id}"}
    )
    assert other.texts[-1][0] != "completion"
    assert completions == {
        "D1": {"file": "completions.D1.jsonl", "prompts": 12, "completions": 2}
    }


def test_a_completion_is_looked_up_by_source_and_id_because_ids_repeat_across_sources(
    tmp_path,
):
    world = build_world(tmp_path)
    blocks = {b["name"]: b for b in read_items(world, "calibration.D1.json")["sources"]}
    only_code = next(i for i in blocks["code"]["ids"] if i not in blocks["math"]["ids"])
    directory = tmp_path / "calibration"
    write_completions(
        directory, "D1", [{"source": "math", "id": only_code, "text": "x"}]
    )
    with pytest.raises(la.AuditError, match=f"math id {only_code}.*not in D1"):
        load_calibration(world, directory)


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (["{not json"], "line 1"),
        ([[1, 2]], "line 1.*object"),
        ([{"source": "code", "id": 1}], "line 1.*text"),
        ([{"source": "code", "text": "x"}], "line 1.*id"),
        ([{"source": "code", "id": 1, "text": 5}], "line 1.*text"),
        ([{"source": "nope", "id": 1, "text": "x"}], "line 1.*source"),
    ],
)
def test_a_malformed_completions_line_is_refused_with_its_line_number(
    tmp_path, lines, message
):
    world = build_world(tmp_path)
    directory = tmp_path / "calibration"
    write_completions(directory, "D1", lines)
    with pytest.raises(la.AuditError, match=message):
        load_calibration(world, directory)


def test_a_completion_for_a_prompt_that_is_not_in_the_draw_is_refused(tmp_path):
    world = build_world(tmp_path)
    directory = tmp_path / "calibration"
    write_completions(directory, "D1", [{"source": "code", "id": 987654, "text": "x"}])
    with pytest.raises(la.AuditError, match="id 987654.*not in D1"):
        load_calibration(world, directory)


def test_two_completions_for_one_prompt_are_refused(tmp_path):
    world = build_world(tmp_path)
    n = {b["name"]: b for b in read_items(world, "calibration.D1.json")["sources"]}[
        "code"
    ]["ids"][0]
    directory = tmp_path / "calibration"
    line = {"source": "code", "id": n, "text": "x"}
    write_completions(directory, "D1", [line, line])
    with pytest.raises(la.AuditError, match="twice"):
        load_calibration(world, directory)


# --------------------------------------------------------------------------------------
# the revisions of the draw are the revisions of the audit


def test_collect_pins_reads_the_revision_of_every_dataset_from_the_item_files(tmp_path):
    world = build_world(tmp_path)
    assert la.collect_pins(world.items_dir) == {
        "news/cnn": "rev-news/cnn",
        "math/gsm": "rev-math/gsm",
        "code/mbpp": "rev-code/mbpp",
        "qa/squad": "rev-qa/squad",
        "cls/ag": "rev-cls/ag",
        "cal/evol": "rev-cal/evol",
        "cal/gsm": "rev-cal/gsm",
        "cal/dolly": "rev-cal/dolly",
    }


def test_collect_pins_refuses_two_revisions_of_one_dataset(tmp_path):
    world = build_world(tmp_path)
    path = world.items_dir / "math.test.json"
    content = json.loads(path.read_text())
    content["revision"] = "other"
    path.write_text(json.dumps(content))
    with pytest.raises(la.AuditError, match="math/gsm.*two revisions"):
        la.collect_pins(world.items_dir)


def test_pinned_source_reads_the_hub_at_the_recorded_revision_and_never_asks_for_the_latest(
    monkeypatch,
):
    import types

    calls = []

    def fake_load_dataset(repo, config, split, revision):
        calls.append((repo, config, split, revision))
        return {"col": ["x", "y"]}

    module = types.ModuleType("datasets")
    module.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", module)
    source = la.PinnedSource({"a/b": "abc123"})
    assert source.revision("a/b") == "abc123"
    assert source.load("a/b", "cfg", "train", ["col"]) == {"col": ["x", "y"]}
    assert calls == [("a/b", "cfg", "train", "abc123")]
    with pytest.raises(la.AuditError, match="c/d"):
        source.revision("c/d")


def test_load_all_returns_the_evaluation_and_calibration_items_together(tmp_path):
    world = build_world(tmp_path)
    loaded = la.load_all(world.items_dir, world.source, world.plan, world.calibration)
    roles = {r: sum(1 for i in loaded.items if i.role == r) for r in la.ROLES}
    assert roles == {"calibration": 60, "design": 25, "validation": 25, "test": 34}
    assert loaded.completions == {}


def test_collect_pins_refuses_a_manifest_that_records_another_revision(tmp_path):
    world = build_world(tmp_path)
    path = world.items_dir / "MANIFEST.json"
    manifest = json.loads(path.read_text())
    manifest["datasets"]["cal/evol"]["revision"] = "other"
    path.write_text(json.dumps(manifest))
    with pytest.raises(la.AuditError, match="MANIFEST.*cal/evol"):
        la.collect_pins(world.items_dir)


# --------------------------------------------------------------------------------------
# the report: counts per pair of roles. Window of 3 words, so that letters make small texts.


def small_corpus() -> list[la.Item]:
    return [
        make_item(
            "D1.code#1",
            "calibration",
            "code",
            ("instruction", "a b c d e f"),
            draw="D1",
        ),
        make_item(
            "D2.math#2", "calibration", "math", ("question", "m n o p q r"), draw="D2"
        ),
        make_item("code.design#3", "design", "code", ("text", "a b c d x y")),
        make_item("code.validation#4", "validation", "code", ("text", "a b c d e f")),
        make_item("code.test#5", "test", "code", ("text", "a b c d e z")),
        make_item(
            "math.validation#6", "validation", "math", ("question", "m n o p q r")
        ),
        make_item("math.test#7", "test", "math", ("question", "m n o p x y")),
        make_item(
            "classification.test#8", "test", "classification", ("text", "u v w x y z")
        ),
        make_item("code.test#9", "test", "code", ("text", "a b")),
    ]


def report_of(items=None, **kwargs):
    options = {"window": 3, "context": 2, "date": "2026-11-19", "inputs": {}}
    options.update(kwargs)
    return la.build_report(small_corpus() if items is None else items, **options)


def row_of_pair(report, roles):
    return next(r for r in report["counts"] if r["roles"] == roles)


def test_the_report_counts_item_pairs_and_shared_windows_for_each_pair_of_roles():
    report = report_of()
    assert [r["roles"] for r in report["counts"]] == [
        "calibration-design", "calibration-validation", "calibration-test",
        "design-validation", "design-test", "validation-test",
    ]  # fmt: skip
    got = {r["roles"]: (r["item_pairs"], r["shared_windows"]) for r in report["counts"]}
    assert got == {
        "calibration-design": (1, 2),  # c1 and d1 share "a b c" and "b c d"
        "calibration-validation": (
            2,
            8,
        ),  # c1 and v1 are identical (4 windows), so are c2 and m1
        "calibration-test": (
            2,
            5,
        ),  # c1 and t1 share 3, c2 and the other math test item 2
        "design-validation": (1, 2),
        "design-test": (1, 2),
        "validation-test": (2, 5),
    }


def test_the_counts_with_and_without_boilerplate_both_appear_and_agree_when_nothing_is_boilerplate():
    # 9 items: "a b c" is held by 1 of 2 calibration items, far above 1%: with 9 items every shared window is
    # boilerplate by the 1% rule. A share of 100% flags nothing.
    report = report_of(share=1.0)
    for row in report["counts"]:
        assert row["item_pairs_clean"] == row["item_pairs"]
        assert row["shared_windows_clean"] == row["shared_windows"]
        assert row["boilerplate_only_pairs"] == 0


def test_a_pair_whose_shared_windows_are_all_boilerplate_is_counted_apart():
    report = report_of(sensitivity_corpus(), share=0.01)
    row = row_of_pair(report, "validation-test")
    assert (
        row["item_pairs"],
        row["item_pairs_clean"],
        row["boilerplate_only_pairs"],
    ) == (3, 0, 3)
    assert (row["shared_windows"], row["shared_windows_clean"]) == (6, 0)


def test_the_counts_tell_how_many_distinct_items_sit_on_each_side():
    row = row_of_pair(report_of(share=1.0), "calibration-test")
    assert (row["items_a"], row["items_b"]) == (2, 2)
    row = row_of_pair(report_of(share=1.0), "validation-test")
    assert (row["items_a"], row["items_b"]) == (2, 2)
    row = row_of_pair(report_of(share=1.0), "design-validation")
    assert (row["items_a"], row["items_b"]) == (1, 1)


def test_the_counts_by_group_split_each_pair_of_roles_by_family_and_source():
    report = report_of(share=1.0)
    rows = {
        (r["roles"], r["a_group"], r["b_group"]): r["item_pairs"]
        for r in report["counts_by_group"]
    }
    assert rows == {
        ("calibration-design", "code", "code"): 1,
        ("calibration-validation", "code", "code"): 1,
        ("calibration-validation", "math", "math"): 1,
        ("calibration-test", "code", "code"): 1,
        ("calibration-test", "math", "math"): 1,
        ("design-validation", "code", "code"): 1,
        ("design-test", "code", "code"): 1,
        ("validation-test", "code", "code"): 1,
        ("validation-test", "math", "math"): 1,
    }


def test_the_counts_by_draw_show_each_calibration_draw_against_each_role():
    report = report_of(share=1.0)
    got = {(r["draw"], r["roles"]): r["item_pairs"] for r in report["per_draw"]}
    assert got == {
        ("D1", "calibration-design"): 1, ("D1", "calibration-validation"): 1, ("D1", "calibration-test"): 1,
        ("D2", "calibration-design"): 0, ("D2", "calibration-validation"): 1, ("D2", "calibration-test"): 1,
    }  # fmt: skip


def test_the_report_counts_items_by_role_and_group_and_those_without_any_window():
    rows = {
        (r["role"], r["group"]): (r["items"], r["without_window"])
        for r in report_of()["items"]
    }
    assert rows[("test", "code")] == (2, 1)  # "a b" is shorter than a window
    assert rows[("test", "classification")] == (1, 0)
    assert rows[("calibration", "code")] == (1, 0)


# --------------------------------------------------------------------------------------
# the report: every pair, with its shared window and context


def test_the_report_lists_every_pair_with_its_ids_counts_similarity_and_example():
    pairs = report_of(share=1.0)["pairs"]
    assert len(pairs) == 9
    entry = next(
        p
        for p in pairs
        if (p["a"]["label"], p["b"]["label"]) == ("D1.code#1", "code.validation#4")
    )
    assert entry["roles"] == "calibration-validation"
    assert entry["a"] == {
        "label": "D1.code#1",
        "role": "calibration",
        "group": "code",
        "draw": "D1",
        "id": 1,
        "row": None,
    }
    assert entry["b"]["role"] == "validation" and entry["b"]["draw"] is None
    assert (entry["shared"], entry["shared_clean"], entry["boilerplate_only"]) == (
        4,
        4,
        False,
    )
    assert (entry["jaccard"], entry["jaccard_clean"]) == (1.0, 1.0)
    assert entry["longest_run_words"] == 6
    assert entry["fields"] == [{"a": "instruction", "b": "text", "windows": 4}]
    assert entry["example"] == {
        "window": "a b c",
        "boilerplate": False,
        "a": {"field": "instruction", "before": "", "after": "d e"},
        "b": {"field": "text", "before": "", "after": "d e"},
    }


def test_pairs_are_ordered_by_pair_of_roles_then_shared_windows_then_labels():
    pairs = report_of(share=1.0)["pairs"]
    order = [(p["roles"], p["shared"], p["a"]["label"], p["b"]["label"]) for p in pairs]
    assert order == sorted(
        order, key=lambda t: (la.ROLE_PAIR_NAMES.index(t[0]), -t[1], t[2], t[3])
    )
    assert [p["roles"] for p in pairs][:3] == [
        "calibration-design",
        "calibration-validation",
        "calibration-validation",
    ]


def test_a_boilerplate_only_pair_is_marked_and_shows_a_boilerplate_example():
    pairs = report_of(sensitivity_corpus(), share=0.01)["pairs"]
    assert len(pairs) == 3
    assert all(p["boilerplate_only"] and p["example"]["boilerplate"] for p in pairs)
    assert all(p["jaccard_clean"] == 0.0 for p in pairs)


# --------------------------------------------------------------------------------------
# the report: the similarity distribution and the top pairs


def test_the_similarity_section_has_one_histogram_per_family_and_role_for_each_measure():
    sim = report_of(share=1.0)["similarity"]
    assert sim["bins"] == la.bin_labels()
    rows = {(r["measure"], r["group"], r["role"]): r for r in sim["max_per_item"]}
    assert {g for _, g, _ in rows} == {"code", "math", "classification", "all"}
    assert {r for *_, r in rows} == {"validation", "test"}
    code_validation = rows[("jaccard", "code", "validation")]
    assert code_validation["items"] == 1
    assert code_validation["histogram"][-1] == 1  # the bin (0.9, 1]
    code_test = rows[("jaccard", "code", "test")]
    assert code_test["items"] == 2
    assert code_test["histogram"][0] == 1  # "a b" has no window: similarity 0
    assert code_test["histogram"][la.bin_labels().index("(0.5, 0.6]")] == 1
    assert rows[("jaccard", "all", "test")]["items"] == 4
    assert sum(rows[("jaccard", "all", "validation")]["histogram"]) == 2


def test_the_top_pairs_are_ranked_by_jaccard_then_shared_windows_then_labels():
    sim = report_of(share=1.0, top_pairs=4)["similarity"]
    top = sim["top_pairs"]["jaccard"]
    assert [(p["a"], p["b"]) for p in top] == [
        ("D1.code#1", "code.validation#4"),
        ("D2.math#2", "math.validation#6"),
        ("D1.code#1", "code.test#5"),
        ("code.validation#4", "code.test#5"),
    ]
    assert top[0]["jaccard"] == 1.0 and top[2]["jaccard"] == pytest.approx(0.6)
    assert set(top[0]) == {
        "a",
        "b",
        "roles",
        "shared",
        "shared_clean",
        "jaccard",
        "jaccard_clean",
    }


def test_the_top_pairs_are_also_ranked_without_boilerplate_windows():
    sim = report_of(sensitivity_corpus(), share=0.01, top_pairs=2)["similarity"]
    assert [p["jaccard_clean"] for p in sim["top_pairs"]["jaccard_clean"]] == [0.0, 0.0]
    assert [p["jaccard"] for p in sim["top_pairs"]["jaccard"]] == [0.25, 0.25]


def test_max_similarity_can_cover_other_roles_and_one_group():
    docs = docs_of(*small_corpus())
    records = la.pair_records(
        docs, la.count_pairs(docs, la.build_index(docs), frozenset()), frozenset()
    )
    best = la.max_similarity(docs, records, "jaccard", roles=("design",), group="code")
    assert {docs[n].item.label: v for n, v in best.items()} == {
        "code.design#3": pytest.approx(2 / 6)
    }


# --------------------------------------------------------------------------------------
# the report: boilerplate and the most frequent windows


def boilerplate_corpus() -> list[la.Item]:
    # 100 test and 100 validation items; two of each hold "p q r s": 2% of 100, more than 1%
    return [*filler(100, "test", "p q r s"), *filler(100, "validation", "p q r s")]


def test_the_report_names_the_windows_it_treated_as_boilerplate_with_who_holds_them():
    section = report_of(boilerplate_corpus(), share=0.01)["boilerplate"]
    assert section["share"] == 0.01
    assert section["cell_sizes"] == {"validation/math": 100, "test/math": 100}
    assert section["min_items"] == {"validation/math": 2, "test/math": 2}
    assert [t["window"] for t in section["treated"]] == ["p q r", "q r s"]
    assert section["treated"][0] == {
        "window": "p q r",
        "items": 4,
        "by_cell": {"test/math": 2, "validation/math": 2},
    }


def test_the_report_lists_the_most_frequent_shared_windows_first_and_marks_the_boilerplate_ones():
    section = report_of(boilerplate_corpus(), share=0.01, top_frequent=5)["boilerplate"]
    assert [w["window"] for w in section["most_frequent"]] == ["p q r", "q r s"]
    assert all(w["items"] == 4 and w["boilerplate"] for w in section["most_frequent"])
    assert section["most_frequent"][0]["by_cell"] == {
        "test/math": 2,
        "validation/math": 2,
    }


def test_a_window_below_the_share_is_listed_as_frequent_but_not_as_treated():
    section = report_of(boilerplate_corpus(), share=0.05, top_frequent=5)["boilerplate"]
    assert section["treated"] == []
    assert [w["boilerplate"] for w in section["most_frequent"]] == [False, False]


def test_frequent_windows_are_ranked_by_holders_and_ties_are_stable():
    items = [
        *[make_item(f"a#{k}", "test", "math", ("t", f"x y z u{k}")) for k in range(3)],
        *[
            make_item(f"b#{k}", "validation", "math", ("t", f"p q r v{k}"))
            for k in range(2)
        ],
    ]
    first = report_of(items, share=1.0, top_frequent=5)["boilerplate"]["most_frequent"]
    assert [(w["window"], w["items"]) for w in first] == [("x y z", 3), ("p q r", 2)]
    again = report_of(list(reversed(items)), share=1.0, top_frequent=5)["boilerplate"][
        "most_frequent"
    ]
    assert [w["window"] for w in again] == [w["window"] for w in first]


# --------------------------------------------------------------------------------------
# the report: what the windows cannot see


def test_the_coverage_counts_the_texts_shorter_than_a_window_by_field():
    rows = {
        (r["set"], r["group"], r["field"]): (r["texts"], r["shorter_than_window"])
        for r in report_of()["coverage"]["short_texts"]
    }
    assert rows[("evaluation", "code", "text")] == (
        4,
        1,
    )  # "a b" has fewer words than a window of 3
    assert rows[("calibration", "code", "instruction")] == (1, 0)
    assert rows[("calibration", "math", "question")] == (1, 0)


# --------------------------------------------------------------------------------------
# the report: Evol-CodeAlpaca calibration rows against the MBPP items (check 3)


def test_check_3_compares_the_code_calibration_prompts_with_the_mbpp_items_of_every_role():
    check = report_of(share=1.0)["check3"]
    assert (check["calibration_source"], check["family"]) == ("code", "code")
    rows = {r["roles"]: r for r in check["counts"]}
    assert set(rows) == {
        "calibration-design",
        "calibration-validation",
        "calibration-test",
    }
    assert [(rows[k]["item_pairs"], rows[k]["items_in_role"]) for k in rows] == [
        (1, 1),
        (1, 1),
        (1, 2),
    ]
    assert all(r["calibration_prompts"] == 1 for r in rows.values())
    assert rows["calibration-test"]["shared_windows"] == 3
    # the math calibration prompt and the math items are not part of check 3
    assert {p["a"] for p in check["pairs"]} == {"D1.code#1"}


def test_check_3_has_the_distribution_of_the_highest_similarity_of_each_mbpp_item():
    sim = report_of(share=1.0)["check3"]["similarity"]
    rows = {(r["measure"], r["role"]): r for r in sim["max_per_item"]}
    assert rows[("jaccard", "design")]["items"] == 1
    assert (
        rows[("jaccard", "design")]["histogram"][la.bin_labels().index("(0.3, 0.4]")]
        == 1
    )
    assert rows[("jaccard", "test")]["items"] == 2
    assert (
        rows[("jaccard", "test")]["histogram"][0] == 1
    )  # the test item without a window
    assert rows[("jaccard", "validation")]["histogram"][-1] == 1
    assert next(p["a"] for p in sim["top_pairs"]["jaccard"]) == "D1.code#1"
    assert sim["top_pairs"]["jaccard"][0]["jaccard"] == 1.0


# --------------------------------------------------------------------------------------
# what the report records about its inputs


def test_describe_inputs_records_the_manifest_the_datasets_and_the_draw_check(tmp_path):
    world = build_world(tmp_path)
    inputs = la.describe_inputs(world.items_dir, {})
    raw = (world.items_dir / "MANIFEST.json").read_bytes()
    assert inputs["manifest_sha256"] == hashlib.sha256(raw).hexdigest()
    assert inputs["seed"] == di.SEED
    assert inputs["datasets"]["cal/evol"] == "rev-cal/evol"
    assert len(inputs["item_files"]) == 20  # 5 families x 3 roles, 5 calibration draws
    assert inputs["draw_items_check"] == {"ok": True, "violations": []}
    assert inputs["completions"] == {}


def test_describe_inputs_reports_an_item_file_that_changed_since_the_draw(tmp_path):
    world = build_world(tmp_path)
    path = world.items_dir / "math.test.json"
    path.write_text(path.read_text().replace('"count"', '"count" ', 1))
    check = la.describe_inputs(world.items_dir, {})["draw_items_check"]
    assert check["ok"] is False
    assert any("math.test.json" in v for v in check["violations"])


# --------------------------------------------------------------------------------------
# the human-readable report


def section(md: str, heading: str) -> str:
    """The text of one `## ` section, from its heading to the next `## ` heading."""
    start = next(
        i for i, line in enumerate(md.splitlines()) if line.startswith(heading)
    )
    lines = md.splitlines()[start + 1 :]
    end = next(
        (i for i, line in enumerate(lines) if line.startswith("## ")), len(lines)
    )
    return "\n".join(lines[:end])


def table_after(text: str, marker: str) -> list[list[str]]:
    """The cells of the first markdown table whose header row starts with `marker`, header row first."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(marker))
    rows = []
    for line in lines[start:]:
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not set("".join(cells)) <= set("-: "):
                rows.append(cells)
        elif rows:
            break
    return rows


def rendered(top_matches_shown: int = 15, sensitivity: bool = False, **kwargs) -> str:
    items = sensitivity_corpus() if sensitivity else None
    if sensitivity:
        kwargs.setdefault("share", 0.01)
    return la.render_markdown(report_of(items, **kwargs), top_matches=top_matches_shown)


def test_the_markdown_has_the_title_with_the_date_and_the_sections_in_order():
    md = rendered(share=1.0)
    assert md.splitlines()[0] == "# Leakage audit, 2026-11-19"
    headings = [line for line in md.splitlines() if line.startswith("## ")]
    assert headings == [
        "## Inputs",
        "## 1. Boilerplate",
        "## 2. Overlapping pairs under A0.12",
        "## 3. Counts per pair of roles",
        "## 4. Matches",
        "## 5. Near duplicates",
        "## 6. Evol-CodeAlpaca against MBPP",
        "## 7. What the windows cannot see",
    ]


def test_the_counts_table_shows_both_counts_with_and_without_boilerplate():
    rows = table_after(section(rendered(share=1.0), "## 3."), "| Roles")
    assert rows[0][:6] == [
        "Roles",
        "Item pairs",
        "Without boilerplate",
        "Boilerplate only",
        "Shared windows",
        "Without boilerplate",
    ]
    by_roles = {r[0]: r for r in rows[1:]}
    assert by_roles["calibration-validation"][1:6] == ["2", "2", "0", "8", "8"]
    assert by_roles["validation-test"][1:6] == ["2", "2", "0", "5", "5"]
    assert len(rows) == 7
    flagged = table_after(section(rendered(sensitivity=True), "## 3."), "| Roles")
    assert {r[0]: r[1:4] for r in flagged[1:]}["validation-test"] == ["3", "0", "3"]


def test_the_matches_show_ids_window_and_context_ranked_by_shared_windows():
    md = section(rendered(share=1.0), "## 4.")
    assert "### calibration-validation" in md
    first = md.index("D1.code#1")
    assert md.index("code.validation#4", first) > first
    assert "`a b c`" in md  # the shared window
    assert "4 shared windows" in md
    # context of two words after the window, in both items
    assert "a b c" in md and "d e" in md
    sub = md[md.index("### calibration-validation") :]
    assert sub.index("D1.code#1") < sub.index(
        "D2.math#2"
    )  # 4 windows each: labels break the tie


def test_every_pair_appears_in_the_markdown_even_when_only_the_best_are_detailed():
    md = rendered(share=1.0, top_matches_shown=1)
    text = section(md, "## 4.")
    for label in (
        "D1.code#1",
        "D2.math#2",
        "code.design#3",
        "math.test#7",
        "code.test#5",
    ):
        assert label in text
    assert "### validation-test" in text
    # one detailed entry for the role pair, the other pair in the compact table
    block = text[text.index("### validation-test") :]
    assert block.count("Shared window:") == 1
    assert (
        "| code.validation#4 against code.test#5 |" in block
        or "| math.validation#6 against math.test#7 |" in block
    )


def test_the_near_duplicate_section_has_the_histograms_and_the_top_pairs():
    md = section(rendered(share=1.0), "## 5.")
    hist = table_after(md, "| Family and role")
    assert (
        hist[0][0] == "Family and role" and hist[0][1] == "Items" and hist[0][2] == "0"
    )
    row = next(r for r in hist if r[0] == "code, test")
    assert row[1] == "2" and row[2] == "1"
    top = table_after(md, "| Pair, all windows")
    assert top[1][:2] == [
        "D1.code#1 against code.validation#4",
        "calibration-validation",
    ]


def test_the_boilerplate_section_names_the_treated_windows_or_says_there_are_none():
    md = section(
        la.render_markdown(report_of(boilerplate_corpus(), share=0.01)), "## 1."
    )
    treated = table_after(md, "| Treated as boilerplate")
    assert [r[0] for r in treated[1:]] == ["p q r", "q r s"]
    none = section(rendered(share=1.0), "## 1.")
    assert "No window was treated as boilerplate" in none
    frequent = table_after(none, "| Most frequent")
    assert frequent[0][:2] == ["Most frequent shared windows", "Items"]


def test_the_check_3_section_has_counts_histograms_and_pairs():
    md = section(rendered(share=1.0), "## 6.")
    counts = table_after(md, "| Roles")
    assert {r[0]: r[1] for r in counts[1:]} == {
        "calibration-design": "1", "calibration-validation": "1", "calibration-test": "1",
    }  # fmt: skip
    assert "D1.code#1" in md


def test_the_coverage_section_lists_the_short_texts():
    md = section(rendered(share=1.0), "## 7.")
    rows = table_after(md, "| Set")
    assert ["evaluation", "code", "text", "4", "1"] in rows


def test_the_markdown_is_deterministic_and_free_of_dashes_ellipses_and_user_paths():
    first = rendered(share=1.0, similarity_threshold=0.5)
    assert first == rendered(share=1.0, similarity_threshold=0.5)
    assert "—" not in first and "…" not in first and "..." not in first
    assert HOME_PREFIX not in first


def test_the_report_records_which_texts_were_compared():
    texts = report_of()["parameters"]["texts_compared"]
    assert texts["evaluation"]["code"] == ["text", "code", "test_list"]
    assert texts["evaluation"]["short_qa"] == ["context", "question", "answers"]
    assert texts["calibration"]["general"] == ["instruction", "response", "completion"]


# --------------------------------------------------------------------------------------
# the files and the command line

SHARED = "the quick brown fox jumps over the lazy dog near the river bank today"  # 13 words, 4 windows


def overlap_world(tmp_path: Path) -> World:
    """Adjacent rows of three tables hold one sentence of their own: each pair is a leak when both are drawn."""
    plant: dict[tuple[str, str | None, str, str, int], str] = {}
    for k in range(20):
        for row in (20 + 2 * k, 21 + 2 * k):
            plant[("news/cnn", "3.0.0", "test", "article", row)] = (
                f"Article {row} {sentence(f'art{row}', 6)} {sentence(f'pair{k}', 22)}"
            )
    for k in range(19):
        for row in (12 + 2 * k, 13 + 2 * k):
            plant[("math/gsm", "main", "test", "question", row)] = (
                f"Problem {row} {sentence(f'q{row}', 4)} {sentence(f'mpair{k}', 22)}"
            )
    for row in range(
        70
    ):  # the calibration questions share their sentence with the test questions above
        plant[("cal/gsm", "main", "train", "question", row)] = (
            f"Train problem {row} {sentence(f'tq{row}', 4)} {sentence(f'mpair{row % 19}', 22)}"
        )
    return build_world(tmp_path, plant=plant)


def brute_force_pairs(items: list[la.Item], window: int) -> dict[tuple[str, str], int]:
    """Shared window strings of every eligible pair, by comparing sets of strings: the slow, obvious way."""
    sets = []
    for item in items:
        found: set[str] = set()
        for _, text in item.texts:
            w = la.words(text)
            found |= {" ".join(w[i : i + window]) for i in range(len(w) - window + 1)}
        sets.append(found)
    out = {}
    for i, a in enumerate(items):
        for j, b in enumerate(items):
            if la.ROLES.index(a.role) < la.ROLES.index(b.role) and la.eligible(a, b):
                shared = sets[i] & sets[j]
                if shared:
                    out[(a.label, b.label)] = len(shared)
    return out


def test_the_report_of_loaded_items_equals_a_brute_force_comparison(tmp_path):
    world = overlap_world(tmp_path)
    loaded = la.load_all(world.items_dir, world.source, world.plan, world.calibration)
    report = la.build_report(loaded.items, inputs={}, date="d")
    expected = brute_force_pairs(loaded.items, la.WINDOW)
    got = {(p["a"]["label"], p["b"]["label"]): p["shared"] for p in report["pairs"]}
    assert got == expected
    roles = {p["roles"] for p in report["pairs"]}
    assert "calibration-test" in roles or "calibration-validation" in roles
    assert (
        "validation-test" in roles
        or "design-validation" in roles
        or "design-test" in roles
    )


def run_main(tmp_path: Path, world: World, *extra: str) -> tuple[int, Path]:
    out = tmp_path / "audits"
    code = la.main(
        ["--items", str(world.items_dir), "--calibration-dir", str(tmp_path / "calibration"),
         "--out-dir", str(out), "--date", "2026-11-19", *extra],
        source=world.source, plan=world.plan, calibration=world.calibration,
    )  # fmt: skip
    return code, out


def test_main_writes_a_markdown_and_a_json_file_named_with_the_date(tmp_path):
    world = overlap_world(tmp_path)
    code, out = run_main(tmp_path, world)
    assert code == 1  # the planted pairs overlap
    assert sorted(p.name for p in out.iterdir()) == [
        "leakage-2026-11-19.json",
        "leakage-2026-11-19.md",
    ]
    report = json.loads((out / "leakage-2026-11-19.json").read_text())
    assert report["date"] == "2026-11-19"
    assert report["inputs"]["draw_items_check"]["ok"] is True
    assert report["pairs"]
    md = (out / "leakage-2026-11-19.md").read_text()
    assert md.startswith("# Leakage audit, 2026-11-19")
    assert "Items compared" in md


def test_main_output_is_byte_identical_from_one_run_to_the_next(tmp_path):
    world = overlap_world(tmp_path)
    _, out = run_main(tmp_path, world)
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    run_main(tmp_path, world)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first


def test_main_reads_the_completions_files_when_they_exist(tmp_path):
    world = overlap_world(tmp_path)
    test_row = read_items(world, "classification.test.json")["items"][0]
    text = world.tables[("cls/ag", None, "test")]["text"][test_row["native_row"]]
    block = {b["name"]: b for b in read_items(world, "calibration.D1.json")["sources"]}[
        "code"
    ]
    write_completions(
        tmp_path / "calibration",
        "D1",
        [{"source": "code", "id": block["ids"][0], "text": f"Sure. {text} Done."}],
    )
    _, out = run_main(tmp_path, world)
    report = json.loads((out / "leakage-2026-11-19.json").read_text())
    pair = next(
        p for p in report["pairs"]
        if p["a"]["label"] == f"D1.code#{block['ids'][0]}" and p["b"]["label"] == f"classification.test#{test_row['id']}"
    )  # fmt: skip
    assert pair["fields"][0] == {
        "a": "completion",
        "b": "text",
        "windows": len(la.words(text)) - la.WINDOW + 1,
    }
    assert report["inputs"]["completions"]["D1"]["completions"] == 1


def test_main_stops_with_a_message_and_writes_nothing_when_an_item_cannot_be_read(
    tmp_path, capsys
):
    world = overlap_world(tmp_path)
    world.source.revisions["math/gsm"] = "moved"
    code, out = run_main(tmp_path, world)
    assert code == 2
    assert not out.exists()
    assert "revision" in capsys.readouterr().err


def test_main_prints_where_it_wrote_and_the_counts(tmp_path, capsys):
    world = overlap_world(tmp_path)
    run_main(tmp_path, world)
    printed = capsys.readouterr().out
    assert "leakage-2026-11-19.md" in printed and "leakage-2026-11-19.json" in printed
    assert "calibration-test" in printed and "validation-test" in printed


def test_the_defaults_come_from_the_location_of_the_script_and_no_path_is_hard_coded():
    tools = Path(la.__file__).resolve().parent
    assert la.REPO_ROOT == tools.parents[1] / "measurements"
    assert HOME_PREFIX not in Path(la.__file__).read_text()
    args = la.build_parser().parse_args([])
    assert args.items == la.REPO_ROOT / "items"
    assert args.calibration_dir == la.REPO_ROOT / "calibration"
    assert args.out_dir == la.REPO_ROOT / "audits"


# --------------------------------------------------------------------------------------
# the second reading of the 1% rule: measured inside each role and family (a cell)


def cell_items(
    group: str, role: str, n: int, with_text: str | None = None, holders: int = 2
):
    out = []
    for k in range(n):
        text = f"{group}{role}{k} " + " ".join(
            f"{group}{role}{k}x{m}" for m in range(5)
        )
        texts = [("t", text)]
        if with_text is not None and k < holders:
            texts.append(("u", with_text))
        out.append(make_item(f"{group[:1]}{role[:1]}#{k}", role, group, *texts))
    return out


def test_cell_counts_tell_how_many_items_of_each_role_and_family_hold_a_window():
    docs = docs_of(
        make_item("a#1", "test", "math", ("t", "p q r")),
        make_item("b#2", "test", "code", ("t", "p q r")),
        make_item("c#3", "test", "code", ("t", "p q r")),
        make_item("d#4", "calibration", "code", ("t", "p q r")),
    )
    counts = la.cell_counts(docs, la.build_index(docs))
    assert counts == {
        la.window_hashes(list("pqr"), 3)[0]: {
            "test/math": 1,
            "test/code": 2,
            "calibration/code": 1,
        }
    }


def test_a_window_in_more_than_one_percent_of_a_cell_and_in_two_items_is_boilerplate_there():
    # 100 test items of one family, two of them hold the window: 2%
    docs = docs_of(
        *cell_items("math", "test", 100, "p q r s"),
        *cell_items("math", "validation", 100),
    )
    counts = la.cell_counts(docs, la.build_index(docs))
    found = la.find_boilerplate_in_cells(docs, counts, 0.01)
    assert found == frozenset(la.window_hashes(list("pqrs"), 3))


def test_one_item_in_a_small_cell_is_not_enough_to_make_boilerplate():
    # 1 of 50 design items is 2%, but a shared window needs at least two items of the cell
    docs = docs_of(
        *cell_items("math", "design", 50, "p q r", holders=1),
        *cell_items("math", "test", 100, "p q r", holders=1),
    )
    counts = la.cell_counts(docs, la.build_index(docs))
    assert la.find_boilerplate_in_cells(docs, counts, 0.01) == frozenset()


def test_the_share_is_measured_inside_the_family_not_against_the_whole_role():
    # 3 of 100 summary test items hold it. The test role also holds 900 items of another family.
    docs = docs_of(
        *cell_items("summary", "test", 100, "p q r s", holders=3),
        *cell_items("code", "test", 900),
    )
    cells = la.cell_counts(docs, la.build_index(docs))
    assert la.find_boilerplate_in_cells(docs, cells, 0.01) == frozenset(
        la.window_hashes(list("pqrs"), 3)
    )


def sensitivity_corpus() -> list[la.Item]:
    """3 of 100 summary test items and 1 summary validation item hold one phrase. 1,100 other items hold none."""
    return [
        *cell_items("summary", "test", 100, "p q r s", holders=3),
        *cell_items("code", "test", 900),
        *cell_items("code", "validation", 200),
        make_item(
            "sv#0", "validation", "summary", ("t", "sv0 sv1 sv2 sv3"), ("u", "p q r s")
        ),
    ]


def test_no_frequent_windows_are_listed_when_none_are_asked_for_even_with_an_empty_index():
    assert report_of(share=1.0, top_frequent=0)["boilerplate"]["most_frequent"] == []
    lone = [make_item("a#1", "test", "math", ("t", "p q r s t u"))]
    report = report_of(lone, share=1.0, top_frequent=0)
    assert report["boilerplate"]["most_frequent"] == []
    assert report["pairs"] == []


def test_the_most_frequent_windows_come_before_the_rule_and_the_treated_windows():
    md = section(rendered(share=1.0), "## 1.")
    assert md.index("Most frequent shared windows") < md.index(
        "Rule (PROTOCOL.md A0.12)"
    )
    assert md.index("Rule (PROTOCOL.md A0.12)") < md.index(
        "No window was treated as boilerplate"
    )


# --------------------------------------------------------------------------------------
# A0.12: overlapping pairs, the item to replace, the exit code


def test_the_defaults_are_the_numbers_of_a0_12():
    assert la.SIMILARITY_THRESHOLD == 0.20
    assert la.MIN_SHARED_WINDOWS == 10


@pytest.mark.parametrize(
    ("role_a", "role_b", "target"),
    [
        ("calibration", "design", "a"),
        ("calibration", "validation", "a"),
        ("calibration", "test", "a"),
        ("design", "validation", "b"),
        ("design", "test", "b"),
        ("validation", "test", "a"),
    ],
)
def test_the_item_to_replace_follows_the_rule_of_a0_12(role_a, role_b, target):
    a = make_item("a#1", role_a, "code")
    b = make_item("b#2", role_b, "code")
    assert la.replacement_target(a, b) is {"a": a, "b": b}[target]


def a0_12(items=None, **kwargs):
    return report_of(items, **kwargs)["a0_12"]


def test_a_pair_with_a_similarity_at_or_above_the_threshold_overlaps():
    section = a0_12(share=1.0, similarity_threshold=0.5, min_shared_windows=99)
    pairs = {(p["a"]["label"], p["b"]["label"]): p for p in section["pairs"]}
    assert set(pairs) == {
        ("D1.code#1", "code.validation#4"),  # 1.0
        ("D2.math#2", "math.validation#6"),  # 1.0
        ("D1.code#1", "code.test#5"),  # 0.6
        ("code.validation#4", "code.test#5"),  # 0.6
    }
    assert {p["overlap"] for p in pairs.values()} == {"similarity"}
    assert section["rule"].startswith("PROTOCOL.md A0.12")


def test_the_similarity_threshold_is_inclusive():
    exactly = a0_12(share=1.0, similarity_threshold=0.6, min_shared_windows=99)
    assert len(exactly["pairs"]) == 4
    above = a0_12(share=1.0, similarity_threshold=0.61, min_shared_windows=99)
    assert len(above["pairs"]) == 2


def long_pair(shared: str, role_b: str = "test") -> list[la.Item]:
    """Two items of different roles that share a few words and have 40 words of their own."""
    own_a = " ".join(f"alpha{k}" for k in range(40))
    own_b = " ".join(f"beta{k}" for k in range(40))
    return [
        make_item("sv#1", "validation", "summary", ("t", f"{own_a} {shared}")),
        make_item(f"s{role_b[0]}#2", role_b, "summary", ("t", f"{own_b} {shared}")),
    ]


def test_ten_shared_windows_overlap_even_when_the_similarity_is_low():
    items = long_pair(
        "p q r s t u"
    )  # 4 windows of 3 words in 44-word texts: Jaccard 0.05
    section = a0_12(items, share=1.0, min_shared_windows=4)
    (pair,) = section["pairs"]
    assert pair["overlap"] == "shared windows"
    assert pair["jaccard"] < 0.2
    assert a0_12(items, share=1.0, min_shared_windows=5)["pairs"] == []


def test_both_reasons_are_named_when_both_apply():
    section = a0_12(share=1.0, similarity_threshold=0.5, min_shared_windows=4)
    first = next(
        p
        for p in section["pairs"]
        if p["a"]["label"] == "D1.code#1" and p["b"]["label"] == "code.validation#4"
    )
    assert first["overlap"] == "similarity and shared windows"


def test_windows_that_are_boilerplate_do_not_count_toward_the_ten():
    items = long_pair("p q r s t u")
    boilerplate = [
        make_item(
            f"st#{k}",
            "test",
            "summary",
            ("t", " ".join(f"gamma{k}x{m}" for m in range(40))),
            ("u", "p q r s t u"),
        )
        for k in range(3, 6)
    ]
    # three test items hold the phrase too: 4 of 100 summary test items in one cell
    fillers = [
        make_item(
            f"sf#{k}",
            "test",
            "summary",
            ("t", " ".join(f"delta{k}x{m}" for m in range(40))),
        )
        for k in range(96)
    ]
    corpus = [*items, *boilerplate, *fillers]
    flagged = a0_12(corpus, share=0.01, min_shared_windows=4)
    assert flagged["pairs"] == []  # the 4 shared windows are boilerplate
    kept = a0_12(corpus, share=1.0, min_shared_windows=4)
    assert (
        len(kept["pairs"]) == 4
    )  # the validation item against each of the four test items


def test_the_similarity_counts_every_window_boilerplate_included():
    # three summary test items and one summary validation item hold a phrase: boilerplate in the test cell.
    section = a0_12(sensitivity_corpus(), share=0.01, min_shared_windows=99)
    assert len(section["pairs"]) == 3  # Jaccard 0.25 over all windows
    assert {p["shared_clean"] for p in section["pairs"]} == {0}
    assert {p["overlap"] for p in section["pairs"]} == {"similarity"}


def test_the_replace_list_names_each_item_once_with_the_pairs_that_condemn_it():
    section = a0_12(share=1.0, similarity_threshold=0.5, min_shared_windows=99)
    labels = [e["label"] for e in section["replace"]]
    assert labels == ["D1.code#1", "D2.math#2", "code.validation#4"]
    first = section["replace"][0]
    assert (first["role"], first["group"], first["draw"], first["id"]) == (
        "calibration",
        "code",
        "D1",
        1,
    )
    assert [r["against"] for r in first["reasons"]] == [
        "code.validation#4",
        "code.test#5",
    ]
    assert first["reasons"][0] == {
        "pair": "D1.code#1 against code.validation#4",
        "against": "code.validation#4",
        "against_role": "validation",
        "similarity": 1.0,
        "shared_windows": 4,
        "shared_windows_clean": 4,
        "overlap": "similarity",
    }
    last = section["replace"][2]  # the validation item against the test item
    assert [r["against"] for r in last["reasons"]] == ["code.test#5"]


def test_a_design_item_is_never_in_the_replace_list():
    items = [
        make_item("code.design#3", "design", "code", ("t", "a b c d e f")),
        make_item("code.test#5", "test", "code", ("t", "a b c d e f")),
        make_item("code.validation#4", "validation", "code", ("t", "a b c d e f")),
    ]
    section = a0_12(items, share=1.0, similarity_threshold=0.5, min_shared_windows=99)
    assert [e["label"] for e in section["replace"]] == [
        "code.validation#4",
        "code.test#5",
    ]
    assert all(e["role"] != "design" for e in section["replace"])


def test_nothing_overlaps_in_a_corpus_without_shared_windows():
    items = [
        make_item("a#1", "validation", "math", ("t", "a b c d e f")),
        make_item("b#2", "test", "math", ("t", "u v w x y z")),
    ]
    section = a0_12(items, share=1.0)
    assert section["pairs"] == [] and section["replace"] == []
    assert section["counts"] == {"overlapping_pairs": 0, "items_to_replace": 0}


def test_the_counts_of_the_section_say_how_many_pairs_and_items_there_are():
    section = a0_12(share=1.0, similarity_threshold=0.5, min_shared_windows=99)
    assert section["counts"] == {"overlapping_pairs": 4, "items_to_replace": 3}
    assert (section["similarity_threshold"], section["min_shared_windows"]) == (0.5, 99)


def test_the_report_records_the_round_and_the_a0_12_parameters():
    report = report_of(round=3)
    assert report["round"] == 3
    assert report["parameters"]["similarity_threshold"] == la.SIMILARITY_THRESHOLD
    assert report["parameters"]["min_shared_windows"] == la.MIN_SHARED_WINDOWS
    assert report_of()["round"] is None


def test_the_markdown_lists_the_overlapping_pairs_and_the_items_to_replace():
    md = section(
        rendered(share=1.0, similarity_threshold=0.5, min_shared_windows=99), "## 2."
    )
    pairs = table_after(md, "| Overlapping pair")
    assert pairs[0][:3] == ["Overlapping pair", "Roles", "Similarity"]
    assert len(pairs) == 1 + 4
    first = pairs[1]
    assert first[0] == "D1.code#1 against code.validation#4"
    assert first[-1] == "D1.code#1"  # the item to replace
    items = table_after(md, "| Item to replace")
    assert [r[0] for r in items[1:]] == ["D1.code#1", "D2.math#2", "code.validation#4"]
    assert "Shared window:" in md  # each pair is shown with its window and context


def test_the_markdown_says_so_when_no_pair_overlaps():
    md = section(
        la.render_markdown(
            report_of(
                [make_item("a#1", "test", "math", ("t", "a b c d e f"))], share=1.0
            )
        ),
        "## 2.",
    )
    assert "No overlapping pair." in md


def test_the_title_and_the_file_names_carry_the_round(tmp_path):
    report = report_of(round=2)
    assert (
        la.render_markdown(report).splitlines()[0]
        == "# Leakage audit, 2026-11-19, round 2"
    )
    md_path, json_path = la.write_report(report, tmp_path)
    assert (md_path.name, json_path.name) == (
        "leakage-2026-11-19-round2.md",
        "leakage-2026-11-19-round2.json",
    )


def test_describe_inputs_records_the_replacements_file(tmp_path):
    world = build_world(tmp_path)
    assert la.describe_inputs(world.items_dir, {})["replacements"] == {"count": 0}
    victim = read_items(world, "math.test.json")["ids"][0]
    replaced = build_world(
        tmp_path / "r", replacements=[di.Replacement("math", "test", victim, reason={})]
    )
    info = la.describe_inputs(replaced.items_dir, {})["replacements"]
    raw = (replaced.items_dir / "replacements.json").read_bytes()
    assert info == {
        "count": 1,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "file": "replacements.json",
    }
    assert la.collect_pins(replaced.items_dir)["math/gsm"] == "rev-math/gsm"
    loaded = la.load_all(
        replaced.items_dir, replaced.source, replaced.plan, replaced.calibration
    )
    assert f"math.test#{victim}" not in {i.label for i in loaded.items}


def test_main_exits_0_when_no_pair_overlaps_and_1_when_one_does(tmp_path, capsys):
    clean = build_world(tmp_path / "clean")
    code, out = run_main(tmp_path / "clean", clean)
    assert code == 0
    assert (
        json.loads((out / "leakage-2026-11-19.json").read_text())["a0_12"]["counts"][
            "overlapping_pairs"
        ]
        == 0
    )
    assert "overlapping pairs: 0" in capsys.readouterr().out
    leaky = overlap_world(tmp_path / "leaky")
    code, out = run_main(tmp_path / "leaky", leaky)
    assert code == 1
    report = json.loads((out / "leakage-2026-11-19.json").read_text())
    assert report["a0_12"]["counts"]["overlapping_pairs"] > 0
    assert report["a0_12"]["replace"]
    assert "overlapping pairs: " in capsys.readouterr().out


def test_main_writes_the_round_into_the_file_names(tmp_path):
    clean = build_world(tmp_path)
    code, out = run_main(tmp_path, clean, "--round", "4")
    assert code == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "leakage-2026-11-19-round4.json",
        "leakage-2026-11-19-round4.md",
    ]


def test_the_audit_the_replacement_and_the_next_audit_close_the_loop(tmp_path):
    world = overlap_world(tmp_path)
    code, out = run_main(tmp_path, world, "--round", "1")
    assert code == 1
    audit = out / "leakage-2026-11-19-round1.json"
    first = json.loads(audit.read_text())
    condemned = {e["label"] for e in first["a0_12"]["replace"]}
    provenance = tmp_path / "prov.json"
    provenance.write_text(json.dumps(world.prov))
    status = di.main(
        ["--provenance", str(provenance), "--items", str(world.items_dir), "--replace-from", str(audit)],
        source=world.source, plan=world.plan, calibration=world.calibration,
        touched_sources=(), n_draws=5, per_source=4,
    )  # fmt: skip
    assert status == 0 and di.check_items(world.items_dir).ok
    loaded = la.load_all(world.items_dir, world.source, world.plan, world.calibration)
    labels = {i.label for i in loaded.items}
    assert not condemned & labels  # every condemned item is gone
    entries = di.load_replacements(world.items_dir / "replacements.json")
    assert (
        len(entries) == len(condemned) == first["a0_12"]["counts"]["items_to_replace"]
    )
    assert all(e.reason["pairs"] for e in entries)
    assert {e.family for e in entries} <= {"summary", "math"}
    _, out2 = run_main(tmp_path, world, "--round", "2")
    second = json.loads((out2 / "leakage-2026-11-19-round2.json").read_text())
    assert second["inputs"]["replacements"]["count"] == len(entries)
    assert (
        second["a0_12"]["counts"]["overlapping_pairs"]
        < first["a0_12"]["counts"]["overlapping_pairs"]
    )
