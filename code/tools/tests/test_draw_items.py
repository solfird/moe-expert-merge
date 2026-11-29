"""Tests of tools/draw_items.py on small synthetic datasets. No network, no model."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import draw_items as di
import item_provenance as ip

# --------------------------------------------------------------------------------------
# fixtures


def prov_entry(total: int, touched: list[int]) -> dict:
    """A provenance entry in the layout of notes/item-provenance.json: touched and clean partition [0, total)."""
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


# --------------------------------------------------------------------------------------
# text normalization and hashes (PROTOCOL A0.5: lowercase, no punctuation)


def test_normalize_text_lowercases_strips_punctuation_and_spaces():
    assert (
        di.normalize_text("  Hello,   WORLD!\n It's 2x_y. ") == "hello world it s 2x y"
    )


def test_normalize_text_keeps_non_ascii_letters():
    assert di.normalize_text("Café ÉTÉ") == "café été"


def test_text_sha256_is_the_sha256_of_the_normalized_text():
    assert di.text_sha256("A  b!") == hashlib.sha256(b"a b").hexdigest()


def test_text_sha256_ignores_case_punctuation_and_spacing_only():
    assert di.text_sha256("Hello, world") == di.text_sha256("hello   WORLD!")
    assert di.text_sha256("hello world") != di.text_sha256("hello worlds")


# --------------------------------------------------------------------------------------
# provenance sets


def test_provenance_sets_expand_clean_and_touched_ranges():
    prov = {"datasets": {"k": prov_entry(10, [0, 1, 5])}}
    sets = di.provenance_sets(prov, "k")
    assert sets.total == 10
    assert sets.touched == frozenset({0, 1, 5})
    assert sets.clean == frozenset({2, 3, 4, 6, 7, 8, 9})


def test_provenance_sets_reject_an_entry_that_is_not_a_partition():
    entry = prov_entry(10, [0, 1])
    entry["clean"]["ranges"] = [[1, 9]]  # id 1 is both touched and clean
    entry["clean"]["count"] = 9
    with pytest.raises(di.ProvenanceError, match="partition"):
        di.provenance_sets({"datasets": {"k": entry}}, "k")


def test_provenance_sets_reject_a_count_that_disagrees_with_the_ranges():
    entry = prov_entry(10, [0, 1])
    entry["clean"]["count"] = 7
    with pytest.raises(di.ProvenanceError, match="count"):
        di.provenance_sets({"datasets": {"k": entry}}, "k")


def test_provenance_sets_reject_an_unknown_key():
    with pytest.raises(di.ProvenanceError, match="missing"):
        di.provenance_sets({"datasets": {}}, "nope")


# --------------------------------------------------------------------------------------
# the draw: validation first, then test, no replacement, one seed


def own_key(p: int) -> str:
    return f"k{p}"


def pair_key(p: int) -> str:
    return f"k{p // 2}"  # ids 2n and 2n+1 share a passage


def test_draw_is_the_front_of_one_seeded_permutation_of_the_sorted_pool():
    pool = list(range(100))
    result = di.draw_family(pool, own_key, set(), n_validation=10, n_test=20, seed=5)
    order = np.random.default_rng(5).permutation(100)
    assert result.validation == [int(i) for i in order[:10]]
    assert result.test == [int(i) for i in order[10:30]]


def test_draw_sorts_the_pool_before_permuting():
    pool = list(range(50))
    shuffled = pool[::-1]
    a = di.draw_family(pool, own_key, set(), 5, 5, seed=3)
    b = di.draw_family(shuffled, own_key, set(), 5, 5, seed=3)
    assert (a.validation, a.test) == (b.validation, b.test)


def test_draw_has_no_replacement_between_validation_and_test():
    result = di.draw_family(list(range(60)), own_key, set(), 25, 30, seed=1)
    assert len(result.validation) == 25 and len(result.test) == 30
    assert set(result.validation).isdisjoint(result.test)


def test_draw_is_deterministic_and_depends_on_the_seed():
    pool = list(range(200))
    a = di.draw_family(pool, own_key, set(), 10, 10, seed=di.SEED)
    b = di.draw_family(pool, own_key, set(), 10, 10, seed=di.SEED)
    c = di.draw_family(pool, own_key, set(), 10, 10, seed=di.SEED + 1)
    assert a == b
    assert a != c


def test_draw_never_selects_two_items_with_the_same_key():
    result = di.draw_family(list(range(100)), pair_key, set(), 20, 25, seed=2)
    chosen = result.validation + result.test
    assert len({pair_key(p) for p in chosen}) == len(chosen)


def test_draw_skips_an_item_that_shares_a_key_with_a_design_item():
    design_keys = {pair_key(p) for p in range(0, 40, 2)}  # every key of ids 0..39
    result = di.draw_family(list(range(80)), pair_key, design_keys, 10, 10, seed=4)
    assert all(p >= 40 for p in result.validation + result.test)


def test_draw_counts_skipped_items_in_the_role_being_filled():
    pool = list(range(100))
    result = di.draw_family(pool, pair_key, set(), 20, 25, seed=2)
    # replay the walk by hand
    order = [int(i) for i in np.random.default_rng(2).permutation(100)]
    seen: set[str] = set()
    skipped = {"validation": 0, "test": 0}
    taken = 0
    for p in order:
        if taken == 45:
            break
        role = "validation" if taken < 20 else "test"
        if pair_key(p) in seen:
            skipped[role] += 1
            continue
        seen.add(pair_key(p))
        taken += 1
    assert result.skipped_validation == skipped["validation"]
    assert result.skipped_test == skipped["test"]
    assert result.skipped_validation + result.skipped_test > 0


def test_draw_raises_when_the_pool_runs_out():
    with pytest.raises(di.PoolExhausted, match="validation"):
        di.draw_family(list(range(10)), own_key, set(), 12, 5, seed=0)
    with pytest.raises(di.PoolExhausted, match="test"):
        di.draw_family(list(range(10)), pair_key, set(), 3, 4, seed=0)  # 5 keys only


# --------------------------------------------------------------------------------------
# positions after shuffle(seed=0), and the passage rule of SQuAD


def test_shuffled_rows_follow_the_numpy_permutation_of_seed_zero():
    perm = np.random.default_rng(0).permutation(50)
    assert di.shuffled_rows(50, [0, 7, 49]) == [
        int(perm[0]),
        int(perm[7]),
        int(perm[49]),
    ]


def test_shuffle_convention_agrees_with_datasets_shuffle():
    datasets = pytest.importorskip("datasets")
    texts = [f"t{i}" for i in range(80)]
    shuffled = datasets.Dataset.from_dict({"text": texts}).shuffle(seed=0)["text"]
    di.verify_shuffle_convention(texts, shuffled)  # does not raise


def test_shuffle_convention_check_fails_on_another_order():
    texts = [f"t{i}" for i in range(80)]
    with pytest.raises(di.ProvenanceError, match="shuffle"):
        di.verify_shuffle_convention(texts, texts[::-1])


def test_clean_positions_that_share_a_passage_with_a_touched_position_are_excluded():
    def passage(p: int) -> str:
        return f"passage {p // 3}"  # positions 9, 10, 11 share passage 3

    eligible, excluded = di.exclude_shared_with_touched(
        list(range(10, 30)), set(range(10)), passage
    )
    assert excluded == 2
    assert eligible == list(range(12, 30))


# --------------------------------------------------------------------------------------
# a small synthetic world: five evaluation families and three calibration sources


class FakeSource:
    """Stands in for the hub: in-memory tables, a fixed revision per repo, the numpy shuffle."""

    def __init__(self, tables: dict[tuple[str, str | None, str], dict[str, list]]):
        self.tables = tables

    def revision(self, repo: str) -> str:
        return f"rev-{repo}"

    def load(self, repo, config, split, columns):
        table = self.tables[(repo, config, split)]
        return {c: list(table[c]) for c in columns}

    def shuffled(self, repo, config, split, column):
        values = self.tables[(repo, config, split)][column]
        rows = np.random.default_rng(0).permutation(len(values))
        return [values[int(r)] for r in rows]


def synthetic_world() -> tuple[
    dict, FakeSource, tuple[di.FamilySpec, ...], tuple[di.CalibrationSource, ...]
]:
    tables: dict[tuple[str, str | None, str], dict[str, list]] = {}
    prov: dict = {"datasets": {}}

    # Summary: native rows. Rows 40 and 41 hold the same article.
    articles = [
        f"Article {i}: markets moved on day {i} with figure {i * 13}."
        for i in range(60)
    ]
    articles[41] = articles[40]
    tables[("news/cnn", "3.0.0", "test")] = {"article": articles}
    prov["datasets"]["news|test"] = prov_entry(60, list(range(20)))

    # Math: native rows.
    questions = [
        f"Problem {i}: Ann has {i} apples and buys {i * 3 + 1} more." for i in range(50)
    ]
    tables[("math/gsm", "main", "test")] = {"question": questions}
    prov["datasets"]["gsm|test"] = prov_entry(50, list(range(12)))

    # Code: four splits joined, ids are task_id.
    task_ids = [list(range(101, 109)), [51, 52, 53], list(range(11, 17)), [1, 2]]
    names = ("train", "validation", "test", "prompt")
    for split, ids in zip(names, task_ids, strict=True):
        tables[("code/mbpp", "full", split)] = {
            "task_id": ids,
            "text": [f"Task {t}: write a function number {t * 7}." for t in ids],
        }
    prov["datasets"]["mbpp|all"] = prov_entry(19, [0, 2, 3, 8, 9, 12, 13, 18])

    # Short QA: shuffled positions, three questions per passage.
    contexts = [
        f"Passage {r // 3} describes subject {r // 3 * 11}." for r in range(120)
    ]
    asked = [f"What is detail {r} of the subject?" for r in range(120)]
    tables[("qa/squad", None, "validation")] = {"context": contexts, "question": asked}
    prov["datasets"]["squad|validation"] = prov_entry(120, list(range(24)))

    # Classification: shuffled positions.
    texts = [f"Wire {i}: company {i} reports result {i * 5}." for i in range(50)]
    tables[("cls/ag", None, "test")] = {"text": texts}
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
            names,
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
            "qa",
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
            "cls",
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

    # Calibration: evol-like (all rows), gsm-like (clean ids), dolly-like (no-context filter, clean ids).
    tables[("cal/evol", None, "train")] = {
        "instruction": [f"Write code {i} that sorts {i * 9} items." for i in range(80)]
    }
    tables[("cal/gsm", "main", "train")] = {
        "question": [
            f"Train problem {i}: {i} birds and {i + 7} nests." for i in range(70)
        ]
    }
    prov["datasets"]["gsmtrain|train"] = prov_entry(70, list(range(0, 70, 5)))
    category = ["open_qa", "brainstorming", "classification"]
    dolly = {
        "instruction": [
            f"Dolly instruction {i}: tell me about thing {i * 17}." for i in range(90)
        ],
        "context": ["" if i % 3 else "some context" for i in range(90)],
        "category": [category[i % 3] for i in range(90)],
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
    return prov, FakeSource(tables), plan, calibration


def family(name: str) -> di.FamilySpec:
    return next(s for s in synthetic_world()[2] if s.name == name)


# --------------------------------------------------------------------------------------
# one evaluation family


def test_family_draw_has_the_sizes_and_the_pools_of_its_spec():
    prov, source, _, _ = synthetic_world()
    spec = family("summary")
    files, stats = di.draw_eval_family(spec, prov, source, seed=di.SEED)
    assert set(files) == {"design", "validation", "test"}
    assert files["design"]["ids"] == [0, 1, 2, 3, 4]
    assert files["validation"]["count"] == len(files["validation"]["ids"]) == 6
    assert files["test"]["count"] == len(files["test"]["ids"]) == 8
    drawn = files["validation"]["ids"] + files["test"]["ids"]
    assert all(20 <= i <= 59 for i in drawn)
    assert len(set(drawn)) == len(drawn)
    assert stats["pool"] == 40


def test_family_files_record_dataset_split_revision_convention_and_hashes():
    prov, source, _, _ = synthetic_world()
    files, _ = di.draw_eval_family(family("summary"), prov, source, seed=di.SEED)
    f = files["validation"]
    assert (f["family"], f["role"], f["seed"]) == ("summary", "validation", di.SEED)
    assert (f["dataset"], f["config"], f["split"]) == ("news/cnn", "3.0.0", "test")
    assert f["revision"] == "rev-news/cnn"
    assert "row" in f["id_convention"]
    articles = source.tables[("news/cnn", "3.0.0", "test")]["article"]
    assert [it["id"] for it in f["items"]] == f["ids"]
    assert all(it["sha256"] == di.text_sha256(articles[it["id"]]) for it in f["items"])


def test_family_draw_never_takes_the_same_article_twice():
    prov, source, _, _ = synthetic_world()
    for seed in range(
        40
    ):  # rows 40 and 41 hold one article: whichever is drawn first wins
        files, _ = di.draw_eval_family(family("summary"), prov, source, seed=seed)
        drawn = files["validation"]["ids"] + files["test"]["ids"]
        assert not {40, 41} <= set(drawn)


def test_family_design_must_lie_in_the_touched_ids():
    prov, source, _, _ = synthetic_world()
    spec = family("summary")
    bad = dataclasses.replace(spec, design=((15, 24),), design_size=10)
    with pytest.raises(di.ProvenanceError, match="design"):
        di.draw_eval_family(bad, prov, source, seed=di.SEED)


def test_family_pool_must_lie_in_the_clean_ids():
    prov, source, _, _ = synthetic_world()
    spec = family("summary")
    bad = dataclasses.replace(spec, pool=((10, 59),))
    with pytest.raises(di.ProvenanceError, match="pool"):
        di.draw_eval_family(bad, prov, source, seed=di.SEED)


def test_family_refuses_a_dataset_whose_size_differs_from_the_provenance():
    prov, source, _, _ = synthetic_world()
    source.tables[("news/cnn", "3.0.0", "test")]["article"].append("A new article.")
    with pytest.raises(di.ProvenanceError, match="rows"):
        di.draw_eval_family(family("summary"), prov, source, seed=di.SEED)


def test_shuffled_family_records_positions_and_native_rows():
    prov, source, _, _ = synthetic_world()
    files, _ = di.draw_eval_family(family("cls"), prov, source, seed=di.SEED)
    perm = np.random.default_rng(0).permutation(50)
    texts = source.tables[("cls/ag", None, "test")]["text"]
    assert "shuffle(seed=0)" in files["test"]["id_convention"]
    for it in files["test"]["items"]:
        assert it["native_row"] == int(perm[it["id"]])
        assert it["sha256"] == di.text_sha256(texts[it["native_row"]])
    assert all(10 <= i <= 49 for i in files["test"]["ids"])
    assert files["design"]["ids"] == [0, 1, 2, 3, 4]


def test_squad_like_family_excludes_passages_of_touched_positions_and_reports_the_count():
    prov, source, _, _ = synthetic_world()
    spec = family("qa")
    files, stats = di.draw_eval_family(spec, prov, source, seed=di.SEED)
    table = source.tables[("qa/squad", None, "validation")]
    perm = np.random.default_rng(0).permutation(120)
    passage = {p: di.text_sha256(table["context"][int(perm[p])]) for p in range(120)}
    touched_passages = {passage[p] for p in range(24)}
    pool = range(24, 120)
    expected_excluded = sum(1 for p in pool if passage[p] in touched_passages)
    assert 0 < expected_excluded < len(pool)
    assert stats["excluded_shared_passage_with_touched"] == expected_excluded
    assert stats["eligible"] == len(pool) - expected_excluded
    drawn = files["validation"]["ids"] + files["test"]["ids"]
    assert all(passage[p] not in touched_passages for p in drawn)
    assert len({passage[p] for p in drawn}) == len(drawn)  # one item per passage
    assert all(
        it["passage_sha256"] == passage[it["id"]] for it in files["test"]["items"]
    )


def test_squad_like_item_hash_covers_passage_and_question():
    prov, source, _, _ = synthetic_world()
    files, _ = di.draw_eval_family(family("qa"), prov, source, seed=di.SEED)
    table = source.tables[("qa/squad", None, "validation")]
    it = files["validation"]["items"][0]
    row = it["native_row"]
    assert it["sha256"] == di.text_sha256(
        table["context"][row] + " " + table["question"][row]
    )


def test_families_without_a_passage_column_report_no_passage_exclusion():
    prov, source, _, _ = synthetic_world()
    _, stats = di.draw_eval_family(family("summary"), prov, source, seed=di.SEED)
    assert "excluded_shared_passage_with_touched" not in stats
    assert set(stats["skipped_shared_passage_or_article"]) == {"validation", "test"}


def test_code_family_is_recorded_by_task_id_with_the_joined_position():
    prov, source, _, _ = synthetic_world()
    files, stats = di.draw_eval_family(family("code"), prov, source, seed=di.SEED)
    clean = provenance_clean(prov, "mbpp|all")
    joined = [
        t
        for s in ("train", "validation", "test", "prompt")
        for t in source.tables[("code/mbpp", "full", s)]["task_id"]
    ]
    for role in ("validation", "test"):
        for it in files[role]["items"]:
            assert it["id"] == joined[it["position"]]
            assert it["position"] in clean
    assert files["validation"]["split"] == "train+validation+test+prompt"
    assert "task_id" in files["validation"]["id_convention"]
    assert stats["pool"] == len(clean)


def test_code_design_is_the_first_touched_items_in_increasing_task_id():
    prov, source, _, _ = synthetic_world()
    files, stats = di.draw_eval_family(family("code"), prov, source, seed=di.SEED)
    touched = di.provenance_sets(prov, "mbpp|all").touched
    joined = [
        t
        for s in ("train", "validation", "test", "prompt")
        for t in source.tables[("code/mbpp", "full", s)]["task_id"]
    ]
    by_task_id = sorted(touched, key=lambda p: joined[p])
    design = files["design"]
    assert design["ids"] == [joined[p] for p in by_task_id[:4]] == [2, 12, 13, 51]
    assert [it["position"] for it in design["items"]] == by_task_id[:4]
    assert all(it["sha256"] for it in design["items"])
    assert (
        stats["design"]
        == "4 items, the first touched ones by increasing task_id (2-51)"
    )


def test_code_design_rule_needs_task_ids():
    prov, source, _, _ = synthetic_world()
    bad = dataclasses.replace(
        family("summary"), design=None, design_first_n_by_task_id=3
    )
    with pytest.raises(di.ProvenanceError, match="task_id"):
        di.draw_eval_family(bad, prov, source, seed=di.SEED)


def test_code_design_needs_enough_touched_items():
    prov, source, _, _ = synthetic_world()
    bad = dataclasses.replace(family("code"), design_first_n_by_task_id=9)
    with pytest.raises(di.ProvenanceError, match="touched"):
        di.draw_eval_family(bad, prov, source, seed=di.SEED)


def test_a_clean_code_item_with_the_text_of_a_design_item_is_skipped():
    prov, source, _, _ = synthetic_world()
    tables = source.tables
    joined_text = [
        t
        for s in ("train", "validation", "test", "prompt")
        for t in tables[("code/mbpp", "full", s)]["text"]
    ]
    clean = sorted(provenance_clean(prov, "mbpp|all"))
    victim = clean[0]
    # the design item of task_id 2 is joined position 18
    tables[("code/mbpp", "full", "train")]["text"][victim] = joined_text[18]
    for seed in range(30):
        files, _ = di.draw_eval_family(family("code"), prov, source, seed=seed)
        drawn = files["validation"]["ids"] + files["test"]["ids"]
        assert 101 + victim not in drawn  # train rows hold task_id 101 + position


def test_family_draw_stops_when_shuffle_convention_does_not_hold():
    prov, source, _, _ = synthetic_world()

    class WrongShuffle(FakeSource):
        def shuffled(self, repo, config, split, column):
            return list(self.tables[(repo, config, split)][column])  # unshuffled

    with pytest.raises(di.ProvenanceError, match="shuffle"):
        di.draw_eval_family(
            family("cls"), prov, WrongShuffle(source.tables), seed=di.SEED
        )


def provenance_clean(prov: dict, key: str) -> frozenset[int]:
    return di.provenance_sets(prov, key).clean


# --------------------------------------------------------------------------------------
# calibration draws


def test_calibration_draws_are_consecutive_slices_of_one_seeded_permutation_of_each_pool():
    prov, source, _, cal = synthetic_world()
    draws, _ = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4
    )
    clean_math = sorted(provenance_clean(prov, "gsmtrain|train"))
    for name, pool in (("code", list(range(80))), ("math", clean_math)):
        order = np.random.default_rng(di.SEED).permutation(len(pool))
        expected = [pool[int(i)] for i in order]
        for k, draw in enumerate(draws):
            block = next(b for b in draw["sources"] if b["name"] == name)
            assert block["ids"] == expected[k * 4 : (k + 1) * 4]


def test_calibration_has_five_draws_of_the_three_sources_in_protocol_order():
    prov, source, _, cal = synthetic_world()
    draws, _ = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4
    )
    assert [d["draw"] for d in draws] == [1, 2, 3, 4, 5]
    for d in draws:
        assert d["role"] == "calibration" and d["seed"] == di.SEED
        assert [b["name"] for b in d["sources"]] == ["code", "math", "general"]
        assert d["count"] == 12 and all(
            b["count"] == 4 == len(b["ids"]) for b in d["sources"]
        )


def test_calibration_draws_do_not_share_an_id_within_a_source():
    prov, source, _, cal = synthetic_world()
    draws, _ = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4
    )
    for k in range(3):
        ids = [i for d in draws for i in d["sources"][k]["ids"]]
        assert len(ids) == len(set(ids)) == 20


def test_calibration_math_and_general_draw_from_clean_ids_only():
    prov, source, _, cal = synthetic_world()
    draws, _ = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4
    )
    for k, key in ((1, "gsmtrain|train"), (2, "dolly|no-context")):
        clean = provenance_clean(prov, key)
        assert all(i in clean for d in draws for i in d["sources"][k]["ids"])


def test_calibration_general_ids_are_positions_in_the_no_context_filter():
    prov, source, _, cal = synthetic_world()
    draws, _ = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4
    )
    table = source.tables[("cal/dolly", None, "train")]
    no_context_rows = [r for r, c in enumerate(table["context"]) if c == ""]
    block = draws[0]["sources"][2]
    assert block["filter"] == "context == ''"
    for it in block["items"]:
        row = no_context_rows[it["id"]]
        assert it["row"] == row and table["context"][row] == ""
        assert it["sha256"] == di.text_sha256(table["instruction"][row])


def test_calibration_reports_the_category_counts_of_each_draw():
    prov, source, _, cal = synthetic_world()
    draws, _ = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4
    )
    table = source.tables[("cal/dolly", None, "train")]
    for d in draws:
        block = d["sources"][2]
        expected: dict[str, int] = {}
        for it in block["items"]:
            expected[table["category"][it["row"]]] = (
                expected.get(table["category"][it["row"]], 0) + 1
            )
        assert block["category_counts"] == dict(sorted(expected.items()))
        assert sum(block["category_counts"].values()) == 4
    assert "category_counts" not in draws[0]["sources"][0]


def test_calibration_all_rows_source_has_no_filter_and_records_the_revision():
    prov, source, _, cal = synthetic_world()
    draws, stats = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4
    )
    block = draws[0]["sources"][0]
    assert "filter" not in block and block["revision"] == "rev-cal/evol"
    assert (block["dataset"], block["config"], block["split"]) == (
        "cal/evol",
        None,
        "train",
    )
    assert stats["code"]["pool"] == 80


def test_calibration_refuses_a_filtered_size_that_differs_from_the_provenance():
    prov, source, _, cal = synthetic_world()
    source.tables[("cal/dolly", None, "train")]["context"][0] = (
        ""  # one more no-context row
    )
    with pytest.raises(di.ProvenanceError, match="rows"):
        di.draw_calibration(prov, source, cal, seed=di.SEED, n_draws=5, per_source=4)


def test_calibration_raises_when_a_pool_cannot_fill_every_draw():
    prov, source, _, cal = synthetic_world()
    with pytest.raises(di.PoolExhausted, match="math"):
        di.draw_calibration(
            prov, source, cal, seed=di.SEED, n_draws=5, per_source=12
        )  # 56 clean ids, 60 wanted


def test_calibration_is_deterministic():
    prov, source, _, cal = synthetic_world()
    a = di.draw_calibration(prov, source, cal, seed=di.SEED, n_draws=5, per_source=4)
    b = di.draw_calibration(prov, source, cal, seed=di.SEED, n_draws=5, per_source=4)
    assert a == b


# --------------------------------------------------------------------------------------
# writing the files and the manifest

LIBRARIES = {"python": "3.12.0", "numpy": "2.5.4", "datasets": "5.1.0"}


def run_draw(out: Path, **kwargs):
    prov, source, plan, cal = synthetic_world()
    options = {
        "n_draws": 5,
        "per_source": 4,
        "libraries": LIBRARIES,
        "provenance_sha256": "p" * 64,
    }
    options.update(kwargs)
    return di.draw_all(prov, source, out, plan, cal, **options)


def expected_names() -> set[str]:
    names = {"MANIFEST.json"}
    for fam in ("summary", "math", "qa", "cls"):
        names |= {f"{fam}.{role}.json" for role in ("design", "validation", "test")}
    names |= {"code.design.json", "code.validation.json", "code.test.json"}
    names |= {f"calibration.D{k}.json" for k in range(1, 6)}
    return names


def test_draw_all_writes_one_file_per_family_role_and_calibration_draw(tmp_path):
    run_draw(tmp_path / "items")
    assert {p.name for p in (tmp_path / "items").iterdir()} == expected_names()


def test_two_runs_give_byte_identical_files(tmp_path):
    run_draw(tmp_path / "a")
    run_draw(tmp_path / "b")
    for name in expected_names():
        assert (tmp_path / "a" / name).read_bytes() == (
            tmp_path / "b" / name
        ).read_bytes(), name


def test_files_are_utf8_json_ending_with_a_newline(tmp_path):
    run_draw(tmp_path)
    raw = (tmp_path / "math.test.json").read_bytes()
    assert raw.endswith(b"\n")
    assert json.loads(raw)["role"] == "test"


def test_manifest_records_counts_seed_libraries_revisions_and_exclusions(tmp_path):
    manifest = run_draw(tmp_path)
    on_disk = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert on_disk == manifest
    assert manifest["seed"] == di.SEED
    assert manifest["libraries"] == LIBRARIES
    assert manifest["provenance_sha256"] == "p" * 64
    assert manifest["counts"]["summary.validation"] == 6
    assert manifest["counts"]["qa.test"] == 6
    assert manifest["counts"]["calibration.D3"] == 12
    assert manifest["counts"]["code.design"] == 4
    assert manifest["datasets"]["qa/squad"]["revision"] == "rev-qa/squad"
    assert manifest["datasets"]["code/mbpp"]["splits"] == [
        "train",
        "validation",
        "test",
        "prompt",
    ]
    assert manifest["exclusions"]["qa"]["excluded_shared_passage_with_touched"] > 0
    assert manifest["exclusions"]["summary"][
        "skipped_shared_passage_or_article"
    ].keys() == {"validation", "test"}
    assert manifest["exclusions"]["code"]["design"].startswith("4 items")
    assert manifest["calibration"]["code"]["pool"] == 80


def test_manifest_lists_every_item_file_with_its_sha256(tmp_path):
    manifest = run_draw(tmp_path)
    assert set(manifest["files"]) == expected_names() - {"MANIFEST.json"}
    for name, digest in manifest["files"].items():
        assert digest == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()


def test_draw_all_records_the_library_versions_it_runs_with_by_default(tmp_path):
    prov, source, plan, cal = synthetic_world()
    manifest = di.draw_all(prov, source, tmp_path, plan, cal, n_draws=5, per_source=4)
    assert manifest["libraries"]["python"].startswith("3.")
    assert manifest["libraries"]["numpy"] == np.__version__


def test_draw_all_refuses_to_overwrite_a_file_that_differs_and_writes_nothing(tmp_path):
    out = tmp_path / "items"
    out.mkdir()
    (out / "summary.test.json").write_text("{}\n")
    with pytest.raises(di.WouldOverwrite, match="summary.test.json"):
        run_draw(out)
    assert [p.name for p in out.iterdir()] == ["summary.test.json"]


def test_draw_all_accepts_files_that_are_identical_to_what_it_would_write(tmp_path):
    run_draw(tmp_path)
    run_draw(tmp_path)  # same bytes: no error


def test_draw_all_overwrites_with_force(tmp_path):
    (tmp_path / "summary.test.json").write_text("{}\n")
    run_draw(tmp_path, force=True)
    assert json.loads((tmp_path / "summary.test.json").read_text())["role"] == "test"


# --------------------------------------------------------------------------------------
# invariant I5: no item id and no normalized text hash in two roles


def edit_file(path: Path, change, refresh_manifest: bool = True) -> None:
    """Change one item file. The manifest hash is refreshed, so that only the invariant under test can fail."""
    content = json.loads(path.read_text())
    change(content)
    path.write_text(json.dumps(content, indent=2) + "\n")
    if refresh_manifest:
        manifest_path = path.parent / "MANIFEST.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["counts"][path.name.removesuffix(".json")] = content.get("count")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def fresh_draw(tmp_path: Path) -> Path:
    run_draw(tmp_path)
    return tmp_path


def test_check_passes_on_a_fresh_draw(tmp_path):
    result = di.check_items(fresh_draw(tmp_path))
    assert result.violations == []
    assert result.ok
    assert result.files == len(expected_names()) - 1
    assert result.items > 100


def test_check_fails_when_an_item_id_is_in_two_roles(tmp_path):
    out = fresh_draw(tmp_path)
    taken = json.loads((out / "math.validation.json").read_text())["items"][0]

    def put_in_test(content):
        content["items"][0] = {
            "id": taken["id"],
            "sha256": "f" * 64,
        }  # same id, other text
        content["ids"][0] = taken["id"]

    edit_file(out / "math.test.json", put_in_test)
    violations = di.check_items(out).violations
    assert len(violations) == 1
    assert violations[0].startswith("I5: id ")
    assert "validation" in violations[0] and "test" in violations[0]


def test_check_fails_when_a_text_hash_is_in_two_roles(tmp_path):
    out = fresh_draw(tmp_path)
    digest = json.loads((out / "summary.design.json").read_text())["items"][0]["sha256"]
    edit_file(out / "summary.test.json", lambda c: c["items"][0].update(sha256=digest))
    result = di.check_items(out)
    assert any(
        "I5" in v and "text hash" in v and "design" in v and "test" in v
        for v in result.violations
    )


def test_check_fails_when_a_calibration_prompt_is_an_evaluation_item(tmp_path):
    out = fresh_draw(tmp_path)
    digest = json.loads((out / "math.test.json").read_text())["items"][0]["sha256"]
    edit_file(
        out / "calibration.D2.json",
        lambda c: c["sources"][1]["items"][0].update(sha256=digest),
    )
    result = di.check_items(out)
    assert any(
        "I5" in v and "calibration" in v and "test" in v for v in result.violations
    )


def test_check_does_not_confuse_equal_ids_of_two_datasets(tmp_path):
    out = fresh_draw(tmp_path)
    summary_ids = [
        i
        for role in ("validation", "test")
        for i in json.loads((out / f"summary.{role}.json").read_text())["ids"]
    ]
    math_ids = {
        i
        for role in ("design", "validation", "test")
        for i in json.loads((out / f"math.{role}.json").read_text())["ids"]
    }
    shared = next(i for i in summary_ids if i not in math_ids)

    def renumber(content):
        content["items"][0]["id"] = shared
        content["ids"][0] = shared

    edit_file(
        out / "math.test.json", renumber
    )  # the id of a CNN row, in the GSM8K test file
    assert di.check_items(out).violations == []


def test_check_fails_when_two_calibration_draws_share_an_id(tmp_path):
    out = fresh_draw(tmp_path)
    first = json.loads((out / "calibration.D1.json").read_text())["sources"][0][
        "items"
    ][0]

    def copy_in(content):
        content["sources"][0]["items"][1] = dict(first)
        content["sources"][0]["ids"][1] = first["id"]

    edit_file(out / "calibration.D2.json", copy_in)
    result = di.check_items(out)
    assert any(
        "calibration draws" in v and "D1" in v and "D2" in v for v in result.violations
    )


def test_check_reports_a_text_in_two_calibration_draws_as_a_note_not_a_violation(
    tmp_path,
):
    out = fresh_draw(tmp_path)
    digest = json.loads((out / "calibration.D1.json").read_text())["sources"][0][
        "items"
    ][0]["sha256"]
    edit_file(
        out / "calibration.D2.json",
        lambda c: c["sources"][0]["items"][1].update(sha256=digest),
    )
    result = di.check_items(out)
    assert result.violations == []
    assert any("more than one calibration draw" in n for n in result.notes)


def test_check_fails_when_validation_and_test_share_a_passage(tmp_path):
    out = fresh_draw(tmp_path)
    passage = json.loads((out / "qa.validation.json").read_text())["items"][0][
        "passage_sha256"
    ]
    edit_file(
        out / "qa.test.json", lambda c: c["items"][0].update(passage_sha256=passage)
    )
    result = di.check_items(out)
    assert any(
        "passage" in v and "validation" in v and "test" in v for v in result.violations
    )


def test_check_fails_when_a_file_repeats_an_id(tmp_path):
    out = fresh_draw(tmp_path)

    def repeat(content):
        content["items"][1] = dict(content["items"][0])
        content["ids"][1] = content["ids"][0]

    edit_file(out / "cls.validation.json", repeat)
    assert any("repeats" in v for v in di.check_items(out).violations)


def test_check_fails_when_count_ids_and_items_disagree(tmp_path):
    out = fresh_draw(tmp_path)
    edit_file(out / "cls.test.json", lambda c: c.update(count=c["count"] + 1))
    edit_file(out / "cls.validation.json", lambda c: c["ids"].reverse())
    violations = di.check_items(out).violations
    assert any("cls.test.json" in v and "count" in v for v in violations)
    assert any("cls.validation.json" in v and "ids" in v for v in violations)


def test_check_fails_when_a_file_no_longer_matches_the_manifest(tmp_path):
    out = fresh_draw(tmp_path)
    edit_file(
        out / "code.test.json",
        lambda c: c.update(split="other"),
        refresh_manifest=False,
    )
    assert any(
        "MANIFEST" in v and "code.test.json" in v
        for v in di.check_items(out).violations
    )


def test_check_fails_without_a_manifest_or_without_item_files(tmp_path):
    out = fresh_draw(tmp_path)
    (out / "MANIFEST.json").unlink()
    assert any("MANIFEST" in v for v in di.check_items(out).violations)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert any("no item files" in v for v in di.check_items(empty).violations)


# --------------------------------------------------------------------------------------
# command line


def write_provenance(path: Path, prov: dict) -> Path:
    path.write_text(json.dumps(prov))
    return path


def test_main_draws_into_the_items_folder_and_checks_the_result(tmp_path, capsys):
    prov, source, plan, cal = synthetic_world()
    provenance = write_provenance(tmp_path / "prov.json", prov)
    code = di.main(
        ["--provenance", str(provenance), "--items", str(tmp_path / "items")],
        source=source,
        plan=plan,
        calibration=cal,
        touched_sources=(),
        n_draws=5,
        per_source=4,
    )
    out = capsys.readouterr().out
    assert code == 0
    assert {p.name for p in (tmp_path / "items").iterdir()} == expected_names()
    manifest = json.loads((tmp_path / "items" / "MANIFEST.json").read_text())
    assert (
        manifest["provenance_sha256"]
        == hashlib.sha256(provenance.read_bytes()).hexdigest()
    )
    assert "I5 holds" in out


def test_main_check_returns_zero_on_a_good_folder_and_one_on_a_bad_one(
    tmp_path, capsys
):
    out = fresh_draw(tmp_path / "items")
    assert di.main(["--check", "--items", str(out)]) == 0
    assert "I5 holds" in capsys.readouterr().out
    digest = json.loads((out / "summary.design.json").read_text())["items"][0]["sha256"]
    edit_file(out / "summary.test.json", lambda c: c["items"][0].update(sha256=digest))
    assert di.main(["--check", "--items", str(out)]) == 1
    assert "I5" in capsys.readouterr().out


def test_main_reports_a_refused_overwrite_as_an_error(tmp_path, capsys):
    prov, source, plan, cal = synthetic_world()
    provenance = write_provenance(tmp_path / "prov.json", prov)
    items = tmp_path / "items"
    items.mkdir()
    (items / "math.test.json").write_text("{}\n")
    code = di.main(
        ["--provenance", str(provenance), "--items", str(items)],
        source=source,
        plan=plan,
        calibration=cal,
        touched_sources=(),
        n_draws=5,
        per_source=4,
    )
    assert code == 2
    assert "math.test.json" in capsys.readouterr().err


def test_default_folders_come_from_the_location_of_the_script():
    root = Path(di.__file__).resolve().parents[2] / "measurements"
    assert di.REPO_ROOT == root
    args = di.build_parser().parse_args([])
    assert args.items == root / "items"
    assert args.provenance == root / "notes" / "item-provenance.json"


# --------------------------------------------------------------------------------------
# the plan is the table of the protocol


PROTOCOL = Path(__file__).resolve().parents[3] / "PROTOCOL.md"
FAMILY_ROWS = {
    "Summary": "summary",
    "Math": "math",
    "Code": "code",
    "Short QA": "short_qa",
    "Classification": "classification",
}


def protocol_rows() -> dict[str, list[str]]:
    rows = {}
    for line in PROTOCOL.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and cells[0] in FAMILY_ROWS and len(cells) == 8:
            rows[FAMILY_ROWS[cells[0]]] = cells
    return rows


def span(cell: str) -> tuple[int, int] | None:
    m = re.search(r"(\d+)-(\d+)", cell)
    return (int(m.group(1)), int(m.group(2))) if m else None


def test_plan_has_the_five_families_of_the_protocol_in_table_order():
    assert [s.name for s in di.PLAN] == list(FAMILY_ROWS.values())
    assert set(protocol_rows()) == set(FAMILY_ROWS.values())


@pytest.mark.parametrize("spec", di.PLAN, ids=lambda s: s.name)
def test_plan_sizes_ranges_and_datasets_equal_the_protocol_table(spec):
    cells = protocol_rows()[spec.name]
    dataset_cell, design, validation, test, pool = (
        cells[1],
        cells[4],
        cells[5],
        cells[6],
        cells[7],
    )
    assert spec.repo in dataset_cell
    if spec.config:
        assert spec.config in dataset_cell
    assert spec.n_validation == int(validation)
    assert spec.n_test == int(test)
    if span(design):
        assert spec.design == (span(design),)
        assert spec.design_size == span(design)[1] - span(design)[0] + 1
    else:
        # A0.11: the first 50 touched MBPP items in increasing task_id
        assert spec.design is None
        assert spec.design_size == int(re.match(r"(\d+) touched ids", design).group(1))
        assert spec.design_first_n_by_task_id == spec.design_size == 50
    if span(pool):
        assert spec.pool == (span(pool),)
    else:
        assert spec.pool is None and re.match(r"474 clean ids", pool)


def test_seed_and_calibration_sizes_equal_the_protocol():
    text = PROTOCOL.read_text()
    assert f"seed {di.SEED}" in text and di.SEED == 20261119
    assert di.N_DRAWS == 5 and di.PER_SOURCE == 128
    assert di.PER_SOURCE * len(di.CALIBRATION) == 384
    assert "Each draw: 384 prompts (128 per source)" in text


def test_calibration_sources_are_the_three_of_the_protocol_with_the_right_id_spaces():
    assert [s.repo for s in di.CALIBRATION] == [
        "theblackcat102/evol-codealpaca-v1",
        "openai/gsm8k",
        "databricks/databricks-dolly-15k",
    ]
    assert [s.split for s in di.CALIBRATION] == ["train", "train", "train"]
    assert di.CALIBRATION[0].prov_key is None  # all rows
    assert di.CALIBRATION[1].prov_key == "openai/gsm8k:main|train"
    assert (
        di.CALIBRATION[2].prov_key == "databricks/databricks-dolly-15k|train#no-context"
    )  # not the 4-categories space
    assert di.CALIBRATION[2].keep_where == ("context", "")


REAL_PROVENANCE = Path(__file__).resolve().parents[2] / "notes" / "item-provenance.json"


@pytest.mark.skipif(
    not REAL_PROVENANCE.exists(), reason="notes/item-provenance.json not present"
)
def test_plan_agrees_with_the_real_provenance_file():
    prov = json.loads(REAL_PROVENANCE.read_text())
    for spec in di.PLAN:
        sets = di.provenance_sets(prov, spec.prov_key)
        pool = sorted(sets.clean) if spec.pool is None else sorted(ip.expand(spec.pool))
        assert set(pool) <= sets.clean, spec.name
        if spec.design:
            assert set(ip.expand(spec.design)) <= sets.touched, spec.name
    assert len(di.provenance_sets(prov, di.PLAN[2].prov_key).clean) == 474
    assert len(di.provenance_sets(prov, di.CALIBRATION[1].prov_key).clean) == 5393
    assert len(di.provenance_sets(prov, di.CALIBRATION[2].prov_key).clean) == 8964


# --------------------------------------------------------------------------------------
# hygiene


SCRIPT = Path(di.__file__)


def test_script_has_no_hard_coded_user_path():
    assert "/Users/" not in SCRIPT.read_text()


def test_script_declares_its_dependencies_inline_and_pinned():
    import tomllib

    block = re.search(
        r"(?m)^# /// script$\n((?:^#(?: .*)?$\n)+?)^# ///$", SCRIPT.read_text()
    )
    assert block, "no PEP 723 block"
    meta = tomllib.loads(
        "".join(
            line[2:] if line.startswith("# ") else line[1:]
            for line in block.group(1).splitlines(True)
        )
    )
    assert (
        meta["requires-python"] == ">=3.12,<3.13"
    )  # Python 3.12, so that `uv run` gives the same manifest
    assert sorted(meta["dependencies"]) == ["datasets==5.1.0", "numpy==2.5.4"]


# --------------------------------------------------------------------------------------
# A0.11: a touched text is a touched item


DOLLY_FOUR = (
    "open_qa",
    "brainstorming",
)  # stands in for the four categories of the router-log filter


def synthetic_touched_sources() -> tuple[di.TouchedSource, ...]:
    return (
        di.TouchedSource(
            "news", "news/cnn", "3.0.0", ("test",), "news|test", "native", ("article",)
        ),
        di.TouchedSource(
            "squad",
            "qa/squad",
            None,
            ("validation",),
            "squad|validation",
            "shuffle",
            ("context", "question"),
        ),
        di.TouchedSource(
            "dolly_no_context",
            "cal/dolly",
            None,
            ("train",),
            "dolly|no-context",
            "native",
            ("instruction",),
            where=(("context", ("",)),),
        ),
        di.TouchedSource(
            "dolly_router_log",
            "cal/dolly",
            None,
            ("train",),
            "dolly|router-log",
            "native",
            ("instruction",),
            where=(("context", ("",)), ("category", DOLLY_FOUR)),
        ),
    )


def world_with_touched():
    """The synthetic world, plus the router-log id space of Dolly (positions 0, 5 and 9 touched)."""
    prov, source, plan, cal = synthetic_world()
    dolly = source.tables[("cal/dolly", None, "train")]
    four = [
        r
        for r, (c, k) in enumerate(
            zip(dolly["context"], dolly["category"], strict=True)
        )
        if c == "" and k in DOLLY_FOUR
    ]
    prov["datasets"]["dolly|router-log"] = prov_entry(len(four), [0, 5, 9])
    return prov, source, plan, cal, synthetic_touched_sources(), four


def touched_of(*texts: str, **named: list[str]) -> di.TouchedTexts:
    by_source = (
        {"earlier": frozenset(di.text_sha256(t) for t in texts)} if texts else {}
    )
    by_source.update(
        {k: frozenset(di.text_sha256(t) for t in v) for k, v in named.items()}
    )
    return di.TouchedTexts(by_source)


def test_touched_texts_hold_the_texts_of_the_touched_ids_of_each_source():
    prov, source, _, _, sources, four = world_with_touched()
    touched = di.touched_texts(prov, source, sources)
    articles = source.tables[("news/cnn", "3.0.0", "test")]["article"]
    assert touched.by_source["news"] == {di.text_sha256(articles[i]) for i in range(20)}

    qa = source.tables[("qa/squad", None, "validation")]
    perm = np.random.default_rng(0).permutation(120)
    expected = {
        di.text_sha256(qa["context"][int(perm[p])] + " " + qa["question"][int(perm[p])])
        for p in range(24)
    }
    assert touched.by_source["squad"] == expected

    dolly = source.tables[("cal/dolly", None, "train")]
    no_context = [r for r, c in enumerate(dolly["context"]) if c == ""]
    assert touched.by_source["dolly_no_context"] == {
        di.text_sha256(dolly["instruction"][no_context[p]])
        for p in range(0, len(no_context), 6)
    }
    assert touched.by_source["dolly_router_log"] == {
        di.text_sha256(dolly["instruction"][four[p]]) for p in (0, 5, 9)
    }


def test_touched_texts_union_is_the_union_of_the_sources():
    touched = touched_of("alpha beta", other=["beta gamma"])
    assert touched.union == {di.text_sha256("alpha beta"), di.text_sha256("beta gamma")}


def test_touched_texts_refuse_a_dataset_whose_size_differs_from_the_provenance():
    prov, source, _, _, sources, _ = world_with_touched()
    source.tables[("news/cnn", "3.0.0", "test")]["article"].append("A new article.")
    with pytest.raises(di.ProvenanceError, match="rows"):
        di.touched_texts(prov, source, sources)


def test_touched_texts_stop_when_the_shuffle_convention_does_not_hold():
    prov, source, _, _, sources, _ = world_with_touched()

    class WrongShuffle(FakeSource):
        def shuffled(self, repo, config, split, column):
            return list(self.tables[(repo, config, split)][column])

    with pytest.raises(di.ProvenanceError, match="shuffle"):
        di.touched_texts(prov, WrongShuffle(source.tables), sources)


def test_an_item_with_a_touched_text_leaves_the_pool_before_the_draw():
    prov, source, _, _ = synthetic_world()
    articles = source.tables[("news/cnn", "3.0.0", "test")]["article"]
    touched = touched_of(articles[30], articles[31])  # two clean rows of the pool
    files, stats = di.draw_eval_family(
        family("summary"), prov, source, seed=di.SEED, touched=touched
    )
    assert stats["pool"] == 40
    assert stats["removed_touched_text"] == 2
    assert stats["eligible"] == 38

    def digest(p: int) -> str:
        return di.text_sha256(articles[p])

    expected = di.draw_family(
        [p for p in range(20, 60) if p not in (30, 31)],
        digest,
        {digest(p) for p in range(5)},
        6,
        8,
        di.SEED,
    )
    assert files["validation"]["ids"] == expected.validation
    assert files["test"]["ids"] == expected.test


def test_a_touched_text_removes_the_item_whatever_the_source_it_came_from():
    prov, source, _, _ = synthetic_world()
    articles = source.tables[("news/cnn", "3.0.0", "test")]["article"]
    for seed in range(20):
        files, _ = di.draw_eval_family(
            family("summary"),
            prov,
            source,
            seed=seed,
            touched=touched_of(other=[articles[p] for p in range(20, 35)]),
        )
        assert all(i >= 35 for i in files["validation"]["ids"] + files["test"]["ids"])


def test_removed_counts_are_unique_items_and_listed_for_every_source():
    prov, source, _, _ = synthetic_world()
    articles = source.tables[("news/cnn", "3.0.0", "test")]["article"]
    touched = di.TouchedTexts(
        {
            "a": frozenset({di.text_sha256(articles[30])}),
            "b": frozenset(
                {di.text_sha256(articles[30]), di.text_sha256(articles[31])}
            ),
            "c": frozenset(),
        }
    )
    _, stats = di.draw_eval_family(
        family("summary"), prov, source, seed=di.SEED, touched=touched
    )
    assert stats["removed_touched_text"] == 2
    assert stats["removed_by_source"] == {"a": 1, "b": 2, "c": 0}


def test_without_touched_texts_nothing_is_removed():
    prov, source, _, _ = synthetic_world()
    a, stats = di.draw_eval_family(family("summary"), prov, source, seed=di.SEED)
    b, _ = di.draw_eval_family(
        family("summary"), prov, source, seed=di.SEED, touched=touched_of()
    )
    assert stats["removed_touched_text"] == 0 and stats["removed_by_source"] == {}
    assert a == b


def test_touched_text_removal_comes_before_the_passage_rule_of_squad():
    prov, source, _, _ = synthetic_world()
    qa = source.tables[("qa/squad", None, "validation")]
    perm = np.random.default_rng(0).permutation(120)

    def text(p: int) -> str:
        return qa["context"][int(perm[p])] + " " + qa["question"][int(perm[p])]

    def passage(p: int) -> str:
        return di.text_sha256(qa["context"][int(perm[p])])

    touched_passages = {passage(p) for p in range(24)}
    victim = next(p for p in range(24, 120) if passage(p) not in touched_passages)
    _, stats = di.draw_eval_family(
        family("qa"), prov, source, seed=di.SEED, touched=touched_of(text(victim))
    )
    rest = [p for p in range(24, 120) if p != victim]
    excluded = sum(1 for p in rest if passage(p) in touched_passages)
    assert stats["removed_touched_text"] == 1
    assert stats["excluded_shared_passage_with_touched"] == excluded
    assert stats["eligible"] == len(rest) - excluded


def test_calibration_rows_with_a_touched_text_leave_the_pool():
    prov, source, _, cal = synthetic_world()
    evol = source.tables[("cal/evol", None, "train")]["instruction"]
    touched = touched_of(mbpp=[evol[5]], humaneval=[evol[6]])
    draws, stats = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4, touched=touched
    )
    assert stats["code"]["pool"] == 80
    assert stats["code"]["removed_touched_text"] == 2
    assert stats["code"]["removed_by_source"] == {"mbpp": 1, "humaneval": 1}
    assert stats["code"]["eligible"] == 78
    pool = [i for i in range(80) if i not in (5, 6)]
    order = np.random.default_rng(di.SEED).permutation(len(pool))
    expected = [pool[int(i)] for i in order]
    for k, draw in enumerate(draws):
        assert draw["sources"][0]["ids"] == expected[k * 4 : (k + 1) * 4]


def test_calibration_removal_covers_gsm8k_train_and_dolly_ids_of_the_pool():
    prov, source, _, cal = synthetic_world()
    gsm = source.tables[("cal/gsm", "main", "train")]["question"]
    dolly = source.tables[("cal/dolly", None, "train")]
    no_context = [r for r, c in enumerate(dolly["context"]) if c == ""]
    clean_dolly = sorted(provenance_clean(prov, "dolly|no-context"))
    clean_math = sorted(provenance_clean(prov, "gsmtrain|train"))
    touched = touched_of(
        gsm[clean_math[0]], dolly["instruction"][no_context[clean_dolly[0]]]
    )
    draws, stats = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4, touched=touched
    )
    assert stats["math"]["removed_touched_text"] == 1
    assert stats["general"]["removed_touched_text"] == 1
    assert stats["code"]["removed_touched_text"] == 0
    assert all(clean_math[0] not in d["sources"][1]["ids"] for d in draws)
    assert all(clean_dolly[0] not in d["sources"][2]["ids"] for d in draws)


def test_calibration_pool_must_still_fill_every_draw_after_the_removal():
    prov, source, _, cal = synthetic_world()
    evol = source.tables[("cal/evol", None, "train")]["instruction"]
    touched = touched_of(*evol[:70])  # 10 rows left, 20 wanted
    with pytest.raises(di.PoolExhausted, match="code"):
        di.draw_calibration(
            prov, source, cal, seed=di.SEED, n_draws=5, per_source=4, touched=touched
        )


def test_draw_all_records_touched_text_sources_and_removed_counts(tmp_path):
    prov, source, plan, cal, sources, four = world_with_touched()
    tables = source.tables
    articles = tables[("news/cnn", "3.0.0", "test")]["article"]
    articles[30] = articles[3]  # a clean row with the text of a touched row
    dolly = tables[("cal/dolly", None, "train")]
    no_context = [r for r, c in enumerate(dolly["context"]) if c == ""]
    clean_dolly = sorted(provenance_clean(prov, "dolly|no-context"))
    # a clean no-context row with the text of the router-log prompt at position 5 of the other id space
    dolly["instruction"][no_context[clean_dolly[0]]] = dolly["instruction"][four[5]]
    manifest = di.draw_all(
        prov,
        source,
        tmp_path,
        plan,
        cal,
        n_draws=5,
        per_source=4,
        libraries=LIBRARIES,
        touched_sources=sources,
    )
    assert manifest["exclusions"]["summary"]["removed_touched_text"] == 1
    assert manifest["exclusions"]["summary"]["removed_by_source"]["news"] == 1
    router_log_texts = {dolly["instruction"][four[p]] for p in (0, 5, 9)}
    expected = sum(
        1
        for q in clean_dolly
        if dolly["instruction"][no_context[q]] in router_log_texts
    )
    assert (
        expected >= 1
    )  # the edited row, and the router-log row itself where it is clean in this id space
    assert manifest["calibration"]["general"]["removed_touched_text"] == expected
    by_source = manifest["calibration"]["general"]["removed_by_source"]
    assert by_source["dolly_router_log"] == expected
    news = manifest["touched_text_sources"]["news"]
    assert news["dataset"] == "news/cnn" and news["splits"] == ["test"]
    assert news["revision"] == "rev-news/cnn"
    assert news["touched_items"] == 20 and news["distinct_texts"] == 20
    assert set(manifest["touched_text_sources"]) == {s.name for s in sources}
    assert di.check_items(tmp_path).ok


def test_main_prints_the_removed_count_of_every_pool(tmp_path, capsys):
    prov, source, plan, cal, sources, _ = world_with_touched()
    articles = source.tables[("news/cnn", "3.0.0", "test")]["article"]
    articles[30] = articles[3]
    provenance = write_provenance(tmp_path / "prov.json", prov)
    code = di.main(
        ["--provenance", str(provenance), "--items", str(tmp_path / "items")],
        source=source,
        plan=plan,
        calibration=cal,
        touched_sources=sources,
        n_draws=5,
        per_source=4,
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "removed as touched text" in out
    for pool in (
        "summary",
        "math",
        "code",
        "qa",
        "cls",
        "calibration.code",
        "calibration.math",
        "calibration.general",
    ):
        assert re.search(rf"^\s+{re.escape(pool)}\s+\d+\s*$", out, re.MULTILINE), pool
    assert re.search(r"^\s+summary\s+1\s*$", out, re.MULTILINE)


def test_touched_sources_cover_the_pools_of_the_protocol_both_dolly_id_spaces_mbpp_and_humaneval():
    keys = {s.prov_key for s in di.TOUCHED}
    for key in (
        ip.CNN_TEST,
        ip.GSM8K_TEST,
        ip.GSM8K_TRAIN,
        ip.SQUAD_VAL,
        ip.AG_TEST,
        ip.MBPP_ALL,
        ip.HUMANEVAL_TEST,
        ip.DOLLY_DISTILL,
        ip.DOLLY_ROUTERLOG,
    ):
        assert key in keys, key
    router_log = next(s for s in di.TOUCHED if s.prov_key == ip.DOLLY_ROUTERLOG)
    assert dict(router_log.where)["category"] == (
        "open_qa",
        "creative_writing",
        "brainstorming",
        "general_qa",
    )
    assert dict(router_log.where)["context"] == ("",)
    assert len({s.name for s in di.TOUCHED}) == len(di.TOUCHED)


@pytest.mark.skipif(
    not REAL_PROVENANCE.exists(), reason="notes/item-provenance.json not present"
)
def test_every_touched_source_is_in_the_real_provenance_file():
    prov = json.loads(REAL_PROVENANCE.read_text())
    for source in di.TOUCHED:
        sets = di.provenance_sets(prov, source.prov_key)
        assert sets.touched, source.name


def test_touched_texts_refuse_a_shuffled_id_space_with_a_filter():
    prov, source, _, _, _, _ = world_with_touched()
    bad = di.TouchedSource(
        "bad",
        "cal/dolly",
        None,
        ("train",),
        "dolly|no-context",
        "shuffle",
        ("instruction",),
        where=(("context", ("",)),),
    )
    with pytest.raises(di.ProvenanceError, match="not supported"):
        di.touched_texts(prov, source, (bad,))


# --------------------------------------------------------------------------------------
# A0.12: replacements. An item that the leakage audit removes is replaced by the next accepted item of the same
# seeded walk. No other id changes.


def test_the_table_loader_is_public_and_joins_the_splits_in_order():
    _, source, plan, _ = synthetic_world()
    spec = next(s for s in plan if s.name == "code")
    table = di.load_table(source, spec, ["task_id", "text"])
    assert table["task_id"] == [
        101,
        102,
        103,
        104,
        105,
        106,
        107,
        108,
        51,
        52,
        53,
    ] + list(range(11, 17)) + [1, 2]
    assert not hasattr(di, "_load_table")


def rep(family: str, role: str, removed: int, **kwargs) -> di.Replacement:
    reason = {"rule": "PROTOCOL.md A0.12", "pairs": []}
    return di.Replacement(family, role, removed, reason=reason, **kwargs)


def summary_walk(extra: int) -> list[int]:
    """The accepted items of the summary walk, by an independent use of `accepted_sequence`."""
    _, source, _, _ = synthetic_world()
    articles = source.tables[("news/cnn", "3.0.0", "test")]["article"]

    def key(p: int) -> str:
        return di.text_sha256(articles[p])

    design = {key(p) for p in range(5)}
    walk = di.accepted_sequence(list(range(20, 60)), key, design, di.SEED)
    return [item for item, _ in itertools.islice(walk, 14 + extra)]


def test_draw_family_continues_the_walk_into_spare_items_without_changing_the_draw():
    pool = list(range(100))
    base = di.draw_family(pool, own_key, set(), n_validation=10, n_test=20, seed=5)
    more = di.draw_family(
        pool, own_key, set(), n_validation=10, n_test=20, seed=5, spare=3
    )
    assert (more.validation, more.test) == (base.validation, base.test)
    order = np.random.default_rng(5).permutation(100)
    assert more.spare == [int(i) for i in order[30:33]]
    assert base.spare == []


def test_draw_family_spare_items_obey_the_key_rule_too():
    pool = list(range(60))
    more = di.draw_family(
        pool, pair_key, {"k0"}, n_validation=5, n_test=5, seed=3, spare=6
    )
    chosen = more.validation + more.test + more.spare
    assert len({pair_key(p) for p in chosen}) == len(chosen)
    assert "k0" not in {pair_key(p) for p in chosen}


def test_draw_family_raises_when_the_spare_items_run_out():
    with pytest.raises(di.PoolExhausted):
        di.draw_family(list(range(12)), own_key, set(), 5, 5, seed=1, spare=4)


def test_a_replaced_validation_item_gives_its_slot_to_the_next_accepted_item():
    prov, source, _, _ = synthetic_world()
    spec = family("summary")
    base, _ = di.draw_eval_family(spec, prov, source, seed=di.SEED)
    victim = base["validation"]["ids"][2]
    files, stats = di.draw_eval_family(
        spec,
        prov,
        source,
        seed=di.SEED,
        replacements=[rep("summary", "validation", victim)],
    )
    new = summary_walk(1)[14]
    expected = list(base["validation"]["ids"])
    expected[2] = new
    assert files["validation"]["ids"] == expected
    assert files["test"] == base["test"] and files["design"] == base["design"]
    entry = files["validation"]["items"][2]
    assert entry["id"] == new and entry["replaces"] == victim
    assert entry["sha256"] == di.text_sha256(
        source.tables[("news/cnn", "3.0.0", "test")]["article"][new]
    )
    assert all(
        "replaces" not in it
        for k, it in enumerate(files["validation"]["items"])
        if k != 2
    )
    resolved = stats["replacements"]
    assert [(r["role"], r["removed"], r["replacement"]) for r in resolved] == [
        ("validation", victim, new)
    ]
    assert files["validation"]["count"] == base["validation"]["count"]


def test_a_replaced_test_item_takes_the_next_accepted_item_and_the_second_takes_the_one_after():
    prov, source, _, _ = synthetic_world()
    spec = family("summary")
    base, _ = di.draw_eval_family(spec, prov, source, seed=di.SEED)
    first, second = base["test"]["ids"][0], base["validation"]["ids"][0]
    files, stats = di.draw_eval_family(
        spec,
        prov,
        source,
        seed=di.SEED,
        replacements=[
            rep("summary", "test", first),
            rep("summary", "validation", second),
        ],
    )
    walk = summary_walk(2)
    assert files["test"]["ids"][0] == walk[14]
    assert files["validation"]["ids"][0] == walk[15]
    changed = sum(
        a != b
        for role in ("validation", "test")
        for a, b in zip(files[role]["ids"], base[role]["ids"], strict=True)
    )
    assert changed == 2
    assert [r["replacement"] for r in stats["replacements"]] == [walk[14], walk[15]]


def test_a_replacement_can_itself_be_replaced_and_still_changes_one_slot():
    prov, source, _, _ = synthetic_world()
    spec = family("summary")
    base, _ = di.draw_eval_family(spec, prov, source, seed=di.SEED)
    victim = base["test"]["ids"][3]
    walk = summary_walk(2)
    files, stats = di.draw_eval_family(
        spec,
        prov,
        source,
        seed=di.SEED,
        replacements=[rep("summary", "test", victim), rep("summary", "test", walk[14])],
    )
    assert files["test"]["ids"][3] == walk[15]
    assert files["test"]["items"][3]["replaces"] == walk[14]
    assert [r["replacement"] for r in stats["replacements"]] == [walk[14], walk[15]]


def test_replacements_of_other_families_are_ignored_by_this_family():
    prov, source, _, _ = synthetic_world()
    spec = family("summary")
    base, _ = di.draw_eval_family(spec, prov, source, seed=di.SEED)
    files, stats = di.draw_eval_family(
        spec, prov, source, seed=di.SEED, replacements=[rep("math", "test", 20)]
    )
    assert files == base and "replacements" not in stats


def test_a_replacement_that_removes_an_item_the_role_does_not_hold_is_refused():
    prov, source, _, _ = synthetic_world()
    base, _ = di.draw_eval_family(family("summary"), prov, source, seed=di.SEED)
    outside = base["test"]["ids"][0]  # a test id named as a validation item
    with pytest.raises(di.ProvenanceError, match="not in validation"):
        di.draw_eval_family(
            family("summary"), prov, source, seed=di.SEED,
            replacements=[rep("summary", "validation", outside)],
        )  # fmt: skip


def test_a_design_item_cannot_be_replaced():
    prov, source, _, _ = synthetic_world()
    with pytest.raises(di.ProvenanceError, match="design"):
        di.draw_eval_family(
            family("summary"), prov, source, seed=di.SEED,
            replacements=[rep("summary", "design", 0)],
        )  # fmt: skip


def test_a_recorded_replacement_id_must_equal_what_the_walk_gives():
    prov, source, _, _ = synthetic_world()
    base, _ = di.draw_eval_family(family("summary"), prov, source, seed=di.SEED)
    victim = base["test"]["ids"][0]
    wrong = rep("summary", "test", victim, replacement=summary_walk(1)[14] + 1)
    with pytest.raises(di.ProvenanceError, match="walk gives"):
        di.draw_eval_family(
            family("summary"), prov, source, seed=di.SEED, replacements=[wrong]
        )
    right = rep("summary", "test", victim, replacement=summary_walk(1)[14])
    files, _ = di.draw_eval_family(
        family("summary"), prov, source, seed=di.SEED, replacements=[right]
    )
    assert files["test"]["ids"][0] == summary_walk(1)[14]


def test_the_replacement_follows_the_passage_rule_and_keeps_the_removed_passage_blocked():
    prov, source, _, _ = synthetic_world()
    spec = family("qa")
    base, _ = di.draw_eval_family(spec, prov, source, seed=di.SEED)
    victim = base["validation"]["items"][0]
    files, _ = di.draw_eval_family(
        spec, prov, source, seed=di.SEED,
        replacements=[rep("qa", "validation", victim["id"])],
    )  # fmt: skip
    passages = [
        it["passage_sha256"]
        for role in ("design", "validation", "test")
        for it in files[role]["items"]
    ]
    assert len(set(passages)) == len(passages)
    assert victim["passage_sha256"] not in passages


def test_the_replacement_is_never_an_item_of_a_touched_text():
    prov, source, _, _, sources, _ = world_with_touched()
    spec = family("summary")
    articles = source.tables[("news/cnn", "3.0.0", "test")]["article"]
    touched = di.touched_texts(prov, source, sources)
    base, _ = di.draw_eval_family(spec, prov, source, seed=di.SEED, touched=touched)
    victims = base["validation"]["ids"][:3]
    files, _ = di.draw_eval_family(
        spec, prov, source, seed=di.SEED, touched=touched,
        replacements=[rep("summary", "validation", v) for v in victims],
    )  # fmt: skip
    for role in ("validation", "test"):
        for it in files[role]["items"]:
            assert di.text_sha256(articles[it["id"]]) not in touched.union


def test_code_replacements_use_task_ids_and_keep_the_position_in_the_record():
    prov, source, _, _ = synthetic_world()
    spec = family("code")
    base, _ = di.draw_eval_family(spec, prov, source, seed=di.SEED)
    victim = base["test"]["items"][1]
    files, stats = di.draw_eval_family(
        spec, prov, source, seed=di.SEED,
        replacements=[rep("code", "test", victim["id"])],
    )  # fmt: skip
    new = files["test"]["items"][1]
    assert new["id"] != victim["id"] and new["replaces"] == victim["id"]
    joined = [
        t
        for s in ("train", "validation", "test", "prompt")
        for t in source.tables[("code/mbpp", "full", s)]["task_id"]
    ]
    assert new["id"] == joined[new["position"]]
    assert stats["replacements"][0]["replacement"] == new["id"]


def calibration_walk(name: str, extra: int) -> list[int]:
    prov, source, _, _ = synthetic_world()
    if name == "code":
        pool = list(range(80))
    elif name == "math":
        pool = sorted(provenance_clean(prov, "gsmtrain|train"))
    else:
        table = source.tables[("cal/dolly", None, "train")]
        rows = [r for r, c in enumerate(table["context"]) if c == ""]
        pool = sorted(provenance_clean(prov, "dolly|no-context"))
        assert max(pool) < len(rows)
    order = np.random.default_rng(di.SEED).permutation(len(pool))
    return [pool[int(i)] for i in order[: 20 + extra]]


def test_a_replaced_calibration_prompt_gets_the_next_unused_item_of_the_permutation():
    prov, source, _, cal = synthetic_world()
    base, _ = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4
    )
    victim = base[1]["sources"][0]["ids"][2]  # D2, code
    draws, stats = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4,
        replacements=[rep("code", "calibration", victim, draw="D2")],
    )  # fmt: skip
    walk = calibration_walk("code", 1)
    expected = list(base[1]["sources"][0]["ids"])
    expected[2] = walk[20]
    assert draws[1]["sources"][0]["ids"] == expected
    for k in range(5):
        for s in range(3):
            if (k, s) != (1, 0):
                assert draws[k]["sources"][s] == base[k]["sources"][s]
    item = draws[1]["sources"][0]["items"][2]
    assert item["id"] == walk[20] and item["replaces"] == victim
    assert [r["replacement"] for r in stats["code"]["replacements"]] == [walk[20]]
    assert stats["code"]["replaced"] == 1
    assert "replacements" not in stats["math"]


def test_calibration_replacements_take_the_unused_items_in_order_and_chain():
    prov, source, _, cal = synthetic_world()
    base, _ = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4
    )
    first = base[0]["sources"][1]["ids"][0]  # D1, math
    other = base[4]["sources"][1]["ids"][3]  # D5, math
    walk = calibration_walk("math", 3)
    draws, stats = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4,
        replacements=[
            rep("math", "calibration", first, draw="D1"),
            rep("math", "calibration", other, draw="D5"),
            rep("math", "calibration", walk[20], draw="D1"),
        ],
    )  # fmt: skip
    assert draws[0]["sources"][1]["ids"][0] == walk[22]
    assert draws[4]["sources"][1]["ids"][3] == walk[21]
    assert [r["replacement"] for r in stats["math"]["replacements"]] == walk[20:23]


def test_calibration_replacement_of_a_filtered_source_keeps_the_row_of_the_new_item():
    prov, source, _, cal = synthetic_world()
    base, _ = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4
    )
    victim = base[2]["sources"][2]["ids"][1]
    draws, _ = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4,
        replacements=[rep("general", "calibration", victim, draw="D3")],
    )  # fmt: skip
    table = source.tables[("cal/dolly", None, "train")]
    rows = [r for r, c in enumerate(table["context"]) if c == ""]
    new = draws[2]["sources"][2]["items"][1]
    assert new["row"] == rows[new["id"]]
    assert new["sha256"] == di.text_sha256(table["instruction"][new["row"]])
    counts = draws[2]["sources"][2]["category_counts"]
    assert sum(counts.values()) == 4


def test_calibration_replacements_that_name_an_unknown_item_or_draw_are_refused():
    prov, source, _, cal = synthetic_world()
    with pytest.raises(di.ProvenanceError, match="not in D2"):
        di.draw_calibration(
            prov, source, cal, seed=di.SEED, n_draws=5, per_source=4,
            replacements=[rep("code", "calibration", 99999, draw="D2")],
        )  # fmt: skip
    with pytest.raises(di.ProvenanceError, match="D9"):
        di.draw_calibration(
            prov, source, cal, seed=di.SEED, n_draws=5, per_source=4,
            replacements=[rep("code", "calibration", 1, draw="D9")],
        )  # fmt: skip


def test_calibration_replacements_stop_when_the_pool_has_no_unused_item_left():
    prov, source, _, cal = synthetic_world()
    base, _ = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=10
    )
    # math pool: 56 clean ids, 50 drawn, 6 unused
    ids = base[0]["sources"][1]["ids"]
    reps = [rep("math", "calibration", i, draw="D1") for i in ids[:6]]
    di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=10, replacements=reps
    )
    reps.append(rep("math", "calibration", ids[6], draw="D1"))
    with pytest.raises(di.PoolExhausted, match="math"):
        di.draw_calibration(
            prov, source, cal, seed=di.SEED, n_draws=5, per_source=10, replacements=reps
        )


def test_a_calibration_replacement_needs_a_draw_and_an_evaluation_replacement_has_none():
    with pytest.raises(di.ProvenanceError, match="draw"):
        di.Replacement.from_dict(
            {
                "family": "code",
                "role": "calibration",
                "removed": 1,
                "draw": None,
                "round": 1,
                "reason": {},
            }
        )
    with pytest.raises(di.ProvenanceError, match="role"):
        di.Replacement.from_dict(
            {
                "family": "code",
                "role": "design",
                "removed": 1,
                "draw": None,
                "round": 1,
                "reason": {},
            }
        )
    with pytest.raises(di.ProvenanceError, match="draw"):
        di.Replacement.from_dict(
            {
                "family": "code",
                "role": "test",
                "removed": 1,
                "draw": "D1",
                "round": 1,
                "reason": {},
            }
        )


def test_the_file_of_replacements_reads_back_what_was_written(tmp_path):
    entries = [
        rep("summary", "test", 5, replacement=9, round=1),
        rep("code", "calibration", 7, draw="D3", replacement=11, round=2),
    ]
    path = tmp_path / "replacements.json"
    path.write_bytes(di.dump_replacements(entries))
    assert di.load_replacements(path) == entries
    assert json.loads(path.read_text())["rule"] == "PROTOCOL.md A0.12"
    assert di.load_replacements(tmp_path / "absent.json") == []


def draw_with(out: Path, replacements) -> dict:
    return run_draw(out, replacements=replacements)


def test_draw_all_with_replacements_changes_one_id_per_replacement_and_logs_them(
    tmp_path,
):
    base = run_draw(tmp_path / "base")
    summary_victim = json.loads((tmp_path / "base" / "summary.test.json").read_text())[
        "ids"
    ][4]
    cal_victim = json.loads((tmp_path / "base" / "calibration.D4.json").read_text())[
        "sources"
    ][0]["ids"][1]
    reps = [
        rep("summary", "test", summary_victim, round=1),
        rep("code", "calibration", cal_victim, draw="D4", round=1),
    ]
    manifest = draw_with(tmp_path / "new", reps)
    changed = 0
    for name in expected_names() - {"MANIFEST.json"}:
        old = json.loads((tmp_path / "base" / name).read_text())
        new = json.loads((tmp_path / "new" / name).read_text())
        if name.startswith("calibration"):
            for a, b in zip(old["sources"], new["sources"], strict=True):
                changed += sum(x != y for x, y in zip(a["ids"], b["ids"], strict=True))
        else:
            changed += sum(x != y for x, y in zip(old["ids"], new["ids"], strict=True))
    assert changed == 2
    assert manifest["counts"] == base["counts"]
    assert [
        (r["family"], r["role"], r["removed"]) for r in manifest["replacements"]
    ] == [
        ("summary", "test", summary_victim),
        ("code", "calibration", cal_victim),
    ]
    assert all(isinstance(r["replacement"], int) for r in manifest["replacements"])
    on_disk = (tmp_path / "new" / "replacements.json").read_bytes()
    assert manifest["replacements_sha256"] == hashlib.sha256(on_disk).hexdigest()
    assert json.loads(on_disk)["replacements"] == manifest["replacements"]
    for name, digest in manifest["files"].items():
        assert (
            digest == hashlib.sha256((tmp_path / "new" / name).read_bytes()).hexdigest()
        )
    assert di.check_items(tmp_path / "new").ok


def test_a_draw_without_replacements_has_no_replacements_key_and_no_file(tmp_path):
    manifest = run_draw(tmp_path)
    assert "replacements" not in manifest and "replacements_sha256" not in manifest
    assert not (tmp_path / "replacements.json").exists()
    assert "replaced" not in json.dumps(manifest["exclusions"])


def test_the_draw_reproduces_itself_from_the_file_of_replacements(tmp_path):
    first_dir = tmp_path / "a"
    run_draw(first_dir)
    victim = json.loads((first_dir / "math.test.json").read_text())["ids"][0]
    run_draw(first_dir, replacements=[rep("math", "test", victim)], force=True)
    loaded = di.load_replacements(first_dir / "replacements.json")
    assert loaded[0].replacement is not None
    run_draw(tmp_path / "b", replacements=loaded)
    for name in expected_names() | {"replacements.json"}:
        assert (first_dir / name).read_bytes() == (
            tmp_path / "b" / name
        ).read_bytes(), name


def test_draw_all_refuses_a_replacement_for_an_unknown_family(tmp_path):
    with pytest.raises(di.ProvenanceError, match="nowhere"):
        run_draw(tmp_path, replacements=[rep("nowhere", "test", 1)])
    assert not any(tmp_path.iterdir())


def test_check_notes_a_replacements_file_that_the_manifest_does_not_match(tmp_path):
    out = tmp_path / "items"
    run_draw(out)
    victim = json.loads((out / "summary.test.json").read_text())["ids"][0]
    run_draw(out, replacements=[rep("summary", "test", victim)], force=True)
    assert di.check_items(out).ok
    path = out / "replacements.json"
    path.write_text(path.read_text().replace('"round": 1', '"round": 2'))
    result = di.check_items(out)
    assert not result.ok and any("replacements.json" in v for v in result.violations)


def test_check_finds_a_removed_item_that_is_still_in_its_role(tmp_path):
    out = tmp_path / "items"
    run_draw(out)
    victim = json.loads((out / "summary.test.json").read_text())["ids"][0]
    run_draw(out, replacements=[rep("summary", "test", victim)], force=True)
    manifest_path = out / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["replacements"][0]["removed"] = json.loads(
        (out / "summary.test.json").read_text()
    )["ids"][1]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    result = di.check_items(out)
    assert not result.ok


def test_check_does_not_read_the_file_of_replacements_as_an_item_file(tmp_path):
    out = tmp_path / "items"
    run_draw(out)
    victim = json.loads((out / "summary.test.json").read_text())["ids"][0]
    run_draw(out, replacements=[rep("summary", "test", victim)], force=True)
    result = di.check_items(out)
    assert result.ok and result.files == len(expected_names()) - 1


def audit_file(path: Path, replace: list[dict]) -> Path:
    path.write_text(
        json.dumps(
            {
                "date": "2026-11-19",
                "round": 1,
                "a0_12": {"rule": "A0.12", "replace": replace},
            }
        )
    )
    return path


def test_main_replace_from_an_audit_adds_the_replacements_and_redraws(tmp_path, capsys):
    prov, source, plan, cal = synthetic_world()
    provenance = write_provenance(tmp_path / "prov.json", prov)
    items = tmp_path / "items"
    options = {
        "source": source,
        "plan": plan,
        "calibration": cal,
        "touched_sources": (),
        "n_draws": 5,
        "per_source": 4,
    }
    argv = ["--provenance", str(provenance), "--items", str(items)]
    assert di.main(argv, **options) == 0
    victim = json.loads((items / "cls.validation.json").read_text())["ids"][0]
    audit = audit_file(
        tmp_path / "audit.json",
        [{
            "label": f"cls.validation#{victim}", "role": "validation", "group": "cls", "draw": None,
            "id": victim,
            "reasons": [{"pair": "cls.design#1 against cls.validation#2", "against": "cls.design#1",
                         "similarity": 0.5, "shared_windows": 12, "shared_windows_clean": 12,
                         "overlap": "similarity >= 0.20"}],
        }],
    )  # fmt: skip
    capsys.readouterr()
    code = di.main([*argv, "--replace-from", str(audit)], **options)
    assert code == 0
    out = capsys.readouterr().out
    assert "1 replacement" in out and "I5 holds" in out
    entries = di.load_replacements(items / "replacements.json")
    assert len(entries) == 1
    assert (entries[0].family, entries[0].role, entries[0].removed) == (
        "cls",
        "validation",
        victim,
    )
    assert entries[0].round == 1 and entries[0].replacement is not None
    assert entries[0].reason["pairs"][0]["against"] == "cls.design#1"
    assert entries[0].reason["audit"] == {"date": "2026-11-19", "round": 1}
    assert victim not in json.loads((items / "cls.validation.json").read_text())["ids"]
    # a second audit adds a second round
    new_id = entries[0].replacement
    audit2 = audit_file(
        tmp_path / "audit2.json",
        [{"label": f"cls.validation#{new_id}", "role": "validation", "group": "cls", "draw": None,
          "id": new_id, "reasons": []}],
    )  # fmt: skip
    assert di.main([*argv, "--replace-from", str(audit2)], **options) == 0
    entries = di.load_replacements(items / "replacements.json")
    assert [e.round for e in entries] == [1, 2]
    assert entries[1].removed == new_id


def test_main_replace_from_an_audit_with_nothing_to_replace_changes_nothing(
    tmp_path, capsys
):
    prov, source, plan, cal = synthetic_world()
    provenance = write_provenance(tmp_path / "prov.json", prov)
    items = tmp_path / "items"
    options = {
        "source": source,
        "plan": plan,
        "calibration": cal,
        "touched_sources": (),
        "n_draws": 5,
        "per_source": 4,
    }
    argv = ["--provenance", str(provenance), "--items", str(items)]
    di.main(argv, **options)
    before = {p.name: p.read_bytes() for p in items.iterdir()}
    audit = audit_file(tmp_path / "audit.json", [])
    assert di.main([*argv, "--replace-from", str(audit)], **options) == 0
    assert {p.name: p.read_bytes() for p in items.iterdir()} == before


def test_an_audit_file_without_the_replace_list_or_with_a_broken_entry_is_an_error(
    tmp_path, capsys
):
    prov, source, plan, cal = synthetic_world()
    provenance = write_provenance(tmp_path / "prov.json", prov)
    items = tmp_path / "items"
    options = {
        "source": source,
        "plan": plan,
        "calibration": cal,
        "touched_sources": (),
        "n_draws": 5,
        "per_source": 4,
    }
    argv = ["--provenance", str(provenance), "--items", str(items)]
    di.main(argv, **options)
    before = {p.name: p.read_bytes() for p in items.iterdir()}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"date": "x"}))
    assert di.main([*argv, "--replace-from", str(bad)], **options) == 2
    assert "a0_12" in capsys.readouterr().err
    broken = audit_file(tmp_path / "broken.json", [{"role": "test", "id": 3}])
    assert di.main([*argv, "--replace-from", str(broken)], **options) == 2
    assert "group" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in items.iterdir()} == before


def test_a_recorded_calibration_replacement_id_must_equal_what_the_permutation_gives():
    prov, source, _, cal = synthetic_world()
    base, _ = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4
    )
    victim = base[0]["sources"][0]["ids"][0]
    walk = calibration_walk("code", 1)
    wrong = rep("code", "calibration", victim, draw="D1", replacement=walk[20] + 1)
    with pytest.raises(di.ProvenanceError, match="walk gives"):
        di.draw_calibration(
            prov,
            source,
            cal,
            seed=di.SEED,
            n_draws=5,
            per_source=4,
            replacements=[wrong],
        )
    right = rep("code", "calibration", victim, draw="D1", replacement=walk[20])
    draws, _ = di.draw_calibration(
        prov, source, cal, seed=di.SEED, n_draws=5, per_source=4, replacements=[right]
    )
    assert draws[0]["sources"][0]["ids"][0] == walk[20]


def test_check_finds_a_removed_item_that_was_put_back_in_its_role(tmp_path):
    out = tmp_path / "items"
    run_draw(out)
    victim = json.loads((out / "summary.test.json").read_text())["ids"][0]
    run_draw(out, replacements=[rep("summary", "test", victim)], force=True)
    assert di.check_items(out).ok

    def put_back(content):
        content["ids"][0] = victim
        content["items"][0]["id"] = victim

    edit_file(out / "summary.test.json", put_back)
    result = di.check_items(out)
    assert any("still there" in v for v in result.violations)
