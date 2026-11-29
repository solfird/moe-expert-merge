"""Item files and the item texts: loaded through `tools/draw_items.py` at the pinned revisions and checked by hash."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fake_data import REPO, FakeSource, entries_for, file_obj, write_items_dir

from soup_eval import items
from soup_eval.schema import FAMILIES, ROLES


@pytest.fixture
def items_dir(tmp_path: Path) -> Path:
    return write_items_dir(tmp_path)


def load(items_dir: Path, family: str, **kw: Any) -> list[items.Item]:
    return items.load_items(items_dir, family, "design", FakeSource(), **kw)


def test_summary_items(items_dir: Path) -> None:
    got = load(items_dir, "summary")
    assert [i.item_id for i in got] == [3, 0, 7]  # the order of the file
    assert got[0].fields == {"article": "Article number 3. It has sentences."}
    assert (got[0].family, got[0].role) == ("summary", "design")


def test_math_items_keep_question_and_answer(items_dir: Path) -> None:
    got = load(items_dir, "math")
    assert got[0].item_id == 5
    assert got[0].fields == {"question": "Question 5?", "answer": "steps\n#### 10,000"}


def test_code_items_are_found_by_position_and_checked_by_task_id(items_dir: Path) -> None:
    got = load(items_dir, "code")
    assert [i.item_id for i in got] == [12, 30, 11]
    assert got[0].fields == {"text": "sub", "code": "c2", "test_list": ["assert s(1)==1"], "test_setup_code": "S=1"}
    assert (
        got[1].fields["text"] == "x30"
    )  # position 5 of the four splits joined in the order train, validation, test, prompt


def test_code_task_id_mismatch_is_refused(items_dir: Path) -> None:
    obj = json.loads((items_dir / "code.design.json").read_text())
    obj["items"][0]["position"] = 0  # task 11 sits there, the file says 12
    (items_dir / "code.design.json").write_text(json.dumps(obj))
    with pytest.raises(items.ItemError, match="task_id"):
        load(items_dir, "code")


def test_short_qa_items_use_the_native_row_and_hold_all_answers(items_dir: Path) -> None:
    got = load(items_dir, "short_qa")
    assert got[0].item_id == 904
    assert got[0].fields == {"context": "Context 4.", "question": "What 4?", "answers": ["ans4", "alt4"]}


def test_classification_items(items_dir: Path) -> None:
    got = load(items_dir, "classification")
    assert [(i.item_id, i.fields) for i in got] == [
        (901, {"text": "News 6.", "label": 2}),
        (902, {"text": "News 9.", "label": 1}),
    ]


@pytest.mark.parametrize("family", FAMILIES)
def test_a_changed_text_is_caught_by_the_hash(items_dir: Path, family: str) -> None:
    path = items_dir / f"{family}.design.json"
    obj = json.loads(path.read_text())
    obj["items"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(obj))
    with pytest.raises(items.ItemError, match="hash"):
        load(items_dir, family)


def test_limit_takes_the_first_items_of_the_file(items_dir: Path) -> None:
    assert [i.item_id for i in load(items_dir, "summary", limit=2)] == [3, 0]
    assert load(items_dir, "summary", limit=0) == []


def test_the_file_must_be_the_role_and_family_asked_for(items_dir: Path) -> None:
    path = items_dir / "math.design.json"
    obj = json.loads(path.read_text())
    path.write_text(json.dumps({**obj, "role": "validation"}))
    with pytest.raises(items.ItemError, match="role"):
        load(items_dir, "math")
    path.write_text(json.dumps({**obj, "family": "code"}))
    with pytest.raises(items.ItemError, match="family"):
        load(items_dir, "math")


def test_ids_and_entries_must_agree(items_dir: Path) -> None:
    path = items_dir / "math.design.json"
    obj = json.loads(path.read_text())
    path.write_text(json.dumps({**obj, "ids": [5, 99]}))
    with pytest.raises(items.ItemError, match="ids"):
        load(items_dir, "math")
    path.write_text(json.dumps({**obj, "count": 7}))
    with pytest.raises(items.ItemError, match="count"):
        load(items_dir, "math")


def test_a_missing_item_file_is_an_error(items_dir: Path) -> None:
    (items_dir / "math.design.json").unlink()
    with pytest.raises(items.ItemError, match="not found"):
        load(items_dir, "math")


def test_item_file_digest_and_dataset_facts(items_dir: Path) -> None:
    f = items.load_item_file(items_dir, "math", "design")
    assert f.dataset == "openai/gsm8k" and f.revision == "r-gsm" and f.config == "main"
    assert len(f.sha256) == 64 and f.path.name == "math.design.json"


def test_revisions_come_from_the_item_files_and_must_match_the_manifest(items_dir: Path) -> None:
    assert items.pinned_revisions(items_dir, ["math", "short_qa"]) == {
        "openai/gsm8k": "r-gsm",
        "rajpurkar/squad": "r-squad",
    }
    manifest = json.loads((items_dir / "MANIFEST.json").read_text())
    manifest["datasets"]["openai/gsm8k"]["revision"] = "other"
    (items_dir / "MANIFEST.json").write_text(json.dumps(manifest))
    with pytest.raises(items.ItemError, match="revision"):
        items.pinned_revisions(items_dir, ["math"])


def test_roles_of_one_family_must_share_a_revision(items_dir: Path) -> None:
    obj = file_obj("math", "validation", entries_for("math"), revision="r-different")
    (items_dir / "math.validation.json").write_text(json.dumps(obj))
    with pytest.raises(items.ItemError, match="revision"):
        items.pinned_revisions(items_dir, ["math"], roles=("design", "validation"))


def test_the_pinned_source_never_asks_the_hub_for_a_revision() -> None:
    source = items.pinned_source({"openai/gsm8k": "abc"})
    assert source.revision("openai/gsm8k") == "abc"
    with pytest.raises(items.ItemError, match="not pinned"):
        source.revision("some/other")


# ---- the committed item files, structure only (no dataset is loaded) ----------------------------------------


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("family", FAMILIES)
def test_the_committed_item_files_are_well_formed(family: str, role: str) -> None:
    f = items.load_item_file(REPO.parent / "measurements" / "items", family, role)
    assert f.family == family and f.role == role
    assert len(f.ids) == len(set(f.ids)) == f.count
    assert f.revision


def test_the_committed_revisions_agree_with_the_manifest() -> None:
    revisions = items.pinned_revisions(REPO.parent / "measurements" / "items", FAMILIES, roles=ROLES)
    assert set(revisions) == {
        "abisee/cnn_dailymail", "openai/gsm8k", "google-research-datasets/mbpp", "rajpurkar/squad", "fancyzhx/ag_news",
    }  # fmt: skip
