"""The record schema is a contract with soup_analysis: keys, types, run folders, jury keys."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from soup_eval import schema


def good(**over: object) -> dict:
    rec = {
        "arm": "P-REAP",
        "rate": 50,
        "draw": 2,
        "role": "design",
        "family": "math",
        "item_id": 7,
        "output": "The answer is 4.",
        "score": 1,
        "aux": {},
        "format": {"empty": False, "cut": False, "repeat": False, "unparseable": False},
        "n_prompt": 31,
        "n_gen": 9,
    }
    rec.update(over)
    return rec


def test_a_good_record_passes() -> None:
    schema.validate_record(good())


def test_the_keys_are_exactly_the_contract() -> None:
    assert schema.RECORD_KEYS == (
        "arm", "rate", "draw", "role", "family", "item_id", "output", "score", "aux", "format", "n_prompt", "n_gen",
    )  # fmt: skip
    assert schema.FORMAT_KEYS == ("empty", "cut", "repeat", "unparseable")
    assert schema.FAMILIES == ("summary", "math", "code", "short_qa", "classification")
    assert schema.ROLES == ("design", "validation", "test")


@pytest.mark.parametrize("key", schema.RECORD_KEYS)
def test_a_missing_key_is_refused(key: str) -> None:
    rec = good()
    del rec[key]
    with pytest.raises(schema.SchemaError, match=key):
        schema.validate_record(rec)


def test_an_extra_key_is_refused() -> None:
    with pytest.raises(schema.SchemaError, match="extra"):
        schema.validate_record(good(extra=1))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("arm", 3),
        ("rate", "50"),
        ("rate", 33),
        ("draw", 6),
        ("draw", -1),
        ("role", "train"),
        ("family", "poetry"),
        ("item_id", "7"),
        ("item_id", True),
        ("output", None),
        ("score", 2),
        ("score", 0.5),
        ("score", True),
        ("aux", []),
        ("format", {"empty": False}),
        ("format", {"empty": 0, "cut": False, "repeat": False, "unparseable": False}),
        ("n_prompt", -1),
        ("n_gen", 1.5),
    ],
)
def test_a_wrong_value_is_refused(key: str, value: object) -> None:
    with pytest.raises(schema.SchemaError):
        schema.validate_record(good(**{key: value}))


def test_score_is_null_only_for_a_summary() -> None:
    schema.validate_record(good(family="summary", score=None))
    with pytest.raises(schema.SchemaError, match="null"):
        schema.validate_record(good(family="math", score=None))


def test_short_qa_aux_carries_em_and_f1_and_score_is_em() -> None:
    schema.validate_record(good(family="short_qa", score=1, aux={"em": 1, "f1": 1.0}))
    with pytest.raises(schema.SchemaError, match="aux"):
        schema.validate_record(good(family="short_qa", score=1, aux={}))
    with pytest.raises(schema.SchemaError, match="em"):
        schema.validate_record(good(family="short_qa", score=0, aux={"em": 1, "f1": 1.0}))
    with pytest.raises(schema.SchemaError, match="f1"):
        schema.validate_record(good(family="short_qa", score=1, aux={"em": 1, "f1": 1.5}))


def test_other_families_have_an_empty_aux() -> None:
    with pytest.raises(schema.SchemaError, match="aux"):
        schema.validate_record(good(family="math", aux={"em": 1}))


def test_validation_does_not_modify_the_record() -> None:
    rec = good()
    before = copy.deepcopy(rec)
    schema.validate_record(rec)
    assert rec == before


@pytest.mark.parametrize("arm", ["Full", "Identity", "No-model"])
def test_baselines_use_rate_0_and_draw_0(arm: str) -> None:
    schema.validate_record(good(arm=arm, rate=0, draw=0))
    for rate, draw in [(25, 0), (0, 1), (50, 3)]:
        with pytest.raises(schema.SchemaError, match="baseline"):
            schema.validate_record(good(arm=arm, rate=rate, draw=draw))


@pytest.mark.parametrize("arm", ["P-REAP", "P-random", "S4-avg", "B-zero"])
def test_other_arms_use_rates_25_50_and_draws_1_to_5(arm: str) -> None:
    for rate in (25, 50):
        for draw in (1, 5):
            schema.validate_record(good(arm=arm, rate=rate, draw=draw))
    for rate, draw in [(0, 1), (25, 0), (50, 6)]:
        with pytest.raises(schema.SchemaError):
            schema.validate_record(good(arm=arm, rate=rate, draw=draw))


@pytest.mark.parametrize("arm", ["P-REAP", "B-zero", "B-soup4"])
def test_rate_75_is_accepted_for_the_design_role_only(arm: str) -> None:
    """A0.24: the Level 2 feasibility look removes 75% on design items. Validation and test keep 25 and 50."""
    for draw in (1, 5):
        schema.validate_record(good(arm=arm, rate=75, draw=draw, role="design"))
    schema.check_cell("design", arm, 75, 1)
    assert schema.run_dir(Path("runs"), "design", arm, 75, 1) == Path("runs") / "design" / arm / "r75" / "D1"
    for role in ("validation", "test"):
        with pytest.raises(schema.SchemaError, match="rate 75"):
            schema.validate_record(good(arm=arm, rate=75, draw=1, role=role))
        with pytest.raises(schema.SchemaError, match="rate 75"):
            schema.check_cell(role, arm, 75, 1)
        with pytest.raises(schema.SchemaError, match="rate 75"):
            schema.run_dir(Path("runs"), role, arm, 75, 1)
        schema.check_cell(role, arm, 50, 1)  # the rates of the study stay


def test_the_design_role_has_no_other_rate_and_the_baselines_stay_at_rate_0() -> None:
    for rate in (0, 10, 60, 100):
        with pytest.raises(schema.SchemaError, match="rate"):
            schema.check_cell("design", "P-REAP", rate, 1)
    with pytest.raises(schema.SchemaError, match="baseline"):
        schema.check_cell("design", "Full", 75, 0)
    assert schema.RATES == (25, 50) and schema.DESIGN_ONLY_RATES == (75,)


@pytest.mark.parametrize("arm", ["B-soup4-TIES", "B-soup4-align"])
def test_the_design_only_arms_of_a0_26_are_accepted_for_the_design_role_only(arm: str) -> None:
    """A0.26: B-soup4-TIES and B-soup4-align are scored on design items; validation and test refuse them."""
    assert arm in schema.DESIGN_ONLY_ARMS and arm in schema.KNOWN_ARMS
    for rate in (50, 75):
        schema.validate_record(good(arm=arm, rate=rate, draw=1, role="design"))
        schema.check_cell("design", arm, rate, 1)
        assert schema.run_dir(Path("runs"), "design", arm, rate, 1) == Path("runs") / "design" / arm / f"r{rate}" / "D1"
    for role in ("validation", "test"):
        for rate in (25, 50):
            with pytest.raises(schema.SchemaError, match="design role only"):
                schema.validate_record(good(arm=arm, rate=rate, draw=1, role=role))
            with pytest.raises(schema.SchemaError, match="design role only"):
                schema.check_cell(role, arm, rate, 1)
            with pytest.raises(schema.SchemaError, match="design role only"):
                schema.run_dir(Path("runs"), role, arm, rate, 1)


def test_the_design_only_arms_are_not_baselines_and_keep_the_draw_rule() -> None:
    assert not set(schema.DESIGN_ONLY_ARMS) & set(schema.BASELINE_ARMS)
    with pytest.raises(schema.SchemaError, match="draw"):
        schema.check_cell("design", "B-soup4-TIES", 50, 6)
    with pytest.raises(schema.SchemaError, match="rate"):
        schema.check_cell("design", "B-soup4-align", 60, 1)


def test_the_arms_of_the_study_stay_as_they_were_in_the_schema() -> None:
    assert not set(schema.DESIGN_ONLY_ARMS) & set(schema.ARMS)
    assert set(schema.KNOWN_ARMS) == set(schema.BASELINE_ARMS) | set(schema.ARMS) | set(schema.DESIGN_ONLY_ARMS)


def test_an_unknown_arm_is_refused() -> None:
    with pytest.raises(schema.SchemaError, match="arm"):
        schema.validate_record(good(arm="P-REEP"))


def test_run_dir_layout(tmp_path: Path) -> None:
    folder = schema.run_dir(tmp_path, "validation", "S4-avg", 25, 3)
    assert folder == tmp_path / "validation" / "S4-avg" / "r25" / "D3"
    assert schema.run_dir(tmp_path, "design", "Full", 0, 0) == tmp_path / "design" / "Full" / "r0" / "D0"
    assert schema.records_path(folder, "short_qa") == folder / "records.short_qa.jsonl"
    assert schema.meta_path(folder) == folder / "meta.json"
    assert schema.jury_dir(tmp_path, "test") == tmp_path / "test" / "jury"


def test_a_repeat_folder_is_a_subfolder_of_the_run_folder(tmp_path: Path) -> None:
    main = schema.run_dir(tmp_path, "design", "Full", 0, 0)
    assert schema.run_dir(tmp_path, "design", "Full", 0, 0, repeat=0) == main
    assert schema.run_dir(tmp_path, "design", "Full", 0, 0, repeat=2) == main / "repeat2"
    assert schema.run_dir(tmp_path, "validation", "S4-avg", 25, 3, repeat=1) == (
        tmp_path / "validation" / "S4-avg" / "r25" / "D3" / "repeat1"
    )


def test_a_repeat_folder_is_not_a_run_folder_for_a_loader_that_globs_the_cells(tmp_path: Path) -> None:
    """The analysis loader and the audit read `<arm>/r*/D*/records.*.jsonl`: a repeat folder is one level deeper."""
    for repeat in (0, 1, 2):
        folder = schema.run_dir(tmp_path, "design", "Full", 0, 0, repeat=repeat)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "records.math.jsonl").write_text("")
    found = sorted((tmp_path / "design").glob("*/r*/D*/records.*.jsonl"))
    assert found == [schema.run_dir(tmp_path, "design", "Full", 0, 0) / "records.math.jsonl"]


@pytest.mark.parametrize("repeat", [-1, 1.5, True, "1"])
def test_a_bad_repeat_is_refused(tmp_path: Path, repeat: object) -> None:
    with pytest.raises(schema.SchemaError, match="repeat"):
        schema.run_dir(tmp_path, "design", "Full", 0, 0, repeat=repeat)  # type: ignore[arg-type]


def test_run_dir_refuses_a_bad_cell(tmp_path: Path) -> None:
    with pytest.raises(schema.SchemaError):
        schema.run_dir(tmp_path, "design", "Full", 25, 0)
    with pytest.raises(schema.SchemaError):
        schema.run_dir(tmp_path, "dev", "Full", 0, 0)


def test_jury_key_round_trip() -> None:
    key = schema.jury_key("P-REAP", 50, 2, 17)
    assert key == "P-REAP|50|2|17"
    assert schema.parse_jury_key(key) == ("P-REAP", 50, 2, 17)
    with pytest.raises(schema.SchemaError):
        schema.parse_jury_key("P-REAP|50|2")
    with pytest.raises(schema.SchemaError):
        schema.parse_jury_key("P-REAP|fifty|2|17")


def test_the_jury_file_names(tmp_path: Path) -> None:
    assert schema.judge_path(tmp_path, "design", "alpha") == tmp_path / "design" / "jury" / "alpha.jsonl"
    assert schema.verdicts_path(tmp_path, "design") == tmp_path / "design" / "jury" / "verdicts.jsonl"
    with pytest.raises(schema.SchemaError):
        schema.judge_path(tmp_path, "design", "../escape")
    with pytest.raises(schema.SchemaError):
        schema.judge_path(tmp_path, "design", "verdicts")


def test_s1_zero_of_a0_33_is_accepted_for_the_design_role_only_and_the_registries_stay() -> None:
    assert "S1-zero" in schema.GEMMA_DESIGN_ONLY_ARMS and "S1-zero" not in schema.KNOWN_ARMS
    schema.validate_record(good(arm="S1-zero", rate=50, draw=1, role="design"))
    schema.check_cell("design", "S1-zero", 50, 2)
    assert (
        schema.run_dir(Path("runs"), "design", "S1-zero", 50, 1) == Path("runs") / "design" / "S1-zero" / "r50" / "D1"
    )
    for role in ("validation", "test"):
        with pytest.raises(schema.SchemaError, match="design role only"):
            schema.check_cell(role, "S1-zero", 50, 1)
        with pytest.raises(schema.SchemaError, match="design role only"):
            schema.validate_record(good(arm="S1-zero", rate=50, draw=1, role=role))
    with pytest.raises(schema.SchemaError, match="draw"):
        schema.check_cell("design", "S1-zero", 50, 6)
    with pytest.raises(schema.SchemaError, match=r"baseline|rate"):
        schema.check_cell("design", "S1-zero", 60, 1)
