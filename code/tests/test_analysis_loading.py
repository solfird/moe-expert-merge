"""soup_analysis.loading: every expected run present, item ids equal to the committed files, scores never dropped."""

import json

import numpy as np
import pytest
from analysis_support import record, run_dir, write_items, write_run, write_study, write_verdicts

from soup_analysis.loading import LoadError, load_role
from soup_analysis.schema import FAMILIES, StudyPlan

IDS = {
    "summary": [30, 10, 20],  # committed order is not sorted
    "math": [5, 6, 7, 8],
    "code": [101, 102],
    "short_qa": [1, 2, 3],
    "classification": [9, 8],
}
PLAN = StudyPlan(
    arms={"Full": (0,), "Identity": (0,), "S4-avg": (50,)}, draws=(1, 2), families=FAMILIES, eligible_soup_arms=()
)


def study_scores():
    """Scores {(arm, rate, draw): {family: [..]}} for PLAN, in committed id order."""
    scores = {}
    for arm, rate, draw in PLAN.expected_runs():
        shift = 1 if arm == "S4-avg" and draw == 2 else 0
        scores[(arm, rate, draw)] = {f: [(i + shift + len(arm)) % 2 for i in range(len(IDS[f]))] for f in FAMILIES}
    return scores


@pytest.fixture
def study(tmp_path):
    runs, items = tmp_path / "runs", tmp_path / "items"
    scores = study_scores()
    write_study(runs, items, "validation", scores, IDS)
    return runs, items, scores


def load(study, plan=PLAN, role="validation"):
    runs, items, _ = study
    return load_role(runs, items, role, plan)


def problems_of(study, **kw) -> list[str]:
    with pytest.raises(LoadError) as info:
        load(study, **kw)
    return info.value.problems


# ---- the happy path ----------------------------------------------------------------------------------------


def test_loads_scores_in_committed_item_order_one_row_per_build(study):
    _, _, scores = study
    data = load(study)
    assert data.role == "validation"
    assert data.item_ids["summary"] == (30, 10, 20)
    for family in FAMILIES:
        built = data.arm("S4-avg", 50)[family]
        assert built.shape == (2, len(IDS[family]))
        assert built[0].tolist() == scores[("S4-avg", 50, 1)][family]
        assert built[1].tolist() == scores[("S4-avg", 50, 2)][family]
        assert data.arm("Full", 0)[family].shape == (1, len(IDS[family]))


def test_record_order_in_the_file_does_not_matter(study):
    runs, _, scores = study
    folder = run_dir(runs, "validation", "S4-avg", 50, 1)
    path = folder / "records.math.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(reversed(lines)) + "\n")
    data = load(study)
    assert data.arm("S4-avg", 50)["math"][0].tolist() == scores[("S4-avg", 50, 1)]["math"]


def test_summary_score_comes_from_the_verdict_file_and_the_record_stays_null(study):
    runs, _, scores = study
    row = json.loads((run_dir(runs, "validation", "Full", 0, 0) / "records.summary.jsonl").read_text().splitlines()[0])
    assert row["score"] is None
    data = load(study)
    assert data.full("summary").tolist() == scores[("Full", 0, 0)]["summary"]


def test_a_summary_record_that_already_carries_the_verdict_score_is_accepted(study):
    runs, _, scores = study
    folder = run_dir(runs, "validation", "Full", 0, 0)
    rows = [
        record("Full", 0, 0, "validation", "summary", i, s)
        for i, s in zip(IDS["summary"], scores[("Full", 0, 0)]["summary"], strict=True)
    ]
    write_run(runs, "validation", "Full", 0, 0, {"summary": rows})
    assert folder.exists()
    load(study)


def test_runs_outside_the_plan_are_ignored(study):
    runs, _, _ = study
    (runs / "validation" / "S9-extra" / "r50" / "D1").mkdir(parents=True)
    load(study)


def test_format_counts_and_identity_differences_are_read(study):
    runs, _, _ = study
    folder = write_run(runs, "validation", "S4-avg", 50, 1, {})  # keep the folder, rewrite math below
    rows = [
        record(
            "S4-avg",
            50,
            1,
            "validation",
            "math",
            5,
            0,
            format={"empty": True, "cut": False, "repeat": False, "unparseable": True},
        ),
        record(
            "S4-avg",
            50,
            1,
            "validation",
            "math",
            6,
            1,
            format={"empty": False, "cut": True, "repeat": False, "unparseable": False},
        ),
        record(
            "S4-avg",
            50,
            1,
            "validation",
            "math",
            7,
            1,
            format={"empty": False, "cut": False, "repeat": True, "unparseable": False},
        ),
        record(
            "S4-avg",
            50,
            1,
            "validation",
            "math",
            8,
            1,
            format={"empty": False, "cut": False, "repeat": False, "unparseable": True},
        ),
    ]
    (folder / "records.math.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    # Identity answers differ from Full on item 6 of math only
    for arm in ("Full", "Identity"):
        path = run_dir(runs, "validation", arm, 0, 0) / "records.math.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if arm == "Identity":
            rows[1]["output"] = "something else"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    data = load(study)
    counts = data.format_counts[("S4-avg", 50, 1, "math")]
    assert counts.n_items == 4
    assert counts.flags == {"empty": 1, "cut": 1, "repeat": 1, "unparseable": 2}
    assert counts.any_flag == 4
    # A0.15: a cut or repeated answer keeps its metric's score, and the correct ones are counted (items 6 and 7)
    assert counts.cut_or_repeat_scored_correct == 2
    # an empty or unparseable answer must score 0: item 8 breaks that, and the count shows it (expected 0)
    assert counts.empty_or_unparseable_scored_correct == 1
    assert data.identity_differences["math"] == 1
    assert data.identity_differences["code"] == 0


def test_sources_hash_every_file_read_and_are_stable(study):
    first, second = load(study), load(study)
    assert first.sources == second.sources
    assert any(p.endswith("verdicts.jsonl") for p in first.sources)
    assert any(p.endswith("records.math.jsonl") for p in first.sources)
    assert any(p.endswith("math.validation.json") for p in first.sources)
    assert all(len(h) == 64 for h in first.sources.values())


# ---- what is missing, said exactly ---------------------------------------------------------------------------


def test_a_missing_run_folder_is_named_once(study):
    runs, _, _ = study
    import shutil

    shutil.rmtree(run_dir(runs, "validation", "S4-avg", 50, 2))
    problems = problems_of(study)
    assert problems == [f"missing run folder: {run_dir(runs, 'validation', 'S4-avg', 50, 2)}"]


def test_a_missing_records_file_is_named(study):
    runs, _, _ = study
    path = run_dir(runs, "validation", "S4-avg", 50, 1) / "records.code.jsonl"
    path.unlink()
    assert problems_of(study) == [f"missing records file: {path}"]


def test_a_missing_or_broken_meta_file_is_named(study):
    runs, _, _ = study
    meta = run_dir(runs, "validation", "S4-avg", 50, 1) / "meta.json"
    meta.unlink()
    assert problems_of(study) == [f"missing meta.json: {meta}"]
    meta.write_text("not json")
    assert any("invalid meta.json" in p and str(meta) in p for p in problems_of(study))
    meta.write_text("[1]")
    assert any("meta.json is not a JSON object" in p for p in problems_of(study))


def test_the_full_run_missing_is_reported_with_its_folder(study):
    runs, _, _ = study
    import shutil

    shutil.rmtree(run_dir(runs, "validation", "Full", 0, 0))
    problems = problems_of(study)
    assert f"missing run folder: {run_dir(runs, 'validation', 'Full', 0, 0)}" in problems


def test_the_item_file_missing_is_named(study):
    _, items, _ = study
    (items / "math.validation.json").unlink()
    problems = problems_of(study)
    assert f"missing item file: {items / 'math.validation.json'}" in problems


def test_every_problem_is_reported_together_not_only_the_first(study):
    runs, _, _ = study
    import shutil

    shutil.rmtree(run_dir(runs, "validation", "S4-avg", 50, 2))
    (run_dir(runs, "validation", "Identity", 0, 0) / "records.code.jsonl").unlink()
    problems = problems_of(study)
    assert len(problems) == 2


def test_the_error_message_lists_the_problems_and_counts_them(study):
    runs, _, _ = study
    (run_dir(runs, "validation", "Identity", 0, 0) / "records.code.jsonl").unlink()
    with pytest.raises(LoadError) as info:
        load(study)
    text = str(info.value)
    assert "1 problem" in text and "records.code.jsonl" in text and "validation" in text


# ---- item ids -------------------------------------------------------------------------------------------------


def rewrite(runs, arm, rate, draw, family, rows):
    path = run_dir(runs, "validation", arm, rate, draw) / f"records.{family}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def math_rows(arm, rate, draw, ids, score=1):
    return [record(arm, rate, draw, "validation", "math", i, score) for i in ids]


def test_missing_and_unexpected_item_ids_are_listed(study):
    runs, _, _ = study
    path = rewrite(runs, "S4-avg", 50, 1, "math", math_rows("S4-avg", 50, 1, [5, 6, 99]))
    problems = problems_of(study)
    assert len(problems) == 1
    assert str(path) in problems[0]
    assert "missing item ids [7, 8]" in problems[0]
    assert "unexpected item ids [99]" in problems[0]


def test_a_duplicated_item_id_is_an_error_even_when_the_set_is_right(study):
    runs, _, _ = study
    path = rewrite(runs, "S4-avg", 50, 1, "math", math_rows("S4-avg", 50, 1, [5, 6, 7, 8, 8]))
    problems = problems_of(study)
    assert len(problems) == 1 and str(path) in problems[0]
    assert "duplicated item ids [8]" in problems[0]


def test_a_duplicate_that_replaces_an_item_is_still_reported(study):
    runs, _, _ = study
    rewrite(runs, "S4-avg", 50, 1, "math", math_rows("S4-avg", 50, 1, [5, 6, 7, 7]))
    problem = problems_of(study)[0]
    assert "missing item ids [8]" in problem and "duplicated item ids [7]" in problem


def test_an_empty_records_file_reports_every_id_missing(study):
    runs, _, _ = study
    rewrite(runs, "S4-avg", 50, 1, "math", [])
    assert "missing item ids [5, 6, 7, 8]" in problems_of(study)[0]


def test_long_id_lists_are_cut_after_twenty_with_a_count(tmp_path):
    ids = {f: list(range(100, 100 + (30 if f == "math" else 2))) for f in FAMILIES}
    runs, items = tmp_path / "runs", tmp_path / "items"
    scores = {key: {f: [1] * len(ids[f]) for f in FAMILIES} for key in PLAN.expected_runs()}
    write_study(runs, items, "validation", scores, ids)
    rewrite(runs, "S4-avg", 50, 1, "math", [])
    problem = problems_of((runs, items, None))[0]
    assert "missing item ids [100, 101" in problem and "(30 in all, first 20 shown)" in problem


# ---- scores: never silently dropped -------------------------------------------------------------------------------


def test_a_null_score_outside_summary_is_a_pending_score_error(study):
    runs, _, _ = study
    rows = math_rows("S4-avg", 50, 1, [5, 6, 7, 8])
    rows[2]["score"] = None
    path = rewrite(runs, "S4-avg", 50, 1, "math", rows)
    problems = problems_of(study)
    assert len(problems) == 1
    assert str(path) in problems[0] and "pending score" in problems[0] and "[7]" in problems[0]


@pytest.mark.parametrize("bad", [2, -1, 0.5, 1.0, True, "1"])
def test_a_score_other_than_integer_zero_or_one_is_an_error(study, bad):
    runs, _, _ = study
    rows = math_rows("S4-avg", 50, 1, [5, 6, 7, 8])
    rows[0]["score"] = bad
    rewrite(runs, "S4-avg", 50, 1, "math", rows)
    assert any("score must be 0 or 1" in p and "[5]" in p for p in problems_of(study))


def test_a_pending_verdict_is_an_error(study):
    runs, _, _ = study
    path = runs / "validation" / "jury" / "verdicts.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    for line in lines:
        if line["key"] == "S4-avg|50|1|10":
            line["accepted"] = None
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    problems = problems_of(study)
    assert any("pending jury verdict" in p and "S4-avg|50|1|10" in p for p in problems)


def test_a_missing_verdict_is_an_error_naming_the_run_and_the_item(study):
    runs, _, _ = study
    path = runs / "validation" / "jury" / "verdicts.jsonl"
    lines = [
        json.loads(line) for line in path.read_text().splitlines() if not line.startswith('{"key": "S4-avg|50|2|20"')
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    problems = problems_of(study)
    assert len(problems) == 1
    assert (
        "missing jury verdicts" in problems[0]
        and "S4-avg" in problems[0]
        and "r50" in problems[0]
        and "D2" in problems[0]
    )
    assert "[20]" in problems[0]


def test_a_summary_with_a_record_score_but_no_verdict_is_still_missing(study):
    runs, _, _ = study
    path = runs / "validation" / "jury" / "verdicts.jsonl"
    lines = [line for line in path.read_text().splitlines() if '"S4-avg|50|1|30"' not in line]
    path.write_text("\n".join(lines) + "\n")
    rows = [record("S4-avg", 50, 1, "validation", "summary", i, 1) for i in IDS["summary"]]
    rewrite(runs, "S4-avg", 50, 1, "summary", rows)
    assert any("missing jury verdicts" in p and "[30]" in p for p in problems_of(study))


def test_the_verdict_file_missing_is_named(study):
    runs, _, _ = study
    path = runs / "validation" / "jury" / "verdicts.jsonl"
    path.unlink()
    assert f"missing jury verdict file: {path}" in problems_of(study)


def test_a_record_score_that_contradicts_the_verdict_is_an_error(study):
    runs, _, scores = study
    wrong = [1 - s for s in scores[("S4-avg", 50, 1)]["summary"]]
    rows = [record("S4-avg", 50, 1, "validation", "summary", i, s) for i, s in zip(IDS["summary"], wrong, strict=True)]
    rewrite(runs, "S4-avg", 50, 1, "summary", rows)
    assert any("contradicts the jury verdict" in p for p in problems_of(study))


def test_a_duplicated_verdict_key_is_an_error(study):
    runs, _, _ = study
    path = runs / "validation" / "jury" / "verdicts.jsonl"
    first = path.read_text().splitlines()[0]
    path.write_text(path.read_text() + first + "\n")
    assert any("duplicated jury verdict key" in p for p in problems_of(study))


def test_a_malformed_verdict_line_and_key_are_errors(study):
    runs, _, _ = study
    path = runs / "validation" / "jury" / "verdicts.jsonl"
    path.write_text(path.read_text() + "not json\n" + json.dumps({"key": "a|b", "accepted": True, "votes": []}) + "\n")
    problems = problems_of(study)
    assert any("invalid JSON" in p and "verdicts.jsonl" in p for p in problems)
    assert any("malformed jury verdict key 'a|b'" in p for p in problems)


def test_a_verdict_accepted_must_be_a_boolean(study):
    runs, _, _ = study
    path = runs / "validation" / "jury" / "verdicts.jsonl"
    path.write_text(path.read_text() + json.dumps({"key": "S4-avg|50|1|10", "accepted": 1, "votes": []}) + "\n")
    assert any("accepted must be true, false or null" in p for p in problems_of(study))


# ---- the record schema ------------------------------------------------------------------------------------------


def test_a_field_that_disagrees_with_the_folder_is_an_error(study):
    runs, _, _ = study
    rows = math_rows("S4-avg", 50, 1, [5, 6, 7, 8])
    rows[1]["arm"] = "S1-avg"
    rows[2]["draw"] = 2
    rows[3]["family"] = "code"
    rewrite(runs, "S4-avg", 50, 1, "math", rows)
    problems = problems_of(study)
    assert any("'arm' is 'S1-avg', expected 'S4-avg'" in p for p in problems)
    assert any("'draw' is 2, expected 1" in p for p in problems)
    assert any("'family' is 'code', expected 'math'" in p for p in problems)


def test_a_role_that_disagrees_is_an_error(study):
    runs, _, _ = study
    rows = math_rows("S4-avg", 50, 1, [5, 6, 7, 8])
    rows[0]["role"] = "test"
    rewrite(runs, "S4-avg", 50, 1, "math", rows)
    assert any("'role' is 'test', expected 'validation'" in p for p in problems_of(study))


def test_missing_keys_and_wrong_types_are_errors(study):
    runs, _, _ = study
    rows = math_rows("S4-avg", 50, 1, [5, 6, 7, 8])
    del rows[0]["n_gen"]
    rows[1]["n_prompt"] = -3
    rows[2]["output"] = 5
    rows[3]["item_id"] = "8"
    rewrite(runs, "S4-avg", 50, 1, "math", rows)
    problems = " ".join(problems_of(study))
    assert "missing keys ['n_gen']" in problems
    assert "n_prompt" in problems and "output" in problems and "item_id" in problems


def test_a_bad_format_dict_and_a_bad_aux_are_errors(study):
    runs, _, _ = study
    rows = math_rows("S4-avg", 50, 1, [5, 6, 7, 8])
    rows[0]["format"] = {"empty": False, "cut": False, "repeat": False}
    rows[1]["format"] = {"empty": 0, "cut": False, "repeat": False, "unparseable": False}
    rows[2]["aux"] = {"em": 1}
    rewrite(runs, "S4-avg", 50, 1, "math", rows)
    problems = " ".join(problems_of(study))
    assert "format must have exactly" in problems and "four booleans" in problems
    assert "aux must be {} outside short_qa" in problems


def test_short_qa_aux_needs_em_and_f1(study):
    runs, _, _ = study
    rows = [record("S4-avg", 50, 1, "validation", "short_qa", i, 1) for i in IDS["short_qa"]]
    rows[0]["aux"] = {"em": 1}
    rows[1]["aux"] = {"em": 2, "f1": 0.5}
    rows[2]["aux"] = {"em": 1, "f1": 1.5}
    rewrite(runs, "S4-avg", 50, 1, "short_qa", rows)
    problems = problems_of(study)
    assert any("aux must be" in p and "short_qa" in p for p in problems)
    assert len([p for p in problems if "aux" in p]) >= 1


def test_a_malformed_json_line_names_file_and_line(study):
    runs, _, _ = study
    path = run_dir(runs, "validation", "S4-avg", 50, 1) / "records.math.jsonl"
    lines = path.read_text().splitlines()
    lines[1] = "{broken"
    path.write_text("\n".join(lines) + "\n")
    assert any(f"{path}:2: invalid JSON" in p for p in problems_of(study))


# ---- other roles, no result -------------------------------------------------------------------------------------


def test_an_unknown_role_is_refused(study):
    with pytest.raises(ValueError, match="role"):
        load(study, role="train")


def test_no_partial_data_is_returned_when_anything_is_missing(study):
    runs, _, _ = study
    (run_dir(runs, "validation", "Identity", 0, 0) / "records.code.jsonl").unlink()
    with pytest.raises(LoadError):
        load(study)


def test_loaded_arrays_are_unsigned_bytes(study):
    data = load(study)
    assert data.arm("S4-avg", 50)["math"].dtype == np.uint8


def test_write_items_helper_is_what_the_loader_reads(tmp_path):
    write_items(tmp_path, "validation", {"math": [3, 1, 2]})
    from soup_analysis.loading import load_item_ids

    assert load_item_ids(tmp_path, "math", "validation") == (3, 1, 2)


def test_item_file_with_duplicate_ids_is_refused(tmp_path):
    write_items(tmp_path, "validation", {"math": [3, 1, 3]})
    from soup_analysis.loading import load_item_ids

    with pytest.raises(LoadError, match="duplicate"):
        load_item_ids(tmp_path, "math", "validation")


def test_verdicts_helper_round_trip(tmp_path):
    path = write_verdicts(tmp_path, "validation", {"A|0|0|1": True})
    assert json.loads(path.read_text())["key"] == "A|0|0|1"


def test_a_file_that_is_not_utf8_is_a_problem_not_a_crash(study):
    runs, _, _ = study
    path = run_dir(runs, "validation", "S4-avg", 50, 1) / "records.math.jsonl"
    path.write_bytes(b'{"arm": "\xff\xfe"}\n')
    problems = problems_of(study)
    assert any("not valid UTF-8" in p and str(path) in p for p in problems)
