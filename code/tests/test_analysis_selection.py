"""soup_analysis.selection: the arm chosen on validation, and the committed file that carries it to the test."""

import json
import subprocess

import pytest
from analysis_support import level_data

from soup_analysis import selection
from soup_analysis.selection import Selection, SelectionError


def all_arms(**overrides):
    base = {
        "S1-avg": 0.50,
        "S1-rep": 0.40,
        "S4-avg": 0.65,
        "S4-rep": 0.45,
        "S4-rand": 0.30,
        "S4-sal": 0.60,
        "P-freq": 0.35,
        "P-REAP": 0.55,
        "P-HOPE": 0.50,
        "P-random": 0.10,
        "M-fold": 0.60,
        "B-soup4": 0.90,
    }
    base.update(overrides)
    levels = {}
    for arm, level in base.items():
        levels[(arm, 50)] = level
        levels[(arm, 25)] = level if arm != "S4-sal" else 0.95  # at 25% S4-sal is best
    return levels


def pick(data, rate=50):
    return selection.select_arms(data, rates=(rate,)).rates[rate]


def pick_eligible(data, eligible, rate=50):
    return selection.select_arms(data, rates=(rate,), eligible=eligible).rates[rate]


def test_best_soup_arm_and_best_pruning_arm_by_primary_measure_at_each_rate():
    chosen = selection.select_arms(level_data(all_arms()))
    assert chosen.role == "validation"
    assert chosen.rates[50].soup_arm == "S4-avg" and chosen.rates[50].pruning_arm == "P-REAP"
    assert chosen.rates[25].soup_arm == "S4-sal" and chosen.rates[25].pruning_arm == "P-REAP"


def test_only_the_eligible_soup_arms_are_candidates_and_only_three_pruning_arms():
    chosen = pick(level_data(all_arms()))
    assert set(chosen.soup_values) == {"S1-avg", "S4-avg", "S4-rand", "S4-sal"}  # eligible and present
    assert set(chosen.pruning_values) == {"P-freq", "P-REAP", "P-HOPE"}
    # B-soup4 (0.90), M-fold (0.60), P-random and the controls never enter, however high they score
    assert chosen.soup_arm == "S4-avg"


@pytest.mark.parametrize("control", ["S1-rep", "S4-rep"])
def test_a_control_is_never_selected_however_well_it_scores(control):
    data = level_data({**all_arms(), (control, 50): 0.99, (control, 25): 0.99})
    chosen = selection.select_arms(data)
    assert chosen.rates[50].soup_arm == "S4-avg" and chosen.rates[25].soup_arm == "S4-sal"
    assert control not in chosen.rates[50].soup_values and control not in chosen.rates[25].soup_values


def test_the_eligible_list_can_shrink_but_never_grow():
    data = level_data(all_arms())
    assert pick_eligible(data, ("S1-avg", "S4-sal")).soup_arm == "S4-sal"
    with pytest.raises(SelectionError, match="eligible"):
        selection.select_arms(data, eligible=("S1-avg", "S4-rep"))
    with pytest.raises(SelectionError, match="eligible"):
        selection.select_arms(data, eligible=("S4-avg", "M-fold"))


def test_an_eligible_arm_that_is_not_in_the_data_is_skipped_but_no_candidate_at_all_is_an_error():
    data = level_data({("S1-avg", 50): 0.5, ("S4-rep", 50): 0.9, ("P-REAP", 50): 0.3})
    assert pick(data).soup_arm == "S1-avg"
    with pytest.raises(SelectionError, match="eligible soup arm"):
        selection.select_arms(level_data({("S4-rep", 50): 0.9, ("P-REAP", 50): 0.3}), rates=(50,))


def test_the_primary_measure_of_the_arm_is_the_mean_over_its_five_builds():
    data = level_data({("S4-avg", 50): [0.9, 0.1, 0.1, 0.1, 0.1], ("S1-avg", 50): 0.4, ("P-REAP", 50): 0.3})
    chosen = pick(data)
    assert chosen.soup_arm == "S1-avg"  # 0.4 beats the mean 0.26 of S4-avg, although S4-avg has the best single build
    assert chosen.soup_values["S4-avg"] == pytest.approx(26.0)


def test_ties_go_to_the_arm_with_fewer_soups():
    data = level_data({("S4-avg", 50): 0.5, ("S1-avg", 50): 0.5, ("P-REAP", 50): 0.3})
    assert pick(data).soup_arm == "S1-avg"
    data = level_data({("S4-rand", 50): 0.5, ("S4-avg", 50): 0.5, ("S1-avg", 50): 0.5, ("P-REAP", 50): 0.3})
    assert pick(data).soup_arm == "S1-avg"  # three-way tie: fewer soups, then alphabetical


def test_ties_between_arms_with_the_same_number_of_soups_go_alphabetically_ignoring_case():
    data = level_data(
        {("S4-sal", 50): 0.5, ("S4-avg", 50): 0.5, ("S4-TIES", 50): 0.5, ("S4-align", 50): 0.5, ("P-REAP", 50): 0.3}
    )
    assert pick(data).soup_arm == "S4-align"
    data = level_data({("S4-sal", 50): 0.5, ("S4-TIES", 50): 0.5, ("P-REAP", 50): 0.3})
    assert pick(data).soup_arm == "S4-sal"  # "sal" before "TIES" when case is ignored


def test_a_tie_is_declared_within_float_noise(monkeypatch):
    data = level_data({("S4-avg", 50): 0.5, ("S1-avg", 50): 0.5, ("P-REAP", 50): 0.3})
    values = {("S4-avg", 50): 50.0 + 1e-12, ("S1-avg", 50): 50.0, ("P-REAP", 50): 30.0}
    monkeypatch.setattr(selection.measures, "primary_measure", lambda d, arm, rate: values[(arm, rate)])
    assert pick(data).soup_arm == "S1-avg"  # 1e-12 is rounding, not a lead: fewer soups wins the tie
    values[("S4-avg", 50)] = 50.0 + 1e-6
    assert pick(data).soup_arm == "S4-avg"


def test_a_clear_winner_beats_a_tie_rule():
    data = level_data({("S1-avg", 50): 0.5, ("S4-avg", 50): 0.55, ("P-REAP", 50): 0.3})
    assert pick(data).soup_arm == "S4-avg"


def test_pruning_ties_go_alphabetically_ignoring_case():
    levels = {("S1-avg", 50): 0.5, ("P-REAP", 50): 0.4, ("P-freq", 50): 0.4, ("P-HOPE", 50): 0.4}
    assert pick(level_data(levels)).pruning_arm == "P-freq"  # "p-freq" before "p-hope" before "p-reap"
    del levels[("P-freq", 50)]
    assert pick(level_data(levels)).pruning_arm == "P-HOPE"
    del levels[("P-HOPE", 50)]
    assert pick(level_data(levels)).pruning_arm == "P-REAP"
    assert pick(level_data({**levels, ("P-HOPE", 50): 0.45})).pruning_arm == "P-HOPE"  # a lead beats alphabetical order


def test_selection_is_read_for_each_rate_independently():
    levels = {
        ("S1-avg", 50): 0.5,
        ("S4-avg", 50): 0.4,
        ("P-REAP", 50): 0.3,
        ("S1-avg", 25): 0.4,
        ("S4-avg", 25): 0.5,
        ("P-REAP", 25): 0.3,
    }
    chosen = selection.select_arms(level_data(levels))
    assert chosen.rates[50].soup_arm == "S1-avg" and chosen.rates[25].soup_arm == "S4-avg"


@pytest.mark.parametrize("role", ["test", "design"])
def test_selection_is_refused_outside_the_validation_role(role):
    with pytest.raises(SelectionError, match="validation"):
        selection.select_arms(level_data(all_arms(), role=role))


def test_a_rate_without_soup_or_pruning_arms_is_an_error():
    with pytest.raises(SelectionError, match="soup arm"):
        selection.select_arms(level_data({("P-REAP", 50): 0.3, ("P-REAP", 25): 0.3}))
    with pytest.raises(SelectionError, match="pruning arm"):
        selection.select_arms(level_data({("S1-avg", 50): 0.3, ("S1-avg", 25): 0.3}))


def test_selection_is_deterministic():
    data = level_data(all_arms())
    assert selection.select_arms(data) == selection.select_arms(data)


# ---- the file ------------------------------------------------------------------------------------------------------


def test_selection_file_holds_role_rates_arms_values_and_a_digest_of_the_validation_files(tmp_path):
    data = level_data(all_arms())
    data.sources = {"runs/validation/S4-avg/r50/D1/records.math.jsonl": "ab" * 32}
    chosen = selection.select_arms(data)
    path = tmp_path / "analysis" / "selection.json"
    selection.write_selection(chosen, path)
    raw = json.loads(path.read_text())
    assert raw["role"] == "validation" and raw["schema"] == "soup-selection-v2"
    assert raw["eligible_soup_arms"] == ["S1-avg", "S4-avg", "S4-rand", "S4-sal", "S4-align", "S4-TIES"]
    assert raw["controls"] == {
        "S1-avg": "S1-rep",
        "S4-avg": "S4-rep",
        "S4-rand": "S4-rep",
        "S4-sal": "S4-rep",
        "S4-align": "S4-rep",
        "S4-TIES": "S4-rep",
    }
    assert raw["rates"]["50"]["soup_arm"] == "S4-avg" and raw["rates"]["50"]["pruning_arm"] == "P-REAP"
    assert raw["rates"]["25"]["soup_arm"] == "S4-sal"
    assert raw["rates"]["50"]["soup_values"]["S4-avg"] == pytest.approx(65.0)
    assert raw["n_source_files"] == 1 and len(raw["source_digest"]) == 64
    assert "tie_rule" in raw and "measure" in raw


def test_selection_round_trips_through_the_file(tmp_path):
    chosen = selection.select_arms(level_data(all_arms()))
    path = tmp_path / "selection.json"
    selection.write_selection(chosen, path)
    assert selection.load_selection(path) == chosen


def test_writing_the_same_selection_again_is_allowed_and_a_different_one_is_refused(tmp_path):
    path = tmp_path / "selection.json"
    chosen = selection.select_arms(level_data(all_arms()))
    selection.write_selection(chosen, path)
    selection.write_selection(chosen, path)
    other = selection.select_arms(level_data(all_arms(**{"S1-avg": 0.99})))
    with pytest.raises(SelectionError, match="already exists"):
        selection.write_selection(other, path)
    assert selection.load_selection(path) == chosen


def test_load_selection_refuses_a_missing_file_a_wrong_role_and_a_malformed_file(tmp_path):
    path = tmp_path / "selection.json"
    with pytest.raises(SelectionError, match="not found"):
        selection.load_selection(path)
    chosen = selection.select_arms(level_data(all_arms()))
    selection.write_selection(chosen, path)
    raw = json.loads(path.read_text())
    for mutate, message in [
        (lambda r: r.update(role="test"), "role"),
        (lambda r: r.update(schema="other"), "schema"),
        (lambda r: r["rates"].pop("25"), "rates"),
        (lambda r: r["rates"]["50"].update(soup_arm="P-REAP"), "eligible"),
        (lambda r: r["rates"]["50"].update(soup_arm="S4-rep"), "eligible"),
        (lambda r: r["rates"]["50"].update(pruning_arm="S4-avg"), "pruning"),
        (lambda r: r.pop("eligible_soup_arms"), "eligible_soup_arms"),
        (lambda r: r["eligible_soup_arms"].append("S4-rep"), "eligible"),
        (lambda r: r["eligible_soup_arms"].remove("S4-avg"), "eligible"),  # the selected arm must stay eligible
    ]:
        broken = json.loads(json.dumps(raw))
        mutate(broken)
        path.write_text(json.dumps(broken))
        with pytest.raises(SelectionError, match=message):
            selection.load_selection(path)
    path.write_text("{not json")
    with pytest.raises(SelectionError, match="not valid JSON"):
        selection.load_selection(path)


# ---- the committed file --------------------------------------------------------------------------


def git(repo, *args):
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
    }
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, env=env)


def test_the_selection_file_must_be_committed_and_unmodified(tmp_path):
    git(tmp_path, "init", "-q")
    path = tmp_path / "analysis" / "selection.json"
    selection.write_selection(selection.select_arms(level_data(all_arms())), path)
    with pytest.raises(SelectionError, match="not committed"):
        selection.verify_committed(path)  # untracked
    git(tmp_path, "add", "analysis/selection.json")
    with pytest.raises(SelectionError, match="not committed"):
        selection.verify_committed(path)  # staged only
    git(tmp_path, "commit", "-q", "-m", "selection")
    selection.verify_committed(path)
    path.write_text(path.read_text() + " ")
    with pytest.raises(SelectionError, match="modified"):
        selection.verify_committed(path)


def test_a_selection_file_outside_any_git_repository_is_refused(tmp_path):
    path = tmp_path / "selection.json"
    selection.write_selection(selection.select_arms(level_data(all_arms())), path)
    with pytest.raises(SelectionError, match="git"):
        selection.verify_committed(path)


def test_the_selection_records_the_eligible_list_it_was_made_from():
    data = level_data(all_arms())
    chosen = selection.select_arms(data, eligible=("S1-avg", "S4-avg", "S4-sal"))
    assert chosen.eligible_soup_arms == ("S1-avg", "S4-avg", "S4-sal")
    assert set(chosen.rates[50].soup_values) == {"S1-avg", "S4-avg", "S4-sal"}
    assert selection.select_arms(data).eligible_soup_arms == (
        "S1-avg",
        "S4-avg",
        "S4-rand",
        "S4-sal",
        "S4-align",
        "S4-TIES",
    )


def test_each_rate_selection_names_the_control_of_its_soup_arm():
    chosen = selection.select_arms(level_data(all_arms()))
    assert chosen.rates[50].control == "S4-rep" and chosen.rates[25].control == "S4-rep"
    assert pick(level_data({("S1-avg", 50): 0.7, ("S4-avg", 50): 0.5, ("P-REAP", 50): 0.3})).control == "S1-rep"


def test_selection_type_is_exported():
    assert Selection is selection.Selection
