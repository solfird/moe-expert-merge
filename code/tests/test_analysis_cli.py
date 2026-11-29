"""soup_analysis.cli and the two tools: make_tables.py and gate_simulation.py."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from analysis_support import latent_scores, write_study

from soup_analysis import cli
from soup_analysis.schema import FAMILIES, StudyPlan

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent / "measurements"
IDS = {
    "summary": list(range(100, 112)),
    "math": list(range(20, 36)),
    "code": list(range(500, 512)),
    "short_qa": list(range(1, 9)),
    "classification": list(range(60, 68)),
}
ARMS = ("P-random", "P-freq", "P-REAP", "P-HOPE", "S1-avg", "S1-rep", "S4-avg", "S4-rep")
PLAN = StudyPlan(
    arms={"Full": (0,), "Identity": (0,), "No-model": (0,), **dict.fromkeys(ARMS, (25, 50))},
    draws=(1, 2, 3, 4, 5),
    families=FAMILIES,
    eligible_soup_arms=("S1-avg", "S4-avg"),
)


def synthetic_scores(seed=0, boost=0.0):
    rng = np.random.default_rng(seed)
    scores = {}
    for family, ids in IDS.items():
        n = len(ids)
        difficulty = rng.standard_normal(n)
        full = latent_scores(rng, difficulty, 0.7, 1, 0.8)[0]
        scores[("Full", 0, 0)] = {**scores.get(("Full", 0, 0), {}), family: full.tolist()}
        scores[("Identity", 0, 0)] = {**scores.get(("Identity", 0, 0), {}), family: full.tolist()}
        scores[("No-model", 0, 0)] = {**scores.get(("No-model", 0, 0), {}), family: [0] * n}
        for arm in ARMS:
            for rate in (25, 50):
                p = 0.6 + (boost if arm == "S4-avg" else 0.0)
                built = latent_scores(rng, difficulty, p, 5, 0.8)
                for draw in range(1, 6):
                    key = (arm, rate, draw)
                    scores[key] = {**scores.get(key, {}), family: built[draw - 1].tolist()}
    return scores


@pytest.fixture
def study(tmp_path):
    runs, items = tmp_path / "runs", tmp_path / "items"
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(PLAN.to_dict()))
    return tmp_path, runs, items, plan_path


def write_role(study, role, **kw):
    _, runs, items, _ = study
    write_study(runs, items, role, synthetic_scores(**kw), IDS)


def run(study, role, *extra, capsys):
    tmp, runs, items, plan = study
    argv = [
        "--role", role, "--runs", str(runs), "--items", str(items), "--plan", str(plan),
        "--json", str(tmp / f"tables.{role}.json"), "--n-boot", "100", "--n-perm", "199", *extra,
    ]  # fmt: skip
    code = cli.make_tables_main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_validation_prints_markdown_writes_json_and_the_selection_on_request(study, capsys):
    tmp = study[0]
    write_role(study, "validation", boost=0.15)
    selection_path = tmp / "analysis" / "selection.json"
    code, out, err = run(study, "validation", "--selection", str(selection_path), "--write-selection", capsys=capsys)
    assert code == 0, err
    assert "## Primary measure" in out and "NOT PROTOCOL SETTINGS" in out
    tables = json.loads((tmp / "tables.validation.json").read_text())
    assert tables["role"] == "validation" and tables["selection"]["rates"]["50"]["soup_arm"] in ("S1-avg", "S4-avg")
    written = json.loads(selection_path.read_text())
    assert written["role"] == "validation" and written["rates"]["50"] == tables["selection"]["rates"]["50"]
    # A0.15: the eligible list comes from the plan and is written explicitly; the controls are never selected
    assert written["eligible_soup_arms"] == ["S1-avg", "S4-avg"]
    assert written["controls"] == {"S1-avg": "S1-rep", "S4-avg": "S4-rep"}
    assert set(written["rates"]["50"]["soup_values"]) == {"S1-avg", "S4-avg"}


def test_the_selection_is_not_written_without_the_flag(study, capsys):
    tmp = study[0]
    write_role(study, "validation")
    selection_path = tmp / "analysis" / "selection.json"
    code, _, _ = run(study, "validation", "--selection", str(selection_path), capsys=capsys)
    assert code == 0 and not selection_path.exists()


def test_a_second_different_selection_is_refused(study, capsys):
    tmp = study[0]
    write_role(study, "validation", boost=0.15)
    selection_path = tmp / "analysis" / "selection.json"
    assert run(study, "validation", "--selection", str(selection_path), "--write-selection", capsys=capsys)[0] == 0
    selection_path.write_text(selection_path.read_text().replace("S4-avg", "S1-avg"))
    code, _, err = run(study, "validation", "--selection", str(selection_path), "--write-selection", capsys=capsys)
    assert code == 2 and "already exists" in err


def test_missing_runs_are_printed_exactly_and_the_exit_code_is_2(study, capsys):
    write_role(study, "validation")
    import shutil

    shutil.rmtree(study[1] / "validation" / "S4-avg" / "r25" / "D3")
    code, out, err = run(study, "validation", capsys=capsys)
    assert code == 2 and out == ""
    assert "1 problem" in err and str(study[1] / "validation" / "S4-avg" / "r25" / "D3") in err


def test_the_tables_json_is_deterministic_and_markdown_too(study, capsys):
    tmp = study[0]
    write_role(study, "validation")
    _, out1, _ = run(study, "validation", capsys=capsys)
    first = (tmp / "tables.validation.json").read_text()
    _, out2, _ = run(study, "validation", capsys=capsys)
    assert out1 == out2 and first == (tmp / "tables.validation.json").read_text()
    json.loads(first)


def git(repo, *args):
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
    }
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, env=env)


def test_the_test_role_runs_the_gate_from_a_committed_selection_only(study, capsys):
    tmp = study[0]
    write_role(study, "validation", boost=0.15)
    write_role(study, "test", seed=5, boost=0.3)
    git(tmp, "init", "-q")
    selection_path = tmp / "analysis" / "selection.json"
    assert run(study, "validation", "--selection", str(selection_path), "--write-selection", capsys=capsys)[0] == 0
    # not committed yet: refused, nothing computed from test data
    code, out, err = run(study, "test", "--selection", str(selection_path), capsys=capsys)
    assert code == 2 and "not committed" in err and out == ""
    git(tmp, "add", "analysis/selection.json")
    git(tmp, "commit", "-q", "-m", "selection")
    code, out, err = run(study, "test", "--selection", str(selection_path), capsys=capsys)
    assert code == 0, err
    assert "## Gate (test)" in out
    tables = json.loads((tmp / "tables.test.json").read_text())
    assert (
        tables["gate"]["order"] == [50, 25]
        and tables["gate"]["rates"][0]["soup_arm"] == tables["selection"]["rates"]["50"]["soup_arm"]
    )


def test_the_test_role_without_a_selection_file_fails_and_does_not_select(study, capsys):
    tmp = study[0]
    write_role(study, "test")
    code, out, err = run(study, "test", "--selection", str(tmp / "analysis" / "selection.json"), capsys=capsys)
    assert code == 2 and "selection file not found" in err and out == ""


def test_write_selection_on_the_test_role_is_refused(study, capsys):
    tmp = study[0]
    write_role(study, "test")
    code, _, err = run(
        study, "test", "--selection", str(tmp / "analysis" / "selection.json"), "--write-selection", capsys=capsys
    )
    assert code == 2 and "validation" in err


def test_the_tools_are_thin_and_run_from_any_directory(study, tmp_path):
    write_role(study, "validation")
    tmp, runs, items, plan = study
    result = subprocess.run(
        [
            sys.executable, str(CODE / "tools" / "make_tables.py"), "--role", "validation", "--runs", str(runs),
            "--items", str(items), "--plan", str(plan), "--json", str(tmp / "out.json"), "--n-boot", "50",
        ],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    assert "# Tables, role validation" in result.stdout
    assert (tmp / "out.json").exists()


def test_the_simulation_tool_prints_every_scenario_and_the_run_time(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"n_sims": 4, "n_perm": 99, "n_boot": 50}))
    out_json = tmp_path / "sim.json"
    result = subprocess.run(
        [sys.executable, str(CODE / "tools" / "gate_simulation.py"), "--config", str(config), "--json", str(out_json)],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    assert "PLACEHOLDER" in result.stdout and "Run time" in result.stdout and "4 simulations" in result.stdout
    report = json.loads(out_json.read_text())
    assert [s["scenario"] for s in report["scenarios"]] == ["null", "null_without_build_variance", "alternative"]
    assert report["config"]["sizes"]["validation"] == {"summary": 100, "math": 200, "code": 150}


def test_the_simulation_cli_overrides_sims_and_seed_and_takes_the_manifest(tmp_path, capsys):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"n_perm": 99, "n_boot": 50}))
    code = cli.gate_simulation_main(
        [
            "--config",
            str(config),
            "--n-sims",
            "3",
            "--seed",
            "11",
            "--json",
            str(tmp_path / "s.json"),
            "--manifest",
            str(ROOT / "items" / "MANIFEST.json"),
        ]
    )
    assert code == 0
    report = json.loads((tmp_path / "s.json").read_text())
    assert report["config"]["n_sims"] == 3 and report["config"]["seed"] == 11
    assert "3 simulations" in capsys.readouterr().out


def test_the_simulation_tool_runs_the_standard_grid_on_request(tmp_path, capsys):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"n_perm": 49, "n_boot": 20}))
    code = cli.gate_simulation_main(
        ["--config", str(config), "--n-sims", "2", "--grid", "--json", str(tmp_path / "grid.json")]
    )
    assert code == 0
    report = json.loads((tmp_path / "grid.json").read_text())
    assert len(report["scenarios"]) == 9 and report["config"]["placeholder"] is True
    out = capsys.readouterr().out
    assert "PLACEHOLDER" in out and "alt_5.0pts_build_sd_2.0" in out and "Run time" in out
