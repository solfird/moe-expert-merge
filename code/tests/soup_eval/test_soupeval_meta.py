"""meta.json: what a run records about itself, and the check that a resumed run is the same run."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from soup_eval import config, meta

LIMITS = {
    "amendment": "A1",
    "max_new_tokens": {"summary": 120, "math": 512, "code": 512, "short_qa": 32, "classification": 8},
}


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
        cwd=repo, check=True, capture_output=True,
    )  # fmt: skip


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    (r / "a.txt").write_text("a")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "one")
    return r


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5_moe", "quantization": {"group_size": 64, "bits": 4, "mode": "affine"}})
    )
    return d


@pytest.fixture
def limits(tmp_path: Path) -> config.Limits:
    p = tmp_path / "limits.json"
    p.write_text(json.dumps(LIMITS))
    return config.load_limits(p)


def collect(repo: Path, model_dir: Path | None, limits: config.Limits, **over: object) -> dict:
    args: dict = {
        "role": "design", "arm": "P-REAP", "rate": 50, "draw": 1, "families": ("math", "code"), "limits": limits,
        "items_dir": Path(__file__).resolve().parents[3] / "measurements" / "items",
        "model_dir": model_dir, "model_revision": "abc123",
        "plan_path": None, "redirect_path": None, "repo_root": repo,
    }  # fmt: skip
    args.update(over)
    return meta.collect_meta(**args)


def test_the_record_of_a_run(repo: Path, model_dir: Path, limits: config.Limits, tmp_path: Path) -> None:
    plan = tmp_path / "plan.json"
    plan.write_text('{"kept": [1]}')
    m = collect(repo, model_dir, limits, plan_path=plan)
    assert (m["arm"], m["rate"], m["draw"], m["role"]) == ("P-REAP", 50, 1, "design")
    assert m["families"] == ["math", "code"]
    assert m["model"]["revision"] == "abc123"
    assert m["model"]["quantization"] == {"group_size": 64, "bits": 4, "mode": "affine"}
    assert len(m["model"]["config_sha256"]) == 64
    assert m["plan"]["sha256"] == meta.file_sha256(plan) and m["plan"]["path"].endswith("plan.json")
    assert m["limits"]["max_new_tokens"] == LIMITS["max_new_tokens"] and len(m["limits"]["sha256"]) == 64
    assert m["limits"]["amendment"] == "A1"
    assert set(m["datasets"]) == {"openai/gsm8k", "google-research-datasets/mbpp"}
    assert all(len(v["revision"]) == 40 for v in m["datasets"].values())
    assert set(m["items"]) == {"math", "code"} and len(m["items"]["math"]["sha256"]) == 64
    assert len(m["prompts"]["sha256"]) == 64 and m["prompts"]["parser_version"]
    assert m["sandbox"]["image"].startswith("python@sha256:")
    assert m["git"]["commit"] and len(m["git"]["commit"]) == 40 and m["git"]["dirty"] is False
    assert set(m["host"]) >= {"node", "system", "machine", "python"}
    assert "numpy" in m["libraries"] and "mlx" in m["libraries"]
    assert m["redirect"] is None
    assert m["conversion_recipe"]["folder_quantization"] == {"group_size": 64, "bits": 4, "mode": "affine"}


def test_the_repeat_number_is_recorded(repo: Path, model_dir: Path, limits: config.Limits) -> None:
    assert collect(repo, model_dir, limits)["repeat"] == 0
    assert collect(repo, model_dir, limits, repeat=2)["repeat"] == 2


def test_a_resume_of_another_repeat_is_refused(
    tmp_path: Path, repo: Path, model_dir: Path, limits: config.Limits
) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    meta.begin_session(folder, collect(repo, model_dir, limits, repeat=1), now="t0", limit=None)
    with pytest.raises(meta.MetaMismatch, match="repeat"):
        meta.begin_session(folder, collect(repo, model_dir, limits, repeat=2), now="t1", limit=None)


def test_the_sandbox_block_only_appears_for_a_run_with_code(repo: Path, model_dir: Path, limits: config.Limits) -> None:
    assert collect(repo, model_dir, limits, families=("math",))["sandbox"] is None


def test_dirty_tree_is_recorded(repo: Path, model_dir: Path, limits: config.Limits) -> None:
    (repo / "a.txt").write_text("changed")
    assert collect(repo, model_dir, limits)["git"]["dirty"] is True


def test_not_a_git_repo_gives_null_commit(tmp_path: Path, model_dir: Path, limits: config.Limits) -> None:
    empty = tmp_path / "nogit"
    empty.mkdir()
    assert collect(empty, model_dir, limits)["git"] == {"commit": None, "dirty": None}


def test_a_baseline_without_a_model(repo: Path, limits: config.Limits) -> None:
    m = collect(repo, None, limits, arm="No-model", rate=0, draw=0, model_revision=None)
    assert m["model"] is None and m["plan"] is None


def test_the_plan_file_must_exist(repo: Path, model_dir: Path, limits: config.Limits, tmp_path: Path) -> None:
    with pytest.raises(meta.MetaError, match="plan"):
        collect(repo, model_dir, limits, plan_path=tmp_path / "missing.json")


def test_the_redirect_spec_is_recorded_by_hash(
    repo: Path, model_dir: Path, limits: config.Limits, tmp_path: Path
) -> None:
    spec = tmp_path / "redirect.json"
    spec.write_text("{}")
    m = collect(repo, model_dir, limits, arm="B-zero", redirect_path=spec)
    assert m["redirect"]["sha256"] == meta.file_sha256(spec)


# ---- starting, resuming, finishing --------------------------------------------------------------------------


def test_start_creates_meta_with_a_session(tmp_path: Path, repo: Path, model_dir: Path, limits: config.Limits) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    static = collect(repo, model_dir, limits)
    started = meta.begin_session(folder, static, now="2026-11-20T10:00:00+00:00", limit=None)
    on_disk = json.loads((folder / "meta.json").read_text())
    assert on_disk == started
    assert on_disk["start_time"] == "2026-11-20T10:00:00+00:00" and on_disk["end_time"] is None
    assert on_disk["sessions"] == [{"start": "2026-11-20T10:00:00+00:00", "end": None, "limit": None, "written": {}}]


def test_finish_records_the_end_and_what_was_written(
    tmp_path: Path, repo: Path, model_dir: Path, limits: config.Limits
) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    meta.begin_session(folder, collect(repo, model_dir, limits), now="t0", limit=5)
    done = meta.end_session(folder, now="t1", written={"math": 3})
    assert done["end_time"] == "t1"
    assert done["sessions"][-1] == {"start": "t0", "end": "t1", "limit": 5, "written": {"math": 3}}


def test_a_resume_keeps_the_first_start_and_adds_a_session(
    tmp_path: Path, repo: Path, model_dir: Path, limits: config.Limits
) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    static = collect(repo, model_dir, limits)
    meta.begin_session(folder, static, now="t0", limit=None)
    meta.end_session(folder, now="t1", written={"math": 2})
    again = meta.begin_session(
        folder, collect(repo, model_dir, limits, families=("math", "code")), now="t2", limit=None
    )
    assert again["start_time"] == "t0" and again["end_time"] is None
    assert [s["start"] for s in again["sessions"]] == ["t0", "t2"]
    assert again["families"] == ["math", "code"]


@pytest.mark.parametrize(
    "change",
    [
        {"model_revision": "other"},
        {"arm": "P-freq"},
        {"rate": 25},
        {"draw": 2},
    ],
)
def test_a_resume_of_another_run_is_refused(
    tmp_path: Path, repo: Path, model_dir: Path, limits: config.Limits, change: dict
) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    meta.begin_session(folder, collect(repo, model_dir, limits), now="t0", limit=None)
    with pytest.raises(meta.MetaMismatch):
        meta.begin_session(folder, collect(repo, model_dir, limits, **change), now="t1", limit=None)


def test_a_resume_with_other_limits_plan_or_model_files_is_refused(
    tmp_path: Path, repo: Path, model_dir: Path, limits: config.Limits
) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    plan = tmp_path / "plan.json"
    plan.write_text("1")
    meta.begin_session(folder, collect(repo, model_dir, limits, plan_path=plan), now="t0", limit=None)
    plan.write_text("2")
    with pytest.raises(meta.MetaMismatch, match="plan"):
        meta.begin_session(folder, collect(repo, model_dir, limits, plan_path=plan), now="t1", limit=None)
    plan.write_text("1")
    other = tmp_path / "other_limits.json"
    other.write_text(json.dumps({**LIMITS, "max_new_tokens": {**LIMITS["max_new_tokens"], "math": 999}}))
    with pytest.raises(meta.MetaMismatch, match="limits"):
        meta.begin_session(
            folder, collect(repo, model_dir, config.load_limits(other), plan_path=plan), now="t1", limit=None
        )
    (model_dir / "config.json").write_text("{}")
    with pytest.raises(meta.MetaMismatch, match="model"):
        meta.begin_session(folder, collect(repo, model_dir, limits, plan_path=plan), now="t1", limit=None)


def test_the_commit_may_change_between_sessions(
    tmp_path: Path, repo: Path, model_dir: Path, limits: config.Limits
) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    meta.begin_session(folder, collect(repo, model_dir, limits), now="t0", limit=None)
    (repo / "b.txt").write_text("b")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "two")
    again = meta.begin_session(folder, collect(repo, model_dir, limits), now="t1", limit=None)
    assert again["git"]["commit"]  # the newest session's commit is the one recorded
    assert len(again["sessions"]) == 2


def test_a_broken_meta_file_is_an_error(tmp_path: Path, repo: Path, model_dir: Path, limits: config.Limits) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "meta.json").write_text("{not json")
    with pytest.raises(meta.MetaError):
        meta.begin_session(folder, collect(repo, model_dir, limits), now="t0", limit=None)
