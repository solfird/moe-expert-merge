"""Freeze guard of amendment A0.10: no validation or test item is scored before A1 and A2 are committed."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from soup_eval import freeze

PROTOCOL_OK = (
    "# P\n\n## Amendments\n\n### A0, 2026-11-19: answers\n\ntext\n\n### A1, 2026-11-25: limits\n\ntext\n\n"
    "### A2, 2026-11-28: noise\n"
)


def git(repo: Path, *args: str) -> str:
    cmd = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args]
    return subprocess.run(cmd, cwd=repo, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "PROTOCOL.md").write_text(PROTOCOL_OK)
    (tmp_path / "items").mkdir()
    (tmp_path / "items" / "math.test.json").write_text("{}")
    (tmp_path / ".gitignore").write_text("ignored.txt\n.DS_Store\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "start")
    return tmp_path


def commit_all(repo: Path) -> None:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "change")


@pytest.mark.parametrize("role", ["validation", "test"])
def test_a_clean_frozen_tree_allows_scoring(repo: Path, role: str) -> None:
    freeze.require_scoring_allowed(role, repo)


def test_design_runs_are_always_allowed(tmp_path: Path) -> None:
    freeze.require_scoring_allowed("design", tmp_path)  # not even a git repository, no protocol


def test_design_runs_are_allowed_before_a1_and_with_a_dirty_tree(repo: Path) -> None:
    (repo / "PROTOCOL.md").write_text("# P\n")
    (repo / "items" / "new.json").write_text("{}")
    freeze.require_scoring_allowed("design", repo)


def test_an_unknown_role_is_refused(repo: Path) -> None:
    with pytest.raises(freeze.FreezeError, match="role"):
        freeze.require_scoring_allowed("train", repo)


@pytest.mark.parametrize("role", ["validation", "test"])
@pytest.mark.parametrize(
    "text",
    [
        "# P\n\n### A0, x\n",  # neither
        "# P\n\n### A1, x\n",  # A1 only
        "# P\n\n### A2, x\n",  # A2 only
        "# P\n\n#### A1, x\n\n#### A2, x\n",  # wrong heading level
        "# P\n\nSee ### A1 and ### A2 in the text.\n",  # mentioned, not headings
        "# P\n\n### A10, x\n\n### A20, x\n",  # other amendments
        "# P\n\n**A1** and **A2**\n",  # bold lines
    ],
)
def test_both_headings_are_required(repo: Path, role: str, text: str) -> None:
    (repo / "PROTOCOL.md").write_text(text)
    commit_all(repo)
    with pytest.raises(freeze.FreezeError, match=r"A1|A2"):
        freeze.require_scoring_allowed(role, repo)


def test_the_error_names_the_missing_heading(repo: Path) -> None:
    (repo / "PROTOCOL.md").write_text("# P\n\n### A1, x\n")
    commit_all(repo)
    with pytest.raises(freeze.FreezeError) as info:
        freeze.require_scoring_allowed("test", repo)
    assert "'### A2'" in str(info.value)
    assert "'### A1'" not in str(info.value)


@pytest.mark.parametrize("role", ["validation", "test"])
def test_an_uncommitted_edit_of_the_protocol_blocks(repo: Path, role: str) -> None:
    (repo / "PROTOCOL.md").write_text(PROTOCOL_OK + "\nedit\n")
    with pytest.raises(freeze.FreezeError, match=r"PROTOCOL\.md"):
        freeze.require_scoring_allowed(role, repo)


def test_a_staged_but_uncommitted_edit_of_the_protocol_blocks(repo: Path) -> None:
    (repo / "PROTOCOL.md").write_text(PROTOCOL_OK + "\nedit\n")
    git(repo, "add", "PROTOCOL.md")
    with pytest.raises(freeze.FreezeError, match=r"PROTOCOL\.md"):
        freeze.require_scoring_allowed("test", repo)


def test_a_committed_edit_of_the_protocol_does_not_block(repo: Path) -> None:
    (repo / "PROTOCOL.md").write_text(PROTOCOL_OK + "\nedit\n")
    commit_all(repo)
    freeze.require_scoring_allowed("test", repo)


def test_an_uncommitted_edit_of_an_item_file_blocks(repo: Path) -> None:
    (repo / "items" / "math.test.json").write_text('{"ids": [1]}')
    with pytest.raises(freeze.FreezeError, match="items"):
        freeze.require_scoring_allowed("validation", repo)


def test_a_new_untracked_item_file_blocks(repo: Path) -> None:
    (repo / "items" / "sub").mkdir()
    (repo / "items" / "sub" / "extra.json").write_text("{}")
    with pytest.raises(freeze.FreezeError, match="items"):
        freeze.require_scoring_allowed("validation", repo)


def test_a_deleted_item_file_blocks(repo: Path) -> None:
    (repo / "items" / "math.test.json").unlink()
    with pytest.raises(freeze.FreezeError, match="items"):
        freeze.require_scoring_allowed("validation", repo)


def test_a_git_ignored_item_file_blocks(repo: Path) -> None:
    (repo / "items" / "ignored.txt").write_text("x")
    with pytest.raises(freeze.FreezeError, match="items"):
        freeze.require_scoring_allowed("validation", repo)


def test_a_ds_store_file_does_not_block(repo: Path) -> None:
    (repo / "items" / ".DS_Store").write_bytes(b"\x00")
    freeze.require_scoring_allowed("validation", repo)


def test_a_ds_store_inside_a_new_subfolder_does_not_block(repo: Path) -> None:
    (repo / "items" / "sub").mkdir()
    (repo / "items" / "sub" / ".DS_Store").write_bytes(b"\x00")
    freeze.require_scoring_allowed("validation", repo)


def test_a_change_elsewhere_does_not_block(repo: Path) -> None:
    (repo / "README.md").write_text("notes")
    (repo / "soup_eval").mkdir()
    (repo / "soup_eval" / "x.py").write_text("x = 1")
    freeze.require_scoring_allowed("validation", repo)


def test_not_a_git_repository_blocks(tmp_path: Path) -> None:
    (tmp_path / "PROTOCOL.md").write_text(PROTOCOL_OK)
    (tmp_path / "items").mkdir()
    with pytest.raises(freeze.FreezeError, match="git"):
        freeze.require_scoring_allowed("test", tmp_path)


def test_a_missing_protocol_blocks(repo: Path) -> None:
    (repo / "PROTOCOL.md").unlink()
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "drop")
    with pytest.raises(freeze.FreezeError, match=r"PROTOCOL\.md"):
        freeze.require_scoring_allowed("test", repo)


def test_a_missing_items_folder_blocks(repo: Path) -> None:
    git(repo, "rm", "-rq", "items")
    git(repo, "commit", "-q", "-m", "drop")
    with pytest.raises(freeze.FreezeError, match="items"):
        freeze.require_scoring_allowed("test", repo)


def test_git_environment_variables_cannot_redirect_the_check(
    repo: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_elsewhere = tmp_path_factory.mktemp("elsewhere")
    git(clean_elsewhere, "init", "-q", "-b", "main")
    (repo / "PROTOCOL.md").write_text(PROTOCOL_OK + "\nedit\n")  # dirty
    monkeypatch.setenv("GIT_DIR", str(clean_elsewhere / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(clean_elsewhere))
    with pytest.raises(freeze.FreezeError, match=r"PROTOCOL\.md"):
        freeze.require_scoring_allowed("test", repo)
