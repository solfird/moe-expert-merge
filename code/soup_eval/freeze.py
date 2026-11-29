"""Freeze guard of amendment A0.10.

No validation or test item is scored before A1 and A2 are committed. The guard refuses unless PROTOCOL.md holds the
headings `### A1` and `### A2` and the working tree has no uncommitted change to PROTOCOL.md or to `items/` (a
modified, staged, deleted, untracked or git-ignored file all count). Runs on design items are always allowed.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from soup_eval.schema import ROLES

REPO_ROOT = Path(__file__).resolve().parents[2] / "measurements"  # the study root: items/, runs/, feasibility/
GUARDED_PATHS = ("PROTOCOL.md", "items")
REQUIRED_HEADINGS = ("### A1", "### A2")
_IGNORED_NAMES = (".DS_Store",)


class FreezeError(RuntimeError):
    """A validation or test item may not be scored yet."""


def _has_heading(text: str, heading: str) -> bool:
    # A heading line starts with exactly these characters and the amendment name ends there: "### A1," yes, "### A10"
    # no.
    return re.search(rf"^{re.escape(heading)}(?![A-Za-z0-9])", text, flags=re.MULTILINE) is not None


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        done = subprocess.run(["git", *args], cwd=repo, env=env, capture_output=True, text=True, check=False)
    except OSError as error:
        raise FreezeError(f"cannot run git to check the working tree: {error}") from error
    if done.returncode != 0:
        raise FreezeError(f"git {' '.join(args)} failed in {repo}: {done.stderr.strip()}")
    return done.stdout


def _dirty_lines(repo: Path) -> list[str]:
    out = _git(repo, "status", "--porcelain=v1", "--untracked-files=all", "--ignored", "--", *GUARDED_PATHS)
    return [line for line in out.splitlines() if line and Path(line[3:]).name not in _IGNORED_NAMES]


def require_scoring_allowed(role: str, repo_root: Path | None = None) -> None:
    """Raise `FreezeError` unless a run on `role` may score its items."""
    if role not in ROLES:
        raise FreezeError(f"role {role!r} is not one of {ROLES}")
    if role == "design":
        return
    repo = REPO_ROOT if repo_root is None else Path(repo_root)
    protocol = repo / "PROTOCOL.md"
    if not protocol.is_file() and (repo.parent / "PROTOCOL.md").is_file():  # PROTOCOL.md sits above measurements/
        protocol = repo.parent / "PROTOCOL.md"
    if not protocol.is_file():
        raise FreezeError(f"{protocol} is missing: the {role} items are not scored without the frozen protocol")
    text = protocol.read_text(encoding="utf-8")
    missing = [h for h in REQUIRED_HEADINGS if not _has_heading(text, h)]
    if missing:
        shown = ", ".join(f"'{h}'" for h in missing)
        raise FreezeError(
            f"PROTOCOL.md has no heading {shown}: amendments A1 and A2 must be committed before the {role} items "
            "are scored (A0.10)"
        )
    if not (repo / "items").is_dir():
        raise FreezeError(f"{repo / 'items'} is missing: the item files are part of the frozen state")
    dirty = _dirty_lines(repo)
    if dirty:
        raise FreezeError(
            "uncommitted change to PROTOCOL.md or items/ (A0.10): " + "; ".join(line.strip() for line in dirty)
        )
