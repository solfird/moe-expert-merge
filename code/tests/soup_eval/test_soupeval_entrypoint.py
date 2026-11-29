"""`python -m soup_eval` as a user starts it, with the committed `limits.json` and `judges.json` (both say unset)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def invoke(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "soup_eval", *args], cwd=REPO, capture_output=True, text=True, timeout=120, check=False
    )


def test_help_lists_the_commands() -> None:
    done = invoke("--help")
    assert done.returncode == 0
    for command in ("run", "score", "baseline", "jury", "verify-items", "same"):
        assert command in done.stdout


def test_no_command_is_a_usage_error() -> None:
    assert invoke().returncode == 2


def test_a_run_with_the_committed_limits_stops_loudly(tmp_path: Path) -> None:
    done = invoke(
        "run", "--role", "design", "--arm", "Full", "--rate", "0", "--draw", "0", "--model", str(tmp_path),
        "--runs-root", str(tmp_path / "runs"),
    )  # fmt: skip
    assert done.returncode == 2
    assert "limits.json still says 'unset'" in done.stderr
    assert not (tmp_path / "runs").exists()


def test_the_jury_with_the_committed_judges_stops_loudly(tmp_path: Path) -> None:
    done = invoke("jury", "estimate", "--n-summaries", "10", "--avg-input-tokens", "900", "--avg-output-tokens", "100")
    assert done.returncode == 2
    assert "judges.json still says 'unset'" in done.stderr
    done = invoke("jury", "run", "--role", "design", "--runs-root", str(tmp_path), "--yes")
    assert done.returncode == 2 and "unset" in done.stderr


def test_a_run_on_validation_is_refused_while_the_protocol_has_no_a1_and_a2(tmp_path: Path) -> None:
    """In this repository, as it stands: A1 and A2 are not committed, so no scored item is run."""
    protocol = (REPO.parent / "PROTOCOL.md").read_text()
    if "### A1" in protocol and "### A2" in protocol:
        return  # the amendments exist: the guard has nothing to refuse here
    done = invoke(
        "run", "--role", "validation", "--arm", "Full", "--rate", "0", "--draw", "0", "--model", str(tmp_path),
        "--model-revision", "x", "--runs-root", str(tmp_path / "runs"),
    )  # fmt: skip
    assert done.returncode == 2 and "A1" in done.stderr
