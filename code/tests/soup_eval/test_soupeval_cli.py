"""The command line, with fakes for the datasets, the model, the sandbox and the router."""

from __future__ import annotations

import contextlib
import hashlib
import json
import subprocess
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from fake_data import FakePost, FakeSource, judge, write_items_dir

from soup_eval import cli, config, records, schema
from soup_eval.generation import Generation
from soup_eval.items import Item
from soup_eval.sandbox import CodeVerdict

LIMITS = {
    "amendment": "A1",
    "max_new_tokens": {"summary": 40, "math": 30, "code": 50, "short_qa": 12, "classification": 8},
}
JUDGES = {
    "amendment": "A1", "router_url": "https://router.example/v1/chat/completions", "api_key_env": "REQUESTY_API_KEY",
    "spend_cap_usd": 50.0, "max_completion_tokens": 1500, "expected_output_tokens": 100, "bytes_per_input_token": 4.0,
    "judges": [judge("alpha", "openai"), judge("beta", "google"), judge("gamma", "mistral")],
}  # fmt: skip


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
        cwd=repo, check=True, capture_output=True,
    )  # fmt: skip


class FakeGen:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def generate(self, item: Item, prompt: str, max_new_tokens: int) -> Generation:
        self.calls.append((item.family, item.item_id))
        texts = {
            "math": "The answer is 10000.", "summary": "A short summary.", "short_qa": "ans4",
            "classification": "Business",
            "code": "```python\ndef f():\n    return 1\n```",
        }  # fmt: skip
        return Generation(texts[item.family], (1, 2, 3), 20)


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.repo = tmp_path / "repo"
        self.runs = tmp_path / "runs"
        (self.repo / "items").mkdir(parents=True)
        write_items_dir(self.repo / "items", roles=("design", "validation", "test"))
        (self.repo / "PROTOCOL.md").write_text("# P\n\n### A1, x\n\n### A2, y\n")
        git(self.repo, "init", "-q", "-b", "main")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "frozen")
        self.limits = tmp_path / "limits.json"
        self.limits.write_text(json.dumps(LIMITS))
        self.judges = tmp_path / "judges.json"
        self.judges.write_text(json.dumps(JUDGES))
        self.model = tmp_path / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text(
            json.dumps({"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}})
        )
        self.plan = tmp_path / "plan.json"
        self.plan.write_text("{}")
        self.gen = FakeGen()
        self.opened: list[tuple[Path, Path | None]] = []
        self.post = FakePost()
        self.env = {"REQUESTY_API_KEY": "sk-fake-key-123"}
        self.docker = True
        self.code_eval_result = True
        self.code_calls: list[Any] = []
        self.deps = cli.Deps(
            repo_root=self.repo,
            limits_path=self.limits,
            judges_path=self.judges,
            source=lambda revisions: FakeSource(),
            open_generator=self._open,
            code_eval=self._code_eval,
            docker_ready=lambda: self.docker,
            http_post=lambda *a: self.post(*a),
            env=self.env,
            now=lambda: "2026-11-20T10:00:00+00:00",
        )

    @contextlib.contextmanager
    def _open(self, model: Path, redirect: Path | None) -> Iterator[FakeGen]:
        self.opened.append((model, redirect))
        yield self.gen

    def _code_eval(self, code: str, setup: str, tests: Sequence[str]) -> CodeVerdict:
        self.code_calls.append((code, setup, list(tests)))
        return CodeVerdict(self.code_eval_result, "passed" if self.code_eval_result else "failed")

    def run(self, *argv: str) -> int:
        return cli.main([*argv], self.deps)

    def common(self, *, role: str = "design") -> list[str]:
        return ["--runs-root", str(self.runs), "--limits", str(self.limits), "--items", str(self.repo / "items")]

    def folder(self, role: str, arm: str, rate: int, draw: int) -> Path:
        return schema.run_dir(self.runs, role, arm, rate, draw)


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def run_args(
    w: World, *extra: str, role: str = "design", arm: str = "Full", rate: str = "0", draw: str = "0"
) -> list[str]:
    return [
        "run",
        "--role",
        role,
        "--arm",
        arm,
        "--rate",
        rate,
        "--draw",
        draw,
        "--model",
        str(w.model),
        *w.common(),
        *extra,
    ]


# ---- run ----------------------------------------------------------------------------------------------------


def test_run_writes_records_and_meta(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    assert world.run(*run_args(world, "--families", "math", "classification")) == 0
    folder = world.folder("design", "Full", 0, 0)
    math = records.read_records(schema.records_path(folder, "math"))
    assert [r["item_id"] for r in math] == [5, 1]
    assert [r["score"] for r in math] == [1, 0]
    assert len(records.read_records(schema.records_path(folder, "classification"))) == 2
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["model"]["quantization"] == {"bits": 4, "group_size": 64, "mode": "affine"}
    assert meta["limits"]["max_new_tokens"]["math"] == 30
    assert world.opened == [(world.model, None)]
    assert "math" in capsys.readouterr().out


def test_run_defaults_to_all_five_families(world: World) -> None:
    assert world.run(*run_args(world)) == 0
    folder = world.folder("design", "Full", 0, 0)
    assert sorted(p.name for p in folder.glob("records.*.jsonl")) == sorted(
        f"records.{f}.jsonl" for f in schema.FAMILIES
    )
    assert world.code_calls  # the code answers went through the evaluator


def test_run_repeat_writes_a_subfolder_that_same_finds_identical(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    assert world.run(*run_args(world, "--families", "math")) == 0
    assert world.run(*run_args(world, "--families", "math", "--repeat", "1")) == 0
    main_folder = world.folder("design", "Full", 0, 0)
    assert (main_folder / "repeat1" / "records.math.jsonl").is_file()
    assert "repeat1" in capsys.readouterr().out
    assert world.run("same", "--a", str(main_folder), "--b", str(main_folder / "repeat1")) == 0


def test_same_exits_1_when_a_repeat_differs(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    assert world.run(*run_args(world, "--families", "math")) == 0

    class Other(FakeGen):
        def generate(self, item: Item, prompt: str, max_new_tokens: int) -> Generation:
            return Generation("The answer is 2000." if item.item_id == 1 else "The answer is 10000.", (1, 2), 20)

    world.gen = Other()
    assert world.run(*run_args(world, "--families", "math", "--repeat", "1")) == 0
    capsys.readouterr()
    main_folder = world.folder("design", "Full", 0, 0)
    assert world.run("same", "--a", str(main_folder), "--b", str(main_folder / "repeat1")) == 1
    assert "differ math: 1" in capsys.readouterr().out


def test_a_negative_repeat_is_refused_before_the_model_loads(world: World) -> None:
    assert world.run(*run_args(world, "--families", "math", "--repeat", "-1")) == 2
    assert world.opened == [] and not world.runs.exists()


def test_run_limit_and_resume(world: World) -> None:
    assert world.run(*run_args(world, "--families", "summary", "--limit", "2")) == 0
    path = schema.records_path(world.folder("design", "Full", 0, 0), "summary")
    assert len(records.read_records(path)) == 2
    assert world.run(*run_args(world, "--families", "summary")) == 0
    assert len(records.read_records(path)) == 3
    assert world.gen.calls == [("summary", 3), ("summary", 0), ("summary", 7)]


def test_an_unset_limits_file_stops_the_run_before_anything(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.deps.limits_path = config.DEFAULT_LIMITS  # the committed limits.json says unset
    argv = [
        "run",
        "--role",
        "design",
        "--arm",
        "Full",
        "--rate",
        "0",
        "--draw",
        "0",
        "--model",
        str(world.model),
        "--runs-root",
        str(world.runs),
        "--items",
        str(world.repo / "items"),
    ]
    assert world.run(*argv) == 2
    assert "unset" in capsys.readouterr().err
    assert world.opened == [] and not world.runs.exists()


def test_the_freeze_guard_stops_a_scored_role_before_the_model_loads(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    (world.repo / "PROTOCOL.md").write_text("# P\n")
    git(world.repo, "commit", "-aqm", "drop amendments")
    argv = run_args(world, role="validation", arm="P-REAP", rate="50", draw="1")
    assert world.run(*argv, "--plan", str(world.plan), "--model-revision", "abc") == 2
    assert "A1" in capsys.readouterr().err
    assert world.opened == [] and not world.runs.exists()


def test_a_scored_role_runs_when_frozen_and_needs_a_model_revision(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = run_args(
        world, "--plan", str(world.plan), "--families", "math", role="validation", arm="P-REAP", rate="50", draw="1"
    )
    assert world.run(*argv) == 2
    assert "model-revision" in capsys.readouterr().err
    assert world.run(*argv, "--model-revision", "abc") == 0
    assert records.done_ids(schema.records_path(world.folder("validation", "P-REAP", 50, 1), "math")) == {5, 1}


def test_a_scored_role_must_use_the_committed_limits_and_items(
    world: World, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy_items = tmp_path / "items_copy"
    copy_items.mkdir()
    write_items_dir(copy_items, roles=("validation",))
    base = [
        "run",
        "--role",
        "validation",
        "--arm",
        "P-REAP",
        "--rate",
        "50",
        "--draw",
        "1",
        "--model",
        str(world.model),
        "--plan",
        str(world.plan),
        "--model-revision",
        "abc",
        "--runs-root",
        str(world.runs),
    ]
    assert world.run(*base, "--limits", str(world.limits), "--items", str(copy_items)) == 2
    assert "items" in capsys.readouterr().err
    other_limits = tmp_path / "other_limits.json"
    other_limits.write_text(world.limits.read_text())
    assert world.run(*base, "--limits", str(other_limits), "--items", str(world.repo / "items")) == 2
    assert "limits" in capsys.readouterr().err
    assert world.opened == []


def test_the_no_model_arm_has_its_own_command(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    assert world.run(*run_args(world, arm="No-model")) == 2
    assert "baseline" in capsys.readouterr().err


def test_family_b_needs_a_redirect_file_and_family_a_refuses_one(
    world: World, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text("{}")
    b = run_args(world, "--plan", str(world.plan), "--families", "math", arm="B-zero", rate="50", draw="1")
    assert world.run(*b) == 2 and "redirect" in capsys.readouterr().err
    assert world.run(*b, "--redirect", str(spec)) == 0
    assert world.opened == [(world.model, spec)]
    a = run_args(
        world,
        "--plan",
        str(world.plan),
        "--redirect",
        str(spec),
        "--families",
        "math",
        arm="P-REAP",
        rate="50",
        draw="1",
    )
    assert world.run(*a) == 2 and "redirect" in capsys.readouterr().err


@pytest.mark.parametrize("arm", ["B-soup4-TIES", "B-soup4-align"])
def test_the_design_only_arms_are_family_b_and_run_for_the_design_role_only(
    world: World, tmp_path: Path, capsys: pytest.CaptureFixture[str], arm: str
) -> None:
    """A0.26: a redirect file is needed; a stock-format run is refused; validation and test refuse the arm."""
    spec = tmp_path / "spec.json"
    spec.write_text("{}")
    b = run_args(world, "--plan", str(world.plan), "--families", "math", arm=arm, rate="75", draw="1")
    assert world.run(*b) == 2 and "redirect" in capsys.readouterr().err
    assert world.run(*b, "--redirect", str(spec)) == 0
    assert world.opened == [(world.model, spec)]
    for role in ("validation", "test"):
        c = run_args(world, "--plan", str(world.plan), "--redirect", str(spec), arm=arm, rate="50", draw="1", role=role)
        assert world.run(*c) == 2 and "design role only" in capsys.readouterr().err


def test_every_arm_but_full_needs_a_plan_file(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    assert world.run(*run_args(world, "--families", "math", arm="P-REAP", rate="50", draw="1")) == 2
    assert "plan" in capsys.readouterr().err
    assert world.run(*run_args(world, "--families", "math")) == 0  # Full needs none


def test_code_needs_docker_and_says_so_before_the_model_loads(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.docker = False
    assert world.run(*run_args(world, "--families", "code")) == 4
    assert "docker" in capsys.readouterr().err.lower()
    assert world.opened == []
    assert world.run(*run_args(world, "--families", "math")) == 0  # no code, no Docker needed


def test_a_bad_cell_is_a_usage_error(world: World) -> None:
    assert world.run(*run_args(world, arm="Full", rate="25")) == 2
    assert world.run(*run_args(world, arm="P-typo", rate="25", draw="1")) == 2


def test_an_item_text_that_does_not_match_its_hash_stops_the_run(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    import fake_data

    fake_data.TABLES[("openai/gsm8k", "main", "test")]["question"][5] = "tampered"
    try:
        assert world.run(*run_args(world, "--families", "math")) == 2
        assert "hash" in capsys.readouterr().err
        assert world.opened == []
    finally:
        fake_data.TABLES[("openai/gsm8k", "main", "test")]["question"][5] = "Question 5?"


# ---- baseline -----------------------------------------------------------------------------------------------


def test_baseline_runs_the_no_model_arm_through_the_same_path(world: World) -> None:
    assert world.run("baseline", "--role", "design", *world.common()) == 0
    folder = world.folder("design", "No-model", 0, 0)
    by_family = {f: records.read_records(schema.records_path(folder, f)) for f in schema.FAMILIES}
    assert all(len(v) > 0 for v in by_family.values())
    assert [r["output"] for r in by_family["classification"]] == [
        "Sports",
        "Sports",
    ]  # tie of labels 2 and 1: the lower index
    assert [r["score"] for r in by_family["classification"]] == [0, 1]
    assert all(
        r["output"] == "" and r["score"] == 0 and r["format"]["empty"]
        for f in ("math", "short_qa", "code")
        for r in by_family[f]
    )
    assert [r["output"] for r in by_family["summary"]] == ["Article number 3. It has sentences."] * 1 + [
        "Article number 0. It has sentences."
    ] + ["Article number 7. It has sentences."]
    assert all(r["score"] is None for r in by_family["summary"])
    assert world.opened == [] and world.gen.calls == []
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["model"] is None


def test_baseline_in_a_scored_role_obeys_the_freeze_guard(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    (world.repo / "PROTOCOL.md").write_text("# P\n")
    git(world.repo, "commit", "-aqm", "x")
    assert world.run("baseline", "--role", "test", *world.common()) == 2
    assert "A1" in capsys.readouterr().err


def test_baseline_takes_the_majority_from_the_validation_labels_whatever_the_role(world: World) -> None:
    import fake_data

    table = fake_data.TABLES[("fancyzhx/ag_news", None, "test")]
    original = list(table["label"])
    try:
        table["label"][6] = 0  # design item 901 is row 6; validation shares the same fake entries
        table["label"][9] = 0
        assert world.run("baseline", "--role", "design", "--families", "classification", *world.common()) == 0
        outs = [
            r["output"]
            for r in records.read_records(
                schema.records_path(world.folder("design", "No-model", 0, 0), "classification")
            )
        ]
        assert outs == ["World", "World"]
    finally:
        table["label"][:] = original


# ---- jury ---------------------------------------------------------------------------------------------------


def seed_summaries(world: World) -> None:
    assert world.run(*run_args(world, "--families", "summary")) == 0


def jury_args(world: World, *rest: str) -> list[str]:
    return [
        "jury",
        *rest,
        "--runs-root",
        str(world.runs),
        "--judges",
        str(world.judges),
        "--items",
        str(world.repo / "items"),
    ]


def test_jury_estimate_for_a_role_sends_nothing(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    seed_summaries(world)
    assert world.run(*jury_args(world, "estimate", "--role", "design")) == 0
    out = capsys.readouterr().out
    assert "alpha" in out and "expected" in out and "USD" in out
    assert world.post.calls == []


def test_jury_estimate_planning_form_needs_no_judges_file(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    argv = [
        "jury", "estimate", "--n-summaries", "1000", "--avg-input-tokens", "900", "--avg-output-tokens", "120",
        "--max-completion-tokens", "1500", "--price", "a:0.2:1.2", "--price", "b:0.3:2.5", "--price", "c:1:4",
    ]  # fmt: skip
    assert world.run(*argv) == 0
    out = capsys.readouterr().out
    expected = (
        1000 * (900 * 0.2e-6 + 120 * 1.2e-6) + 1000 * (900 * 0.3e-6 + 120 * 2.5e-6) + 1000 * (900 * 1e-6 + 120 * 4e-6)
    )
    assert f"{expected:.4f}" in out
    assert world.post.calls == []


def test_jury_estimate_planning_form_names_what_is_missing(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    assert world.run("jury", "estimate", "--n-summaries", "10", "--price", "a:1:1") == 2
    assert "avg-input-tokens" in capsys.readouterr().err


def test_jury_run_prints_the_estimate_and_needs_yes(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    seed_summaries(world)
    assert world.run(*jury_args(world, "run", "--role", "design")) == 2
    captured = capsys.readouterr()
    assert "expected" in captured.out and "--yes" in captured.err
    assert world.post.calls == []


def test_jury_run_without_the_key_stops_before_any_call(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    seed_summaries(world)
    del world.env["REQUESTY_API_KEY"]
    assert world.run(*jury_args(world, "run", "--role", "design", "--yes")) == 4
    assert "REQUESTY_API_KEY" in capsys.readouterr().err
    assert world.post.calls == []


def test_jury_run_vote_and_score_end_to_end(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    seed_summaries(world)
    assert world.run(*jury_args(world, "run", "--role", "design", "--yes")) == 0
    assert len(world.post.calls) == 9 and all(
        c["headers"]["Authorization"][7:] == "sk-fake-key-123" for c in world.post.calls
    )
    assert world.run(*jury_args(world, "vote", "--role", "design")) == 0
    verdicts = [json.loads(x) for x in schema.verdicts_path(world.runs, "design").read_text().splitlines()]
    assert len(verdicts) == 3 and all(v["accepted"] for v in verdicts)
    assert (
        world.run(
            "score",
            "--role",
            "design",
            "--runs-root",
            str(world.runs),
            "--items",
            str(world.repo / "items"),
            "--limits",
            str(world.limits),
        )
        == 0
    )
    recs = records.read_records(schema.records_path(world.folder("design", "Full", 0, 0), "summary"))
    assert [r["score"] for r in recs] == [1, 1, 1]
    assert "3" in capsys.readouterr().out


def test_jury_run_402_exits_3(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    seed_summaries(world)
    world.post.reply = lambda call: (402, "payment required")
    assert world.run(*jury_args(world, "run", "--role", "design", "--yes")) == 3
    assert "402" in capsys.readouterr().err


def test_jury_run_cap_exits_3(world: World, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    seed_summaries(world)
    obj = {**JUDGES, "spend_cap_usd": 0.0001}
    world.judges.write_text(json.dumps(obj))
    assert world.run(*jury_args(world, "run", "--role", "design", "--yes")) == 3
    assert "cap" in capsys.readouterr().err
    assert world.post.calls == []


def test_unset_judges_stop_jury_run(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    seed_summaries(world)
    world.deps.judges_path = config.DEFAULT_JUDGES  # the committed judges.json says unset
    assert (
        world.run(
            "jury",
            "run",
            "--role",
            "design",
            "--runs-root",
            str(world.runs),
            "--items",
            str(world.repo / "items"),
            "--yes",
        )
        == 2
    )
    assert "unset" in capsys.readouterr().err


def test_a_scored_role_must_use_the_committed_judges_file(
    world: World, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = tmp_path / "other_judges.json"
    other.write_text(world.judges.read_text())
    argv = [
        "jury",
        "run",
        "--role",
        "test",
        "--runs-root",
        str(world.runs),
        "--judges",
        str(other),
        "--items",
        str(world.repo / "items"),
        "--yes",
    ]
    assert world.run(*argv) == 2
    assert "judges" in capsys.readouterr().err
    assert world.post.calls == []


def test_jury_in_a_scored_role_obeys_the_freeze_guard(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    (world.repo / "PROTOCOL.md").write_text("# P\n")
    git(world.repo, "commit", "-aqm", "x")
    for sub in ("run", "vote"):
        argv = jury_args(world, sub, "--role", "test") + (["--yes"] if sub == "run" else [])
        assert world.run(*argv) == 2
        assert "A1" in capsys.readouterr().err
    assert world.post.calls == []


# ---- score and verify-items ---------------------------------------------------------------------------------


def score_args(world: World, *rest: str, role: str = "design") -> list[str]:
    return [
        "score",
        "--role",
        role,
        "--runs-root",
        str(world.runs),
        "--items",
        str(world.repo / "items"),
        "--limits",
        str(world.limits),
        *rest,
    ]


def test_score_accepts_untouched_records(world: World) -> None:
    assert world.run(*run_args(world, "--families", "math", "short_qa", "classification")) == 0
    assert world.run(*score_args(world)) == 0


def test_score_finds_a_score_that_does_not_match_the_output_and_fixes_it_on_request(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    assert world.run(*run_args(world, "--families", "math")) == 0
    path = schema.records_path(world.folder("design", "Full", 0, 0), "math")
    recs = records.read_records(path)
    recs[1]["score"] = 1  # item 1 is wrong in its output
    records.rewrite_records(path, recs)
    assert world.run(*score_args(world)) == 1
    assert "mismatch" in capsys.readouterr().out
    assert world.run(*score_args(world, "--fix")) == 0
    assert [r["score"] for r in records.read_records(path)] == [1, 0]
    assert world.run(*score_args(world)) == 0


def test_score_reports_the_cut_or_repeated_answers_scored_as_correct_per_arm(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    class Looping(FakeGen):
        def generate(self, item: Item, prompt: str, max_new_tokens: int) -> Generation:
            return Generation("The answer is 10000.", (7,) * max_new_tokens, 20)

    world.gen = Looping()
    assert world.run(*run_args(world, "--families", "math")) == 0
    capsys.readouterr()
    assert world.run(*score_args(world)) == 0
    out = capsys.readouterr().out
    assert "cut or repeated answers, Full r0 D0 math: 2, of which scored as correct: 1" in out


def test_score_finds_a_flag_that_does_not_match_the_text(world: World) -> None:
    assert world.run(*run_args(world, "--families", "math")) == 0
    path = schema.records_path(world.folder("design", "Full", 0, 0), "math")
    recs = records.read_records(path)
    recs[0]["format"]["unparseable"] = True
    records.rewrite_records(path, recs)
    assert world.run(*score_args(world)) == 1


def test_score_in_a_scored_role_obeys_the_freeze_guard(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    (world.repo / "PROTOCOL.md").write_text("# P\n")
    git(world.repo, "commit", "-aqm", "x")
    assert world.run(*score_args(world, role="validation")) == 2


def test_verify_items_passes_on_matching_texts(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    assert world.run("verify-items", "--items", str(world.repo / "items"), "--roles", "design") == 0
    out = capsys.readouterr().out
    assert "design" in out and "ok" in out


def test_verify_items_reports_a_mismatch_and_an_unsupported_assertion(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    import fake_data

    fake_data.TABLES[("google-research-datasets/mbpp", "full", "train")]["test_list"][1] = ["assert s(1) < 3"]
    try:
        assert world.run("verify-items", "--items", str(world.repo / "items"), "--roles", "design") == 1
        assert "unsupported" in capsys.readouterr().out.lower()
    finally:
        fake_data.TABLES[("google-research-datasets/mbpp", "full", "train")]["test_list"][1] = ["assert s(1)==1"]


def test_verify_items_can_run_the_reference_solutions_in_the_sandbox(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["verify-items", "--items", str(world.repo / "items"), "--roles", "design", "--families", "code"]
    assert world.run(*argv, "--run-reference") == 0
    assert [c[0] for c in world.code_calls] == ["c2", "c", "c1"]  # the dataset's code, in the order of the item file
    assert "reference solutions: 3/3 pass" in capsys.readouterr().out


def test_a_failing_reference_solution_is_listed_not_an_error(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.code_eval_result = False
    argv = ["verify-items", "--items", str(world.repo / "items"), "--roles", "design", "--families", "code"]
    assert world.run(*argv, "--run-reference") == 0
    out = capsys.readouterr().out
    assert "reference solutions: 0/3 pass" in out and "reference fails: task 12" in out


def test_the_reference_run_needs_docker(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.docker = False
    argv = ["verify-items", "--items", str(world.repo / "items"), "--roles", "design", "--families", "code"]
    assert world.run(*argv, "--run-reference") == 4


def test_usage_errors_exit_2(world: World) -> None:
    assert world.run() == 2
    assert world.run("run") == 2
    assert world.run("frobnicate") == 2


# ---- A0.32: the spec file of an arm of another model ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("arm", "rate"), [("S1-avg", "50"), ("B-soup1", "50"), ("P-REAP", "75"), ("B-soup4-align", "75")]
)
def test_an_arm_spec_serves_any_arm_and_is_recorded_as_the_redirect_file(
    world: World, tmp_path: Path, arm: str, rate: str
) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text('{"kind": "model-arm-spec"}')
    args = run_args(world, "--plan", str(world.plan), "--families", "math", arm=arm, rate=rate, draw="1")
    assert world.run(*args, "--arm-spec", str(spec)) == 0
    assert world.opened == [(world.model, spec)]
    meta_file = json.loads((world.folder("design", arm, int(rate), 1) / "meta.json").read_text())
    assert meta_file["redirect"]["sha256"] == hashlib.sha256(spec.read_bytes()).hexdigest()


def test_an_arm_spec_and_a_redirect_file_are_not_given_together(
    world: World, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text("{}")
    args = run_args(world, "--plan", str(world.plan), "--families", "math", arm="B-soup1", rate="50", draw="1")
    assert world.run(*args, "--arm-spec", str(spec), "--redirect", str(spec)) == 2
    assert "--arm-spec" in capsys.readouterr().err and world.opened == []


def test_the_full_model_takes_no_arm_spec(world: World, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text("{}")
    args = run_args(world, "--families", "math", "--arm-spec", str(spec))
    assert world.run(*args) == 2 and "--arm-spec" in capsys.readouterr().err and world.opened == []


def test_an_arm_spec_keeps_the_other_rules_of_the_cell(
    world: World, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text("{}")
    no_plan = run_args(world, "--families", "math", "--arm-spec", str(spec), arm="P-REAP", rate="50", draw="1")
    assert world.run(*no_plan) == 2 and "--plan" in capsys.readouterr().err
    bad_rate = run_args(world, "--plan", str(world.plan), "--arm-spec", str(spec), arm="P-REAP", rate="60", draw="1")
    assert world.run(*bad_rate) == 2 and world.opened == []
