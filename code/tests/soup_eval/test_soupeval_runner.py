"""The generation loop with a fake generator: records, resume, flags, guards, meta."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from soup_eval import config, freeze, meta, records, runner, schema
from soup_eval.generation import Generation
from soup_eval.items import Item
from soup_eval.sandbox import CodeVerdict, SandboxUnavailable

LIMITS = {
    "amendment": "A1",
    "max_new_tokens": {"summary": 40, "math": 30, "code": 50, "short_qa": 12, "classification": 8},
}
PROTOCOL_OK = "# P\n\n### A1, x\n\n### A2, y\n"


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
        cwd=repo, check=True, capture_output=True,
    )  # fmt: skip


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    (r / "items").mkdir(parents=True)
    git(r, "init", "-q", "-b", "main")
    (r / "PROTOCOL.md").write_text(PROTOCOL_OK)
    (r / "items" / "x.json").write_text("{}")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "frozen")
    return r


@pytest.fixture
def limits(tmp_path: Path) -> config.Limits:
    p = tmp_path / "limits.json"
    p.write_text(json.dumps(LIMITS))
    return config.load_limits(p)


def math_items(n: int, role: str = "design") -> list[Item]:
    return [Item("math", role, 10 + i, {"question": f"Q{i}", "answer": f"x\n#### {i}"}) for i in range(n)]


class Fake:
    """Answers each math item with its number; other families get fixed text."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[tuple[str, int, str, int]] = []
        self.fail_on = fail_on

    def generate(self, item: Item, prompt: str, max_new_tokens: int) -> Generation:
        self.calls.append((item.family, item.item_id, prompt, max_new_tokens))
        if self.fail_on == f"{item.family}:{item.item_id}":
            raise RuntimeError("the GPU fell over")
        if item.family == "math":
            n = item.item_id - 10
            return Generation(f"The answer is {n}.", (1, 2, 3), 17)
        if item.family == "summary":
            return Generation("A short summary.", (4, 5), 40)
        return Generation("x", (1,), 3)


def no_code(code: str, setup: str, tests: Sequence[str]) -> CodeVerdict:
    raise AssertionError("no code in this test")


def plan(tmp_path: Path, limits: config.Limits, **over: Any) -> runner.RunPlan:
    args: dict[str, Any] = {
        "runs_root": tmp_path / "runs",
        "role": "design",
        "arm": "Full",
        "rate": 0,
        "draw": 0,
        "families": ("math",),
        "limits": limits,
        "limit": None,
    }
    args.update(over)
    return runner.RunPlan(**args)


def static(plan_: runner.RunPlan, repo: Path, **over: Any) -> dict:
    items_dir = Path(__file__).resolve().parents[3] / "measurements" / "items"
    args: dict[str, Any] = {
        "role": plan_.role,
        "arm": plan_.arm,
        "rate": plan_.rate,
        "draw": plan_.draw,
        "repeat": plan_.repeat,
        "families": plan_.families,
        "limits": plan_.limits,
        "items_dir": items_dir,
        "model_dir": None,
        "model_revision": None,
        "plan_path": None,
        "redirect_path": None,
        "repo_root": repo,
    }
    args.update(over)
    return meta.collect_meta(**args)


def run(tmp_path: Path, repo: Path, limits: config.Limits, gen: Any, items: dict, **over: Any) -> runner.RunSummary:
    p = plan(tmp_path, limits, **over)
    return runner.run_arm(p, items, gen, no_code, static_meta=static(p, repo), repo_root=repo)


def folder_of(tmp_path: Path, role: str = "design", arm: str = "Full", rate: int = 0, draw: int = 0) -> Path:
    return schema.run_dir(tmp_path / "runs", role, arm, rate, draw)


def test_records_follow_the_contract(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    gen = Fake()
    summary = run(tmp_path, repo, limits, gen, {"math": math_items(3)})
    recs = records.read_records(schema.records_path(folder_of(tmp_path), "math"))
    assert [r["item_id"] for r in recs] == [10, 11, 12]
    first = recs[1]
    assert first == {
        "arm": "Full", "rate": 0, "draw": 0, "role": "design", "family": "math", "item_id": 11,
        "output": "The answer is 1.", "score": 1, "aux": {},
        "format": {"empty": False, "cut": False, "repeat": False, "unparseable": False}, "n_prompt": 17, "n_gen": 3,
    }  # fmt: skip
    assert list(first) == list(schema.RECORD_KEYS)
    assert summary.written == {"math": 3} and summary.skipped == {"math": 0}


def test_the_generator_gets_the_prompt_and_the_limit_of_the_family(
    tmp_path: Path, repo: Path, limits: config.Limits
) -> None:
    gen = Fake()
    run(tmp_path, repo, limits, gen, {"math": math_items(1)})
    family, item_id, prompt, max_new = gen.calls[0]
    assert (family, item_id, max_new) == ("math", 10, 30)
    assert prompt.startswith("Q0\n\nSolve step by step.")


def test_a_wrong_answer_scores_zero(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    items = [Item("math", "design", 10, {"question": "Q", "answer": "#### 99"})]
    run(tmp_path, repo, limits, Fake(), {"math": items})
    assert records.read_records(schema.records_path(folder_of(tmp_path), "math"))[0]["score"] == 0


def test_the_limit_makes_a_cut_and_a_cut_answer_keeps_its_score(
    tmp_path: Path, repo: Path, limits: config.Limits
) -> None:
    class Long(Fake):
        def generate(self, item: Item, prompt: str, max_new_tokens: int) -> Generation:
            return Generation("The answer is 0.", tuple(range(max_new_tokens)), 5)

    run(tmp_path, repo, limits, Long(), {"math": math_items(1)})
    rec = records.read_records(schema.records_path(folder_of(tmp_path), "math"))[0]
    assert rec["format"]["cut"] is True and rec["score"] == 1 and rec["n_gen"] == 30  # gold of item 10 is 0


def test_a_loop_is_a_flag_and_the_answer_keeps_its_score(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    class Loop(Fake):
        def generate(self, item: Item, prompt: str, max_new_tokens: int) -> Generation:
            return Generation("The answer is 0. " * 5, (7,) * 26, 5)

    run(tmp_path, repo, limits, Loop(), {"math": math_items(1)})
    rec = records.read_records(schema.records_path(folder_of(tmp_path), "math"))[0]
    assert rec["format"] == {"empty": False, "cut": False, "repeat": True, "unparseable": False} and rec["score"] == 1


def test_an_unparseable_answer_scores_zero(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    class Lost(Fake):
        def generate(self, item: Item, prompt: str, max_new_tokens: int) -> Generation:
            return Generation("I do not know.", (1, 2), 5)

    run(tmp_path, repo, limits, Lost(), {"math": math_items(1)})
    rec = records.read_records(schema.records_path(folder_of(tmp_path), "math"))[0]
    assert rec["format"]["unparseable"] is True and rec["score"] == 0


def test_summaries_wait_for_the_jury_unless_empty_and_a_cut_or_looping_one_goes_to_the_jury(
    tmp_path: Path, repo: Path, limits: config.Limits
) -> None:
    class Mixed(Fake):
        def generate(self, item: Item, prompt: str, max_new_tokens: int) -> Generation:
            if item.item_id == 2:
                return Generation("", (), 20)
            if item.item_id == 3:
                return Generation("A summary that is cut", tuple(range(max_new_tokens)), 20)
            if item.item_id == 4:
                return Generation("again " * 20, (7,) * 30, 20)
            return Generation("A summary.", (4, 5), 20)

    items = [Item("summary", "design", i, {"article": "Some article."}) for i in (1, 2, 3, 4)]
    run(tmp_path, repo, limits, Mixed(), {"summary": items}, families=("summary",))
    recs = records.read_records(schema.records_path(folder_of(tmp_path), "summary"))
    assert [(r["item_id"], r["score"]) for r in recs] == [(1, None), (2, 0), (3, None), (4, None)]
    assert recs[1]["format"]["empty"] is True
    assert recs[2]["format"]["cut"] is True and recs[3]["format"]["repeat"] is True


def test_short_qa_records_em_and_f1(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    class Qa(Fake):
        def generate(self, item: Item, prompt: str, max_new_tokens: int) -> Generation:
            return Generation("Denver", (1,), 30)

    items = [Item("short_qa", "design", 900, {"context": "c", "question": "q", "answers": ["Denver Broncos"]})]
    run(tmp_path, repo, limits, Qa(), {"short_qa": items}, families=("short_qa",))
    rec = records.read_records(schema.records_path(folder_of(tmp_path), "short_qa"))[0]
    assert rec["score"] == 0 and rec["aux"]["em"] == 0 and 0 < rec["aux"]["f1"] < 1


def test_code_goes_through_the_evaluator(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    calls: list = []

    def code_eval(code: str, setup: str, tests: Sequence[str]) -> CodeVerdict:
        calls.append((code, setup, list(tests)))
        return CodeVerdict(True, "passed")

    class Coder(Fake):
        def generate(self, item: Item, prompt: str, max_new_tokens: int) -> Generation:
            return Generation("```python\ndef f():\n    return 1\n```", (1, 2), 30)

    items = [
        Item("code", "design", 11, {"text": "t", "code": "c", "test_list": ["assert f() == 1"], "test_setup_code": ""})
    ]
    p = plan(tmp_path, limits, families=("code",))
    runner.run_arm(p, {"code": items}, Coder(), code_eval, static_meta=static(p, repo), repo_root=repo)
    rec = records.read_records(schema.records_path(folder_of(tmp_path), "code"))[0]
    assert rec["score"] == 1 and calls == [("def f():\n    return 1\n", "", ["assert f() == 1"])]


def test_resume_skips_what_is_written_and_a_failed_item_leaves_no_record(
    tmp_path: Path, repo: Path, limits: config.Limits
) -> None:
    items = {"math": math_items(5)}
    with pytest.raises(RuntimeError, match="fell over"):
        run(tmp_path, repo, limits, Fake(fail_on="math:12"), items)
    path = schema.records_path(folder_of(tmp_path), "math")
    assert [r["item_id"] for r in records.read_records(path)] == [10, 11]
    gen = Fake()
    summary = run(tmp_path, repo, limits, gen, items)
    assert [c[1] for c in gen.calls] == [12, 13, 14]
    assert [r["item_id"] for r in records.read_records(path)] == [10, 11, 12, 13, 14]
    assert summary.written == {"math": 3} and summary.skipped == {"math": 2}
    assert len(json.loads((folder_of(tmp_path) / "meta.json").read_text())["sessions"]) == 2


def test_a_rerun_of_a_finished_run_generates_nothing(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    items = {"math": math_items(2)}
    run(tmp_path, repo, limits, Fake(), items)
    gen = Fake()
    summary = run(tmp_path, repo, limits, gen, items)
    assert gen.calls == [] and summary.written == {"math": 0} and summary.skipped == {"math": 2}


def test_a_torn_tail_is_repaired_before_the_resume(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    items = {"math": math_items(3)}
    run(tmp_path, repo, limits, Fake(), {"math": items["math"][:2]})
    path = schema.records_path(folder_of(tmp_path), "math")
    with path.open("ab") as f:
        f.write(b'{"arm": "Fu')
    gen = Fake()
    run(tmp_path, repo, limits, gen, items)
    assert [c[1] for c in gen.calls] == [12]
    assert [r["item_id"] for r in records.read_records(path)] == [10, 11, 12]


def test_the_sandbox_being_down_stops_the_run_without_a_zero(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    def down(code: str, setup: str, tests: Sequence[str]) -> CodeVerdict:
        raise SandboxUnavailable("daemon gone")

    class Coder(Fake):
        def generate(self, item: Item, prompt: str, max_new_tokens: int) -> Generation:
            return Generation("```python\ndef f():\n    return 1\n```", (1, 2), 30)

    items = [
        Item("code", "design", 11, {"text": "t", "code": "c", "test_list": ["assert f() == 1"], "test_setup_code": ""})
    ]
    p = plan(tmp_path, limits, families=("code",))
    with pytest.raises(SandboxUnavailable):
        runner.run_arm(p, {"code": items}, Coder(), down, static_meta=static(p, repo), repo_root=repo)
    assert records.read_records(schema.records_path(folder_of(tmp_path), "code")) == []


def test_limit_takes_the_first_items(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    gen = Fake()
    run(tmp_path, repo, limits, gen, {"math": math_items(5)}, limit=2)
    assert [c[1] for c in gen.calls] == [10, 11]


def test_the_meta_file_is_written_with_start_and_end(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    run(tmp_path, repo, limits, Fake(), {"math": math_items(2)})
    m = json.loads((folder_of(tmp_path) / "meta.json").read_text())
    assert m["start_time"] and m["end_time"] and m["sessions"][0]["written"] == {"math": 2}


def test_the_items_of_the_plan_must_be_of_its_role_and_families(
    tmp_path: Path, repo: Path, limits: config.Limits
) -> None:
    with pytest.raises(ValueError, match="role"):
        run(tmp_path, repo, limits, Fake(), {"math": math_items(1, role="validation")})
    assert not (tmp_path / "runs").exists()
    with pytest.raises(ValueError, match="famil"):
        run(tmp_path, repo, limits, Fake(), {"code": []})
    items = [Item("code", "design", 1, {})]
    with pytest.raises(ValueError, match="family"):
        run(tmp_path, repo, limits, Fake(), {"math": items})


@pytest.mark.parametrize(
    "wrong",
    [
        {"arm": "P-REAP", "rate": 50, "draw": 1},
        {"rate": 25, "arm": "P-REAP", "draw": 2},
        {"families": ("math", "code")},
    ],
)
def test_the_meta_must_describe_the_plan_it_is_stored_with(
    tmp_path: Path, repo: Path, limits: config.Limits, wrong: dict
) -> None:
    p = plan(tmp_path, limits)
    bad = static(p, repo, **wrong)
    with pytest.raises(ValueError, match="meta"):
        runner.run_arm(p, {"math": math_items(1)}, Fake(), no_code, static_meta=bad, repo_root=repo)
    assert not (tmp_path / "runs").exists()


def test_a_meta_of_another_role_is_refused(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    p = plan(tmp_path, limits)
    bad = {**static(p, repo), "role": "validation"}
    with pytest.raises(ValueError, match="meta"):
        runner.run_arm(p, {"math": math_items(1)}, Fake(), no_code, static_meta=bad, repo_root=repo)


def test_a_repeat_run_writes_inside_the_run_folder_and_leaves_the_main_records_alone(
    tmp_path: Path, repo: Path, limits: config.Limits
) -> None:
    items = {"math": math_items(2)}
    run(tmp_path, repo, limits, Fake(), items)
    main_records = schema.records_path(folder_of(tmp_path), "math")
    before = main_records.read_bytes()
    summary = run(tmp_path, repo, limits, Fake(), items, repeat=1)
    repeat_folder = folder_of(tmp_path) / "repeat1"
    assert summary.folder == repeat_folder
    assert [r["item_id"] for r in records.read_records(schema.records_path(repeat_folder, "math"))] == [10, 11]
    assert main_records.read_bytes() == before
    assert json.loads((repeat_folder / "meta.json").read_text())["repeat"] == 1
    assert json.loads((folder_of(tmp_path) / "meta.json").read_text())["repeat"] == 0
    assert sorted((tmp_path / "runs" / "design").glob("*/r*/D*/records.*.jsonl")) == [main_records]


def test_two_repeats_do_not_share_a_folder(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    items = {"math": math_items(1)}
    run(tmp_path, repo, limits, Fake(), items, repeat=1)
    gen = Fake()
    run(tmp_path, repo, limits, gen, items, repeat=2)
    assert len(gen.calls) == 1  # repeat 2 is not "already done" because repeat 1 exists
    assert (folder_of(tmp_path) / "repeat1").is_dir() and (folder_of(tmp_path) / "repeat2").is_dir()


def test_a_repeat_is_resumable_like_any_run(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    items = {"math": math_items(3)}
    with pytest.raises(RuntimeError, match="fell over"):
        run(tmp_path, repo, limits, Fake(fail_on="math:11"), items, repeat=1)
    gen = Fake()
    run(tmp_path, repo, limits, gen, items, repeat=1)
    assert [c[1] for c in gen.calls] == [11, 12]


def test_the_meta_of_a_repeat_must_say_so(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    p = plan(tmp_path, limits, repeat=1)
    with pytest.raises(ValueError, match="meta"):
        runner.run_arm(
            p, {"math": math_items(1)}, Fake(), no_code, static_meta=static(p, repo, repeat=0), repo_root=repo
        )


def test_a_second_writer_is_refused(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    folder = folder_of(tmp_path)
    with records.run_lock(folder), pytest.raises(records.RunLocked):
        run(tmp_path, repo, limits, Fake(), {"math": math_items(1)})


def test_a_bad_cell_is_refused_before_anything_is_written(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    with pytest.raises(schema.SchemaError):
        run(tmp_path, repo, limits, Fake(), {"math": math_items(1)}, rate=25)
    assert not (tmp_path / "runs").exists()


# ---- the freeze guard at the door ---------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["validation", "test"])
def test_a_frozen_repo_lets_a_scored_role_run(tmp_path: Path, repo: Path, limits: config.Limits, role: str) -> None:
    run(tmp_path, repo, limits, Fake(), {"math": math_items(1, role=role)}, role=role)
    assert records.read_records(schema.records_path(folder_of(tmp_path, role), "math"))[0]["role"] == role


@pytest.mark.parametrize("role", ["validation", "test"])
def test_before_a1_and_a2_a_scored_role_is_refused_and_nothing_is_written(
    tmp_path: Path, repo: Path, limits: config.Limits, role: str
) -> None:
    (repo / "PROTOCOL.md").write_text("# P\n")
    git(repo, "commit", "-aqm", "no amendments")
    gen = Fake()
    with pytest.raises(freeze.FreezeError):
        run(tmp_path, repo, limits, gen, {"math": math_items(1, role=role)}, role=role)
    assert gen.calls == [] and not (tmp_path / "runs").exists()


def test_a_dirty_protocol_refuses_a_scored_role(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    (repo / "PROTOCOL.md").write_text(PROTOCOL_OK + "edit")
    with pytest.raises(freeze.FreezeError):
        run(tmp_path, repo, limits, Fake(), {"math": math_items(1, role="test")}, role="test")


def test_design_items_run_in_a_repo_that_is_not_frozen(tmp_path: Path, repo: Path, limits: config.Limits) -> None:
    (repo / "PROTOCOL.md").write_text("# P\n")
    run(tmp_path, repo, limits, Fake(), {"math": math_items(1)})
    assert records.done_ids(schema.records_path(folder_of(tmp_path), "math")) == {10}
