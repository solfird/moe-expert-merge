"""One item to a prompt and an answer to a score: the five families together, and the No-model baselines."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from soup_eval import baselines, tasks
from soup_eval.items import Item
from soup_eval.sandbox import CodeVerdict

NO = {"empty": False, "cut": False, "repeat": False, "unparseable": False}


def item(family: str, **fields: Any) -> Item:
    return Item(family, "design", 1, fields)


SUMMARY = item("summary", article="A" * 3500)
MATH = item("math", question="What is 3+4?", answer="3+4=<<3+4=7>>7\n#### 7")
CODE = item("code", text="Write f.", code="def f(x): return x", test_list=["assert f(1) == 1"], test_setup_code="S = 1")
QA = item("short_qa", context="Denver won.", question="Who won?", answers=["Denver", "Denver Broncos"])
CLS = item("classification", text="Stocks fell.", label=2)


class FakeCode:
    def __init__(self, passed: bool) -> None:
        self.passed, self.calls = passed, []

    def __call__(self, code: str, setup: str, tests: Sequence[str]) -> CodeVerdict:
        self.calls.append((code, setup, list(tests)))
        return CodeVerdict(self.passed, "passed" if self.passed else "failed")


def test_prompts_per_family() -> None:
    assert tasks.build_prompt(SUMMARY) == "Summarize this news article in 2 or 3 sentences.\n\n" + "A" * 3000
    assert tasks.build_prompt(MATH).startswith("What is 3+4?\n\nSolve step by step.")
    assert tasks.build_prompt(CODE).startswith("You are an expert Python programmer")
    assert "assert f(1) == 1" in tasks.build_prompt(CODE)
    assert tasks.build_prompt(QA).endswith("Question: Who won?")
    assert tasks.build_prompt(CLS).endswith("Stocks fell.")


def test_unknown_family() -> None:
    with pytest.raises(ValueError, match="family"):
        tasks.build_prompt(item("poetry"))


@pytest.mark.parametrize(
    ("it", "output", "expected"),
    [
        (MATH, "The answer is 7.", False),
        (MATH, "no idea", True),
        (CLS, "Business", False),
        (CLS, "dunno", True),
        (QA, "anything", False),
        (SUMMARY, "text", False),
        (CODE, "```python\ndef f(x):\n    return x\n```", False),
        (CODE, "I would loop.", True),
    ],
)
def test_unparseable_by_family(it: Item, output: str, expected: bool) -> None:
    assert tasks.is_unparseable(it, output) is expected


def test_math_score() -> None:
    assert tasks.score_answer(MATH, "The answer is 7.", NO, FakeCode(True)) == (1, {})
    assert tasks.score_answer(MATH, "The answer is 8.", NO, FakeCode(True)) == (0, {})


def test_short_qa_score_has_aux() -> None:
    assert tasks.score_answer(QA, "Denver Broncos", NO, FakeCode(True)) == (1, {"em": 1, "f1": 1.0})


def test_classification_score() -> None:
    assert tasks.score_answer(CLS, "Business", NO, FakeCode(True)) == (1, {})
    assert tasks.score_answer(CLS, "Sports", NO, FakeCode(True)) == (0, {})


def test_summary_is_pending() -> None:
    assert tasks.score_answer(SUMMARY, "A summary.", NO, FakeCode(True)) == (None, {})


def test_code_runs_the_extracted_block_with_setup_and_tests() -> None:
    evaluator = FakeCode(True)
    answer = "Here you go:\n```python\ndef f(x):\n    return x\n```\nDone."
    assert tasks.score_answer(CODE, answer, NO, evaluator) == (1, {})
    assert evaluator.calls == [("def f(x):\n    return x\n", "S = 1", ["assert f(1) == 1"])]
    assert tasks.score_answer(CODE, answer, NO, FakeCode(False)) == (0, {})


@pytest.mark.parametrize("flag", ["empty", "unparseable"])
def test_an_empty_or_unparseable_answer_never_reaches_the_sandbox(flag: str) -> None:
    evaluator = FakeCode(True)
    answer = "```python\ndef f(x):\n    return x\n```"
    assert tasks.score_answer(CODE, answer, {**NO, flag: True}, evaluator) == (0, {})
    assert evaluator.calls == []


@pytest.mark.parametrize("flag", ["cut", "repeat"])
def test_a_cut_or_repeated_code_answer_is_still_run_and_keeps_the_result(flag: str) -> None:
    answer = "```python\ndef f(x):\n    return x\n"  # cut inside the fence
    evaluator = FakeCode(True)
    assert tasks.score_answer(CODE, answer, {**NO, flag: True}, evaluator) == (1, {})
    assert len(evaluator.calls) == 1
    assert tasks.score_answer(CODE, answer, {**NO, flag: True}, FakeCode(False)) == (0, {})


@pytest.mark.parametrize("flag", ["cut", "repeat"])
def test_a_cut_or_repeated_math_answer_keeps_its_score(flag: str) -> None:
    assert tasks.score_answer(MATH, "The answer is 7.", {**NO, flag: True}, FakeCode(True)) == (1, {})


def test_format_flags_for_an_item() -> None:
    flags = tasks.flags_for(MATH, "I do not know", [1, 2, 3], limit=512)
    assert flags == {"empty": False, "cut": False, "repeat": False, "unparseable": True}
    assert tasks.flags_for(CLS, "Sports", list(range(8)), limit=8)["cut"] is True


# ---- No-model baselines (PROTOCOL section 3) ----------------------------------------------------------------------


def test_lead_three_sentences() -> None:
    assert baselines.lead_sentences("One. Two! Three? Four. Five.", 3) == "One. Two! Three?"
    assert baselines.lead_sentences("  Only one sentence  ", 3) == "Only one sentence"


def test_the_summary_baseline_uses_the_article_as_the_model_sees_it() -> None:
    article = "S1. " * 10 + "x" * 4000
    gen = baselines.NoModelGenerator(majority_label="Sports")
    out = gen.generate(item("summary", article=article), "p", 99)
    assert out.text == "S1. S1. S1."
    assert (out.token_ids, out.n_prompt) == ((), 0)


def test_the_classification_baseline_is_the_majority_label() -> None:
    gen = baselines.NoModelGenerator(majority_label="Business")
    assert gen.generate(CLS, "p", 8).text == "Business"


def test_the_classification_baseline_without_a_label_refuses() -> None:
    with pytest.raises(ValueError, match="majority label"):
        baselines.NoModelGenerator(majority_label=None).generate(CLS, "p", 8)
    with pytest.raises(ValueError, match="not one of"):
        baselines.NoModelGenerator(majority_label="Politics")


@pytest.mark.parametrize("it", [MATH, CODE, QA])
def test_math_code_and_qa_baselines_are_an_empty_answer(it: Item) -> None:
    out = baselines.NoModelGenerator(majority_label="Sports").generate(it, "p", 8)
    assert out.text == "" and out.token_ids == ()


def test_majority_label() -> None:
    assert baselines.majority_label([0, 1, 1, 2, 1, 3]) == "Sports"
    assert baselines.majority_label([2, 2, 3, 3]) == "Business"  # a tie goes to the lower label index
    assert baselines.majority_label([3]) == "Sci/Tech"
    with pytest.raises(ValueError, match="no label"):
        baselines.majority_label([])


def test_the_baselines_score_through_the_same_path() -> None:
    gen = baselines.NoModelGenerator(majority_label="Business")
    for it, expected in [(MATH, (0, {})), (CODE, (0, {})), (QA, (0, {"em": 0, "f1": 0.0})), (CLS, (1, {}))]:
        out = gen.generate(it, "p", 8)
        flags = tasks.flags_for(it, out.text, out.token_ids, limit=8)
        got = tasks.score_answer(it, out.text, flags, FakeCode(True))
        assert got == expected, it.family
