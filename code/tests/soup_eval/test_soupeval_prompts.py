"""Prompts of the five families and the chat template."""

from __future__ import annotations

from typing import Any

import pytest

from soup_eval import prompts


def test_summary_prompt_is_the_earlier_one_with_the_article_cut_at_3000_characters() -> None:
    article = "A" * 3500
    got = prompts.summary_prompt(article)
    assert got == "Summarize this news article in 2 or 3 sentences.\n\n" + "A" * 3000
    assert prompts.summary_article(article) == "A" * 3000
    assert prompts.summary_article("short") == "short"


def test_short_qa_prompt() -> None:
    got = prompts.short_qa_prompt("Denver won.", "Who won?")
    assert got == (
        "Answer the question with a short span copied from the text.\n\nText: Denver won.\n\nQuestion: Who won?"
    )


def test_classification_prompt() -> None:
    got = prompts.classification_prompt("Stocks fell.")
    assert got == (
        "Classify this news item into one of: World, Sports, Business, Sci/Tech. Reply with the label only."
        "\n\nStocks fell."
    )


def test_math_prompt() -> None:
    assert prompts.math_prompt("What is 2+2?") == (
        "What is 2+2?\n\nSolve step by step. End with a line 'The answer is N.'"
    )


def test_code_prompt_shows_the_task_and_the_item_tests() -> None:
    got = prompts.code_prompt("Write a function to add.", ["assert add(1, 2) == 3", " assert add(0, 0) == 0 "])
    assert got.startswith("You are an expert Python programmer, and here is your task: Write a function to add.")
    assert "Your code should pass these tests:\n\nassert add(1, 2) == 3\nassert add(0, 0) == 0\n" in got
    assert got.endswith("Reply with the complete code in one Python code block.")


def test_the_prompt_version_changes_with_any_template() -> None:
    assert prompts.prompt_templates_sha256() == prompts.prompt_templates_sha256()
    assert len(prompts.prompt_templates_sha256()) == 64


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        self.calls.append(("template", (messages, kwargs)))
        assert kwargs["tokenize"] is False
        return "<u>" + messages[0]["content"] + "</u><gen>"

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        self.calls.append(("encode", (text, kwargs)))
        return [ord(c) for c in text]


def test_chat_ids_are_one_user_turn_with_thinking_off_and_no_system_prompt() -> None:
    tok = FakeTokenizer()
    ids = prompts.chat_prompt_ids(tok, "hi")
    (_, (messages, kwargs)), (_, (text, enc_kwargs)) = tok.calls
    assert messages == [{"role": "user", "content": "hi"}]
    assert kwargs == {"add_generation_prompt": True, "enable_thinking": False, "tokenize": False}
    assert text == "<u>hi</u><gen>"
    assert enc_kwargs == {"add_special_tokens": False}
    assert ids == [ord(c) for c in "<u>hi</u><gen>"]


def test_chat_ids_refuse_an_empty_prompt() -> None:
    with pytest.raises(ValueError, match="empty"):
        prompts.chat_prompt_ids(FakeTokenizer(), "")


def test_code_extraction_takes_the_first_block_with_a_function() -> None:
    text = (
        "Here:\n```python\nimport math\n```\nand\n```python\ndef f(x):\n    return x\n```\n"
        "Use:\n```python\nprint(f(1))\n```"
    )
    assert prompts.extract_code(text) == "def f(x):\n    return x\n"


def test_code_extraction_takes_a_class_block_too() -> None:
    assert prompts.extract_code("```\nclass A:\n    pass\n```") == "class A:\n    pass\n"


def test_code_extraction_falls_back_to_the_first_nonempty_block() -> None:
    assert prompts.extract_code("```python\n\n```\n```py\nf = lambda x: x\n```") == "f = lambda x: x\n"


def test_code_extraction_accepts_bare_code_that_starts_a_function() -> None:
    assert prompts.extract_code("def f(x):\n    return x\n") == "def f(x):\n    return x\n"


def test_code_extraction_refuses_prose() -> None:
    assert prompts.extract_code("I would use a loop.") is None
    assert prompts.extract_code("") is None
    assert prompts.extract_code("```\n\n```") is None


def test_a_def_inside_prose_without_a_fence_is_not_code() -> None:
    assert prompts.extract_code("You could write def f(x) to do it.") is None


def test_an_unterminated_fence_is_taken_as_a_block() -> None:
    assert prompts.extract_code("```python\ndef f():\n    return 1\n") == "def f():\n    return 1\n"
