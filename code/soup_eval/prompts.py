"""Prompt wording of the five families, the chat template and the code extraction.

Reused verbatim from the earlier study (`research/drafts/moe-segment-routing`), so the results stay comparable:
- summary, short QA, classification: the strings of `short.py` `items()`; the article is cut at 3,000 characters;
- math: `gsm_prompt` of `segroute.py`;
- chat: `chat` of `segroute.py`, one user turn, thinking off, no system prompt.

NOT in the earlier study, and not fixed by PROTOCOL.md: the Code prompt and the extraction of the code from the answer.
The earlier study used MBPP only as distillation prompts, never scored. The prompt below is the MBPP wording of Austin
et al. (2021), which shows the item's own assertions so that the function name is known, plus one line that asks for a
code block. It is PROVISIONAL: amendment A1 must confirm or replace it. The templates are hashed into `meta.json`.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Any

ARTICLE_CHARS = 3000
SUMMARY_INSTRUCTION = "Summarize this news article in 2 or 3 sentences.\n\n"
QA_INSTRUCTION = "Answer the question with a short span copied from the text.\n\nText: "
QA_QUESTION = "\n\nQuestion: "
CLASSIFICATION_INSTRUCTION = (
    "Classify this news item into one of: World, Sports, Business, Sci/Tech. Reply with the label only.\n\n"
)
MATH_SUFFIX = "\n\nSolve step by step. End with a line 'The answer is N.'"
CODE_HEAD = "You are an expert Python programmer, and here is your task: "
CODE_TESTS = " Your code should pass these tests:\n\n"
CODE_TAIL = "\n\nReply with the complete code in one Python code block."
CHAT_OPTIONS = {"add_generation_prompt": True, "enable_thinking": False}
PARSER_VERSION = "soup-eval-1"


def summary_article(article: str) -> str:
    """The article as the model and the judges see it: the first 3,000 characters."""
    return article[:ARTICLE_CHARS]


def summary_prompt(article: str) -> str:
    return SUMMARY_INSTRUCTION + summary_article(article)


def short_qa_prompt(context: str, question: str) -> str:
    return f"{QA_INSTRUCTION}{context}{QA_QUESTION}{question}"


def classification_prompt(text: str) -> str:
    return CLASSIFICATION_INSTRUCTION + text


def math_prompt(question: str) -> str:
    return question + MATH_SUFFIX


def code_prompt(text: str, tests: Sequence[str]) -> str:
    return CODE_HEAD + text + CODE_TESTS + "\n".join(t.strip() for t in tests) + CODE_TAIL


def prompt_templates_sha256() -> str:
    """One hash of every template and option, recorded in `meta.json` next to the parser version."""
    parts = [
        SUMMARY_INSTRUCTION, str(ARTICLE_CHARS), QA_INSTRUCTION, QA_QUESTION, CLASSIFICATION_INSTRUCTION, MATH_SUFFIX,
        CODE_HEAD, CODE_TESTS, CODE_TAIL, repr(sorted(CHAT_OPTIONS.items())), PARSER_VERSION,
    ]  # fmt: skip
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def chat_prompt_ids(tokenizer: Any, user_text: str) -> list[int]:
    """Token ids of one user turn, thinking off, no system prompt (`chat` of `segroute.py`).

    The template is rendered to text and encoded without special tokens, which is what `apply_chat_template` does
    inside when it tokenizes; it returns the same ids whatever its default return type in the installed transformers.
    """
    if not user_text:
        raise ValueError("the user text of a prompt must not be empty")
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": user_text}], **CHAT_OPTIONS, tokenize=False)
    return list(tokenizer.encode(rendered, add_special_tokens=False))


_FENCE = re.compile(r"```[ \t]*[A-Za-z0-9_+-]*[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL)
_DEFINES = re.compile(r"^\s*(?:def|class)\s", re.MULTILINE)
_STARTS_WITH_DEFINITION = re.compile(r"^(?:def|class)\s", re.MULTILINE)


def extract_code(output: str) -> str | None:
    """The candidate code of a Code answer, or None when the answer holds no code block and no function.

    The first fenced block that defines a function or a class; else the first non-empty fenced block; else, with no
    fence at all, the whole text when a line starts with `def` or `class`.
    """
    blocks = [b for b in _FENCE.findall(output) if b.strip()]
    for block in blocks:
        if _DEFINES.search(block):
            return block
    if blocks:
        return blocks[0]
    if "```" not in output and _STARTS_WITH_DEFINITION.search(output):
        return output
    return None
