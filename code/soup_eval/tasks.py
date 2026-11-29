"""From an item to its prompt, and from an answer to its score, for the five families."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from soup_eval import formats, prompts, scoring
from soup_eval.items import Item
from soup_eval.sandbox import CodeVerdict

CodeEvaluator = Callable[[str, str, Sequence[str]], CodeVerdict]
"""(candidate code, the item's test_setup_code, the item's assertions) -> verdict. The real one is the sandbox."""


def build_prompt(item: Item) -> str:
    f = item.fields
    if item.family == "summary":
        return prompts.summary_prompt(f["article"])
    if item.family == "math":
        return prompts.math_prompt(f["question"])
    if item.family == "code":
        return prompts.code_prompt(f["text"], f["test_list"])
    if item.family == "short_qa":
        return prompts.short_qa_prompt(f["context"], f["question"])
    if item.family == "classification":
        return prompts.classification_prompt(f["text"])
    raise ValueError(f"family {item.family!r} has no prompt")


def _raw_score(item: Item, output: str) -> scoring.Scored:
    f = item.fields
    if item.family == "summary":
        return scoring.score_summary()
    if item.family == "math":
        return scoring.score_math(output, f["answer"])
    if item.family == "short_qa":
        return scoring.score_short_qa(output, f["answers"])
    if item.family == "classification":
        return scoring.score_classification(output, f["label"])
    if item.family == "code":
        return scoring.Scored(None, {}, prompts.extract_code(output) is None)
    raise ValueError(f"family {item.family!r} has no score")


def is_unparseable(item: Item, output: str) -> bool:
    return _raw_score(item, output).unparseable


def flags_for(item: Item, output: str, token_ids: Sequence[int], limit: int) -> dict[str, bool]:
    return formats.format_flags(
        output=output, token_ids=token_ids, limit=limit, unparseable=is_unparseable(item, output)
    )


def score_answer(
    item: Item, output: str, flags: Mapping[str, bool], code_eval: CodeEvaluator
) -> tuple[int | None, dict[str, Any]]:
    """The score and `aux` of one answer (A0.15). An empty or unparseable answer scores 0 and code never runs for it;
    a cut or repeated answer is scored like any other, a cut code answer included."""
    raw = _raw_score(item, output)
    if item.family == "code" and not any(flags[flag] for flag in scoring.ZEROING_FLAGS):
        code = prompts.extract_code(output)
        assert code is not None  # not unparseable
        verdict = code_eval(code, item.fields["test_setup_code"], item.fields["test_list"])
        raw = scoring.Scored(int(verdict.passed), {}, False)
    elif item.family == "code":
        raw = scoring.Scored(0, {}, raw.unparseable)
    return scoring.finalize(item.family, raw, flags)
