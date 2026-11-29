"""The No-model baselines of PROTOCOL section 3, run through the same code path as every arm.

Summary: the first three sentences of the article (`lead_sentences` of the earlier `baseline.py`, applied to the
article as the model sees it). Classification: the majority label of the validation labels (a tie goes to the lower
label index). Math, Code, Short QA: the empty answer, which the format rule scores 0 and shows as an empty answer.
"""

from __future__ import annotations

import collections
import re
from collections.abc import Sequence

from soup_eval import prompts
from soup_eval.generation import Generation
from soup_eval.items import Item
from soup_eval.scoring import LABELS

NO_MODEL = "No-model"


def lead_sentences(article: str, n: int) -> str:
    parts = re.split(r"(?<=[.!?])\s+", article.strip())
    return " ".join(parts[:n])


def majority_label(labels: Sequence[int]) -> str:
    """The most frequent label name; a tie goes to the lower label index."""
    if not labels:
        raise ValueError("no label to take a majority of")
    counts = collections.Counter(labels)
    best = max(counts.values())
    return LABELS[min(label for label, n in counts.items() if n == best)]


class NoModelGenerator:
    def __init__(self, majority_label: str | None) -> None:
        if majority_label is not None and majority_label not in LABELS:
            raise ValueError(f"majority label {majority_label!r} is not one of {LABELS}")
        self._label = majority_label

    def generate(self, item: Item, prompt: str, max_new_tokens: int) -> Generation:
        if item.family == "summary":
            text = lead_sentences(prompts.summary_article(item.fields["article"]), 3)
        elif item.family == "classification":
            if self._label is None:
                raise ValueError("the classification baseline needs the majority label of the validation labels")
            text = self._label
        else:
            text = ""
        return Generation(text, (), 0)
