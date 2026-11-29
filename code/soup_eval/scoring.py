"""Scoring per family: PROTOCOL section 4 and amendment A0.6.

Reused verbatim from the earlier study (`research/drafts/moe-segment-routing`, function bodies unchanged, so the
results stay comparable with the earlier reports; `tests/soup_eval/test_soupeval_verbatim.py` compares the trees):
- `norm`, `f1`, `label_of`, `LABELS`: `short.py` (SQuAD answer normalization, token F1, AG News label parser);
- `gsm_answer`: `segroute.py` (final number of a GSM8K answer).
Exact match for short QA, `float(pred) == float(gold)` for math and the gold split `answer.split("####")[-1]` are the
lines of `short.py` `item_metrics` and `segroute.py` `_gsm8k_locked`.

A0.15 (clarifying A0.6): an empty or unparseable answer scores 0, in every family. A cut or repeated answer keeps the
score its metric gives; the flags are reported, and the count of such answers scored as correct is reported per arm
(`soup_eval score` prints it). Summary: an empty answer scores 0 and is not sent to the jury; a cut or repeated summary
waits for the jury like any other. Short QA: `em` and `f1` are zeroed for an empty answer only.
`ZERO_ON_FORMAT_FAILURE` lists the families the rule applies to and `ZEROING_FLAGS` the flags that force the zero.
"""

from __future__ import annotations

import collections
import re
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
ZERO_ON_FORMAT_FAILURE = ("summary", "math", "code", "short_qa", "classification")
ZEROING_FLAGS = ("empty", "unparseable")


@dataclass(frozen=True)
class Scored:
    """What a family's own rule says about an answer, before the format flags are applied."""

    score: int | None  # 0 or 1; None while a jury verdict is pending (summary)
    aux: dict[str, Any] = field(default_factory=dict)
    unparseable: bool = False


def norm(s: str) -> str:
    """SQuAD answer normalization: lowercase, no punctuation or articles, single spaces."""
    s = s.lower()
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred: str, gold: str) -> float:
    """Token-overlap F1 between a prediction and a gold answer."""
    p, g = norm(pred).split(), norm(gold).split()
    common = sum((collections.Counter(p) & collections.Counter(g)).values())
    if not common:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def label_of(out: str) -> str | None:
    """The single AG News label named in an output, or None when zero or several match."""
    o = out.lower()
    hits = [lab for lab in LABELS if lab.lower() in o or (lab == "Sci/Tech" and ("sci" in o or "tech" in o))]
    return hits[0] if len(hits) == 1 else None


def gsm_answer(text: str) -> str | None:
    """The last number of an answer, commas and dollar signs removed (`segroute.py`)."""
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def gsm_gold(answer: str) -> str:
    """The reference number of a GSM8K row: the text after the last `####`, commas removed."""
    return answer.split("####")[-1].strip().replace(",", "")


def score_math(output: str, answer: str) -> Scored:
    """Exact match on the final number of the output against the number after `####` in the row's answer."""
    gold = gsm_gold(answer)
    pred = gsm_answer(output)
    ok = pred is not None and float(pred) == float(gold)
    return Scored(int(ok), {}, pred is None)


def score_short_qa(output: str, answers: Sequence[str]) -> Scored:
    """Exact match (the score) and token F1, each the best over the reference answers."""
    em = int(max(norm(output) == norm(g) for g in answers))
    best_f1 = max(f1(output, g) for g in answers)
    return Scored(em, {"em": em, "f1": best_f1}, False)


def score_classification(output: str, label: int) -> Scored:
    """Accuracy: the one label named in the output equals the row's label. Zero or several labels: unparseable."""
    found = label_of(output)
    return Scored(int(found == LABELS[label]), {}, found is None)


def score_summary() -> Scored:
    """A summary has no rule of its own: the jury votes later."""
    return Scored(None, {}, False)


def finalize(family: str, raw: Scored, flags: Mapping[str, bool]) -> tuple[int | None, dict[str, Any]]:
    """Apply A0.15: an empty or unparseable answer scores 0; a cut or repeated one keeps the score of its metric."""
    if family in ZERO_ON_FORMAT_FAILURE and any(flags[flag] for flag in ZEROING_FLAGS):
        return 0, ({"em": 0, "f1": 0.0} if family == "short_qa" else {})
    return raw.score, dict(raw.aux)
