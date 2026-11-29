"""Format failures, counted by rule with no judge (PROTOCOL section 4): four flags next to every score.

Only `empty` and `unparseable` force a score of 0 (A0.15); `cut` and `repeat` are reported and the score stays.

- `empty`: the answer text is blank (no generated token, or tokens that decode to white space only). The text decides,
  not the token count, so that the No-model baselines, which have text and no tokens, are judged like the rest.
- `cut`: the generation reached the token limit of its family (`n_gen >= limit`). An answer that ends on the very last
  allowed token cannot be told from a cut one and counts as cut.
- `repeat`: the last 24 generated tokens are one block of at most 12 tokens, repeated. This is `is_loop` of the earlier
  study (`failures.py`), unchanged, on the generated token ids.
- `unparseable`: the family's parser finds no answer: no number for math, no code block or function for code, no or
  several known labels for classification (the earlier label parser). Summary and short QA have no such rule.
"""

from __future__ import annotations

from collections.abc import Sequence

TAIL = 24
MAX_BLOCK = 12


def is_loop(ids: Sequence[int]) -> bool:
    """True when the last TAIL tokens are one block of at most MAX_BLOCK tokens, repeated."""
    if len(ids) < TAIL:
        return False
    tail = list(ids[-TAIL:])
    return any(all(tail[i] == tail[i - p] for i in range(p, TAIL)) for p in range(1, MAX_BLOCK + 1))


def format_flags(*, output: str, token_ids: Sequence[int], limit: int, unparseable: bool) -> dict[str, bool]:
    """The four flags of one answer. `token_ids` are the generated tokens, the end-of-sequence token excluded."""
    n_gen = len(token_ids)
    return {
        "empty": not output.strip(),
        "cut": n_gen >= limit,
        "repeat": is_loop(token_ids),
        "unparseable": unparseable,
    }
