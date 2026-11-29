"""What a generator returns, and the generator protocol the runner uses (the real one wraps `greedy_generate`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from soup_eval.items import Item


@dataclass(frozen=True)
class Generation:
    text: str  # the decoded answer
    token_ids: tuple[int, ...]  # the generated tokens, the end-of-sequence token excluded
    n_prompt: int  # tokens of the prompt, chat template included


class Generator(Protocol):
    def generate(self, item: Item, prompt: str, max_new_tokens: int) -> Generation: ...
