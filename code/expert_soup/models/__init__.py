"""Per-model adapters of amendment A0.28: Gemma 4, Nemotron 3.5 Lightning (and, in `qwen4bit`, the 4-bit Qwen3.5 of
the precision control)."""

from __future__ import annotations

from pathlib import Path

from expert_soup.models.base import Adapter, ModelError

NAMES = ("gemma4", "nemotron")


def get_adapter(name: str, folder: str | Path) -> Adapter:
    """The adapter of the model `name` reading the local folder `folder`."""
    if name == "gemma4":
        from expert_soup.models.gemma4 import Gemma4Adapter

        return Gemma4Adapter(folder)
    if name == "nemotron":
        from expert_soup.models.nemotron import NemotronAdapter

        return NemotronAdapter(folder)
    raise ModelError(f"no adapter for {name!r}; the models are {NAMES}")
