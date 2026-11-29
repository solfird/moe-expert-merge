"""The real generator: `greedy_generate` of `expert_soup.mlx_taps` on an MLX model, stock or with a redirect installed.

MLX is imported here and nowhere else in `soup_eval`, so that the rest of the harness (and its tests) runs without it.

Memory (A0.24). MLX keeps every freed buffer in a cache and, with no limit, the cache grows during a long run: the peak
footprint of a run was 35 to 36 GiB for a 19.5 GB model. `open_generator` sets a limit on that cache for the time the
generator is open (`cache_limit_gib`, 2 GiB by default, `None` leaves the MLX default) and puts the old limit back;
`MlxGenerator.generate` clears the cache after every item. Neither changes what is computed: the greedy tokens are the
same (tests, and Full on 5 design items per family before and after, `soup_eval same`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any

from soup_eval import prompts
from soup_eval.generation import Generation
from soup_eval.items import Item

DEFAULT_CACHE_LIMIT_GIB = 2.0


class MlxGenerator:
    """Greedy decoding with one fixed token limit per call, the chat template of the model's tokenizer."""

    def __init__(self, model: Any, tokenizer: Any, config: Mapping[str, Any] | None = None) -> None:
        from expert_soup.mlx_taps import eos_ids_of

        self._model = model
        self._tokenizer = tokenizer
        self._eos = eos_ids_of(tokenizer, dict(config) if config is not None else None)

    def generate(self, item: Item, prompt: str, max_new_tokens: int) -> Generation:
        import mlx.core as mx

        from expert_soup.mlx_taps import greedy_generate

        try:
            ids = prompts.chat_prompt_ids(self._tokenizer, prompt)
            out = greedy_generate(self._model, ids, max_new_tokens, self._eos)
            return Generation(self._tokenizer.decode(out), tuple(out), len(ids))
        finally:
            mx.clear_cache()  # the freed buffers of this item are not kept for the next one


@contextmanager
def redirect(model: Any, specs: Mapping[int, Any]) -> Iterator[None]:
    """The redirect format on the layers of `specs` while the block runs (`expert_soup.mlx_redirect.redirected`)."""
    from expert_soup.mlx_redirect import redirected

    with redirected(model, specs):
        yield


def is_arm_spec(path: Path) -> bool:
    """Whether `path` is the spec file of an arm of another model (A0.32: `"kind": "model-arm-spec"`), not a redirect
    spec of the Qwen family B arms. A missing or unreadable file is not one: the redirect loader names that error."""
    import json

    try:
        obj = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return False
    return isinstance(obj, dict) and obj.get("kind") == "model-arm-spec"


def arm_spec_model(path: Path) -> str | None:
    """The model a spec file of an arm names (`"model"`: `gemma4`, `nemotron`), None when it names none."""
    import json

    obj = json.loads(Path(path).read_text())
    model = obj.get("model") if isinstance(obj, dict) else None
    return model if isinstance(model, str) else None


@contextmanager
def open_loaded_generator(
    model_dir: Path,
    install: Callable[[Any], AbstractContextManager[None]] | None,
    *,
    tokenizer_wrapper: Callable[[Any], Any] | None = None,
    cache_limit_gib: float | None = DEFAULT_CACHE_LIMIT_GIB,
) -> Iterator[MlxGenerator]:
    """Load an MLX folder with stock MLX-LM and, when `install` is given, run its context manager on the loaded model
    for the length of the block (the redirect of a family B arm, the arm of A0.32).

    `cache_limit_gib` limits the MLX buffer cache while the generator is open (the old limit is put back on exit);
    `None` leaves the MLX default, which has no limit."""
    import mlx.core as mx

    from expert_soup.mlx_side import load_folder

    if cache_limit_gib is not None and cache_limit_gib < 0:
        raise ValueError(f"cache_limit_gib must not be negative, got {cache_limit_gib}")
    previous = None if cache_limit_gib is None else mx.set_cache_limit(int(cache_limit_gib * 2**30))
    try:
        loaded = load_folder(model_dir)
        tokenizer = loaded.tokenizer if tokenizer_wrapper is None else tokenizer_wrapper(loaded.tokenizer)
        generator = MlxGenerator(loaded.model, tokenizer, loaded.config)
        if install is None:
            yield generator
            return
        with install(loaded.model):
            yield generator
    finally:
        if previous is not None:
            mx.set_cache_limit(previous)


@contextmanager
def open_generator(
    model_dir: Path,
    redirect_path: Path | None,
    *,
    tokenizer_wrapper: Callable[[Any], Any] | None = None,
    cache_limit_gib: float | None = DEFAULT_CACHE_LIMIT_GIB,
) -> Iterator[MlxGenerator]:
    """Load an MLX folder with stock MLX-LM and, for a family B arm, put its redirect spec on the model.

    A spec file of an arm of another model (A0.32, `is_arm_spec`) goes to the code of the model it names (A0.36:
    `nemotron`; any other name, or none, goes to the Gemma code, which refuses what it does not know), which installs
    the arm after its own checks. `cache_limit_gib` limits the MLX buffer cache while the generator is open (the old
    limit is put back on exit); `None` leaves the MLX default, which has no limit."""
    if redirect_path is not None and is_arm_spec(redirect_path):
        if arm_spec_model(redirect_path) == "nemotron":
            from expert_soup.mlx_nemotron_arms import open_arm_generator
        else:
            from expert_soup.mlx_gemma_arms import open_arm_generator

        with open_arm_generator(
            model_dir, redirect_path, tokenizer_wrapper=tokenizer_wrapper, cache_limit_gib=cache_limit_gib
        ) as generator:
            yield generator
        return
    from soup_eval.redirect_io import load_redirect_specs

    install = None
    if redirect_path is not None:
        specs = load_redirect_specs(redirect_path)
        install = lambda model: redirect(model, specs)  # noqa: E731
    with open_loaded_generator(
        model_dir, install, tokenizer_wrapper=tokenizer_wrapper, cache_limit_gib=cache_limit_gib
    ) as generator:
        yield generator
