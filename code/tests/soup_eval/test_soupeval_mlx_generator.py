"""The real generator on a tiny MLX model: `greedy_generate`, the chat template, the redirect. No large model."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import pytest
from mlx_support import save_checkpoint

from expert_soup.reference import RedirectSpec, Replacement
from soup_eval import redirect_io
from soup_eval.items import Item

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup.mlx_side import ConvertRecipe, convert_checkpoint, load_folder, moe_blocks  # noqa: E402
from expert_soup.mlx_taps import eos_ids_of, greedy_generate  # noqa: E402
from soup_eval import mlx_generator  # noqa: E402

FP32 = ConvertRecipe(quantize=False, dtype="float32")
ITEM = Item("math", "design", 1, {})
PROMPT = "t7 t8 t9 t4"


class Words:
    """The word-level tiny tokenizer with a chat template: `t5 <user text> t6`."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[tuple[list, dict]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        self.calls.append((messages, kwargs))
        return f"t5 {messages[0]['content']} t6"

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        return self.inner.encode(text, **kwargs)

    def decode(self, ids: list[int]) -> str:
        return self.inner.decode(ids)


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory, tiny_model: Any) -> Path:
    root = tmp_path_factory.mktemp("gen")
    save_checkpoint(tiny_model, root / "hf")
    convert_checkpoint(root / "hf", root / "fp32", FP32)
    return root / "fp32"


@pytest.fixture
def loaded(folder: Path) -> Any:
    return load_folder(folder)


def test_the_generator_is_greedy_generate_with_the_chat_template(loaded: Any) -> None:
    tok = Words(loaded.tokenizer)
    gen = mlx_generator.MlxGenerator(loaded.model, tok, loaded.config)
    out = gen.generate(ITEM, PROMPT, 6)
    ids = [5, 7, 8, 9, 4, 6]
    expected = greedy_generate(loaded.model, ids, 6, eos_ids_of(tok, loaded.config))
    assert out.token_ids == tuple(expected) and len(expected) > 0
    assert out.n_prompt == len(ids)
    assert out.text == tok.decode(expected)
    messages, kwargs = tok.calls[0]
    assert messages == [{"role": "user", "content": PROMPT}]
    assert kwargs == {"add_generation_prompt": True, "enable_thinking": False, "tokenize": False}


def test_generation_is_deterministic_and_respects_the_limit(loaded: Any) -> None:
    gen = mlx_generator.MlxGenerator(loaded.model, Words(loaded.tokenizer), loaded.config)
    a, b = gen.generate(ITEM, PROMPT, 5), gen.generate(ITEM, PROMPT, 5)
    assert a == b
    assert len(a.token_ids) <= 5
    assert len(gen.generate(ITEM, PROMPT, 2).token_ids) <= 2


def specs_for(model: Any, replace_all: bool) -> dict[int, RedirectSpec]:
    n = int(next(iter(moe_blocks(model).values())).num_experts)
    return {
        layer: RedirectSpec(replacements={e: Replacement("zero") for e in range(n)} if replace_all else {})
        for layer in moe_blocks(model)
    }


def test_a_redirect_with_nothing_removed_equals_the_stock_model(loaded: Any) -> None:
    """Invariant I8, seen from the harness: B-zero with an empty removed set answers like Full."""
    tok = Words(loaded.tokenizer)
    stock = mlx_generator.MlxGenerator(loaded.model, tok, loaded.config).generate(ITEM, PROMPT, 8)
    with mlx_generator.redirect(loaded.model, specs_for(loaded.model, replace_all=False)):
        redirected = mlx_generator.MlxGenerator(loaded.model, tok, loaded.config).generate(ITEM, PROMPT, 8)
    assert redirected == stock


def test_a_redirect_that_zeroes_every_expert_changes_the_answer_and_is_taken_off_after(loaded: Any) -> None:
    tok = Words(loaded.tokenizer)
    gen = mlx_generator.MlxGenerator(loaded.model, tok, loaded.config)
    stock = gen.generate(ITEM, PROMPT, 8)
    blocks_before = dict(moe_blocks(loaded.model))
    with mlx_generator.redirect(loaded.model, specs_for(loaded.model, replace_all=True)):
        zeroed = gen.generate(ITEM, PROMPT, 8)
    assert zeroed.token_ids != stock.token_ids
    assert dict(moe_blocks(loaded.model)) == blocks_before
    assert gen.generate(ITEM, PROMPT, 8) == stock


def test_open_generator_loads_a_folder_and_installs_the_redirect_file(
    folder: Path, tmp_path: Path, loaded: Any
) -> None:
    spec = tmp_path / "spec.json"
    redirect_io.write_redirect_specs(spec, specs_for(loaded.model, replace_all=True))
    with mlx_generator.open_generator(folder, None, tokenizer_wrapper=Words) as plain:
        stock = plain.generate(ITEM, PROMPT, 8)
    with mlx_generator.open_generator(folder, spec, tokenizer_wrapper=Words) as redirected:
        zeroed = redirected.generate(ITEM, PROMPT, 8)
    assert zeroed.token_ids != stock.token_ids


# ---- memory (A0.24): a cache limit for the run, the cache cleared after every item -------------------------------


class Recorder:
    """Stands in for an `mx` function: records the arguments of every call and returns a fixed value."""

    def __init__(self, value: Any = None) -> None:
        self.calls: list[tuple] = []
        self.value = value

    def __call__(self, *args: Any) -> Any:
        self.calls.append(args)
        return self.value


def test_the_cache_is_cleared_after_every_item(loaded: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    clear = Recorder()
    monkeypatch.setattr(mx, "clear_cache", clear)
    gen = mlx_generator.MlxGenerator(loaded.model, Words(loaded.tokenizer), loaded.config)
    gen.generate(ITEM, PROMPT, 4)
    assert len(clear.calls) == 1
    gen.generate(ITEM, PROMPT, 4)
    assert len(clear.calls) == 2


def test_the_cache_is_cleared_when_a_generation_fails(loaded: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    clear = Recorder()
    monkeypatch.setattr(mx, "clear_cache", clear)
    gen = mlx_generator.MlxGenerator(loaded.model, Words(loaded.tokenizer), loaded.config)
    with pytest.raises(ValueError, match="negative"):
        gen.generate(ITEM, PROMPT, -1)
    assert len(clear.calls) == 1


def test_the_default_cache_limit_is_two_gib() -> None:
    assert mlx_generator.DEFAULT_CACHE_LIMIT_GIB == 2.0


def test_open_generator_sets_the_cache_limit_for_the_block_and_puts_the_old_one_back(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setter = Recorder(value=777)
    monkeypatch.setattr(mx, "set_cache_limit", setter)
    with mlx_generator.open_generator(folder, None, tokenizer_wrapper=Words, cache_limit_gib=0.5):
        assert setter.calls == [(2**29,)]
    assert setter.calls == [(2**29,), (777,)]


def test_open_generator_uses_the_default_limit_when_none_is_given(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setter = Recorder(value=5)
    monkeypatch.setattr(mx, "set_cache_limit", setter)
    with mlx_generator.open_generator(folder, None, tokenizer_wrapper=Words):
        pass
    assert setter.calls[0] == (int(mlx_generator.DEFAULT_CACHE_LIMIT_GIB * 2**30),)


def test_a_limit_of_none_leaves_the_mlx_default_alone(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setter = Recorder(value=5)
    monkeypatch.setattr(mx, "set_cache_limit", setter)
    with mlx_generator.open_generator(folder, None, tokenizer_wrapper=Words, cache_limit_gib=None):
        pass
    assert setter.calls == []


def test_the_old_cache_limit_is_put_back_when_the_block_fails(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setter = Recorder(value=777)
    monkeypatch.setattr(mx, "set_cache_limit", setter)
    with (
        pytest.raises(RuntimeError, match="boom"),
        mlx_generator.open_generator(folder, None, tokenizer_wrapper=Words, cache_limit_gib=1.0),
    ):
        raise RuntimeError("boom")
    assert setter.calls[-1] == (777,)


def test_a_negative_cache_limit_is_refused_before_anything_is_loaded(folder: Path) -> None:
    with (
        pytest.raises(ValueError, match="cache_limit_gib"),
        mlx_generator.open_generator(folder, None, tokenizer_wrapper=Words, cache_limit_gib=-1.0),
    ):
        pass


def test_the_answers_do_not_depend_on_the_cache_limit(folder: Path) -> None:
    """The limit changes how buffers are reused, not what is computed: greedy tokens are the same."""
    with mlx_generator.open_generator(folder, None, tokenizer_wrapper=Words, cache_limit_gib=None) as unlimited:
        free = [unlimited.generate(ITEM, PROMPT, n) for n in (3, 8)]
    with mlx_generator.open_generator(folder, None, tokenizer_wrapper=Words, cache_limit_gib=0.0) as none_kept:
        tight = [none_kept.generate(ITEM, PROMPT, n) for n in (3, 8)]
    assert tight == free


# ---- A0.32: an arm of another model, installed by the code of that model -----------------------------------------


def test_a_loaded_generator_runs_the_install_hook_around_the_block(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    seen: list[Any] = []

    @contextlib.contextmanager
    def install(model: Any) -> Any:
        events.append("on")
        seen.append(model)
        try:
            yield
        finally:
            events.append("off")

    with mlx_generator.open_loaded_generator(folder, install, tokenizer_wrapper=Words) as generator:
        events.append("block")
        answer = generator.generate(ITEM, PROMPT, 4)
    assert events == ["on", "block", "off"] and len(seen) == 1
    with mlx_generator.open_loaded_generator(folder, None, tokenizer_wrapper=Words) as plain:
        assert plain.generate(ITEM, PROMPT, 4) == answer  # a hook that changes nothing changes nothing


def test_a_loaded_generator_takes_the_hook_off_when_the_block_fails(folder: Path) -> None:
    events: list[str] = []

    @contextlib.contextmanager
    def install(model: Any) -> Any:
        try:
            yield
        finally:
            events.append("off")

    with (
        pytest.raises(RuntimeError, match="boom"),
        mlx_generator.open_loaded_generator(folder, install, tokenizer_wrapper=Words),
    ):
        raise RuntimeError("boom")
    assert events == ["off"]


def test_a_loaded_generator_sets_and_restores_the_cache_limit(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setter = Recorder(value=9)
    monkeypatch.setattr(mx, "set_cache_limit", setter)
    with mlx_generator.open_loaded_generator(folder, None, tokenizer_wrapper=Words, cache_limit_gib=0.25):
        assert setter.calls == [(2**28,)]
    assert setter.calls == [(2**28,), (9,)]
    with (
        pytest.raises(ValueError, match="cache_limit_gib"),
        mlx_generator.open_loaded_generator(folder, None, tokenizer_wrapper=Words, cache_limit_gib=-1.0),
    ):
        pass


def test_an_arm_spec_goes_to_the_code_of_the_model_and_a_redirect_spec_does_not(
    folder: Path, tmp_path: Path, loaded: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, Path, dict]] = []

    @contextlib.contextmanager
    def fake(model_dir: Path, spec_path: Path, **kwargs: Any) -> Any:
        calls.append((model_dir, spec_path, kwargs))
        yield "the generator of the arm"

    import expert_soup.mlx_gemma_arms as arms

    monkeypatch.setattr(arms, "open_arm_generator", fake)
    arm_spec = tmp_path / "arm.json"
    arm_spec.write_text('{"kind": "model-arm-spec"}')
    with mlx_generator.open_generator(folder, arm_spec, tokenizer_wrapper=Words, cache_limit_gib=None) as got:
        assert got == "the generator of the arm"
    assert calls == [(folder, arm_spec, {"tokenizer_wrapper": Words, "cache_limit_gib": None})]
    redirect_spec = tmp_path / "redirect.json"
    redirect_io.write_redirect_specs(redirect_spec, specs_for(loaded.model, replace_all=True))
    with mlx_generator.open_generator(folder, redirect_spec, tokenizer_wrapper=Words):
        pass
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [('{"kind": "model-arm-spec"}', True), ('{"kind": "other"}', False), ("{}", False), ("[1]", False), ("{", False)],
)
def test_the_kind_of_a_spec_file_is_read_from_its_json(tmp_path: Path, text: str, expected: bool) -> None:
    path = tmp_path / "s.json"
    path.write_text(text)
    assert mlx_generator.is_arm_spec(path) is expected
    assert mlx_generator.is_arm_spec(tmp_path / "missing.json") is False
