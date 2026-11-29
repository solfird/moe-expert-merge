"""A0.36: the harness sends the spec file of an arm to the code of the model the file names."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import pytest

from soup_eval import mlx_generator


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Path, Path, dict[str, Any]]]:
    seen: list[tuple[str, Path, Path, dict[str, Any]]] = []

    def fake(name: str) -> Any:
        @contextlib.contextmanager
        def opener(model_dir: Path, spec_path: Path, **kwargs: Any) -> Any:
            seen.append((name, model_dir, spec_path, kwargs))
            yield f"the generator of {name}"

        return opener

    import expert_soup.mlx_gemma_arms as gemma
    import expert_soup.mlx_nemotron_arms as nemotron

    monkeypatch.setattr(gemma, "open_arm_generator", fake("gemma4"))
    monkeypatch.setattr(nemotron, "open_arm_generator", fake("nemotron"))
    return seen


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"kind": "model-arm-spec", "model": "nemotron"}', "nemotron"),
        ('{"kind": "model-arm-spec", "model": "gemma4"}', "gemma4"),
        ('{"kind": "model-arm-spec", "model": "qwen"}', "gemma4"),  # the Gemma code refuses what it does not know
        ('{"kind": "model-arm-spec"}', "gemma4"),
    ],
)
def test_an_arm_spec_goes_to_the_code_of_the_model_it_names(
    tmp_path: Path, calls: list[Any], text: str, expected: str
) -> None:
    spec = tmp_path / "arm.json"
    spec.write_text(text)
    model = tmp_path / "model"
    with mlx_generator.open_generator(model, spec, cache_limit_gib=None) as got:
        assert got == f"the generator of {expected}"
    assert calls == [(expected, model, spec, {"tokenizer_wrapper": None, "cache_limit_gib": None})]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"kind": "model-arm-spec", "model": "nemotron"}', "nemotron"),
        ('{"model": 3}', None),
        ("[1]", None),
        ("{}", None),
    ],
)
def test_the_model_of_a_spec_file_is_read_from_its_json(tmp_path: Path, text: str, expected: str | None) -> None:
    path = tmp_path / "s.json"
    path.write_text(text)
    assert mlx_generator.arm_spec_model(path) == expected
