"""Determinism of the MLX side: a build made twice gives identical files after conversion, and greedy generation from a
freshly loaded model gives the same tokens every time (A0.3: one checkpoint per arm type is built twice)."""

import pytest
from mlx_support import plan_all, save_checkpoint, stock_model, tree_hashes

from expert_soup.plan import FAMILY_A_ARMS

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup.mlx_side import (  # noqa: E402
    RECIPE_4BIT,
    RECIPE_FULL,
    ConvertRecipe,
    convert_checkpoint,
    load_folder,
)
from expert_soup.mlx_taps import greedy_generate  # noqa: E402

VARIANTS = {
    "fp32": ConvertRecipe(quantize=False, dtype="float32"),
    "bf16": RECIPE_FULL,
    "4bit": RECIPE_4BIT,
}


@pytest.mark.parametrize("variant", VARIANTS)
def test_greedy_generation_is_identical_across_runs_and_across_fresh_loads(tmp_path, wide_model, variant):
    save_checkpoint(wide_model, tmp_path / "hf")
    convert_checkpoint(tmp_path / "hf", tmp_path / "m", VARIANTS[variant])
    prompt = [5, 9, 2, 33, 17, 8, 41, 3]
    first = load_folder(tmp_path / "m")
    a = greedy_generate(first.model, prompt, max_new_tokens=24, eos_ids=set())
    b = greedy_generate(first.model, prompt, max_new_tokens=24, eos_ids=set())
    c = greedy_generate(load_folder(tmp_path / "m").model, prompt, max_new_tokens=24, eos_ids=set())
    assert len(a) == 24
    assert a == b == c


@pytest.mark.parametrize("arm", FAMILY_A_ARMS)
def test_a_stock_build_made_twice_gives_identical_mlx_files(tmp_path, wide_model, wide_calibrated, arm):
    folders = []
    for run in ("first", "second"):
        plans = plan_all(wide_calibrated, arm, 6)
        model, _ = stock_model(wide_model, wide_calibrated, plans)
        save_checkpoint(model, tmp_path / run / "hf")
        folders.append(convert_checkpoint(tmp_path / run / "hf", tmp_path / run / "q4", RECIPE_4BIT))
    first, second = tree_hashes(folders[0]), tree_hashes(folders[1])
    assert first.keys() == second.keys() and "model.safetensors" in first
    assert first == second
