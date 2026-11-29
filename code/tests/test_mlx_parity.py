"""Invariants I6 and I12 on the MLX side: the converted tiny model agrees with `reference.py` (written from the vendor
transformers code) on the selected experts, each gate, the routed output and the shared-expert output, on every MoE
layer, and with the transformers model on the logits. Same for the stock-format build of every family A arm."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mlx_support import plan_all, save_checkpoint, stock_model
from transformers import Qwen3_5MoeForCausalLM

from expert_soup.plan import FAMILY_A_ARMS
from expert_soup.reference import moe_block_reference
from expert_soup.tiny import layer_tensors, make_tiny_model

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
mlx_lm = pytest.importorskip("mlx_lm")

from expert_soup.mlx_side import (  # noqa: E402
    RECIPE_4BIT,
    RECIPE_FULL,
    ConvertRecipe,
    GateRuleError,
    block_dtype,
    block_parts,
    check_gate_rule,
    convert_checkpoint,
    load_folder,
    moe_blocks,
)

FP32 = ConvertRecipe(quantize=False, dtype="float32")
FP32_4BIT = ConvertRecipe(quantize=True, dtype="float32")
# MLX float32 on the GPU against torch float32 on the CPU. The tolerance is a share of the largest magnitude of the
# tensor compared: measured differences are about 4e-7 of that magnitude (a few float32 steps), the limit is 1e-5.
SCALE_TOL = 1e-5
N = 6  # experts kept in the stock builds


def to_torch(a: "mx.array") -> torch.Tensor:
    return torch.from_numpy(np.array(a.astype(mx.float32)))


def ids(seed: int = 0, shape: tuple[int, int] = (2, 30)) -> torch.Tensor:
    return torch.randint(0, 64, shape, generator=torch.Generator().manual_seed(seed))


def assert_close(got: torch.Tensor, expected: torch.Tensor) -> float:
    """Largest absolute difference, which must stay under `SCALE_TOL` times the largest magnitude of `expected`."""
    diff = float((got - expected).abs().max())
    assert diff <= SCALE_TOL * float(expected.abs().max()), f"max difference {diff}"
    return diff


def by_expert(index: torch.Tensor, gates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Selected experts and their gates in ascending expert order (MLX's top-k is unordered)."""
    order = torch.sort(index, dim=-1).indices
    return torch.gather(index, -1, order), torch.gather(gates, -1, order)


def assert_block_agrees(block, w, hidden: torch.Tensor) -> dict[str, float]:
    """The block on `hidden` (T, H) against `moe_block_reference`; returns the largest absolute differences."""
    parts = block_parts(block, mx.array(hidden.numpy()))
    ref = moe_block_reference(hidden, w)
    index, gates = by_expert(to_torch(parts.index).long(), to_torch(parts.gates))
    ref_index, ref_gates = by_expert(ref.top_k_index, ref.top_k_weights)
    assert torch.equal(index, ref_index), "different experts selected"
    return {
        "gates": assert_close(gates, ref_gates),
        "routed": assert_close(to_torch(parts.routed), ref.routed),
        "shared": assert_close(to_torch(parts.shared), ref.shared),
        "output": assert_close(to_torch(parts.output), ref.output),
    }


@pytest.fixture(scope="module")
def narrow_loaded(tmp_path_factory, tiny_model):
    root = tmp_path_factory.mktemp("parity")
    save_checkpoint(tiny_model, root / "hf")
    convert_checkpoint(root / "hf", root / "fp32", FP32)
    return load_folder(root / "fp32")


@pytest.fixture(scope="module")
def wide_loaded(tmp_path_factory, wide_model):
    root = tmp_path_factory.mktemp("parity_wide")
    save_checkpoint(wide_model, root / "hf")
    convert_checkpoint(root / "hf", root / "fp32", FP32)
    return load_folder(root / "fp32")


# ---- the block of the stock MLX-LM model ----------------------------------------------------------------------


def test_moe_blocks_gives_every_moe_layer_of_the_model_by_index(narrow_loaded):
    blocks = moe_blocks(narrow_loaded.model)
    assert sorted(blocks) == [0, 1]
    assert all(hasattr(b, "switch_mlp") and hasattr(b, "shared_expert") for b in blocks.values())
    assert type(blocks[0]).__name__ == "Qwen3NextSparseMoeBlock"


@pytest.mark.parametrize("recipe", [FP32, RECIPE_FULL, RECIPE_4BIT], ids=["fp32", "bf16", "4bit"])
def test_the_decomposed_block_is_bitwise_the_stock_block(tmp_path, wide_model, recipe):
    """`block_parts` repeats the lines of `Qwen3NextSparseMoeBlock.__call__`; the repeat must not drift."""
    save_checkpoint(wide_model, tmp_path / "hf")
    convert_checkpoint(tmp_path / "hf", tmp_path / "m", recipe)
    loaded = load_folder(tmp_path / "m")
    for block in moe_blocks(loaded.model).values():
        x = mx.array(np.random.default_rng(0).standard_normal((3, 17, 64)).astype(np.float32)).astype(
            block_dtype(block)
        )
        assert mx.array_equal(block_parts(block, x).output, block(x))


def test_block_dtype_is_the_storage_dtype_also_for_a_quantized_block(tmp_path, wide_model):
    save_checkpoint(wide_model, tmp_path / "hf")
    convert_checkpoint(tmp_path / "hf", tmp_path / "q", RECIPE_4BIT)
    convert_checkpoint(tmp_path / "hf", tmp_path / "f", FP32)
    assert block_dtype(moe_blocks(load_folder(tmp_path / "q").model)[0]) == mx.bfloat16
    assert block_dtype(moe_blocks(load_folder(tmp_path / "f").model)[0]) == mx.float32


def test_the_gate_rule_check_refuses_a_block_that_does_not_renormalize_or_is_sharded():
    ok = SimpleNamespace(norm_topk_prob=True, sharding_group=None)
    check_gate_rule(ok)
    with pytest.raises(GateRuleError, match="norm_topk_prob"):
        check_gate_rule(SimpleNamespace(norm_topk_prob=False, sharding_group=None))
    with pytest.raises(GateRuleError, match="sharded"):
        check_gate_rule(SimpleNamespace(norm_topk_prob=True, sharding_group=object()))


# ---- I6 on the MLX side: the block against the slow reference ---------------------------------------------------


@pytest.mark.parametrize("layer", [0, 1])
def test_each_moe_layer_agrees_with_the_slow_reference_on_fixed_hidden_states(narrow_loaded, tiny_model, layer):
    hidden = torch.randn(74, 16, generator=torch.Generator().manual_seed(10 + layer))
    assert_block_agrees(moe_blocks(narrow_loaded.model)[layer], layer_tensors(tiny_model, layer), hidden)


@pytest.mark.parametrize("layer", [0, 1])
def test_each_layer_agrees_at_the_quantizable_width_and_gates_sum_to_one_on_1000_tokens(wide_loaded, wide_model, layer):
    hidden = torch.randn(1000, 64, generator=torch.Generator().manual_seed(20 + layer))
    block = moe_blocks(wide_loaded.model)[layer]
    assert_block_agrees(block, layer_tensors(wide_model, layer), hidden)
    sums = to_torch(block_parts(block, mx.array(hidden.numpy())).gates.sum(axis=-1))
    torch.testing.assert_close(sums, torch.ones(1000), rtol=0, atol=1e-6)


def test_logits_agree_with_the_transformers_model(narrow_loaded, tiny_model):
    tokens = ids()
    with torch.no_grad():
        expected = tiny_model(tokens).logits
    got = to_torch(narrow_loaded.model(mx.array(tokens.numpy())))
    assert_close(got, expected)


def test_logits_agree_with_the_transformers_model_at_the_quantizable_width(wide_loaded, wide_model):
    tokens = ids(1, (2, 40))
    with torch.no_grad():
        expected = wide_model(tokens).logits
    assert_close(to_torch(wide_loaded.model(mx.array(tokens.numpy()))), expected)


def test_the_bf16_variant_stays_close_to_the_transformers_logits(tmp_path, tiny_model):
    """Not a bit-exact test: bf16 keeps 8 bits of mantissa; measured, the logits move by 4.4% of their scale."""
    save_checkpoint(tiny_model, tmp_path / "hf")
    convert_checkpoint(tmp_path / "hf", tmp_path / "bf16", RECIPE_FULL)
    model = load_folder(tmp_path / "bf16").model
    tokens = ids()
    with torch.no_grad():
        expected = tiny_model(tokens).logits
    got = to_torch(model(mx.array(tokens.numpy())))
    scale = float(expected.abs().max())
    assert float((got - expected).abs().max()) < 0.1 * scale
    assert float((got - expected).abs().max()) > 0  # the test would pass trivially if bf16 were not in use


# ---- I4 and I12 for the stock builds of every family A arm ------------------------------------------------------


@pytest.mark.parametrize("arm", FAMILY_A_ARMS)
def test_stock_build_converts_loads_with_stock_mlx_lm_and_agrees_with_the_reference(
    tmp_path, tiny_model, narrow_calibrated, arm
):
    plans = plan_all(narrow_calibrated, arm, N)
    model, built = stock_model(tiny_model, narrow_calibrated, plans)
    save_checkpoint(model, tmp_path / "hf")
    convert_checkpoint(tmp_path / "hf", tmp_path / "mlx", FP32)
    loaded = mlx_lm.load(str(tmp_path / "mlx"))[0]  # no custom code
    blocks = moe_blocks(loaded)
    assert loaded.language_model.args.num_experts == N
    for i, b in enumerate(built):  # I3 on the converted folder
        assert blocks[i].gate.weight.shape[0] == blocks[i].switch_mlp.gate_proj.weight.shape[0] == N
        assert blocks[i].switch_mlp.down_proj.weight.shape[0] == N
        hidden = torch.randn(61, 16, generator=torch.Generator().manual_seed(30 + i))
        assert_block_agrees(blocks[i], b.as_weights(layer_tensors(tiny_model, i)), hidden)
    tokens = ids(2)
    with torch.no_grad():
        expected = model(tokens).logits
    assert_close(to_torch(loaded(mx.array(tokens.numpy()))), expected)


def test_a_stock_build_is_not_the_full_model_the_parity_tests_do_not_pass_by_comparing_nothing(
    tmp_path, tiny_model, narrow_calibrated, narrow_loaded
):
    plans = plan_all(narrow_calibrated, "S4-avg", N)
    model, _ = stock_model(tiny_model, narrow_calibrated, plans)
    save_checkpoint(model, tmp_path / "hf")
    convert_checkpoint(tmp_path / "hf", tmp_path / "mlx", FP32)
    small = load_folder(tmp_path / "mlx").model
    tokens = mx.array(ids().numpy())
    assert not np.allclose(np.array(small(tokens)), np.array(narrow_loaded.model(tokens)), atol=1e-3)
    assert isinstance(model, Qwen3_5MoeForCausalLM)


def test_logits_agree_when_the_config_has_the_vendor_mrope_parameters(tmp_path):
    """The vendor config sets `mrope_interleaved`; MLX-LM ignores it, exact for text with one position stream."""
    model = make_tiny_model(seed=5, quantizable=True, mrope=True)
    save_checkpoint(model, tmp_path / "hf")
    convert_checkpoint(tmp_path / "hf", tmp_path / "fp32", FP32)
    tokens = ids(3, (2, 40))
    with torch.no_grad():
        expected = model(tokens).logits
    assert_close(to_torch(load_folder(tmp_path / "fp32").model(mx.array(tokens.numpy()))), expected)
