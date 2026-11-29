"""Family B on the MLX side (invariant I11): the redirect forward installed on a loaded MLX model keeps the original
router, serves removed experts from their replacement (zero, constant, original expert, soup) with summed gates and the
replacement evaluated once, and equals the slow reference of `reference.py`."""

import numpy as np
import pytest
import torch
from mlx_support import TIES, save_checkpoint
from transformers import Qwen3_5MoeForCausalLM

from expert_soup.build import build_redirect_layer
from expert_soup.plan import FAMILY_B_ARMS
from expert_soup.reference import RedirectSpec, Replacement, moe_block_reference, redirect_reference
from expert_soup.select import plan_layer
from expert_soup.tiny import layer_tensors
from expert_soup.weights import MoEWeights

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup.mlx_redirect import (  # noqa: E402
    RedirectMoE,
    install_redirect,
    redirected,
    restore_blocks,
)
from expert_soup.mlx_side import (  # noqa: E402
    ConvertRecipe,
    block_parts,
    convert_checkpoint,
    load_folder,
    moe_blocks,
)

FP32 = ConvertRecipe(quantize=False, dtype="float32")
SCALE_TOL = 1e-5  # share of the largest magnitude of the tensor; measured about 4e-7
ARMS = [
    ("B-zero", 3), ("B-zero", 6), ("B-const", 3), ("B-const", 6), ("B-rep4", 3), ("B-soup1", 3), ("B-soup1", 6),
    ("B-soup4", 3), ("B-cluster", 3), ("B-cluster", 6),
]  # fmt: skip
HIDDEN = 16


def to_torch(a: "mx.array") -> torch.Tensor:
    return torch.from_numpy(np.array(a.astype(mx.float32)))


def assert_close(got: torch.Tensor, expected: torch.Tensor) -> float:
    diff = float((got - expected).abs().max())
    assert diff <= SCALE_TOL * max(float(expected.abs().max()), 1e-9), f"max difference {diff}"
    return diff


def by_expert(index: torch.Tensor, gates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    order = torch.sort(index, dim=-1).indices
    return torch.gather(index, -1, order), torch.gather(gates, -1, order)


def redirect_spec(calibrated, arm: str, target: int, layer: int) -> RedirectSpec:
    cal = calibrated[layer]
    plan = plan_layer(
        arm, layer, 8, target, counts=cal.inputs.counts, reap=cal.inputs.reap, similarity=cal.similarity,
        ties=TIES,
    )  # fmt: skip
    return build_redirect_layer(plan, cal.weights, cal.inputs).spec


def assert_redirect_agrees(block, w: MoEWeights, spec: RedirectSpec, hidden: torch.Tensor) -> None:
    mlx_block = RedirectMoE(block, spec)
    parts = mlx_block.parts(mx.array(hidden.numpy()))
    ref = redirect_reference(hidden, w, spec)
    index, gates = by_expert(to_torch(parts.index).long(), to_torch(parts.gates))
    ref_index, ref_gates = by_expert(ref.top_k_index, ref.top_k_weights)
    assert torch.equal(index, ref_index), "the original router must select the same experts"
    assert_close(gates, ref_gates)
    assert_close(to_torch(parts.routed), ref.routed)
    assert_close(to_torch(parts.shared), ref.shared)
    assert_close(to_torch(parts.output), ref.output)
    assert_close(to_torch(mlx_block(mx.array(hidden.numpy()))), ref.output)


@pytest.fixture(scope="module")
def loaded(tmp_path_factory, tiny_model):
    root = tmp_path_factory.mktemp("redirect")
    save_checkpoint(tiny_model, root / "hf")
    convert_checkpoint(root / "hf", root / "fp32", FP32)
    return load_folder(root / "fp32")


# ---- equal to the slow reference for every family B arm -----------------------------------------------------------


def test_every_family_b_arm_is_covered_by_the_cases_below():
    assert {arm for arm, _ in ARMS} == set(FAMILY_B_ARMS)


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("arm, target", ARMS)
def test_the_redirect_block_equals_the_slow_reference(loaded, tiny_model, narrow_calibrated, arm, target, layer):
    spec = redirect_spec(narrow_calibrated, arm, target, layer)
    hidden = torch.randn(83, HIDDEN, generator=torch.Generator().manual_seed(40 + layer))
    w = layer_tensors(tiny_model, layer)
    assert_redirect_agrees(moe_blocks(loaded.model)[layer], w, spec, hidden)
    if arm != "B-cluster" or target < 8:  # the arm must have replaced something that tokens actually select
        selected = moe_block_reference(hidden, w).top_k_index
        replaced = torch.tensor(sorted(spec.replacements))
        assert torch.isin(selected, replaced).any(), "no token selects a replaced expert: the test checks nothing"


def test_a_replaced_expert_changes_the_output_against_the_full_block(loaded, tiny_model, narrow_calibrated):
    """The redirect is not the identity: B-zero at 3 of 8 kept experts differs from the full block."""
    spec = redirect_spec(narrow_calibrated, "B-zero", 3, 1)
    hidden = torch.randn(83, HIDDEN, generator=torch.Generator().manual_seed(2))
    block = moe_blocks(loaded.model)[1]
    full = to_torch(block_parts(block, mx.array(hidden.numpy())).output)
    redirected_out = to_torch(RedirectMoE(block, spec)(mx.array(hidden.numpy())))
    assert float((full - redirected_out).abs().max()) > 1e-2


# ---- the semantics, checked on the stock MLX block instead of the torch reference -------------------------------


def test_b_zero_drops_the_gate_of_a_removed_expert_and_does_not_renormalize(loaded, narrow_calibrated):
    spec = redirect_spec(narrow_calibrated, "B-zero", 3, 0)
    removed = sorted(spec.replacements)
    block = moe_blocks(loaded.model)[0]
    x = mx.array(torch.randn(50, HIDDEN, generator=torch.Generator().manual_seed(8)).numpy())
    stock = block_parts(block, x)
    keep = ~mx.any(stock.index[..., None] == mx.array(removed), axis=-1)  # (T, k) slots that hit a kept expert
    expected = (stock.expert_outputs * (stock.gates * keep)[..., None]).sum(axis=-2)
    got = RedirectMoE(block, spec).parts(x)
    np.testing.assert_allclose(np.array(got.routed), np.array(expected), rtol=1e-5, atol=1e-5)
    assert float(mx.max(got.gates.sum(axis=-1))) <= 1.0 + 1e-6 and not bool(mx.all(keep))  # sums stay what they were


def test_a_soup_receives_the_summed_gates_of_every_slot_that_points_to_it(loaded, narrow_calibrated):
    """B-soup1 at 3 of 8: every removed expert answers with the same soup, evaluated once per token with the sum."""
    spec = redirect_spec(narrow_calibrated, "B-soup1", 3, 1)
    block = moe_blocks(loaded.model)[1]
    x = mx.array(torch.randn(70, HIDDEN, generator=torch.Generator().manual_seed(9)).numpy())
    stock = block_parts(block, x)
    removed = mx.array(sorted(spec.replacements))
    hit = mx.any(stock.index[..., None] == removed, axis=-1)  # (T, k)
    soup_gate = (stock.gates * hit).sum(axis=-1)  # summed gates that point to the soup
    kept_part = (stock.expert_outputs * (stock.gates * ~hit)[..., None]).sum(axis=-2)
    gu, dn = spec.extra_gate_up[0].numpy(), spec.extra_down[0].numpy()
    xn = np.array(x)
    hidden_act = (xn @ gu[:8].T) / (1 + np.exp(-(xn @ gu[:8].T))) * (xn @ gu[8:].T)
    soup_out = hidden_act @ dn.T
    expected = np.array(kept_part) + np.array(soup_gate)[:, None] * soup_out
    got = RedirectMoE(block, spec).parts(x)
    np.testing.assert_allclose(np.array(got.routed), expected, rtol=1e-4, atol=1e-4)
    assert bool(mx.any(hit.sum(axis=-1) == 2)), "the fixture must have tokens that sum two gates"


def test_an_original_replacement_and_a_selected_kept_expert_count_once_with_the_summed_gate(loaded, tiny_model):
    """Removed expert 3 is answered by kept expert 1; a token that selects both runs expert 1 once, with both gates."""
    w = layer_tensors(tiny_model, 0)
    spec = RedirectSpec({3: Replacement("original", 1)})
    block = moe_blocks(loaded.model)[0]
    x = torch.randn(300, HIDDEN, generator=torch.Generator().manual_seed(3))
    ref = moe_block_reference(x, w)
    both = ((ref.top_k_index == 1).any(-1) & (ref.top_k_index == 3).any(-1)).sum()
    assert int(both) > 0, "the fixture must have tokens that select both experts"
    assert_redirect_agrees(block, w, spec, x)


def test_a_constant_adds_gate_times_constant_with_no_expert_evaluation(loaded, tiny_model):
    w = layer_tensors(tiny_model, 1)
    constants = torch.arange(2 * HIDDEN, dtype=torch.float32).reshape(2, HIDDEN) / 10
    spec = RedirectSpec({2: Replacement("const", 0), 5: Replacement("const", 1)}, constants=constants)
    x = torch.randn(200, HIDDEN, generator=torch.Generator().manual_seed(4))
    assert_redirect_agrees(moe_blocks(loaded.model)[1], w, spec, x)


def test_extra_experts_may_be_copies_of_kept_experts_and_several_experts_may_share_one_constant_row(loaded, tiny_model):
    w = layer_tensors(tiny_model, 0)
    spec = RedirectSpec(
        {
            0: Replacement("extra", 0),
            1: Replacement("extra", 0),
            2: Replacement("const", 0),
            3: Replacement("const", 0),
        },
        constants=torch.ones(1, HIDDEN),
        extra_gate_up=w.gate_up_proj[4:5].clone(),
        extra_down=w.down_proj[4:5].clone(),
    )
    assert_redirect_agrees(moe_blocks(loaded.model)[0], w, spec, torch.randn(150, HIDDEN))


# ---- the identities ----------------------------------------------------------------------------------------------


def test_b_zero_with_an_empty_removed_set_equals_the_full_model_bit_for_bit(loaded, tiny_model, narrow_calibrated):
    specs = {i: redirect_spec(narrow_calibrated, "B-zero", 8, i) for i in range(2)}
    assert all(not s.replacements for s in specs.values())
    ids = mx.array(torch.randint(0, 64, (3, 40), generator=torch.Generator().manual_seed(1)).numpy())
    before = loaded.model(ids)
    with redirected(loaded.model, specs):
        inside = loaded.model(ids)
    assert mx.array_equal(inside, before)


def test_b_cluster_with_n_equal_to_the_expert_count_equals_the_full_model(loaded, tiny_model, narrow_calibrated):
    specs = {i: redirect_spec(narrow_calibrated, "B-cluster", 8, i) for i in range(2)}
    assert all(len(s.replacements) == 8 for s in specs.values())  # every expert is answered by its own copy
    ids = mx.array(torch.randint(0, 64, (3, 40), generator=torch.Generator().manual_seed(1)).numpy())
    before = loaded.model(ids)
    with redirected(loaded.model, specs):
        inside = loaded.model(ids)
    assert_close(to_torch(inside), to_torch(before))
    with torch.no_grad():
        assert_close(to_torch(inside), tiny_model(torch.from_numpy(np.array(ids)).long()).logits)


def test_a_redirected_model_with_replacements_differs_from_the_full_model_and_agrees_with_a_reference_model(
    loaded, tiny_model, narrow_calibrated
):
    """Whole-model check: the redirect on every layer equals the transformers model whose blocks use the reference."""
    specs = {i: redirect_spec(narrow_calibrated, "B-soup4", 3, i) for i in range(2)}
    ids = torch.randint(0, 64, (2, 30), generator=torch.Generator().manual_seed(5))
    with redirected(loaded.model, specs):
        got = to_torch(loaded.model(mx.array(ids.numpy())))
    full = to_torch(loaded.model(mx.array(ids.numpy())))
    assert float((got - full).abs().max()) > 1e-3
    expected = reference_logits(tiny_model, specs, ids)
    assert_close(got, expected)


def reference_logits(model: Qwen3_5MoeForCausalLM, specs: dict[int, RedirectSpec], ids: torch.Tensor) -> torch.Tensor:
    """Logits of the transformers model with each MoE block replaced by `redirect_reference` (a forward hook)."""
    handles = []
    for i, spec in specs.items():
        block = model.model.layers[i].mlp
        w = layer_tensors(model, i)

        def hook(module, args, output, w=w, spec=spec):
            x = args[0]
            return redirect_reference(x.reshape(-1, x.shape[-1]), w, spec).output.reshape(x.shape)

        handles.append(block.register_forward_hook(hook))
    with torch.no_grad():
        logits = model(ids).logits
    for handle in handles:
        handle.remove()
    return logits


# ---- installing and removing -------------------------------------------------------------------------------------


def test_the_redirect_comes_off_and_the_parameter_tree_only_gains_the_extra_experts(loaded, narrow_calibrated):
    from mlx.utils import tree_flatten

    originals = dict(moe_blocks(loaded.model))
    before = {k for k, _ in tree_flatten(loaded.model.parameters())}
    specs = {0: redirect_spec(narrow_calibrated, "B-zero", 3, 0), 1: redirect_spec(narrow_calibrated, "B-soup4", 3, 1)}
    with redirected(loaded.model, specs):
        inside = {k for k, _ in tree_flatten(loaded.model.parameters())}
        assert all(isinstance(b, RedirectMoE) for b in moe_blocks(loaded.model).values())
    added = inside - before
    assert before <= inside and added and all(".mlp.extra_mlp." in k for k in added)
    assert not any(".layers.0." in k for k in added)  # B-zero holds no extra expert
    assert all(b is originals[i] for i, b in moe_blocks(loaded.model).items())


def test_install_and_restore_work_without_the_context_manager_and_a_layer_may_stay_stock(loaded, narrow_calibrated):
    originals = install_redirect(loaded.model, {1: redirect_spec(narrow_calibrated, "B-soup1", 3, 1)})
    blocks = moe_blocks(loaded.model)
    assert not isinstance(blocks[0], RedirectMoE) and isinstance(blocks[1], RedirectMoE)
    restore_blocks(loaded.model, originals)
    assert not any(isinstance(b, RedirectMoE) for b in moe_blocks(loaded.model).values())


def test_the_redirect_comes_off_also_when_the_forward_pass_raises(loaded, narrow_calibrated):
    specs = {0: redirect_spec(narrow_calibrated, "B-zero", 3, 0)}
    with pytest.raises(IndexError), redirected(loaded.model, specs):
        raise IndexError("inside")
    assert not any(isinstance(b, RedirectMoE) for b in moe_blocks(loaded.model).values())


def test_a_spec_that_does_not_fit_the_block_is_refused_and_nothing_is_installed(loaded, tiny_model):
    w = layer_tensors(tiny_model, 0)
    bad_specs = {
        "expert out of range": RedirectSpec({9: Replacement("zero")}),
        "original that is itself replaced": RedirectSpec({3: Replacement("original", 1), 1: Replacement("zero")}),
        "constant without constants": RedirectSpec({3: Replacement("const", 0)}),
        "constant row out of range": RedirectSpec({3: Replacement("const", 2)}, constants=torch.zeros(1, HIDDEN)),
        "constants of the wrong width": RedirectSpec(
            {3: Replacement("const", 0)}, constants=torch.zeros(1, HIDDEN + 1)
        ),
        "extra without tensors": RedirectSpec({3: Replacement("extra", 0)}),
        "extra of the wrong width": RedirectSpec(
            {3: Replacement("extra", 0)}, extra_gate_up=w.gate_up_proj[:1, :, :8], extra_down=w.down_proj[:1]
        ),
        "extra out of range": RedirectSpec(
            {3: Replacement("extra", 1)}, extra_gate_up=w.gate_up_proj[:1], extra_down=w.down_proj[:1]
        ),
    }
    originals = dict(moe_blocks(loaded.model))
    for name, spec in bad_specs.items():
        with pytest.raises(ValueError):
            install_redirect(loaded.model, {0: spec})
        assert all(b is originals[i] for i, b in moe_blocks(loaded.model).items()), name
    with pytest.raises(ValueError, match="layer"):
        install_redirect(loaded.model, {7: RedirectSpec({})})


# ---- 4-bit models: replacements are quantized like the experts they join ------------------------------------------


@pytest.fixture(scope="module")
def wide_q4_loaded(tmp_path_factory, wide_model):
    root = tmp_path_factory.mktemp("redirect_q4")
    save_checkpoint(wide_model, root / "hf")
    convert_checkpoint(root / "hf", root / "q4", ConvertRecipe(quantize=True, dtype="float32"))
    return load_folder(root / "q4")


def dequantized(layer) -> torch.Tensor:
    return to_torch(mx.dequantize(layer.weight, layer.scales, layer.biases, layer.group_size, layer.bits))


def dequantized_weights(block, top_k: int) -> MoEWeights:
    """The block's tensors as float32 torch tensors, packed ones dequantized (reference input for a 4-bit model)."""
    gate_up = torch.cat([dequantized(block.switch_mlp.gate_proj), dequantized(block.switch_mlp.up_proj)], dim=1)
    return MoEWeights(
        router=dequantized(block.gate), gate_up_proj=gate_up, down_proj=dequantized(block.switch_mlp.down_proj),
        shared_gate_proj=dequantized(block.shared_expert.gate_proj),
        shared_up_proj=dequantized(block.shared_expert.up_proj),
        shared_down_proj=dequantized(block.shared_expert.down_proj),
        shared_expert_gate=dequantized(block.shared_expert_gate), top_k=top_k,
    )  # fmt: skip


@pytest.mark.parametrize("arm", ["B-zero", "B-const", "B-soup4", "B-cluster"])
def test_on_a_4bit_model_the_redirect_equals_the_reference_on_the_dequantized_weights(
    wide_q4_loaded, wide_model, wide_calibrated, arm
):
    target = 8 if arm == "B-cluster" else 3
    cal = wide_calibrated[1]
    plan = plan_layer(
        arm, 1, 8, target, counts=cal.inputs.counts, reap=cal.inputs.reap, similarity=cal.similarity, ties=TIES
    )
    spec = build_redirect_layer(plan, cal.weights, cal.inputs).spec
    block = moe_blocks(wide_q4_loaded.model)[1]
    redirect = RedirectMoE(block, spec)
    w = dequantized_weights(block, top_k=2)
    reference_spec = spec
    if spec.extra_gate_up is not None:  # the soups the model uses are the quantized ones: compare with those
        assert redirect.extra_mlp.gate_proj.bits == block.switch_mlp.gate_proj.bits == 4
        assert redirect.extra_mlp.gate_proj.group_size == block.switch_mlp.gate_proj.group_size == 64
        extra = redirect.extra_mlp
        reference_spec = RedirectSpec(
            spec.replacements,
            spec.constants,
            torch.cat([dequantized(extra.gate_proj), dequantized(extra.up_proj)], dim=1),
            dequantized(extra.down_proj),
        )
    hidden = torch.randn(120, 64, generator=torch.Generator().manual_seed(6))
    ref = redirect_reference(hidden, w, reference_spec)
    got = redirect.parts(mx.array(hidden.numpy()))
    index, gates = by_expert(to_torch(got.index).long(), to_torch(got.gates))
    ref_index, ref_gates = by_expert(ref.top_k_index, ref.top_k_weights)
    assert torch.equal(index, ref_index)
    assert_close(gates, ref_gates)
    assert_close(to_torch(got.routed), ref.routed)
    assert_close(to_torch(got.output), ref.output)


def test_on_a_4bit_model_an_empty_redirect_equals_the_full_model_bit_for_bit(wide_q4_loaded, wide_calibrated):
    specs = {i: redirect_spec(wide_calibrated, "B-zero", 8, i) for i in range(2)}
    ids = mx.array(torch.randint(0, 64, (2, 30), generator=torch.Generator().manual_seed(1)).numpy())
    before = wide_q4_loaded.model(ids)
    with redirected(wide_q4_loaded.model, specs):
        assert mx.array_equal(wide_q4_loaded.model(ids), before)
