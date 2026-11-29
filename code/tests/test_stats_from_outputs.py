"""`LayerStats.update_from_outputs`: the same accumulation when the expert outputs are already known."""

import pytest
import torch

from expert_soup.reference import moe_block_reference
from expert_soup.stats import LayerStats, selected_expert_outputs
from expert_soup.tiny import layer_tensors, make_tiny_model

FIELDS = (
    "coselect_counts",
    "norm_prod_sums",
    "gate_sums",
    "norm_sums",
    "norm_square_sums",
    "gate_norm_sums",
    "gate_norm_square_sums",
    "output_sums",
)


@pytest.fixture(scope="module")
def case():
    w = layer_tensors(make_tiny_model(seed=2), 0)
    hidden = torch.randn(90, 16, generator=torch.Generator().manual_seed(4))
    ref = moe_block_reference(hidden, w)
    return w, hidden, ref


def test_update_from_outputs_equals_update_on_the_same_tokens(case):
    w, hidden, ref = case
    a, b = LayerStats(8, 16), LayerStats(8, 16)
    a.update(hidden, ref.top_k_index, ref.top_k_weights, w.gate_up_proj, w.down_proj, w.act_fn)
    outputs = selected_expert_outputs(hidden, ref.top_k_index, w.gate_up_proj, w.down_proj, w.act_fn)
    b.update_from_outputs(ref.top_k_index, ref.top_k_weights, outputs)
    assert a.total_tokens == b.total_tokens == 90
    for name in FIELDS:
        assert torch.equal(getattr(a, name), getattr(b, name)), name


def test_update_from_outputs_adds_batches_like_update(case):
    _, _, ref = case
    whole, parts = LayerStats(8, 16), LayerStats(8, 16)
    whole.update_from_outputs(ref.top_k_index, ref.top_k_weights, ref.expert_outputs)
    for lo, hi in ((0, 30), (30, 90)):
        parts.update_from_outputs(ref.top_k_index[lo:hi], ref.top_k_weights[lo:hi], ref.expert_outputs[lo:hi])
    assert parts.total_tokens == 90
    assert torch.equal(whole.coselect_counts, parts.coselect_counts)
    torch.testing.assert_close(whole.norm_prod_sums, parts.norm_prod_sums, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(whole.output_sums, parts.output_sums, rtol=1e-6, atol=1e-6)


def test_update_from_outputs_refuses_inconsistent_shapes(case):
    _, _, ref = case
    stats = LayerStats(8, 16)
    with pytest.raises(ValueError, match="same shape"):
        stats.update_from_outputs(ref.top_k_index, ref.top_k_weights[:, :1], ref.expert_outputs)
    with pytest.raises(ValueError, match="outputs"):
        stats.update_from_outputs(ref.top_k_index, ref.top_k_weights, ref.expert_outputs[:, :1])
    with pytest.raises(ValueError, match="out of range"):
        stats.update_from_outputs(ref.top_k_index + 8, ref.top_k_weights, ref.expert_outputs)
    with pytest.raises(ValueError, match="hidden size"):
        stats.update_from_outputs(ref.top_k_index, ref.top_k_weights, ref.expert_outputs[..., :8])
