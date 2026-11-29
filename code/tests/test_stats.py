"""stats.py: per-layer statistics, the HOPE HDF5 file, the constants and the shared-probe similarity."""

import math

import h5py
import numpy as np
import pytest
import torch

from expert_soup.reference import expert_forward, moe_block_reference
from expert_soup.stats import (
    LayerStats,
    attach_stats_hook,
    probe_similarity,
    sample_probe,
    write_hope_file,
)
from expert_soup.tiny import layer_tensors, make_tiny_model
from expert_soup.weights import MoEWeights

H = 16


@pytest.fixture(scope="module")
def tensors() -> MoEWeights:
    return layer_tensors(make_tiny_model(seed=2), 0)


def routed_batch(t: MoEWeights, tokens: int, seed: int):
    torch.manual_seed(seed)
    hidden = torch.randn(tokens, H)
    ref = moe_block_reference(hidden, t)
    return hidden, ref.top_k_index, ref.top_k_weights, ref.expert_outputs


def naive(index, gates, outputs, num_experts):
    """HOPE's per-token accumulation, written as plain loops in float64 (note, section 'HDF5 observation file')."""
    e = num_experts
    prod = np.zeros((e, e))
    co = np.zeros((e, e), dtype=np.int64)
    first = {k: np.zeros(e) for k in ("gate", "norm", "norm2", "gn", "gn2")}
    out_sum = np.zeros((e, outputs.shape[-1]))
    k = index.shape[1]
    for t in range(index.shape[0]):
        norms = [float(outputs[t, s].double().norm()) for s in range(k)]
        for a in range(k):
            ea, ga = int(index[t, a]), float(gates[t, a])
            first["gate"][ea] += ga
            first["norm"][ea] += norms[a]
            first["norm2"][ea] += norms[a] ** 2
            first["gn"][ea] += ga * norms[a]
            first["gn2"][ea] += (ga * norms[a]) ** 2
            out_sum[ea] += outputs[t, a].double().numpy()
            for b in range(a, k):
                eb, gb = int(index[t, b]), float(gates[t, b])
                w = ga * gb * norms[a] * norms[b]
                prod[ea, eb] += w
                co[ea, eb] += 1
                if a != b:
                    prod[eb, ea] += w
                    co[eb, ea] += 1
    return prod, co, first, out_sum


def test_statistics_equal_the_plain_loop_of_the_hope_note(tensors):
    hidden, index, gates, outputs = routed_batch(tensors, 120, 0)
    stats = LayerStats(8, H)
    stats.update(hidden, index, gates, tensors.gate_up_proj, tensors.down_proj, tensors.act_fn)
    prod, co, first, out_sum = naive(index, gates, outputs, 8)
    assert stats.total_tokens == 120
    assert np.array_equal(stats.coselect_counts.numpy(), co)
    np.testing.assert_allclose(stats.norm_prod_sums.numpy(), prod, rtol=2e-5)
    np.testing.assert_allclose(stats.gate_sums.numpy(), first["gate"], rtol=2e-5)
    np.testing.assert_allclose(stats.norm_sums.numpy(), first["norm"], rtol=2e-5)
    np.testing.assert_allclose(stats.norm_square_sums.numpy(), first["norm2"], rtol=2e-5)
    np.testing.assert_allclose(stats.gate_norm_sums.numpy(), first["gn"], rtol=2e-5)
    np.testing.assert_allclose(stats.gate_norm_square_sums.numpy(), first["gn2"], rtol=2e-5)
    np.testing.assert_allclose(stats.output_sums.numpy(), out_sum, rtol=2e-5, atol=1e-5)
    assert torch.equal(stats.coselect_counts, stats.coselect_counts.T)
    assert torch.equal(stats.norm_prod_sums, stats.norm_prod_sums.T)


def test_accumulators_are_wide_and_batches_add_up(tensors):
    a = routed_batch(tensors, 50, 1)
    b = routed_batch(tensors, 70, 2)
    split = LayerStats(8, H)
    for hidden, index, gates, _ in (a, b):
        split.update(hidden, index, gates, tensors.gate_up_proj, tensors.down_proj, tensors.act_fn)
    whole = LayerStats(8, H)
    both = [torch.cat([a[i], b[i]]) for i in range(3)]
    whole.update(*both, tensors.gate_up_proj, tensors.down_proj, tensors.act_fn)
    assert split.total_tokens == whole.total_tokens == 120
    assert torch.equal(split.coselect_counts, whole.coselect_counts)
    torch.testing.assert_close(split.norm_prod_sums, whole.norm_prod_sums, rtol=1e-5, atol=0)
    assert split.norm_prod_sums.dtype == torch.float64 and split.coselect_counts.dtype == torch.int64
    assert split.gate_norm_sums.dtype == torch.float64


def test_counts_are_selection_frequencies_and_sum_to_tokens_times_top_k(tensors):
    hidden, index, gates, _ = routed_batch(tensors, 90, 3)
    stats = LayerStats(8, H)
    stats.update(hidden, index, gates, tensors.gate_up_proj, tensors.down_proj, tensors.act_fn)
    assert stats.counts().sum().item() == 90 * 2
    assert torch.equal(stats.counts(), torch.bincount(index.flatten(), minlength=8))


def test_reap_numerator_and_score_are_the_conditional_mean_of_gate_times_norm(tensors):
    hidden, index, gates, outputs = routed_batch(tensors, 100, 4)
    stats = LayerStats(8, H)
    stats.update(hidden, index, gates, tensors.gate_up_proj, tensors.down_proj, tensors.act_fn)
    norms = outputs.norm(dim=-1)
    for e in range(8):
        mask = index == e
        expected_sum = (gates[mask] * norms[mask]).double().sum()
        assert stats.gate_norm_sums[e].item() == pytest.approx(expected_sum.item(), rel=2e-5)
        assert stats.reap_scores()[e].item() == pytest.approx(expected_sum.item() / mask.sum().item(), rel=2e-5)


def test_pair_matrix_is_the_conditional_mean_and_its_diagonal_is_the_squared_term(tensors):
    hidden, index, gates, _ = routed_batch(tensors, 100, 5)
    stats = LayerStats(8, H)
    stats.update(hidden, index, gates, tensors.gate_up_proj, tensors.down_proj, tensors.act_fn)
    f = stats.pair_matrix()
    co = stats.coselect_counts
    assert f.dtype == torch.float64
    for i, j in [(0, 1), (2, 5), (3, 3)]:
        if co[i, j] > 0:
            assert f[i, j].item() == pytest.approx((stats.norm_prod_sums[i, j] / co[i, j]).item())
    diag = torch.diagonal(f)
    torch.testing.assert_close(diag, stats.gate_norm_square_sums / stats.counts().double())
    assert (diag >= stats.reap_scores() ** 2 - 1e-12).all()  # Jensen: E[x^2] >= (E[x])^2


def test_never_selected_expert_has_zero_score_zero_constant_and_zero_pair_row(tensors):
    hidden, index, gates, _ = routed_batch(tensors, 60, 6)
    index = torch.where(index == 7, torch.zeros_like(index) + 6, index)
    index[:, 1] = torch.where(index[:, 0] == index[:, 1], (index[:, 0] + 1) % 7, index[:, 1])
    stats = LayerStats(8, H)
    stats.update(hidden, index, gates, tensors.gate_up_proj, tensors.down_proj, tensors.act_fn)
    assert stats.counts()[7] == 0
    assert stats.reap_scores()[7].item() == 0.0
    assert torch.equal(stats.constants()[7], torch.zeros(H))
    assert (stats.pair_matrix()[7] == 0).all() and (stats.pair_matrix()[:, 7] == 0).all()


def hand_weights() -> MoEWeights:
    down = torch.tensor([(1.0, 0.0), (0.0, 1.0), (2.0, -1.0), (-1.0, 3.0)]).reshape(4, 2, 1)
    return MoEWeights(
        router=torch.zeros(4, 2),
        gate_up_proj=torch.eye(2).expand(4, 2, 2).clone(),
        down_proj=down,
        shared_gate_proj=torch.zeros(1, 2),
        shared_up_proj=torch.zeros(1, 2),
        shared_down_proj=torch.zeros(2, 1),
        shared_expert_gate=torch.zeros(1, 2),
        top_k=2,
    )


def test_constant_is_the_mean_output_over_the_tokens_that_selected_the_expert():
    w = hand_weights()
    silu1, silu2 = 1 / (1 + math.exp(-1)), 2 / (1 + math.exp(-2))
    hidden = torch.tensor([[1.0, 2.0], [2.0, 1.0], [1.0, 2.0]])  # f_e = silu(x0) * x1 * down_e
    scale = [2 * silu1, silu2, 2 * silu1]
    index = torch.tensor([[0, 1], [0, 2], [1, 2]])
    gates = torch.full((3, 2), 0.5)
    stats = LayerStats(4, 2)
    stats.update(hidden, index, gates, w.gate_up_proj, w.down_proj, w.act_fn)
    d = w.down_proj.reshape(4, 2)
    expected0 = (scale[0] + scale[1]) / 2 * d[0]  # tokens 0 and 1 selected expert 0
    expected2 = (scale[1] + scale[2]) / 2 * d[2]  # tokens 1 and 2 selected expert 2
    torch.testing.assert_close(stats.constants()[0], expected0)
    torch.testing.assert_close(stats.constants()[2], expected2)
    assert torch.equal(stats.constants()[3], torch.zeros(2))  # never selected
    assert stats.constants().dtype == torch.float32


def test_computation_is_in_float32_even_for_bfloat16_inputs(tensors):
    hidden, index, gates, _ = routed_batch(tensors, 80, 7)
    hb, gub, db, gb = (
        hidden.bfloat16(),
        tensors.gate_up_proj.bfloat16(),
        tensors.down_proj.bfloat16(),
        gates.bfloat16(),
    )
    low = LayerStats(8, H)
    low.update(hb, index, gb, gub, db, tensors.act_fn)
    wide = LayerStats(8, H)
    wide.update(hb.float(), index, gb.float(), gub.float(), db.float(), tensors.act_fn)
    for name in ("norm_prod_sums", "gate_norm_sums", "norm_square_sums", "output_sums"):
        torch.testing.assert_close(getattr(low, name), getattr(wide, name), rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize(
    ("hidden", "index", "gates", "message"),
    [
        (torch.zeros(4, 5), torch.zeros(4, 2, dtype=torch.long), torch.zeros(4, 2), "hidden"),
        (torch.zeros(4, H), torch.zeros(3, 2, dtype=torch.long), torch.zeros(4, 2), "shape"),
        (torch.zeros(4, H), torch.zeros(4, 2, dtype=torch.long), torch.zeros(4, 3), "shape"),
        (torch.zeros(4, H), torch.full((4, 2), 8, dtype=torch.long), torch.zeros(4, 2), "range"),
        (torch.zeros(4, H), torch.full((4, 2), -1, dtype=torch.long), torch.zeros(4, 2), "range"),
    ],
)
def test_update_refuses_inconsistent_inputs(tensors, hidden, index, gates, message):
    stats = LayerStats(8, H)
    with pytest.raises(ValueError, match=message):
        stats.update(hidden, index, gates, tensors.gate_up_proj, tensors.down_proj, tensors.act_fn)


def test_hook_on_the_vendor_experts_module_receives_hidden_index_and_weights():
    model = make_tiny_model(seed=2)
    block = model.model.layers[1].mlp
    hooked = LayerStats(8, H)
    handle = attach_stats_hook(block.experts, hooked)
    captured: list[tuple] = []
    spy = block.experts.register_forward_hook(lambda m, args, out: captured.append(args))
    ids = torch.randint(0, 64, (1, 24))
    with torch.no_grad():
        model(ids)
    handle.remove()
    spy.remove()
    assert len(captured) == 1
    hidden, index, gates = captured[0]
    assert hidden.shape == (24, H) and index.shape == (24, 2) and gates.shape == (24, 2)
    replay = LayerStats(8, H)
    t = layer_tensors(model, 1)
    replay.update(hidden, index, gates, t.gate_up_proj, t.down_proj, t.act_fn)
    assert hooked.total_tokens == 24
    assert torch.equal(hooked.coselect_counts, replay.coselect_counts)
    torch.testing.assert_close(hooked.norm_prod_sums, replay.norm_prod_sums)
    handle2 = attach_stats_hook(block.experts, hooked)
    with torch.no_grad():
        model(ids)
    handle2.remove()
    assert hooked.total_tokens == 48


# ---- HDF5 file ---------------------------------------------------------------------------------------------

EXPECTED = {
    "norm_prod_sums": ((8, 8), np.float64),
    "coselect_counts": ((8, 8), np.int64),
    "gate_sums": ((8,), np.float64),
    "norm_sums": ((8,), np.float64),
    "norm_square_sums": ((8,), np.float64),
    "gate_norm_sums": ((8,), np.float64),
    "gate_norm_square_sums": ((8,), np.float64),
    "total_tokens": ((), np.int64),
}


def test_hope_file_has_exactly_the_layout_of_the_note(tmp_path, tensors):
    layers = []
    for i in range(3):
        hidden, index, gates, _ = routed_batch(tensors, 40 + i, 10 + i)
        s = LayerStats(8, H)
        s.update(hidden, index, gates, tensors.gate_up_proj, tensors.down_proj, tensors.act_fn)
        layers.append(s)
    path = tmp_path / "obs.h5"
    write_hope_file(path, layers)
    with h5py.File(path, "r") as f:
        assert list(f.keys()) == ["layer_0", "layer_1", "layer_2"]
        assert dict(f.attrs) == {}
        for i, s in enumerate(layers):
            g = f[f"layer_{i}"]
            assert dict(g.attrs) == {}
            assert set(g.keys()) == set(EXPECTED)
            for name, (shape, dtype) in EXPECTED.items():
                ds = g[name]
                assert ds.shape == shape, name
                assert ds.dtype == np.dtype(dtype), name
                assert ds.compression is None and ds.chunks is None and dict(ds.attrs) == {}, name
            assert g["total_tokens"][()] == 40 + i
            assert np.array_equal(g["coselect_counts"][()], s.coselect_counts.numpy())
            assert np.array_equal(g["norm_prod_sums"][()], s.norm_prod_sums.numpy())
            assert np.array_equal(g["gate_norm_sums"][()], s.gate_norm_sums.numpy())
            # what `hope solve` computes from the file
            co = g["coselect_counts"][()]
            f_matrix = np.divide(g["norm_prod_sums"][()], co, out=np.zeros((8, 8)), where=co > 0)
            np.testing.assert_allclose(f_matrix, s.pair_matrix().numpy())
            # what `hope baselines` reads: frequency is the diagonal of the counts
            assert np.array_equal(np.diag(co), s.counts().numpy())


def test_hope_file_refuses_an_empty_list_and_overwrites_nothing_silently(tmp_path, tensors):
    with pytest.raises(ValueError, match="layer"):
        write_hope_file(tmp_path / "a.h5", [])
    s = LayerStats(8, H)
    path = tmp_path / "b.h5"
    write_hope_file(path, [s])
    with pytest.raises(FileExistsError):
        write_hope_file(path, [s])


# ---- shared probe ------------------------------------------------------------------------------------------


def test_probe_similarity_of_parallel_opposite_and_orthogonal_experts():
    w = hand_weights()
    probe = torch.tensor([[1.0, 2.0], [2.0, 1.0], [3.0, 1.0]])
    sim = probe_similarity(probe, w.gate_up_proj, w.down_proj, w.act_fn)
    d = torch.tensor([(1.0, 0.0), (0.0, 1.0), (2.0, -1.0), (-1.0, 3.0)])
    unit = d / d.norm(dim=1, keepdim=True)
    torch.testing.assert_close(sim, unit @ unit.T, rtol=1e-6, atol=1e-6)  # all gates positive here
    assert sim.dtype == torch.float32
    assert torch.equal(sim, sim.T)


def test_probe_similarity_is_the_token_average_of_cosines(tensors):
    torch.manual_seed(11)
    probe = torch.randn(30, H)
    sim = probe_similarity(probe, tensors.gate_up_proj, tensors.down_proj, tensors.act_fn, chunk_tokens=7)
    outs = [expert_forward(probe, tensors.gate_up_proj[e], tensors.down_proj[e], tensors.act_fn) for e in range(8)]
    for i, j in [(0, 1), (2, 7), (4, 4), (6, 3)]:
        cos = torch.nn.functional.cosine_similarity(outs[i], outs[j], dim=1)
        assert sim[i, j].item() == pytest.approx(cos.mean().item(), abs=1e-6)
    whole = probe_similarity(probe, tensors.gate_up_proj, tensors.down_proj, tensors.act_fn, chunk_tokens=1000)
    torch.testing.assert_close(sim, whole, rtol=1e-6, atol=1e-6)
    assert torch.allclose(torch.diagonal(sim), torch.ones(8), atol=1e-6)


def test_probe_similarity_of_an_expert_with_zero_output_is_zero_not_nan(tensors):
    down = tensors.down_proj.clone()
    down[2] = 0
    sim = probe_similarity(torch.randn(10, H), tensors.gate_up_proj, down, tensors.act_fn)
    assert torch.isfinite(sim).all()
    assert (sim[2] == 0).all() and (sim[:, 2] == 0).all()


def test_probe_similarity_runs_in_float32_for_bfloat16_inputs(tensors):
    torch.manual_seed(12)
    probe = torch.randn(20, H).bfloat16()
    low = probe_similarity(probe, tensors.gate_up_proj.bfloat16(), tensors.down_proj.bfloat16(), tensors.act_fn)
    wide = probe_similarity(
        probe.float(),
        tensors.gate_up_proj.bfloat16().float(),
        tensors.down_proj.bfloat16().float(),
        tensors.act_fn,
    )
    torch.testing.assert_close(low, wide, rtol=1e-6, atol=1e-6)


def test_sample_probe_is_seeded_without_replacement_and_size_checked():
    hidden = torch.arange(100.0).reshape(50, 2)
    a, b = sample_probe(hidden, 10, seed=1), sample_probe(hidden, 10, seed=1)
    assert torch.equal(a, b) and a.shape == (10, 2)
    assert not torch.equal(a, sample_probe(hidden, 10, seed=2))
    assert len({tuple(r) for r in a.tolist()}) == 10
    assert all(tuple(r) in {tuple(x) for x in hidden.tolist()} for r in a.tolist())
    with pytest.raises(ValueError, match="probe"):
        sample_probe(hidden, 51, seed=0)
    with pytest.raises(ValueError, match="probe"):
        sample_probe(hidden, 0, seed=0)
    everything = sample_probe(hidden, 50, seed=3)  # without replacement, asking for all rows returns each row once
    assert sorted(everything[:, 0].tolist()) == hidden[:, 0].tolist()
