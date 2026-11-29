"""The statistics collector on the MLX model: taps on the MoE blocks, greedy generation, the calibration-completion
records, the shared probe sampler of A0.3 and the soup-traffic diagnostic. The reference is the PyTorch hook of
`stats.py` on the same tokens through the transformers tiny model."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from mlx_support import plan_all, save_checkpoint, stock_model

from expert_soup.stats import LayerStats, attach_stats_hook

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
mlx_lm = pytest.importorskip("mlx_lm")
from mlx.utils import tree_flatten  # noqa: E402

from expert_soup.mlx_side import (  # noqa: E402
    RECIPE_4BIT,
    ConvertRecipe,
    block_parts,
    convert_checkpoint,
    load_folder,
    moe_blocks,
)
from expert_soup.mlx_taps import (  # noqa: E402
    CalibrationPrompt,
    CompletionRecord,
    ProbeSampler,
    StatsCollector,
    eos_ids_of,
    greedy_generate,
    run_calibration,
    selection_counts,
    soup_traffic,
    tapped,
    write_completions,
)

FP32 = ConvertRecipe(quantize=False, dtype="float32")
SCALE_TOL = 1e-4  # share of the largest magnitude; the statistics add 400 float32 terms, measured about 1e-6


@pytest.fixture(scope="module")
def loaded(tmp_path_factory, tiny_model):
    root = tmp_path_factory.mktemp("taps")
    save_checkpoint(tiny_model, root / "hf")
    convert_checkpoint(root / "hf", root / "fp32", FP32)
    return load_folder(root / "fp32")


def token_ids(batch: int = 8, length: int = 50, seed: int = 123) -> torch.Tensor:
    return torch.randint(0, 64, (batch, length), generator=torch.Generator().manual_seed(seed))


def torch_stats(model, ids: torch.Tensor) -> list[LayerStats]:
    """The PyTorch hook of `stats.py` on a transformers model, one `LayerStats` per layer."""
    cfg = model.config
    stats = [LayerStats(cfg.num_experts, cfg.hidden_size) for _ in range(cfg.num_hidden_layers)]
    handles = [attach_stats_hook(layer.mlp.experts, s) for layer, s in zip(model.model.layers, stats, strict=True)]
    with torch.no_grad():
        model(ids)
    for handle in handles:
        handle.remove()
    return stats


FIELDS = (
    "norm_prod_sums",
    "gate_sums",
    "norm_sums",
    "norm_square_sums",
    "gate_norm_sums",
    "gate_norm_square_sums",
    "output_sums",
)


def assert_stats_agree(got: list[LayerStats], expected: list[LayerStats]) -> None:
    assert len(got) == len(expected)
    for g, e in zip(got, expected, strict=True):
        assert g.total_tokens == e.total_tokens
        assert torch.equal(g.coselect_counts, e.coselect_counts), "different experts selected"
        for name in FIELDS:
            a, b = getattr(g, name), getattr(e, name)
            diff = float((a - b).abs().max())
            assert diff <= SCALE_TOL * max(float(b.abs().max()), 1e-9), (name, diff)


def collect(model, ids: torch.Tensor, **kwargs) -> StatsCollector:
    collector = StatsCollector(model, **kwargs)
    with tapped(model, collector.sink):
        model(mx.array(ids.numpy()))
    return collector


# ---- the taps ---------------------------------------------------------------------------------------------------


def test_a_tapped_model_gives_the_same_logits_and_the_taps_come_off(loaded):
    ids = mx.array(token_ids(2, 20).numpy())
    before = loaded.model(ids)
    original = dict(moe_blocks(loaded.model))
    names = [k for k, _ in tree_flatten(loaded.model.parameters())]
    with tapped(loaded.model, lambda layer, x, parts: None):
        assert [k for k, _ in tree_flatten(loaded.model.parameters())] == names  # same parameter tree
        assert all(b is not original[i] for i, b in moe_blocks(loaded.model).items())  # the blocks are replaced
        assert mx.array_equal(loaded.model(ids), before)  # and compute the same thing
    assert all(b is original[i] for i, b in moe_blocks(loaded.model).items())
    assert mx.array_equal(loaded.model(ids), before)


def test_the_taps_come_off_also_when_the_forward_pass_raises(loaded):
    original = dict(moe_blocks(loaded.model))

    def boom(layer, x, parts):
        raise RuntimeError("sink failed")

    with pytest.raises(RuntimeError, match="sink failed"), tapped(loaded.model, boom):
        loaded.model(mx.array(token_ids(1, 5).numpy()))
    assert all(b is original[i] for i, b in moe_blocks(loaded.model).items())


def test_the_sink_sees_every_layer_with_hidden_states_selections_gates_and_outputs(loaded):
    seen = []
    ids = mx.array(token_ids(3, 11).numpy())
    with tapped(loaded.model, lambda layer, x, parts: seen.append((layer, x, parts))):
        loaded.model(ids)
    assert [layer for layer, _, _ in seen] == [0, 1]
    for _, x, parts in seen:
        assert x.shape == (3, 11, 16)
        assert parts.index.shape == parts.gates.shape == (3, 11, 2)
        assert parts.expert_outputs.shape == (3, 11, 2, 16)
        assert int(parts.index.min()) >= 0 and int(parts.index.max()) < 8
        np.testing.assert_allclose(np.array(parts.gates.sum(axis=-1)), 1.0, atol=1e-6)  # trained gate rule


def test_the_hidden_state_the_sink_receives_is_the_input_of_the_block(loaded):
    captured = {}
    ids = mx.array(token_ids(1, 9).numpy())

    def sink(layer, x, parts):
        captured[layer] = (x, parts)

    with tapped(loaded.model, sink):
        loaded.model(ids)
    block = moe_blocks(loaded.model)[1]
    x, parts = captured[1]
    assert mx.array_equal(block_parts(block, x).output, parts.output)


# ---- statistics against the PyTorch hook ----------------------------------------------------------------------


def test_statistics_on_a_prompt_equal_the_pytorch_hook_on_the_same_tokens(loaded, tiny_model):
    ids = token_ids()
    collector = collect(loaded.model, ids)
    assert_stats_agree(collector.finish(), torch_stats(tiny_model, ids))


def test_the_flush_size_does_not_change_the_statistics(loaded, tiny_model):
    ids = token_ids()
    one_batch = collect(loaded.model, ids, flush_tokens=1 << 20).finish()
    many = collect(loaded.model, ids, flush_tokens=7).finish()
    assert_stats_agree(many, one_batch)


def test_the_collector_reports_only_after_finish_and_takes_no_tokens_after_it(loaded):
    collector = StatsCollector(loaded.model)
    with pytest.raises(RuntimeError, match="finish"):
        collector.layer_stats()
    with tapped(loaded.model, collector.sink):
        loaded.model(mx.array(token_ids(1, 4).numpy()))
    stats = collector.finish()
    assert [s.total_tokens for s in stats] == [4, 4]
    assert collector.finish() == stats and collector.layer_stats() == stats
    with pytest.raises(RuntimeError, match="finished"), tapped(loaded.model, collector.sink):
        loaded.model(mx.array(token_ids(1, 4).numpy()))


def test_statistics_of_a_quantized_model_use_the_outputs_the_quantized_model_produced(tmp_path, wide_model):
    save_checkpoint(wide_model, tmp_path / "hf")
    convert_checkpoint(tmp_path / "hf", tmp_path / "q4", RECIPE_4BIT)
    model = load_folder(tmp_path / "q4").model
    stats = collect(model, token_ids(4, 25)).finish()
    assert [s.total_tokens for s in stats] == [100, 100]
    assert [int(s.coselect_counts.diagonal().sum()) for s in stats] == [200, 200]  # 100 tokens x top-2
    assert all(float(s.gate_norm_sums.sum()) > 0 for s in stats)
    assert all(s.constants().shape == (8, 64) for s in stats)


# ---- greedy generation ------------------------------------------------------------------------------------------


def test_greedy_generation_twice_gives_the_same_tokens_and_obeys_the_limit(loaded):
    prompt = token_ids(1, 12)[0].tolist()
    a = greedy_generate(loaded.model, prompt, max_new_tokens=20, eos_ids=set())
    b = greedy_generate(loaded.model, prompt, max_new_tokens=20, eos_ids=set())
    assert a == b and len(a) == 20
    assert greedy_generate(loaded.model, prompt, max_new_tokens=5, eos_ids=set()) == a[:5]
    assert greedy_generate(loaded.model, prompt, max_new_tokens=0, eos_ids=set()) == []


def test_greedy_generation_equals_argmax_of_the_full_sequence_logits(loaded):
    """The cache path (one prefill, then one token at a time) picks the tokens the uncached model would."""
    prompt = token_ids(1, 12)[0].tolist()
    out = greedy_generate(loaded.model, prompt, max_new_tokens=8, eos_ids=set())
    seq = list(prompt)
    for expected in out:
        logits = loaded.model(mx.array([seq]))
        assert int(mx.argmax(logits[0, -1])) == expected
        seq.append(expected)


def test_generation_stops_before_an_end_of_sequence_token_and_does_not_return_it(loaded):
    prompt = token_ids(1, 12)[0].tolist()
    free = greedy_generate(loaded.model, prompt, max_new_tokens=10, eos_ids=set())
    stop = free[3]
    cut = free.index(stop)
    assert greedy_generate(loaded.model, prompt, max_new_tokens=10, eos_ids={stop}) == free[:cut]


def test_generation_refuses_an_empty_prompt_and_a_negative_limit(loaded):
    with pytest.raises(ValueError, match="prompt"):
        greedy_generate(loaded.model, [], max_new_tokens=3, eos_ids=set())
    with pytest.raises(ValueError, match="max_new_tokens"):
        greedy_generate(loaded.model, [1, 2], max_new_tokens=-1, eos_ids=set())


def test_eos_ids_of_gathers_the_tokenizer_and_config_ids(loaded):
    assert eos_ids_of(loaded.tokenizer, loaded.config) >= {1}
    assert eos_ids_of(None, {"eos_token_id": [5, 6]}) == {5, 6}
    assert eos_ids_of(None, {"eos_token_id": 7}) == {7}
    assert eos_ids_of(None, {}) == set()


# ---- calibration records: prompt and generated tokens -------------------------------------------------------------


def calibration_prompts() -> list[CalibrationPrompt]:
    rows = token_ids(3, 9, seed=5).tolist()
    return [CalibrationPrompt("code", 110389, tuple(rows[0])), CalibrationPrompt("math", 7, tuple(rows[1])),
            CalibrationPrompt("general", 7, tuple(rows[2]))]  # fmt: skip


def decode(tokens: list[int]) -> str:
    return " ".join(f"t{t}" for t in tokens)


def test_calibration_collects_prompt_and_generated_tokens_like_the_pytorch_hook_on_the_whole_sequence(
    loaded, tiny_model
):
    prompts = calibration_prompts()
    collector = StatsCollector(loaded.model, probe_size=8, probe_seed=3)
    records = run_calibration(
        loaded.model, prompts, max_new_tokens=6, eos_ids=set(), decode=decode, collector=collector
    )
    assert [(r.source, r.id) for r in records] == [("code", 110389), ("math", 7), ("general", 7)]
    expected = [LayerStats(8, 16) for _ in range(2)]
    for p, r in zip(prompts, records, strict=True):
        generated = [int(t[1:]) for t in r.text.split()]
        assert len(generated) == 6
        for got, e in zip(expected, torch_stats(tiny_model, torch.tensor([[*p.token_ids, *generated]])), strict=True):
            for name in ("coselect_counts", *FIELDS):
                getattr(got, name).add_(getattr(e, name))
            got.total_tokens += e.total_tokens
    assert [s.total_tokens for s in expected] == [3 * (9 + 6)] * 2
    assert_stats_agree(collector.finish(), expected)


def test_a_generation_that_ends_on_eos_does_not_count_the_eos_token(loaded):
    prompt = calibration_prompts()[0]
    free = greedy_generate(loaded.model, list(prompt.token_ids), max_new_tokens=10, eos_ids=set())
    stop = free[2]
    collector = StatsCollector(loaded.model)
    (record,) = run_calibration(
        loaded.model, [prompt], max_new_tokens=10, eos_ids={stop}, decode=decode, collector=collector
    )
    kept = free[: free.index(stop)]
    assert record.text == decode(kept)
    assert [s.total_tokens for s in collector.finish()] == [9 + len(kept)] * 2


def test_calibration_records_are_written_in_the_format_of_the_leakage_audit(tmp_path, loaded):
    collector = StatsCollector(loaded.model)
    records = run_calibration(
        loaded.model, calibration_prompts(), max_new_tokens=4, eos_ids=set(), decode=decode, collector=collector
    )
    path = tmp_path / "calibration" / "completions.D1.jsonl"
    write_completions(path, records)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and path.read_text().endswith("\n")
    parsed = [json.loads(line) for line in lines]
    assert all(set(rec) == {"source", "id", "text"} for rec in parsed)
    assert [(rec["source"], rec["id"]) for rec in parsed] == [("code", 110389), ("math", 7), ("general", 7)]
    assert all(type(rec["id"]) is int and isinstance(rec["text"], str) for rec in parsed)
    tools = Path(__file__).resolve().parents[1] / "tools"
    sys.path.insert(0, str(tools))
    try:
        import leakage_audit
    except Exception:  # the audit script is another agent's file and needs `datasets`
        pytest.skip("tools/leakage_audit.py cannot be imported here")
    finally:
        sys.path.remove(str(tools))
    assert leakage_audit.read_completions(path) == {(r.source, r.id): r.text for r in records}


def test_write_completions_refuses_what_the_audit_would_refuse_and_an_existing_file(tmp_path):
    ok = CompletionRecord("code", 1, "é text\nline 2")
    path = tmp_path / "completions.D1.jsonl"
    write_completions(path, [ok])
    assert json.loads(path.read_text(encoding="utf-8"))["text"] == "é text\nline 2"
    assert "é" in path.read_text(encoding="utf-8")  # not escaped
    with pytest.raises(FileExistsError):
        write_completions(path, [ok])
    with pytest.raises(ValueError, match="source"):
        write_completions(tmp_path / "a.jsonl", [CompletionRecord("poems", 1, "x")])
    with pytest.raises(ValueError, match="twice"):
        write_completions(tmp_path / "b.jsonl", [ok, CompletionRecord("code", 1, "y")])
    with pytest.raises(ValueError, match="integer"):
        write_completions(tmp_path / "c.jsonl", [CompletionRecord("code", True, "y")])  # type: ignore[arg-type]
    assert not (tmp_path / "a.jsonl").exists() and not (tmp_path / "b.jsonl").exists()


def test_completions_with_unicode_line_separators_stay_one_line_per_record(tmp_path):
    """Python's `splitlines` (used by the audit's reader) also cuts at U+0085, U+2028, U+2029, which JSON leaves raw."""
    text = "a\u2028b\x85c\u2029d\x0be\x0cf\x1cg\r\nh"
    path = tmp_path / "completions.D1.jsonl"
    write_completions(path, [CompletionRecord("math", 3, text), CompletionRecord("math", 4, "next")])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["text"] for line in lines] == [text, "next"]


# ---- the shared probe of A0.3 -------------------------------------------------------------------------------------


def test_the_probe_is_n_hidden_states_per_layer_drawn_from_the_calibration_tokens(loaded):
    seen: dict[int, list[np.ndarray]] = {0: [], 1: []}
    collector = StatsCollector(loaded.model, probe_size=32, probe_seed=11)
    ids = token_ids(8, 50)

    def both(layer, x, parts):
        seen[layer].append(np.array(x.reshape(-1, 16)))
        collector.sink(layer, x, parts)

    with tapped(loaded.model, both):
        loaded.model(mx.array(ids.numpy()))
    collector.finish()
    for layer in (0, 1):
        hidden = np.concatenate(seen[layer])
        probe, index = collector.probe(layer), collector.probe_indices(layer)
        assert probe.shape == (32, 16) and probe.dtype == torch.float32
        assert index.tolist() == sorted(set(index.tolist())) and index.min() >= 0 and index.max() < 400
        np.testing.assert_array_equal(probe.numpy(), hidden[index])  # the rows are the hidden states of those tokens
    assert collector.probe_indices(0).tolist() == collector.probe_indices(1).tolist()  # one shared set of tokens


def test_the_probe_does_not_depend_on_how_the_tokens_were_batched_and_depends_on_the_seed(loaded):
    ids = token_ids(8, 50)
    whole = collect(loaded.model, ids, probe_size=40, probe_seed=1)
    rows = StatsCollector(loaded.model, probe_size=40, probe_seed=1)
    with tapped(loaded.model, rows.sink):
        for r in range(8):  # one forward pass per prompt instead of one for all of them
            loaded.model(mx.array(ids[r : r + 1].numpy()))
    other = collect(loaded.model, ids, probe_size=40, probe_seed=2)
    whole.finish(), rows.finish(), other.finish()
    assert whole.probe_indices(0).tolist() == rows.probe_indices(0).tolist()
    assert whole.probe_indices(0).tolist() != other.probe_indices(0).tolist()


def test_the_probe_sampler_is_uniform_over_the_tokens():
    sampler = ProbeSampler(n=200, seed=0)
    hidden = np.arange(5000, dtype=np.float32)[:, None] * np.ones((1, 4), dtype=np.float32)
    for start in range(0, 5000, 64):  # arbitrary batch sizes, including a last short one
        sampler.add(0, hidden[start : start + 64])
    index = sampler.indices(0)
    assert len(index) == 200 and len(set(index.tolist())) == 200
    np.testing.assert_array_equal(sampler.rows(0)[:, 0], index.astype(np.float32))
    counts = np.histogram(index, bins=10, range=(0, 5000))[0]
    assert counts.min() >= 5 and counts.max() <= 40  # 20 expected per tenth, the bound is wide


def test_a_probe_larger_than_the_number_of_tokens_is_refused():
    sampler = ProbeSampler(n=10, seed=0)
    sampler.add(0, np.zeros((6, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="probe"):
        sampler.rows(0)


# ---- the soup-traffic diagnostic ----------------------------------------------------------------------------------


def torch_selection_counts(model, ids: torch.Tensor) -> list[torch.Tensor]:
    stats = torch_stats(model, ids)
    return [s.counts() for s in stats]


@pytest.mark.parametrize("arm", ["S1-avg", "S4-avg"])
def test_soup_traffic_is_the_share_of_selections_that_reach_each_new_expert(
    tmp_path, tiny_model, narrow_calibrated, loaded, arm
):
    plans = plan_all(narrow_calibrated, arm, 6)
    model, _ = stock_model(tiny_model, narrow_calibrated, plans)
    save_checkpoint(model, tmp_path / "hf")
    convert_checkpoint(tmp_path / "hf", tmp_path / "mlx", FP32)
    built = load_folder(tmp_path / "mlx")
    ids = token_ids(8, 50, seed=77)
    traffic = soup_traffic(loaded.model, built.model, plans, mx.array(ids.numpy()))
    full_counts, built_counts = torch_selection_counts(tiny_model, ids), torch_selection_counts(model, ids)
    assert [t.layer for t in traffic] == [0, 1]
    selections = 8 * 50 * 2
    for t, plan, fc, bc in zip(traffic, plans, full_counts, built_counts, strict=True):
        assert t.selections == selections
        n_kept = len(plan.kept)
        assert len(t.new_share) == len(t.member_share) == len(plan.groups)
        for g, group in enumerate(plan.groups):
            assert t.new_share[g] == pytest.approx(int(bc[n_kept + g]) / selections)
            assert t.member_share[g] == pytest.approx(sum(int(fc[m]) for m in group) / selections)
        assert 0 < sum(t.new_share) <= 1 and 0 < sum(t.member_share) <= 1


def test_soup_traffic_of_a_build_without_new_experts_is_empty(tmp_path, tiny_model, narrow_calibrated, loaded):
    plans = plan_all(narrow_calibrated, "P-REAP", 6)
    model, _ = stock_model(tiny_model, narrow_calibrated, plans)
    save_checkpoint(model, tmp_path / "hf")
    convert_checkpoint(tmp_path / "hf", tmp_path / "mlx", FP32)
    built = load_folder(tmp_path / "mlx")
    traffic = soup_traffic(loaded.model, built.model, plans, mx.array(token_ids(2, 10).numpy()))
    assert all(t.new_share == () and t.member_share == () for t in traffic)


def test_selection_counts_count_every_selection_once(loaded):
    counts = selection_counts(loaded.model, mx.array(token_ids(4, 25).numpy()))
    assert sorted(counts) == [0, 1]
    assert all(c.shape == (8,) and int(c.sum()) == 4 * 25 * 2 for c in counts.values())
