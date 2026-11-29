"""Step 1 of the closing round (A0.26): do similar experts exist? `expert_soup.feas_pairs`.

Synthetic data only: the tiny model of the session fixtures (8 experts, top-2, 96 probe tokens), no network. The
expected values are computed here, independently of the module, by loops in float64 that follow the definition of the
A0.3 similarity: every expert on the probe, the cosine of two outputs on one token, averaged over tokens."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from assemble_support import write_vendor_folder

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup import feas_pairs as fp  # noqa: E402
from expert_soup.feas_level0 import distribution  # noqa: E402
from expert_soup.make_plan import layer_similarity  # noqa: E402
from expert_soup.select import kept_by_reap  # noqa: E402

E = 8
TOP_K = 2
PAIRS = E * (E - 1) // 2


# ---- references written from the definitions ---------------------------------------------------------------------


def slow_outputs(probe: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor) -> np.ndarray:
    """The output of every expert on every probe token, float64: (E, P, H)."""
    x = probe.double().numpy()
    gu, dn = gate_up.double().numpy(), down.double().numpy()
    width = dn.shape[2]
    outs = []
    for e in range(gu.shape[0]):
        gate, up = x @ gu[e, :width].T, x @ gu[e, width:].T
        outs.append(((gate / (1 + np.exp(-gate))) * up) @ dn[e].T)
    return np.array(outs)


def slow_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def slow_selected(probe: torch.Tensor, router: torch.Tensor, top_k: int) -> np.ndarray:
    logits = probe.double().numpy() @ router.double().numpy().T
    mask = np.zeros(logits.shape, dtype=bool)
    for t, row in enumerate(logits):
        mask[t, np.argsort(-row, kind="stable")[:top_k]] = True
    return mask


def slow_sums(outs: np.ndarray, selected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e, p, _ = outs.shape
    sums, tokens = np.zeros((e, e)), np.zeros((e, e), dtype=np.int64)
    for i in range(e):
        for j in range(e):
            for t in range(p):
                if selected[t, i] and selected[t, j]:
                    sums[i, j] += slow_cosine(outs[i, t], outs[j, t])
                    tokens[i, j] += 1
    return sums, tokens


def layer_inputs(calibrated, layer: int = 0):
    cal = calibrated[layer]
    return {
        "w": cal.weights,
        "probe": cal.inputs.probe,
        "counts": cal.stats.counts(),
        "reap": cal.stats.reap_scores(),
        "calibration_coselect": cal.stats.coselect_counts,
    }


# ---- the selection on the probe ----------------------------------------------------------------------------------


def test_the_probe_selection_marks_the_top_k_experts_of_the_vendor_router_on_every_token(calibrated):
    w, probe = calibrated[0].weights, calibrated[0].inputs.probe
    got = fp.probe_selection(probe, w.router, w.top_k)
    assert got.dtype == torch.bool and tuple(got.shape) == (probe.shape[0], E)
    assert w.top_k == TOP_K and (got.sum(dim=1) == TOP_K).all()
    assert np.array_equal(got.numpy(), slow_selected(probe, w.router, TOP_K))


# ---- the cosine sums ---------------------------------------------------------------------------------------------


def test_cosine_sums_on_the_selected_tokens_match_a_float64_loop_over_pairs_and_tokens(calibrated):
    w, probe = calibrated[0].weights, calibrated[0].inputs.probe
    generator = torch.Generator().manual_seed(11)
    selected = torch.rand(probe.shape[0], E, generator=generator) < 0.5  # an arbitrary mask: not only top-2 tokens
    sums, tokens = fp.pair_cosine_sums(probe, w.gate_up_proj, w.down_proj, w.act_fn, selected)
    want_sums, want_tokens = slow_sums(slow_outputs(probe, w.gate_up_proj, w.down_proj), selected.numpy())
    assert sums.dtype == torch.float64 and tokens.dtype == torch.int64
    assert np.array_equal(tokens.numpy(), want_tokens)
    assert np.abs(sums.numpy() - want_sums).max() < 1e-4
    assert (tokens == tokens.T).all() and torch.allclose(sums, sums.T, atol=1e-5)


def test_with_every_token_selected_the_sums_are_the_a0_3_similarity_of_make_plan(calibrated):
    w, probe = calibrated[0].weights, calibrated[0].inputs.probe
    everything = torch.ones(probe.shape[0], E, dtype=torch.bool)
    sums, tokens = fp.pair_cosine_sums(probe, w.gate_up_proj, w.down_proj, w.act_fn, everything)
    assert (tokens == probe.shape[0]).all()
    assert np.abs((sums / probe.shape[0]).numpy() - layer_similarity(w, probe).numpy()).max() < 1e-6


def test_a_chunk_that_does_not_divide_the_probe_changes_nothing(calibrated):
    w, probe = calibrated[0].weights, calibrated[0].inputs.probe
    selected = fp.probe_selection(probe, w.router, w.top_k)
    whole = fp.pair_cosine_sums(probe, w.gate_up_proj, w.down_proj, w.act_fn, selected, chunk_tokens=probe.shape[0])
    parts = fp.pair_cosine_sums(probe, w.gate_up_proj, w.down_proj, w.act_fn, selected, chunk_tokens=7)
    assert torch.equal(whole[1], parts[1]) and torch.allclose(whole[0], parts[0], atol=1e-5)


def test_an_expert_with_a_zero_output_has_cosine_zero_with_every_expert(calibrated):
    w, probe = calibrated[0].weights, calibrated[0].inputs.probe
    down = w.down_proj.clone()
    down[3] = 0.0
    everything = torch.ones(probe.shape[0], E, dtype=torch.bool)
    sums, _ = fp.pair_cosine_sums(probe, w.gate_up_proj, down, w.act_fn, everything)
    assert torch.equal(sums[3], torch.zeros(E, dtype=torch.float64)) and torch.equal(sums[:, 3], sums[3])


def test_the_sums_refuse_a_mask_that_does_not_match_the_probe(calibrated):
    w, probe = calibrated[0].weights, calibrated[0].inputs.probe
    with pytest.raises(fp.PairsError, match="selection mask"):
        fp.pair_cosine_sums(probe, w.gate_up_proj, w.down_proj, w.act_fn, torch.ones(5, E, dtype=torch.bool))
    with pytest.raises(fp.PairsError, match="selection mask"):
        fp.pair_cosine_sums(probe, w.gate_up_proj, w.down_proj, w.act_fn, torch.ones(probe.shape[0], E - 1).bool())


# ---- ranks, summaries, top pairs ---------------------------------------------------------------------------------


def test_frequency_ranks_start_at_1_for_the_most_selected_and_a_tie_goes_to_the_lower_expert():
    ranks = fp.frequency_ranks(torch.tensor([5, 9, 5, 0, 9, 7]))
    assert ranks.tolist() == [4, 1, 5, 6, 2, 3]  # 9 (expert 1), 9 (expert 4), 7, 5 (expert 0), 5 (expert 2), 0


def test_the_summary_counts_pairs_at_or_above_each_threshold_and_takes_percentiles_by_linear_interpolation():
    values = np.array([0.5, 0.2, 0.1, 0.0999999, 0.19999, -0.3, 0.7, 0.0])
    s = fp.summarize(values)
    assert s["n"] == 8 and s["max"] == 0.7
    assert (s["ge_0.1"], s["ge_0.2"], s["ge_0.5"]) == (5, 3, 2)  # "at or above": 0.1, 0.2 and 0.5 themselves count
    assert s["p99"] == pytest.approx(float(np.percentile(values, 99, method="linear")))
    assert s["p99_9"] == pytest.approx(float(np.percentile(values, 99.9, method="linear")))


def test_the_summary_of_no_pair_has_a_count_of_zero_and_no_value():
    s = fp.summarize(np.array([]))
    assert s == {"n": 0, "max": None, "p99": None, "p99_9": None, "ge_0.1": 0, "ge_0.2": 0, "ge_0.5": 0}


def test_the_top_pairs_are_ordered_by_cosine_then_by_the_first_then_the_second_expert():
    values = np.array([0.3, 0.9, 0.9, 0.1, 0.3])
    first, second = np.array([0, 1, 0, 2, 0]), np.array([1, 2, 3, 3, 2])
    # 0.9: (0, 3) before (1, 2) because the first expert comes first; 0.3: (0, 1) before (0, 2)
    assert fp.top_pairs(values, first, second, 3).tolist() == [2, 1, 0]
    assert fp.top_pairs(values, first, second, 10).tolist() == [2, 1, 0, 4, 3]  # fewer pairs than asked


# ---- one layer ---------------------------------------------------------------------------------------------------


def analyze(calibrated, layer: int = 0, **kwargs):
    inputs = layer_inputs(calibrated, layer)
    return fp.analyze_layer(layer, n_keep=4, **inputs, **kwargs)


def test_a_layer_has_e_choose_2_pairs_and_the_cosines_of_the_a0_3_similarity(calibrated):
    result = analyze(calibrated)
    assert len(result.cosine) == PAIRS and result.first.tolist() == [i for i in range(E) for _ in range(i + 1, E)]
    assert (result.first < result.second).all()
    sim = layer_similarity(calibrated[0].weights, calibrated[0].inputs.probe).double().numpy()
    assert np.array_equal(result.cosine, sim[result.first, result.second])
    assert result.record()["pairs"] == PAIRS


def test_the_co_selected_cosine_is_the_mean_over_the_probe_tokens_that_select_both_experts(calibrated):
    w, probe = calibrated[0].weights, calibrated[0].inputs.probe
    result = analyze(calibrated, min_coselected=1)
    outs = slow_outputs(probe, w.gate_up_proj, w.down_proj)
    selected = slow_selected(probe, w.router, TOP_K)
    for i, j, tokens, cosine in zip(
        result.first, result.second, result.probe_tokens, result.cosine_coselected, strict=True
    ):
        both = [t for t in range(probe.shape[0]) if selected[t, i] and selected[t, j]]
        assert tokens == len(both)
        if both:
            assert cosine == pytest.approx(np.mean([slow_cosine(outs[i, t], outs[j, t]) for t in both]), abs=1e-5)


def test_a_pair_is_eligible_for_the_co_selected_variant_from_the_minimum_number_of_tokens(calibrated):
    selected = slow_selected(calibrated[0].inputs.probe, calibrated[0].weights.router, TOP_K)
    together = selected.T.astype(int) @ selected.astype(int)
    counts = sorted({int(together[i, j]) for i in range(E) for j in range(i + 1, E)})
    assert len(counts) >= 3 and counts[0] < counts[1]  # the data has pairs on both sides of every boundary below
    for minimum in (counts[1], counts[1] + 1, counts[-1]):
        result = analyze(calibrated, min_coselected=minimum)
        want = [together[i, j] >= minimum for i, j in zip(result.first, result.second, strict=True)]
        assert result.eligible.tolist() == want
        assert 0 < result.eligible.sum() < PAIRS
    none = analyze(calibrated, min_coselected=counts[-1] + 1)
    assert not none.eligible.any()
    assert none.record()["coselected"] == {"eligible_pairs": 0, **fp.summarize(np.array([]))}


def test_the_default_minimum_is_20_tokens_and_the_thresholds_are_those_of_a0_26():
    assert fp.MIN_COSELECTED == 20 and fp.THRESHOLDS == (0.1, 0.2, 0.5) and fp.SIMILAR_AT == 0.5
    assert fp.TOP_PAIRS == 10 and fp.RATE == 50


def test_the_ranks_and_the_reap_decision_of_each_member_of_a_top_pair_are_those_of_the_layer(calibrated):
    inputs = layer_inputs(calibrated)
    result = analyze(calibrated)
    kept = set(kept_by_reap(inputs["reap"], 4))
    by_count = sorted(range(E), key=lambda e: (-int(inputs["counts"][e]), e))
    rows = result.record(top=PAIRS)["top_pairs"]
    assert len(rows) == PAIRS
    assert [r["cosine"] for r in rows] == sorted((r["cosine"] for r in rows), reverse=True)
    for row in rows:
        for member, expert in zip(row["members"], (row["first"], row["second"]), strict=True):
            assert member["expert"] == expert
            assert member["frequency_rank"] == by_count.index(expert) + 1
            assert member["calibration_selections"] == int(inputs["counts"][expert])
            assert member["reap_at_50"] == ("kept" if expert in kept else "removed")
        assert row["calibration_coselected_tokens"] == int(inputs["calibration_coselect"][row["first"], row["second"]])


def test_the_co_selected_top_pairs_come_only_from_eligible_pairs_and_carry_the_all_token_cosine(calibrated):
    result = analyze(calibrated, min_coselected=5)
    rows = result.record(top=PAIRS)["coselected_top_pairs"]
    assert len(rows) == int(result.eligible.sum()) and rows
    for row in rows:
        k = int(np.flatnonzero((result.first == row["first"]) & (result.second == row["second"]))[0])
        assert result.eligible[k] and row["probe_coselected_tokens"] >= 5
        assert row["cosine"] == result.cosine_coselected[k] and row["cosine_all_tokens"] == result.cosine[k]
    assert [r["cosine"] for r in rows] == sorted((r["cosine"] for r in rows), reverse=True)


def test_the_layer_record_holds_the_a0_26_counts_and_the_level_1_distribution(calibrated):
    record = analyze(calibrated).record()
    assert set(record) == {"layer", "pairs", "all", "distribution", "coselected", "top_pairs", "coselected_top_pairs"}
    assert set(record["all"]) == {"n", "max", "p99", "p99_9", "ge_0.1", "ge_0.2", "ge_0.5"}
    sim = layer_similarity(calibrated[0].weights, calibrated[0].inputs.probe).double().numpy()
    assert record["distribution"] == distribution(sim[np.triu_indices(E, 1)])  # the definition of Level 1
    assert len(record["top_pairs"]) == min(fp.TOP_PAIRS, PAIRS)


def test_a_layer_refuses_inputs_that_do_not_fit_and_names_the_layer(calibrated):
    inputs = layer_inputs(calibrated)
    with pytest.raises(fp.PairsError, match=r"layer 7.*probe"):
        fp.analyze_layer(7, n_keep=4, **{**inputs, "probe": torch.zeros(5, 3)})
    with pytest.raises(fp.PairsError, match=r"layer 7.*selection counts"):
        fp.analyze_layer(7, n_keep=4, **{**inputs, "counts": inputs["counts"][:5]})
    with pytest.raises(fp.PairsError, match=r"layer 7.*REAP"):
        fp.analyze_layer(7, n_keep=4, **{**inputs, "reap": inputs["reap"][:5]})
    with pytest.raises(fp.PairsError, match=r"layer 7.*co-selection"):
        fp.analyze_layer(7, n_keep=4, **{**inputs, "calibration_coselect": inputs["calibration_coselect"][:5]})
    with pytest.raises(fp.PairsError, match=r"layer 7.*kept"):
        fp.analyze_layer(7, n_keep=0, **inputs)


# ---- pooled over the layers --------------------------------------------------------------------------------------


def test_the_pooled_values_are_those_of_all_pairs_of_all_layers_together(calibrated):
    results = [analyze(calibrated, 0), analyze(calibrated, 1, min_coselected=5)]
    results[0] = analyze(calibrated, 0, min_coselected=5)
    pooled = fp.pool(results)
    both = np.concatenate([r.cosine for r in results])
    assert pooled["pairs"] == 2 * PAIRS and pooled["all"] == fp.summarize(both)
    eligible = np.concatenate([r.cosine_coselected[r.eligible] for r in results])
    assert pooled["coselected"] == {"eligible_pairs": len(eligible), **fp.summarize(eligible)}
    assert pooled["all"]["max"] == max(r.record()["all"]["max"] for r in results)
    for key in ("ge_0.1", "ge_0.2", "ge_0.5"):
        assert pooled["all"][key] == sum(r.record()["all"][key] for r in results)
    top = pooled["top_pairs"]
    assert len(top) == fp.TOP_PAIRS and [r["cosine"] for r in top] == sorted((r["cosine"] for r in top), reverse=True)
    assert top[0]["cosine"] == pooled["all"]["max"] and top[0]["layer"] in (0, 1)
    assert pooled["similar_pairs"] == {"all": pooled["all"]["ge_0.5"], "coselected": pooled["coselected"]["ge_0.5"]}


def test_the_pooled_top_pairs_name_their_layer_and_break_ties_by_the_lower_layer(calibrated):
    first = analyze(calibrated, 0)
    twin = analyze(calibrated, 0)
    twin.layer = 5  # the same cosines: every pair of the two layers ties
    top = fp.pool([twin, first])["top_pairs"]
    assert [(r["layer"], r["first"], r["second"]) for r in top[:4]] == [
        (0, top[0]["first"], top[0]["second"]),
        (5, top[0]["first"], top[0]["second"]),
        (0, top[2]["first"], top[2]["second"]),
        (5, top[2]["first"], top[2]["second"]),
    ]
    assert top[0]["cosine"] == top[1]["cosine"]


def test_nothing_to_pool_is_refused():
    with pytest.raises(fp.PairsError, match="no layer"):
        fp.pool([])


# ---- agreement with Level 1 --------------------------------------------------------------------------------------


def level1_like(calibrated, shift: float = 0.0) -> dict:
    out = {}
    for layer in (0, 1):
        sim = layer_similarity(calibrated[layer].weights, calibrated[layer].inputs.probe).double().numpy()
        d = distribution(sim[np.triu_indices(E, 1)])
        out[str(layer)] = {"pairs": {"all": {**d, "q50": d["q50"] + shift}}}
    return out


def test_the_agreement_with_level_1_is_zero_for_the_same_computation_and_shows_a_shift(calibrated):
    results = [analyze(calibrated, 0), analyze(calibrated, 1)]
    same = fp.level1_agreement(results, level1_like(calibrated))
    assert set(same["keys"]) == {"q05", "q25", "q50", "q75", "q95", "mean"} and same["layers"] == 2
    assert all(v["max_abs_difference"] < 1e-9 for v in same["keys"].values())
    shifted = fp.level1_agreement(results, level1_like(calibrated, shift=0.25))
    assert shifted["keys"]["q50"]["max_abs_difference"] == pytest.approx(0.25)
    assert shifted["keys"]["q95"]["max_abs_difference"] < 1e-9
    q50 = [r.record()["distribution"]["q50"] for r in results]
    assert shifted["keys"]["q50"]["mean_over_layers_here"] == pytest.approx(np.mean(q50))
    assert shifted["keys"]["q50"]["mean_over_layers_level_1"] == pytest.approx(np.mean(q50) + 0.25)


def test_the_agreement_refuses_a_level_1_file_that_lacks_a_layer_or_has_another_pair_count(calibrated):
    results = [analyze(calibrated, 0), analyze(calibrated, 1)]
    level1 = level1_like(calibrated)
    with pytest.raises(fp.PairsError, match=r"layer 1"):
        fp.level1_agreement(results, {"0": level1["0"]})
    broken = {**level1, "1": {"pairs": {"all": {**level1["1"]["pairs"]["all"], "n": 99}}}}
    with pytest.raises(fp.PairsError, match=r"layer 1.*99"):
        fp.level1_agreement(results, broken)
    with pytest.raises(fp.PairsError, match=r"layer 0.*q95"):
        fp.level1_agreement(results[:1], {"0": {"pairs": {"all": {"n": PAIRS}}}})
    with pytest.raises(fp.PairsError, match=r"layer 0.*no pairs.all"):
        fp.level1_agreement(results[:1], {"0": {"pairs": {}}})
    with pytest.raises(fp.PairsError, match=r"layer 0 is missing"):
        fp.level1_agreement(results[:1], {"0": None})


def test_a_layer_without_a_pair_has_no_distribution(calibrated):
    from dataclasses import replace

    result = analyze(calibrated)
    empty = replace(result, cosine=np.array([]))
    with pytest.raises(fp.PairsError, match=r"layer 0.*no pair"):
        empty.distribution()


def test_the_layers_of_a_document_must_agree_on_the_probe_size_and_top_k(calibrated):
    from dataclasses import replace

    a, b = analyze(calibrated, 0), analyze(calibrated, 1)
    with pytest.raises(fp.PairsError, match="probe_size"):
        fp.build_document([a, replace(b, probe_size=5)], inputs={}, n_keep=4, level1=None)
    with pytest.raises(fp.PairsError, match="top_k"):
        fp.build_document([a, replace(b, top_k=3)], inputs={}, n_keep=4, level1=None)
    with pytest.raises(fp.PairsError, match="no layer"):
        fp.build_document([], inputs={}, n_keep=4, level1=None)


def test_the_json_text_refuses_a_nan():
    assert fp.dumps({"b": 1, "a": [1.5]}) == '{\n  "a": [\n    1.5\n  ],\n  "b": 1\n}\n'
    with pytest.raises(ValueError, match="JSON"):
        fp.dumps({"x": float("nan")})


# ---- the document and the text -----------------------------------------------------------------------------------


def document(calibrated, **kwargs) -> dict:
    results = [analyze(calibrated, 0, min_coselected=5), analyze(calibrated, 1, min_coselected=5)]
    inputs = {"calibration_meta_sha256": "a" * 64, "vendor_config_sha256": "b" * 64}
    return fp.build_document(results, inputs=inputs, n_keep=4, level1=level1_like(calibrated), **kwargs)


def test_the_document_is_deterministic_to_the_byte(calibrated):
    assert fp.dumps(document(calibrated)) == fp.dumps(document(calibrated))
    assert fp.render_text(document(calibrated)) == fp.render_text(document(calibrated))
    assert fp.dumps(document(calibrated)).endswith("}\n")


def test_the_document_states_the_settings_definitions_and_choices(calibrated):
    doc = document(calibrated)
    assert doc["settings"]["thresholds"] == [0.1, 0.2, 0.5] and doc["settings"]["similar_pair_at"] == 0.5
    assert doc["settings"]["min_coselected_tokens"] == fp.MIN_COSELECTED == 20
    assert doc["settings"]["percentiles"] == [99.0, 99.9] and doc["settings"]["top_pairs"] == 10
    assert doc["settings"]["rate_percent"] == 50 and doc["settings"]["experts_kept_at_rate"] == 4
    assert [layer["layer"] for layer in doc["layers"]] == [0, 1]
    assert doc["inputs"]["calibration_meta_sha256"] == "a" * 64
    assert doc["level1_agreement"]["layers"] == 2
    assert all(isinstance(c, str) and c for c in doc["choices"]) and len(doc["choices"]) >= 4
    assert "A0.26" in doc["amendment"]


def test_the_text_has_one_line_per_layer_and_the_pooled_lines(calibrated):
    text = fp.render_text(document(calibrated))
    for layer in (0, 1):
        assert f"layer {layer}:" in text
    assert "pooled" in text and "similar pair" in text and "Level 1" in text
    assert text.count("co-selected top pair") >= 1 and text.endswith("\n")


def test_a_document_without_a_level_1_file_says_so(calibrated):
    results = [analyze(calibrated, 0)]
    doc = fp.build_document(results, inputs={}, n_keep=4, level1=None)
    assert doc["level1_agreement"] is None
    assert "no Level 1 file" in fp.render_text(doc)


def test_the_text_says_when_no_pair_has_enough_co_selected_tokens(calibrated):
    results = [analyze(calibrated, 0, min_coselected=10**6)]
    doc = fp.build_document(results, inputs={}, n_keep=4, level1=level1_like(calibrated))
    text = fp.render_text(doc)
    assert "pooled, co-selected variant: no pair has the minimum number of co-selected tokens" in text
    assert "co-selected: no eligible pair" in text and "co-selected top pair" not in text.replace(
        "pooled co-selected", ""
    )


# ---- the command line --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cli_world(tmp_path_factory, wide_model):
    pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    from calibrate_support import run_tiny_calibration

    from expert_soup.mlx_side import RECIPE_4BIT, convert_checkpoint

    root = tmp_path_factory.mktemp("pairs_cli")
    vendor = write_vendor_folder(wide_model, root / "vendor", dtype="float32", layout="vendor")
    cal = run_tiny_calibration(convert_checkpoint(vendor, root / "full", RECIPE_4BIT), root / "cal")
    return root, vendor, cal


def level1_file(vendor: Path, cal: Path, path: Path, shift: float = 0.0) -> Path:
    from expert_soup.assemble import VendorFolder
    from expert_soup.calibrate import CalibrationFolder

    v, folder = VendorFolder(vendor), CalibrationFolder(cal, draw=1)
    layers = {}
    for layer in v.layers:
        sim = layer_similarity(v.layer(layer), folder.probe(layer).float()).double().numpy()
        d = distribution(sim[np.triu_indices(v.num_experts, 1)])
        layers[str(layer)] = {"pairs": {"all": {**d, "q05": d["q05"] + shift}}}
    path.write_text(json.dumps({"layers": layers}))
    return path


def args_of(world, out: Path, level1: Path) -> list[str]:
    _, vendor, cal = world
    return ["--vendor", str(vendor), "--calibration", str(cal), "--level1", str(level1),
            "--out-json", str(out / "pairs.json"), "--out-txt", str(out / "pairs.txt")]  # fmt: skip


def test_the_command_line_writes_both_files_with_the_same_bytes_every_time(cli_world, tmp_path):
    _, vendor, cal = cli_world
    level1 = level1_file(vendor, cal, tmp_path / "level1.json")
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        assert fp.main(args_of(cli_world, tmp_path / name, level1)) == 0
    for name in ("pairs.json", "pairs.txt"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    doc = json.loads((tmp_path / "a" / "pairs.json").read_text())
    assert [layer["layer"] for layer in doc["layers"]] == [0, 1] and doc["pooled"]["pairs"] == 2 * PAIRS
    assert doc["settings"]["experts_kept_at_rate"] == 4 and doc["inputs"]["level1_sha256"]
    assert all(v["max_abs_difference"] < 1e-6 for v in doc["level1_agreement"]["keys"].values())
    assert "/Users/" not in (tmp_path / "a" / "pairs.json").read_text()  # no path in the output


def test_the_command_line_reports_a_level_1_shift_and_never_overwrites_an_output(cli_world, tmp_path, capsys):
    _, vendor, cal = cli_world
    level1 = level1_file(vendor, cal, tmp_path / "level1.json", shift=0.5)
    assert fp.main(args_of(cli_world, tmp_path, level1)) == 0
    doc = json.loads((tmp_path / "pairs.json").read_text())
    assert doc["level1_agreement"]["keys"]["q05"]["max_abs_difference"] == pytest.approx(0.5)
    before = (tmp_path / "pairs.json").read_bytes()
    assert fp.main(args_of(cli_world, tmp_path, level1)) == 2
    assert "pairs.json" in capsys.readouterr().err and (tmp_path / "pairs.json").read_bytes() == before


def test_the_command_line_names_the_file_it_cannot_read_and_writes_nothing(cli_world, tmp_path, capsys):
    _, vendor, cal = cli_world
    missing = tmp_path / "no_level1.json"
    assert fp.main(args_of(cli_world, tmp_path, missing)) == 2
    assert "no_level1.json" in capsys.readouterr().err and list(tmp_path.iterdir()) == []
    level1 = level1_file(vendor, cal, tmp_path / "level1.json")
    bad = [*args_of(cli_world, tmp_path, level1)]
    bad[bad.index("--calibration") + 1] = str(tmp_path / "no_calibration")
    assert fp.main(bad) == 2 and "no_calibration" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["level1.json"]
    bad[bad.index("--calibration") + 1] = str(cal)
    bad[bad.index("--vendor") + 1] = str(tmp_path / "no_vendor")
    assert fp.main(bad) == 2 and "no_vendor" in capsys.readouterr().err


def test_the_command_line_refuses_a_level_1_file_that_is_not_json_or_has_no_layers_object(cli_world, tmp_path, capsys):
    bad = tmp_path / "bad_level1.json"
    for text, message in (
        ("this is not json", "not a Level 1 file"),
        ('{"other": 1}', "not a Level 1 file"),
        ('{"layers": [1, 2]}', "must be an object"),
    ):
        bad.write_text(text)
        assert fp.main(args_of(cli_world, tmp_path, bad)) == 2
        err = capsys.readouterr().err
        assert "bad_level1.json" in err and message in err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad_level1.json"]


def test_the_command_line_refuses_a_calibration_run_that_does_not_cover_the_layers_of_the_vendor_folder(
    cli_world, tmp_path, capsys, monkeypatch
):
    from expert_soup.assemble import VendorFolder

    class FirstLayerOnly(VendorFolder):
        def __init__(self, folder):
            super().__init__(folder)
            self.layers = self.layers[:1]

    _, vendor, cal = cli_world
    monkeypatch.setattr(fp, "VendorFolder", FirstLayerOnly)
    level1 = level1_file(vendor, cal, tmp_path / "level1.json")
    assert fp.main(args_of(cli_world, tmp_path, level1)) == 2
    assert "calibration run covers layers" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["level1.json"]


def test_the_command_line_checks_both_outputs_before_it_computes_and_writes_neither_when_one_exists(
    cli_world, tmp_path, capsys
):
    _, vendor, cal = cli_world
    level1 = level1_file(vendor, cal, tmp_path / "level1.json")
    (tmp_path / "pairs.txt").write_text("already here")
    assert fp.main(args_of(cli_world, tmp_path, level1)) == 2
    assert "pairs.txt" in capsys.readouterr().err
    assert not (tmp_path / "pairs.json").exists() and (tmp_path / "pairs.txt").read_text() == "already here"
