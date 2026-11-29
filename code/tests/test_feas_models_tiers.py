"""Tiers 1 and 2 of A0.28 on tiny Gemma 4 and Nemotron models: the measures against brute-force versions written from
their definitions, the shares and the new rows by hand, and the files."""

from __future__ import annotations

import json
import math
import shutil

import numpy as np
import pytest
import torch
from models_fixtures import *  # noqa: F403
from models_fixtures import KINDS  # noqa: F401
from models_support import EXPERTS

pytestmark = pytest.mark.mlx
pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup import feas_models as fm  # noqa: E402
from expert_soup import feas_models_tiers as tiers  # noqa: E402
from expert_soup.calibrate import CalibrationFolder  # noqa: E402
from expert_soup.feas_defs import FeasibilityError  # noqa: E402
from expert_soup.feas_level0 import distribution, h3_statistics, pair_values  # noqa: E402
from expert_soup.make_plan import MakePlanError  # noqa: E402
from expert_soup.models import get_adapter  # noqa: E402
from expert_soup.models.base import LayerWeights, Routing  # noqa: E402
from expert_soup.stats import LayerStats  # noqa: E402

# ---- Tier 1 -------------------------------------------------------------------------------------------------------


def brute_h3(tensors: dict[str, torch.Tensor], groups: dict[str, tuple[str, ...]]) -> dict[str, dict[str, np.ndarray]]:
    """The statistics of Level 0 from their definitions, in float64 numpy, one pair and one expert at a time."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for column, members in {**groups, "both": tuple(t for m in groups.values() for t in m)}.items():
        flat = np.concatenate([tensors[t].double().reshape(tensors[t].shape[0], -1).numpy() for t in members], axis=1)
        e = flat.shape[0]
        diff = flat - flat.mean(axis=0)
        ratio = np.linalg.norm(diff, axis=1) / np.linalg.norm(flat, axis=1)
        agree = np.ones((e, e))
        cosine = np.ones((e, e))
        for i in range(e):
            for j in range(e):
                if i != j:
                    agree[i, j] = float((np.sign(diff[i]) == np.sign(diff[j])).mean())
                    cosine[i, j] = float(flat[i] @ flat[j] / np.linalg.norm(flat[i]) / np.linalg.norm(flat[j]))
        out[column] = {
            "ratio": ratio,
            "agreement": pair_values(agree),
            "cosine": pair_values(cosine),
            "mean_ratio": np.array([np.linalg.norm(flat.mean(axis=0)) / np.linalg.norm(flat, axis=1).mean()]),
        }
    return out


def test_tier_1_record_equals_the_definitions_for_every_column(folder, kind):
    adapter = get_adapter(kind, folder)
    lw = adapter.layer(adapter.layers[1])
    record = tiers.tier1_record(adapter, lw, chunk_entries=1000)
    brute = brute_h3(lw.experts, {k: tuple(v) for k, v in adapter.tier1_groups.items()})
    assert set(record["raw"]["ratio"]) == {*adapter.tier1_groups, "both"}
    for column, values in brute.items():
        for name, key in (("ratio", "ratio"), ("agreement", "agreement"), ("cosine", "cosine")):
            want = distribution(values[key])
            for stat, number in want.items():
                assert record["raw"][name][column][stat] == pytest.approx(number, rel=1e-4, abs=1e-5), (
                    column,
                    name,
                    stat,
                )
        assert record["raw"]["mean_expert"][column]["ratio"] == pytest.approx(float(values["mean_ratio"][0]), rel=1e-4)
    assert record["experts"] == EXPERTS and record["pairs"] == EXPERTS * (EXPERTS - 1) // 2


def test_the_chunk_size_changes_no_value_beyond_float_rounding(folder, kind):
    adapter = get_adapter(kind, folder)
    lw = adapter.layer(adapter.layers[0])
    small, large = (
        tiers.tier1_record(adapter, lw, chunk_entries=997),
        tiers.tier1_record(adapter, lw, chunk_entries=10**7),
    )
    for column in small["raw"]["ratio"]:
        for stat, value in small["raw"]["ratio"][column].items():
            assert value == pytest.approx(large["raw"]["ratio"][column][stat], rel=1e-6)


def test_gemma_columns_are_the_columns_of_the_fused_vendor_tensor(folder, kind):
    if kind != "gemma4":
        pytest.skip("Gemma 4 stores the gate and the up projection apart; Nemotron has no gate projection")
    adapter = get_adapter("gemma4", folder)
    lw = adapter.layer(adapter.layers[0])
    fused = h3_statistics(torch.cat([lw.experts["gate_proj"], lw.experts["up_proj"]], dim=1), lw.experts["down_proj"])
    got = tiers.tier1_record(adapter, lw)["raw"]
    for column in ("gate_up", "down", "both"):
        assert got["ratio"][column] == distribution(fused.ratio[column]) or all(
            got["ratio"][column][k] == pytest.approx(v, rel=1e-6) for k, v in distribution(fused.ratio[column]).items()
        )
        for k, v in distribution(pair_values(fused.agreement[column])).items():
            assert got["agreement"][column][k] == pytest.approx(v, rel=1e-6)


def test_an_expert_of_all_zero_weights_is_refused_with_its_layer_and_tensor(folder, kind):
    adapter = get_adapter(kind, folder)
    lw = adapter.layer(adapter.layers[0])
    name = adapter.tier1_groups[next(iter(adapter.tier1_groups))][0]
    experts = {k: v.clone() for k, v in lw.experts.items()}
    experts[name][3] = 0
    bad = LayerWeights(lw.layer, lw.router, lw.bias, experts, lw.extras)
    with pytest.raises(FeasibilityError, match=rf"layer {lw.layer}: expert 3 has all-zero weights in {name}"):
        tiers.tier1_record(adapter, bad)


def test_the_tier_1_text_names_the_columns_the_definitions_and_the_rows(world, folder, kind):
    doc = tiers.run_tier1(kind, folder, world, "tiny/repo")
    text = (world / "tier1.md").read_text()
    adapter = get_adapter(kind, folder)
    for column in adapter.tier1_groups:
        assert f"difference ratio {column}" in text and f"sign agreement {column}" in text
    assert "weight cosine both" in text and "mean-expert ratio both" in text
    assert "Difference ratio (A0.9 a)" in text and "Columns of this model" in text
    assert "all 3 layers" in text and "smallest over layers" in text
    assert "weight-matched alignment" not in text.split("## Definitions")[1].split("## Raw weights")[0].replace(
        "the weight-matched alignment of Level 0 is not computed", ""
    )
    assert doc["meta"]["columns"] == {c: list(t) for c, t in adapter.tier1_groups.items()}


def test_tier_1_is_deterministic_and_a_different_file_is_refused(world, folder, kind):
    tiers.run_tier1(kind, folder, world, "tiny/repo")
    first = (world / "tier1.json").read_bytes(), (world / "tier1.md").read_bytes()
    tiers.run_tier1(kind, folder, world, "tiny/repo")
    assert (world / "tier1.json").read_bytes() == first[0] and (world / "tier1.md").read_bytes() == first[1]
    with pytest.raises(FeasibilityError, match="exists and differs"):
        tiers.run_tier1(kind, folder, world, "other/repo")
    for name in ("tier1.json", "tier1.md"):
        (world / name).unlink()


def test_no_tier_runs_without_a_passed_parity_file(calibrated, folder, kind, tmp_path):
    out = tmp_path / "model"
    shutil.copytree(calibrated, out / "calibration")
    with pytest.raises(fm.ModelsError, match="run `parity` first"):
        tiers.run_tier1(kind, folder, out, "tiny/repo")
    with pytest.raises(fm.ModelsError, match="run `parity` first"):
        tiers.run_tier2(kind, folder, out, "tiny/repo")
    assert not (out / "tier1.json").exists() and not (out / "tier2.json").exists()


# ---- Tier 2 (b) by hand -------------------------------------------------------------------------------------------


def hand_stats() -> LayerStats:
    """8 experts, hidden size 2. Selection counts 10 9 8 7 6 5 4 3, gate sums 1 to 8 over 10, and REAP scores
    3 8 1 7 2 6 4 5: the best experts by REAP are 1, 3, 5, 7, 6, 0, 4, 2, not the most selected."""
    stats = LayerStats(8, 2)
    counts = torch.tensor([10, 9, 8, 7, 6, 5, 4, 3])
    stats.coselect_counts = torch.diag(counts.long())
    stats.gate_sums = torch.tensor([1.0, 2, 3, 4, 5, 6, 7, 8], dtype=torch.float64) / 10
    stats.gate_norm_sums = counts.double() * torch.tensor([3.0, 8, 1, 7, 2, 6, 4, 5], dtype=torch.float64)
    stats.total_tokens = 12
    return stats


class StubAdapter:
    """Linear scores on the rows, gates equal to the softmax over the top-k: enough for `new_row_shares`."""

    top_k = 2

    def scores_for_rows(self, hidden, lw, rows, bias):
        return hidden @ rows.T + (0 if bias is None else bias)

    def route(self, hidden, lw):
        scores = hidden @ lw.router.T
        values, index = torch.topk(scores, self.top_k, dim=-1)
        return Routing(index, torch.softmax(values, dim=-1), scores)


def test_the_removed_shares_by_hand():
    stats = hand_stats()
    # probe tokens select (0, 7), (6, 7), (1, 2), (5, 3) with gates 0.6 0.4 each
    index = torch.tensor([[0, 7], [6, 7], [1, 2], [5, 3]])
    gates = torch.tensor([[0.6, 0.4]] * 4)
    routing = Routing(index, gates, torch.zeros(4, 8))
    record = tiers.removal_record(StubAdapter(), stats, routing, {25: 6, 50: 4, 75: 2})
    # REAP keeps 1 3 5 7 6 0 4 2 in that order: at 50% the kept are 1 3 5 7 and the removed 0 2 4 6
    r50 = record["50"]
    assert r50["experts_kept"] == 4 and r50["experts_removed"] == 4
    assert r50["shares"]["gate_calibration"] == pytest.approx((0.1 + 0.3 + 0.5 + 0.7) / 3.6)
    assert r50["shares"]["selection_calibration"] == pytest.approx((10 + 8 + 6 + 4) / 52)
    # on the probe: the removed 0 2 4 6 are hit by (0, 7) -> expert 0, (6, 7) -> 6, (1, 2) -> 2, (5, 3) -> none
    assert r50["shares"]["selection_probe"] == pytest.approx(3 / 8)
    assert r50["shares"]["gate_probe"] == pytest.approx((0.6 + 0.6 + 0.4) / 4.0)
    # 25%: removed 2 and 4; 75%: removed 0 2 4 5 6 7
    assert record["25"]["experts_removed"] == 2 and record["75"]["experts_removed"] == 6
    assert record["25"]["shares"]["gate_calibration"] == pytest.approx((0.3 + 0.5) / 3.6)
    assert record["25"]["shares"]["selection_calibration"] == pytest.approx((8 + 6) / 52)
    assert record["75"]["shares"]["gate_calibration"] == pytest.approx((0.1 + 0.3 + 0.5 + 0.6 + 0.7 + 0.8) / 3.6)
    assert record["75"]["shares"]["selection_calibration"] == pytest.approx((10 + 8 + 6 + 5 + 4 + 3) / 52)
    assert [record[r]["never_selected_removed"] for r in ("25", "50", "75")] == [0, 0, 0]


def test_the_never_selected_experts_the_kept_set_removes_are_counted_by_hand():
    stats = hand_stats()
    stats.coselect_counts[2, 2] = 0  # expert 2 (REAP last) and expert 5 (kept at 50%, removed at 75%) never selected
    stats.coselect_counts[5, 5] = 0
    stats.gate_norm_sums[5] = 0
    routing = Routing(torch.tensor([[0, 1]]), torch.tensor([[0.5, 0.5]]), torch.zeros(1, 8))
    record = tiers.removal_record(StubAdapter(), stats, routing, {25: 6, 50: 4, 75: 2})
    assert tiers.never_selected(stats) == [2, 5]
    # REAP scores now 3 8 0 7 2 0 4 5: the last two are 2 and 5, so they are removed at 25% only if kept N is 6
    assert [record[r]["never_selected_removed"] for r in ("25", "50", "75")] == [2, 2, 2]


def test_the_rates_are_whole_numbers_of_experts():
    assert tiers.n_keep_by_rate(128) == {25: 96, 50: 64, 75: 32}
    with pytest.raises(MakePlanError, match="not a whole number of experts"):
        tiers.n_keep_by_rate(130)


# ---- Tier 2 (c) by hand -------------------------------------------------------------------------------------------


def test_a_soup_row_is_the_weighted_mean_direction_with_the_weighted_mean_norm_and_the_weighted_mean_bias():
    router = torch.tensor([[3.0, 0.0], [0.0, 1.0], [1.0, 1.0], [5.0, 5.0]])
    lw = LayerWeights(4, router, torch.tensor([0.1, 0.5, 0.0, 0.0]), {})
    counts = torch.tensor([3, 1, 2, 2])
    rows, bias, with_row = tiers.soup_rows(lw, counts, [[0, 1]])
    mean = torch.tensor([0.75 * 3.0, 0.25 * 1.0])  # weights 3/4 and 1/4
    norm = 0.75 * 3.0 + 0.25 * 1.0  # weighted mean of the norms 3 and 1
    np.testing.assert_allclose(rows[0].numpy(), (mean / mean.norm() * norm).numpy(), rtol=1e-6)
    np.testing.assert_allclose(bias.numpy(), [0.75 * 0.1 + 0.25 * 0.5], rtol=1e-6)
    assert with_row == [0]
    no_bias = LayerWeights(4, router, None, {})
    assert tiers.soup_rows(no_bias, counts, [[0, 1]])[1] is None


def test_a_group_that_no_calibration_token_selected_gets_no_row_and_the_others_keep_theirs():
    """A0.29: a group whose members have zero selections gets no new row; the group after it still gets its own."""
    lw = LayerWeights(6, torch.eye(4) + 1.0, torch.tensor([0.5, 0.5, 0.2, 0.9]), {})
    rows, bias, with_row = tiers.soup_rows(lw, torch.tensor([2, 1, 0, 0]), [[0, 1], [2, 3]])
    assert with_row == [0] and rows.shape == (1, 4) and bias.shape == (1,)
    rows, bias, with_row = tiers.soup_rows(lw, torch.tensor([0, 0, 0, 4]), [[0, 1], [2, 3]])
    assert with_row == [1] and np.isclose(float(bias[0]), 0.9)  # the group of 2 and 3 is weighted by 0 and 4
    rows, bias, with_row = tiers.soup_rows(lw, torch.zeros(4, dtype=torch.long), [[0, 1], [2, 3]])
    assert with_row == [] and rows.shape == (0, 4) and bias.shape == (0,)


def test_a_weighted_mean_row_of_zero_has_no_direction_and_stops_with_its_layer_and_group():
    lw = LayerWeights(7, torch.tensor([[1.0, 0.0], [-1.0, 0.0]]), None, {})
    with pytest.raises(FeasibilityError, match="layer 7, group 0: the weighted mean router row is the zero vector"):
        tiers.soup_rows(lw, torch.tensor([1, 1]), [[0, 1]])


def test_the_share_of_a_new_row_and_of_its_members_by_hand():
    # 4 experts in 2 dimensions. Kept experts 0 and 1 are the axes; the removed pair (2, 3) is (1, 1) and (1, 1.4) so
    # that the soup row points along (1, 1.2) with norm 1.7 (weights 1 and 1: norms 1.414 and 1.72: mean 1.567).
    router = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 1.4]])
    lw = LayerWeights(0, router, None, {})
    probe = torch.tensor([[1.0, 0.1], [0.1, 1.0], [1.0, 1.0], [2.0, 2.0], [3.0, -1.0]])  # the last: the row is second
    shares = tiers.new_row_shares(StubAdapter(), lw, probe, torch.tensor([5, 5, 1, 1]), [0, 1], [[2, 3]])
    row = router[2:].norm(dim=1).mean() * (router[2:].mean(dim=0) / router[2:].mean(dim=0).norm())
    scores = probe @ torch.cat([router[:2], row[None]]).T
    expected = (torch.topk(scores, 2, dim=-1).indices == 2).any(dim=-1).float().mean()
    assert shares[0]["share_new"] == pytest.approx(float(expected))
    full = torch.topk(probe @ router.T, 2, dim=-1).indices
    members = ((full == 2) | (full == 3)).any(dim=-1).float().mean()
    assert shares[0]["share_members"] == pytest.approx(float(members))
    assert shares[0]["members"] == 2 and 0 <= shares[0]["share_new"] <= 1


def test_the_bias_of_a_new_row_moves_the_share():
    router = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.3, 0.3], [0.3, 0.3]])
    probe = torch.tensor([[1.0, 0.2], [0.2, 1.0], [0.5, 0.5]])
    counts = torch.tensor([5, 5, 1, 1])

    class Biased(StubAdapter):
        pass

    without = tiers.new_row_shares(
        Biased(), LayerWeights(0, router, torch.zeros(4), {}), probe, counts, [0, 1], [[2, 3]]
    )
    high = tiers.new_row_shares(
        Biased(), LayerWeights(0, router, torch.tensor([0.0, 0.0, 5.0, 5.0]), {}), probe, counts, [0, 1], [[2, 3]]
    )
    assert (
        without[0]["share_new"] < 1.0 and high[0]["share_new"] == 1.0
    )  # a high enough bias puts the row in every top-k


def test_a_group_with_no_row_counts_as_a_share_of_zero_and_keeps_its_members_share():
    """A0.29 by hand: experts 2 and 3 are one group each; expert 3 was never selected, so its group has no row."""
    router = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]])
    lw = LayerWeights(0, router, None, {})
    probe = torch.tensor([[1.0, 0.2], [0.2, 1.0], [-1.0, -1.0], [-2.0, -1.5]])  # the last two tokens like expert 3
    shares = tiers.new_row_shares(StubAdapter(), lw, probe, torch.tensor([5, 5, 3, 0]), [0, 1], [[2], [3]])
    assert shares[1]["no_row"] is True and shares[0]["no_row"] is False
    assert shares[1]["share_new"] == 0.0 and shares[1]["members"] == 1
    full = torch.topk(probe @ router.T, 2, dim=-1).indices
    assert shares[1]["share_members"] == pytest.approx(float((full == 3).any(dim=-1).float().mean()))
    assert shares[1]["share_members"] > 0  # on the probe tokens the full model does select it
    assert shares[1]["mean_rank_among_kept"] is None and shares[1]["max_margin_over_kth_kept"] is None
    # the row of the other group is ranked among the kept rows and its own row only
    row = router[2]
    scores = probe @ torch.cat([router[:2], row[None]]).T
    expected = (torch.topk(scores, 2, dim=-1).indices == 2).any(dim=-1).float().mean()
    assert shares[0]["share_new"] == pytest.approx(float(expected))


def test_the_kept_rows_must_be_at_least_as_many_as_the_slots_of_a_token():
    lw = LayerWeights(3, torch.eye(4), None, {})
    with pytest.raises(FeasibilityError, match="layer 3: 1 kept rows, fewer than the 2 experts a token selects"):
        tiers.new_row_shares(StubAdapter(), lw, torch.ones(2, 4), torch.ones(4, dtype=torch.long), [0], [[1, 2, 3]])


def test_kept_experts_and_groups_must_partition_the_layer():
    lw = LayerWeights(2, torch.eye(4), None, {})
    with pytest.raises(FeasibilityError, match="layer 2: the kept experts and the groups must partition the 4 experts"):
        tiers.new_row_shares(StubAdapter(), lw, torch.ones(3, 4), torch.ones(4, dtype=torch.long), [0, 1], [[1, 2]])


# ---- Tier 2 on the tiny models ------------------------------------------------------------------------------------


def brute_outputs(kind: str, lw: LayerWeights, x: torch.Tensor) -> torch.Tensor:
    """Every expert on every token, one at a time in float64, from the formulas of the model code."""
    x = x.double()
    e = lw.num_experts
    out = torch.zeros(e, x.shape[0], x.shape[1], dtype=torch.float64)
    for i in range(e):
        for t in range(x.shape[0]):
            if kind == "gemma4":
                g, u, d = (lw.experts[k][i].double() for k in ("gate_proj", "up_proj", "down_proj"))
                a = g @ x[t]
                gelu = 0.5 * a * (1 + torch.tanh(math.sqrt(2 / math.pi) * (a + 0.044715 * a**3)))
                out[i, t] = d @ (gelu * (u @ x[t]))
            else:
                a = lw.experts["fc1"][i].double() @ x[t]
                out[i, t] = lw.experts["fc2"][i].double() @ (torch.clamp(a, min=0) ** 2)
    return out


def test_the_pairs_of_a_layer_equal_a_brute_force_run_of_the_definitions(world, folder, kind):
    adapter = get_adapter(kind, folder)
    run = CalibrationFolder(world / "calibration", draw=1)
    layer = adapter.layers[1]
    lw, probe, stats = adapter.layer(layer), run.probe(layer).float(), run.layer_stats(layer)
    pairs, record = tiers.tier2_layer(adapter, lw, probe, stats, min_coselected=2)
    ref = adapter.reference(probe, lw)  # the slow gate rule: which experts each probe token selects
    x2 = adapter.expert_input(probe, lw)
    out = brute_outputs(kind, lw, x2)
    unit = out / out.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    selected = torch.zeros(16, EXPERTS, dtype=torch.bool).scatter_(1, ref.index, True)
    first, second = np.triu_indices(EXPERTS, 1)
    for k in range(len(first)):
        i, j = int(first[k]), int(second[k])
        cos = (unit[i] * unit[j]).sum(dim=-1)  # per token
        both = selected[:, i] & selected[:, j]
        assert pairs.cosine[k] == pytest.approx(float(cos.mean()), abs=2e-6)
        assert pairs.probe_tokens[k] == int(both.sum())
        if both.any():
            assert pairs.cosine_coselected[k] == pytest.approx(float(cos[both].mean()), abs=2e-6)
        else:
            assert np.isnan(pairs.cosine_coselected[k])
    assert pairs.eligible.tolist() == (pairs.probe_tokens >= 2).tolist()
    assert record["tokens"] == {"probe": 16, "calibration": int(stats.total_tokens)}


def test_the_record_of_a_layer_holds_the_rates_the_arms_and_the_shares_of_the_amendment(world, folder, kind):
    adapter = get_adapter(kind, folder)
    run = CalibrationFolder(world / "calibration", draw=1)
    layer = adapter.layers[0]
    _, record = tiers.tier2_layer(adapter, adapter.layer(layer), run.probe(layer).float(), run.layer_stats(layer))
    assert set(record["removal"]) == {"25", "50", "75"}
    assert [record["removal"][r]["experts_removed"] for r in ("25", "50", "75")] == [4, 8, 12]
    for rate in record["removal"].values():
        assert set(rate["shares"]) == {"gate_calibration", "selection_calibration", "gate_probe", "selection_probe"}
        assert all(0 <= v <= 1 for v in rate["shares"].values())
    assert set(record["rows"]) == {"S1-avg", "S4-avg"}
    assert len(record["rows"]["S1-avg"]) == 1 and len(record["rows"]["S4-avg"]) == 4
    assert record["rows"]["S1-avg"][0]["members"] == 9  # 16 experts, 50%: 7 kept by REAP and 1 soup of the 9 removed
    assert sum(g["members"] for g in record["rows"]["S4-avg"]) == 12  # 4 kept by REAP and 4 soups of the 12 removed


class ZeroedCounts:
    """The statistics of a layer with the selection counts of some experts set to zero. The REAP scores are those of
    the run, so the kept set and the groups do not move."""

    def __init__(self, stats, zeroed):
        self._stats, self._zeroed = stats, list(zeroed)

    def __getattr__(self, name):
        return getattr(self._stats, name)

    def counts(self):
        counts = self._stats.counts().clone()
        counts[self._zeroed] = 0
        return counts


def s4_groups(adapter, lw, probe, stats):
    """The groups of S4-avg at 50% removed in a layer, from the tool's own functions."""
    from expert_soup.select import plan_layer
    from expert_soup.stats import probe_similarity_from_outputs

    x = adapter.expert_input(probe, lw)
    sim = probe_similarity_from_outputs(lambda c: adapter.expert_outputs(c, lw), x, lw.num_experts)
    plan = plan_layer(
        "S4-avg",
        lw.layer,
        lw.num_experts,
        EXPERTS // 2,
        counts=stats.counts(),
        reap=stats.reap_scores(),
        similarity=sim,
    )
    return plan.groups


def layer_with_a_group_never_selected(world, folder, kind):
    adapter = get_adapter(kind, folder)
    run = CalibrationFolder(world / "calibration", draw=1)
    layer = adapter.layers[1]
    lw, probe, stats = adapter.layer(layer), run.probe(layer).float(), run.layer_stats(layer)
    groups = s4_groups(adapter, lw, probe, stats)
    return adapter, lw, probe, stats, groups, ZeroedCounts(stats, groups[2])


def test_a_group_never_selected_gets_no_row_in_the_record_and_nothing_else_of_the_layer_changes(world, folder, kind):
    adapter, lw, probe, stats, groups, zeroed = layer_with_a_group_never_selected(world, folder, kind)
    _, normal = tiers.tier2_layer(adapter, lw, probe, stats)
    _, record = tiers.tier2_layer(adapter, lw, probe, zeroed)
    s4 = record["rows"]["S4-avg"]
    assert [g["no_row"] for g in s4] == [False, False, True, False]
    assert s4[2]["share_new"] == 0.0 and s4[2]["members"] == len(groups[2])
    assert 0 <= s4[2]["share_members"] <= 1
    assert record["never_selected"]["experts"] == sorted(int(e) for e in groups[2])
    assert record["never_selected"]["count"] == len(groups[2])
    assert all(g["no_row"] is False for g in normal["rows"]["S4-avg"]) and normal["never_selected"]["count"] == 0
    # the REAP scores are those of the run, so the rates and their kept sets are the same
    assert set(record["removal"]) == {"25", "50", "75"}


def test_the_never_selected_experts_are_counted_in_the_removed_set_of_each_rate(world, folder, kind):
    adapter, lw, probe, stats, _, zeroed = layer_with_a_group_never_selected(world, folder, kind)
    _, record = tiers.tier2_layer(adapter, lw, probe, zeroed)
    never = set(record["never_selected"]["experts"])
    reap = stats.reap_scores()
    for rate, n_keep in tiers.n_keep_by_rate(lw.num_experts).items():
        from expert_soup.select import kept_by_reap

        removed = set(range(lw.num_experts)) - set(kept_by_reap(reap, n_keep))
        assert record["removal"][str(rate)]["never_selected_removed"] == len(never & removed)


def test_the_document_reports_the_layers_the_groups_and_the_experts_without_a_row(
    world, folder, kind, monkeypatch, tmp_path
):
    adapter, lw, _, _, groups, _ = layer_with_a_group_never_selected(world, folder, kind)
    out = tmp_path / "model"
    shutil.copytree(world, out)
    real = CalibrationFolder.layer_stats
    monkeypatch.setattr(
        CalibrationFolder, "layer_stats",
        lambda self, layer: ZeroedCounts(real(self, layer), groups[2]) if layer == lw.layer else real(self, layer),
    )  # fmt: skip
    doc = tiers.run_tier2(kind, folder, out, "tiny/repo", min_coselected=2)
    report = doc["no_row"]
    assert report["rate_percent"] == 50 and report["arms"]["S1-avg"] == {
        "layers": [],
        "groups": 0,
        "experts": 0,
        "detail": [],
    }
    s4 = report["arms"]["S4-avg"]
    assert s4["layers"] == [lw.layer] and s4["groups"] == 1 and s4["experts"] == len(groups[2])
    assert s4["detail"] == [{"layer": lw.layer, "group": 2, "members": sorted(int(e) for e in groups[2])}]
    never = doc["never_selected"]
    run = CalibrationFolder(out / "calibration", draw=1)
    expected = {
        layer: set((real(run, layer).counts() == 0).nonzero().flatten().tolist())
        | (set(groups[2]) if layer == lw.layer else set())
        for layer in adapter.layers
    }
    assert {int(k): v["experts"] for k, v in never["per_layer"].items()} == {k: sorted(v) for k, v in expected.items()}
    assert never["total"] == sum(len(v) for v in expected.values())
    assert never["layers_with_any"] == sum(1 for v in expected.values() if v) and set(never["removed_by_rate"]) == {
        "25",
        "50",
        "75",
    }
    text = (out / "tier2.md").read_text()
    assert f"S4-avg, layer {lw.layer}, group 2: no row: members never selected ({len(groups[2])} members)" in text
    assert "Experts never selected on the calibration run" in text


def test_a_run_with_no_group_without_a_row_says_so(world, folder, kind, tmp_path):
    out = tmp_path / "model"
    shutil.copytree(world, out)
    doc = tiers.run_tier2(kind, folder, out, "tiny/repo", min_coselected=2)
    assert all(a["groups"] == 0 and a["layers"] == [] for a in doc["no_row"]["arms"].values())
    assert "no group without a row" in (out / "tier2.md").read_text()


def test_the_shares_grow_with_the_rate(world, folder, kind):
    adapter = get_adapter(kind, folder)
    run = CalibrationFolder(world / "calibration", draw=1)
    layer = adapter.layers[2]
    _, record = tiers.tier2_layer(adapter, adapter.layer(layer), run.probe(layer).float(), run.layer_stats(layer))
    for key in ("selection_calibration", "gate_calibration", "selection_probe", "gate_probe"):
        values = [record["removal"][r]["shares"][key] for r in ("25", "50", "75")]
        assert values == sorted(values) and values[0] < values[-1]


def test_tier_2_writes_the_json_and_the_text_and_the_counts_agree_with_the_pairs(world, folder, kind):
    doc = tiers.run_tier2(kind, folder, world, "tiny/repo")
    pooled = doc["pairs"]["pooled"]
    assert pooled["pairs"] == 3 * 120 and pooled["layers"] == 3
    assert pooled["shares"]["all"]["ge_0.1"] == pytest.approx(pooled["all"]["ge_0.1"] / pooled["pairs"])
    eligible = pooled["coselected"]["eligible_pairs"]
    if eligible:
        assert pooled["shares"]["coselected_of_eligible_pairs"]["ge_0.2"] == pytest.approx(
            pooled["coselected"]["ge_0.2"] / eligible
        )
    assert doc["meta"]["calibration"]["prompts"] == 9 and doc["meta"]["inputs"]["parity_passed"]
    assert doc["meta"]["settings"]["experts_kept_by_rate"] == {"25": 12, "50": 8, "75": 4}
    text = (world / "tier2.md").read_text()
    for heading in ("(a) Pairs of experts", "(b) Share of the routing", "(c) Selection share of the new router rows"):
        assert heading in text
    assert "S1-avg" in text and "S4-avg" in text and "all rows" in text
    assert json.loads((world / "tier2.json").read_text()) == json.loads(json.dumps(doc))
    assert (world / "tier2.resources.json").is_file()


def test_tier_2_is_deterministic(world, folder, kind, tmp_path):
    tiers.run_tier2(kind, folder, world, "tiny/repo")
    out = tmp_path / "again"
    shutil.copytree(world, out)
    for name in ("tier2.json", "tier2.md", "tier2.resources.json"):
        (out / name).unlink()
    tiers.run_tier2(kind, folder, out, "tiny/repo")
    assert (out / "tier2.json").read_bytes() == (world / "tier2.json").read_bytes()
    assert (out / "tier2.md").read_bytes() == (world / "tier2.md").read_bytes()


def test_tier_2_stops_on_a_calibration_that_does_not_fit_the_model(world, folder, kind, tmp_path):
    other = "nemotron" if kind == "gemma4" else "gemma4"
    other_folder = tmp_path / "other"
    from models_support import build_tiny

    build_tiny(other, other_folder, quantize=False, dtype="float32")
    with pytest.raises(fm.ModelsError, match="made for another model or another snapshot"):
        tiers.run_tier2(other, other_folder, world, "tiny/repo")


def test_the_share_of_the_members_is_read_in_the_full_model_and_not_in_the_model_with_the_new_row():
    router = torch.tensor([[0.0, 1.0], [0.0, -1.0], [1.0, 0.0], [-1.0, 0.0]])
    lw = LayerWeights(0, router, None, {})
    probe = torch.tensor([[-5.0, 0.0], [5.0, 0.0], [0.5, 3.0], [-0.5, -3.0]])
    shares = tiers.new_row_shares(StubAdapter(), lw, probe, torch.tensor([5, 5, 3, 1]), [0, 1], [[2, 3]])
    # the soup row is (1, 0): it is in the top-2 of the last three tokens and not of the first; the members are in the
    # top-2 of the full model on every token
    assert shares[0]["share_new"] == pytest.approx(0.75)
    assert shares[0]["share_members"] == pytest.approx(1.0)


def test_h3_refuses_a_group_that_names_a_tensor_the_layer_does_not_have_and_a_group_called_both():
    from expert_soup.feas_level0 import h3_from_tensors

    tensors = {"a": torch.randn(3, 4), "b": torch.randn(3, 4)}
    with pytest.raises(FeasibilityError, match="layer 4: the group names a tensor 'c' that is not in the layer"):
        h3_from_tensors(tensors, {"x": ("a", "c")}, where="layer 4")
    with pytest.raises(FeasibilityError, match="`both` is a column of the result"):
        h3_from_tensors(tensors, {"both": ("a",), "y": ("b",)})


def test_the_similarity_refuses_an_outputs_function_that_gives_the_wrong_number_of_experts():
    from expert_soup.stats import probe_similarity_from_outputs

    with pytest.raises(ValueError, match="outputs_of gave 3 experts, expected 4"):
        probe_similarity_from_outputs(lambda x: torch.ones(3, x.shape[0], 2), torch.ones(5, 2), 4)
