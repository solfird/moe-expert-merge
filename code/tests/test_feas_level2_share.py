"""The selection share of new router rows and of removed experts on the probe (A0.24), against a slow reference.

Synthetic tensors only, no model, no network. The fast code is checked against explicit loops written here from the
definitions (softmax over the rows, the 8 best, gates divided by their sum), and against cases computed by hand.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from expert_soup import feas_level2_share as share
from expert_soup.build import soup_router_row

# ---- the slow reference ----------------------------------------------------------------------------------------


def slow_top_k(logits: list[float], k: int) -> list[tuple[int, float]]:
    """(row, gate) of the k best rows of one token: softmax over all rows, then the k values divided by their sum."""
    top = max(logits)
    probs = [math.exp(v - top) for v in logits]
    total = sum(probs)
    probs = [p / total for p in probs]
    best = sorted(range(len(probs)), key=lambda i: (-probs[i], i))[:k]
    norm = sum(probs[i] for i in best)
    return [(i, probs[i] / norm) for i in best]


def slow_logits(probe: torch.Tensor, rows: torch.Tensor) -> list[list[float]]:
    return [[sum(float(x) * float(r) for x, r in zip(tok, row, strict=True)) for row in rows] for tok in probe]


def slow_stock(router, probe, counts, kept, groups, k):
    rows = [router[e] for e in kept]
    for g in groups:
        rows.append(soup_router_row(router[list(g)], counts[list(g)]))
    rows_t = torch.stack(rows)
    all_logits = slow_logits(probe, rows_t)
    full_logits = slow_logits(probe, router)
    out = []
    for j, g in enumerate(groups):
        new = len(kept) + j
        sel = gate = 0.0
        ranks, margin = [], -1e9
        member_sel = member_gate = member_slots = 0.0
        for t, logits in enumerate(all_logits):
            top = slow_top_k(logits, k)
            for row, gt in top:
                if row == new:
                    sel += 1
                    gate += gt
            kept_logits = logits[: len(kept)]
            ranks.append(1 + sum(1 for v in kept_logits if v > logits[new]))
            eighth = sorted(kept_logits, reverse=True)[k - 1]
            margin = max(margin, logits[new] - eighth)
            full_top = slow_top_k(full_logits[t], k)
            hit = [gt for row, gt in full_top if row in g]
            member_sel += 1 if hit else 0
            member_gate += sum(hit)
            member_slots += len(hit)
        n = len(all_logits)
        out.append(
            {
                "members": len(g), "share_new": sel / n, "gate_new": gate / n, "mean_rank_among_kept": sum(ranks) / n,
                "max_margin_over_8th_kept": margin, "share_members": member_sel / n, "gate_members": member_gate / n,
                "slots_members": member_slots / n,
            }
        )  # fmt: skip
    return out


def synthetic(seed: int, experts: int = 12, hidden: int = 5, tokens: int = 30):
    g = torch.Generator().manual_seed(seed)
    router = torch.randn(experts, hidden, generator=g)
    probe = torch.randn(tokens, hidden, generator=g)
    counts = torch.randint(0, 9, (experts,), generator=g).float() + 1
    return router, probe, counts


# ---- top-k gates and member statistics -------------------------------------------------------------------------


def test_top_k_gates_are_the_softmax_of_all_rows_divided_by_the_sum_of_the_best():
    logits = torch.tensor([[0.0, 1.0, 2.0, -1.0]])
    index, gates = share.top_k_gates(logits, 2)
    assert sorted(index[0].tolist()) == [1, 2]
    p = torch.softmax(logits, dim=-1)[0]
    want = {1: float(p[1] / (p[1] + p[2])), 2: float(p[2] / (p[1] + p[2]))}
    for i, g in zip(index[0].tolist(), gates[0].tolist(), strict=True):
        assert g == pytest.approx(want[i], abs=1e-6)
    assert float(gates.sum()) == pytest.approx(1.0, abs=1e-6)


def test_member_stats_by_hand():
    index = torch.tensor([[0, 1], [2, 3], [4, 5], [1, 4]])
    gates = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3], [0.1, 0.9]])
    stats = share.member_stats(index, gates, [1, 4])
    # tokens: 0 has member 1 (gate 0.4); 1 none; 2 has member 4 (0.7); 3 has both (1.0): share 3 of 4
    assert stats["share"] == pytest.approx(3 / 4)
    assert stats["gate"] == pytest.approx((0.4 + 0.0 + 0.7 + 1.0) / 4)
    assert stats["slots"] == pytest.approx((1 + 0 + 1 + 2) / 4)


# ---- stock-format new rows: hand case and slow reference --------------------------------------------------------


def test_a_new_row_that_points_where_its_members_pointed_is_selected_and_gets_their_gate_by_hand():
    # kept rows 0..3 give logits 0, 0, 1, -1 on the token (1, 0); members 4 and 5 are both (3, 0): the new row is (3, 0)
    router = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0], [3.0, 0.0], [3.0, 0.0]])
    probe = torch.tensor([[1.0, 0.0]] * 4)
    counts = torch.ones(6)
    (g,) = share.stock_row_share(router, probe, counts, kept=[0, 1, 2, 3], groups=[[4, 5]], top_k=2)
    e = math.e
    assert g["share_new"] == 1.0
    assert g["gate_new"] == pytest.approx(e**3 / (e**3 + e), abs=1e-6)
    # the full model: rows 4 and 5 are the two best, each gate 0.5, together 1
    assert g["share_members"] == 1.0 and g["gate_members"] == pytest.approx(1.0, abs=1e-6)
    assert g["slots_members"] == 2.0
    assert g["mean_rank_among_kept"] == 1.0 and g["members"] == 2
    assert g["max_margin_over_8th_kept"] == pytest.approx(3.0 - 0.0)  # 2nd best kept logit is 0


def test_a_row_that_is_the_mean_of_orthogonal_rows_is_not_selected():
    router = torch.eye(8)  # rows are unit vectors; the token points at row 0
    probe = torch.tensor([[1.0] + [0.0] * 7] * 5)
    counts = torch.ones(8)
    (g,) = share.stock_row_share(router, probe, counts, kept=[0, 1, 2], groups=[[3, 4, 5, 6, 7]], top_k=1)
    assert g["share_new"] == 0.0 and g["gate_new"] == 0.0
    assert g["mean_rank_among_kept"] == 2.0  # below row 0, level with rows 1 and 2... but not above them
    assert g["max_margin_over_8th_kept"] < 0


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_stock_row_share_equals_the_slow_reference(seed):
    router, probe, counts = synthetic(seed)
    kept, groups = [0, 2, 3, 5, 8, 9, 11], [[1, 4, 6], [7, 10]]
    fast = share.stock_row_share(router, probe, counts, kept, groups, top_k=3)
    slow = slow_stock(router, probe, counts, kept, groups, 3)
    assert len(fast) == len(slow) == 2
    for f, s in zip(fast, slow, strict=True):
        assert f.keys() == s.keys()
        for key in s:
            assert f[key] == pytest.approx(s[key], abs=1e-5), key


def test_stock_row_share_refuses_a_group_nobody_selected():
    router, probe, counts = synthetic(0)
    counts[[4, 6]] = 0
    with pytest.raises(share.ShareError, match=r"group 0.*never selected"):
        share.stock_row_share(router, probe, counts, [0, 2, 3, 5, 8, 9, 11], [[4, 6], [1, 7, 10]], top_k=3)


def test_stock_row_share_refuses_a_plan_that_does_not_partition_the_experts():
    router, probe, counts = synthetic(0)
    with pytest.raises(share.ShareError, match="partition"):
        share.stock_row_share(router, probe, counts, [0, 2, 3], [[1, 4]], top_k=3)


# ---- redirect format: the removed experts and their groups ------------------------------------------------------


def test_redirect_share_by_hand():
    # four rows, token (1, 0): logits 2, 1, 0, 0; k = 2: top-2 are rows 0 and 1, gates e^2/(e^2+e), e/(e^2+e)
    router = torch.tensor([[2.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    probe = torch.tensor([[1.0, 0.0]] * 3)
    out = share.redirect_share(router, probe, removed=[1, 3], groups=[[1], [3]], top_k=2)
    e = math.e
    assert out["groups"][0]["share"] == 1.0
    assert out["groups"][0]["gate"] == pytest.approx(e / (e**2 + e), abs=1e-6)
    assert out["groups"][1]["share"] == 0.0 and out["groups"][1]["gate"] == 0.0
    assert out["all_removed"]["share"] == 1.0 and out["all_removed"]["slots"] == 1.0
    assert out["all_removed"]["gate"] == pytest.approx(e / (e**2 + e), abs=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_redirect_share_equals_the_slow_reference(seed):
    router, probe, _ = synthetic(seed)
    removed, groups = [1, 4, 6, 7, 10], [[1, 4], [6, 7, 10]]
    fast = share.redirect_share(router, probe, removed, groups, top_k=3)
    logits = slow_logits(probe, router)
    n = len(logits)
    for j, group in enumerate([*groups, removed]):
        sel = gate = slots = 0.0
        for row_logits in logits:
            hit = [g for r, g in slow_top_k(row_logits, 3) if r in group]
            sel += bool(hit)
            gate += sum(hit)
            slots += len(hit)
        got = fast["all_removed"] if j == len(groups) else fast["groups"][j]
        assert got["share"] == pytest.approx(sel / n, abs=1e-6)
        assert got["gate"] == pytest.approx(gate / n, abs=1e-6)
        assert got["slots"] == pytest.approx(slots / n, abs=1e-6)


def test_redirect_share_refuses_groups_that_are_not_the_removed_set():
    router, probe, _ = synthetic(0)
    with pytest.raises(share.ShareError, match="removed"):
        share.redirect_share(router, probe, removed=[1, 4], groups=[[1]], top_k=3)


# ---- a whole model: plans, layers, aggregates -------------------------------------------------------------------


def plan_layers(kind: str) -> list[dict]:
    if kind == "stock":
        return [
            {
                "layer": layer,
                "kept": [0, 2, 3, 5, 8, 9, 11],
                "removed": [1, 4, 6, 7, 10],
                "groups": [[1, 4, 6], [7, 10]],
            }
            for layer in (3, 4)
        ]
    return [
        {"layer": layer, "kept": [0, 2, 3, 5, 8, 9, 11], "removed": [1, 4, 6, 7, 10], "groups": [[1, 4], [6, 7, 10]]}
        for layer in (3, 4)
    ]


def inputs_of(layer: int):
    router, probe, counts = synthetic(layer)
    return router, probe, counts


def test_compute_share_lists_every_layer_and_averages_over_them():
    result = share.compute_share(plan_layers("stock"), inputs_of, kind="stock", top_k=3)
    assert [row["layer"] for row in result["layers"]] == [3, 4]
    assert len(result["layers"][0]["groups"]) == 2
    mean = result["mean"]["groups"][0]
    for key in ("share_new", "gate_new", "share_members", "gate_members"):
        want = (result["layers"][0]["groups"][0][key] + result["layers"][1]["groups"][0][key]) / 2
        assert mean[key] == pytest.approx(want, abs=1e-9)
    lo = min(r["groups"][0]["share_new"] for r in result["layers"])
    hi = max(r["groups"][0]["share_new"] for r in result["layers"])
    assert (mean["share_new_min"], mean["share_new_max"]) == (lo, hi)


def test_compute_share_for_the_redirect_format():
    result = share.compute_share(plan_layers("redirect"), inputs_of, kind="redirect", top_k=3)
    assert len(result["layers"][0]["groups"]) == 2 and "all_removed" in result["layers"][0]
    assert result["mean"]["all_removed"]["share"] == pytest.approx(
        sum(r["all_removed"]["share"] for r in result["layers"]) / 2, abs=1e-9
    )
    assert result["mean"]["groups"][1]["share_min"] <= result["mean"]["groups"][1]["share"]


def test_compute_share_refuses_an_unknown_kind():
    with pytest.raises(share.ShareError, match="kind"):
        share.compute_share(plan_layers("stock"), inputs_of, kind="soup", top_k=3)


def test_the_text_and_the_json_are_the_same_bytes_twice(tmp_path: Path):
    stock = share.compute_share(plan_layers("stock"), inputs_of, kind="stock", top_k=3)
    redirect = share.compute_share(plan_layers("redirect"), inputs_of, kind="redirect", top_k=3)
    doc = {"stock": {"S4-avg.r50": stock}, "redirect": {"B-soup4.r50": redirect}}
    assert share.render_text(doc) == share.render_text(json.loads(json.dumps(doc)))
    assert json.dumps(doc, sort_keys=True) == json.dumps(
        {
            "stock": {"S4-avg.r50": share.compute_share(plan_layers("stock"), inputs_of, kind="stock", top_k=3)},
            "redirect": {
                "B-soup4.r50": share.compute_share(plan_layers("redirect"), inputs_of, kind="redirect", top_k=3)
            },
        },
        sort_keys=True,
    )
    text = share.render_text(doc)
    assert "S4-avg.r50" in text and "B-soup4.r50" in text and "layer 3" in text
    assert "—" not in text and "…" not in text


def test_load_plan_reads_the_layers_of_a_plan_file(tmp_path: Path):
    path = tmp_path / "S4-avg.r50.D1.plan.json"
    path.write_text(json.dumps({"format": 1, "layers": plan_layers("stock"), "provenance": {}}))
    layers = share.load_plan(path)
    assert [p["layer"] for p in layers] == [3, 4] and layers[0]["groups"] == [[1, 4, 6], [7, 10]]


def test_load_plan_refuses_a_file_without_layers(tmp_path: Path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"format": 1}))
    with pytest.raises(share.ShareError, match=r"bad\.json.*layers"):
        share.load_plan(path)
    with pytest.raises(share.ShareError, match="not found"):
        share.load_plan(tmp_path / "missing.json")


def test_the_margin_is_aggregated_by_the_largest_value_over_the_layers_not_the_mean():
    def inputs(layer: int):
        router, probe, counts = synthetic(layer, tokens=40)
        return router, probe * (1.0 if layer == 3 else 2.0), counts

    result = share.compute_share(plan_layers("stock"), inputs, kind="stock", top_k=3)
    margins = [row["groups"][0]["max_margin_over_8th_kept"] for row in result["layers"]]
    assert margins[0] != margins[1]
    assert result["mean"]["groups"][0]["max_margin_over_8th_kept"] == max(margins)
