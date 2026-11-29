"""Tiers 1 and 2 of amendment A0.28 on a model with an adapter (Gemma 4, Nemotron 3.5 Lightning).

Tier 1, weights only. The Level 0 measures of the raw weights of every MoE layer, over all pairs of experts: the
difference of an expert from the mean expert against the expert, the sign agreement between two differences, the cosine
between experts, the size of the mean expert against its members. Same code as Level 0 (`feas_level0.h3_from_tensors`).
The columns are those of the adapter (`gate_up`, `down`, `both` for Gemma 4; `fc1`, `fc2`, `both` for Nemotron).
A0.28 names these four measures and no alignment, so the weight-matched alignment of Level 0 is not computed.

Tier 2, one calibration pass (the files of `feas_models calibrate`):
(a) the pair counts of A0.26 step 1: the cosine between the outputs of every pair of experts on the 2,048 probe tokens,
    counts at or above 0.1, 0.2 and 0.5, percentiles, the ten highest pairs, on all probe tokens and on the tokens
    where both experts are selected (pairs with at least 20 such tokens). `feas_pairs` does the counting; only the
    outputs of the experts and the gate rule come from the adapter.
(b) with the REAP kept set at 25%, 50% and 75% of the experts removed in every layer, the share of the gate mass and of
    the selections that goes to the removed experts, on all calibration tokens (the statistics of the run) and on the
    probe tokens (the adapter's gate rule on the probe).
(c) at 50% removed, the selection share on the probe tokens of the new router row of S1-avg (one soup of all removed
    experts) and of the four rows of S4-avg (four soups, groups by average-linkage clustering of the probe
    similarity), the rows built by the row rule of A0.3 (`build.soup_router_row`: direction of the mean of the members'
    rows weighted by selection counts, norm set to the weighted mean norm), and next to it the share of tokens whose
    top-k in the full model holds at least one member. For a gate with a bias per expert the new bias is the mean of the
    members' biases with the same weights as the row (A0.28). A new row has no `per_expert_scale`, and A0.28 gives no
    rule for one, so no gate value of a new row is computed. A group none of whose members a calibration token
    selected gets no row (A0.29): "no row: members never selected", a new-row share of 0, its members' share still
    reported; the groups, layers and experts concerned, and the experts never selected per layer, are reported.

Reading convention of A0.28 (applied in `feas_models_summary`): a model "agrees with Qwen" when under 0.01% of its pairs
are at or above 0.5 and under 0.5% are at or above 0.2, on all probe tokens.

Refusals: no passed `parity.json` for these inputs, a calibration run that does not fit the model, a weighted mean row
of zero (no direction), fewer kept rows than the experts a token selects, an output that exists with other content.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from expert_soup import feas_defs, feas_render, feas_state
from expert_soup.build import soup_router_row
from expert_soup.calibrate import CalibrationError, CalibrationFolder
from expert_soup.feas_defs import FeasibilityError
from expert_soup.feas_level0 import CHUNK_ENTRIES, _block, h3_from_tensors
from expert_soup.feas_level1 import removed_shares_from_stats, removed_shares_of_selection
from expert_soup.feas_level2_share import member_stats
from expert_soup.feas_models import CHOICES, DRAW, ModelsError, adapter_for, require_parity
from expert_soup.feas_pairs import (
    MIN_COSELECTED,
    PERCENTILES,
    SIMILAR_AT,
    THRESHOLDS,
    TOP_PAIRS,
    LayerPairs,
    check_layer_inputs,
    layer_pairs_from_sums,
    pair_cosine_sums_from_outputs,
    pool,
)
from expert_soup.feas_reader import sha256_file
from expert_soup.feas_state import canonical_json, write_atomic, write_result
from expert_soup.make_plan import removed_per_layer
from expert_soup.models.base import Adapter, LayerWeights
from expert_soup.select import kept_by_reap, plan_layer
from expert_soup.stats import probe_similarity_from_outputs

RATES = (25, 50, 75)  # A0.28 Tier 2 (b)
SOUP_ARMS = ("S1-avg", "S4-avg")  # A0.28 Tier 2 (c)
SOUP_RATE = 50
REPORT_KEYS = ("q05", "q25", "q50", "q75", "q95", "mean")


# ---- Tier 1 -------------------------------------------------------------------------------------------------------


def tier1_record(adapter: Adapter, lw: LayerWeights, *, chunk_entries: int = CHUNK_ENTRIES) -> dict[str, Any]:
    """The Level 0 record of the raw weights of one layer: distributions over the experts and over the pairs."""
    stats = h3_from_tensors(
        lw.experts,
        adapter.tier1_groups,
        chunk_entries=chunk_entries,
        where=f"layer {lw.layer}",
    )
    experts = lw.num_experts
    return {"layer": lw.layer, "experts": experts, "pairs": experts * (experts - 1) // 2, "raw": _block(stats)}


def _tier1_columns(adapter_columns: Mapping[str, Sequence[str]]) -> list[tuple[str, tuple[str, ...]]]:
    out: list[tuple[str, tuple[str, ...]]] = []
    for label, kind, key in (("difference ratio", "ratio", "q50"), ("sign agreement", "agreement", "q50")):
        out += [(f"{label} {col}", (kind, col, key)) for col in (*adapter_columns, "both")]
    out.append(("weight cosine both", ("cosine", "both", "q50")))
    out.append(("mean-expert ratio both", ("mean_expert", "both", "ratio")))
    return out


def level0_means(layers: Mapping[int, Mapping[str, Any]], block: str = "raw") -> dict[str, float]:
    """Mean over the layers of the per-layer median of each key measure of a Level 0 or Tier 1 record, by the names
    of the columns of the Tier 1 table (`difference ratio both`, `sign agreement gate_up`, ...)."""
    first = layers[min(layers)]
    columns = [c for c in first[block]["ratio"] if c != "both"]
    out = {}
    for name, path in _tier1_columns(dict.fromkeys(columns, ())):
        getter = feas_render._getter(block, *path)
        out[name] = float(np.mean([getter(layers[k]) for k in sorted(layers)]))
    return out


def tier1_definitions(columns: Mapping[str, Sequence[str]], labels: Mapping[str, str]) -> list[str]:
    """The sentences of `feas_defs.LEVEL0_DEFINITIONS` (the same wording), then the columns of this model."""
    out = [feas_defs.LEVEL0_DEFINITIONS[k] for k in ("distribution", "ratio", "agreement", "cosine", "mean_expert")]
    out.append(
        "Columns of this model: "
        + "; ".join(f"`{c}` is {labels[c]} ({', '.join(f'`{t}`' for t in members)})" for c, members in columns.items())
        + "; `both` is every tensor. Where the sentences above say `gate_up_proj` and `down_proj`, read the first "
        "and the second column."
    )
    return out


def render_tier1(data: Mapping[str, Any]) -> str:
    meta = data["meta"]
    layers = {int(k): v for k, v in data["layers"].items()}
    columns = meta["columns"]
    header = ["layers", *(name for name, _ in _tier1_columns(columns))]
    getters = [feas_render._getter("raw", *path) for _, path in _tier1_columns(columns)]
    first = layers[min(layers)]
    out = [
        f"# Feasibility look, A0.28 Tier 1: weights only, {data['model']}",
        "",
        "Exploratory (A0.28). It supports no claim of section 1 of the protocol and uses no validation or test item. "
        "The weights are the dequantized 4-bit weights (the full-precision files are not on disk).",
        "",
        f"- Model: `{meta['hf_repo']}`, snapshot `{meta['identity']['revision']}`.",
        f"- Layers: {len(layers)} MoE layers of {meta['experts_per_layer']} experts, "
        f"{meta['pairs_per_layer']:,} expert "
        f"pairs per layer (layers {', '.join(str(layer) for layer in sorted(layers))}).",
        f"- Commit: {feas_render._provenance(meta)}.",
        "- Choices and deviations to be recorded by the author:",
        *[f"  - {d}" for d in meta["deviations"]],
        *[f"  - {c}" for c in meta["choices"]],
        "",
        "## Definitions",
        "",
        *[f"- {sentence}" for sentence in tier1_definitions(columns, meta["labels"])],
        "",
        "Each cell of the first table is the mean, over the layers of the row, of the per-layer median (q50) of the "
        "statistic, to three decimals; the last two rows give the smallest and the largest per-layer median.",
        "",
        "## Raw weights",
        "",
        *feas_render.table(header, feas_render._group_rows(layers, getters)),
        "",
        "## Spread within a layer",
        "",
        "Mean over all layers of the 5th, 50th and 95th percentile over the experts (difference ratio) or over the "
        "pairs of experts (sign agreement, weight cosine), all tensors together.",
        "",
    ]
    spread = []
    for label, kind in (
        ("difference ratio, both", "ratio"),
        ("sign agreement, both", "agreement"),
        ("weight cosine, both", "cosine"),
    ):
        spread.append(
            [
                label,
                *(
                    feas_render.f3(float(np.mean([layers[k]["raw"][kind]["both"][q] for k in layers])))
                    for q in ("q05", "q50", "q95")
                ),
            ]
        )
    out += feas_render.table(["statistic", "q05", "q50", "q95"], spread)
    out.append("")
    out.append(f"Experts per layer {first['experts']}; the table above is the whole of Tier 1.")
    return "\n".join(out) + "\n"


# ---- Tier 2: one layer --------------------------------------------------------------------------------------------


def soup_rows(
    lw: LayerWeights, counts: torch.Tensor, groups: Sequence[Sequence[int]]
) -> tuple[torch.Tensor, torch.Tensor | None, list[int]]:
    """The new router rows of the groups (A0.3: `build.soup_router_row`) and, for a gate with a bias per expert, the
    new biases: the mean of the members' biases with the weights of the row, the selection counts (A0.28).

    A group whose members all have zero selections gets no row (A0.29). Returns (rows, biases, the indices of the
    groups that have a row); `rows` has one line per such group."""
    rows, biases, with_row = [], [], []
    for j, group in enumerate(groups):
        members = list(group)
        weights = counts[members].float()
        if float(weights.sum()) <= 0:
            continue  # A0.29: "no row: members never selected"
        try:
            rows.append(soup_router_row(lw.router[members], counts[members]))
        except ValueError as error:
            raise FeasibilityError(f"layer {lw.layer}, group {j}: {error}") from error
        if lw.bias is not None:
            biases.append((weights * lw.bias[members].float()).sum() / weights.sum())
        with_row.append(j)
    stacked = torch.stack(rows) if rows else torch.zeros(0, lw.router.shape[1])
    if lw.bias is None:
        return stacked, None, with_row
    return stacked, (torch.stack(biases) if biases else torch.zeros(0)), with_row


def new_row_shares(
    adapter: Adapter,
    lw: LayerWeights,
    probe: torch.Tensor,
    counts: torch.Tensor,
    kept: Sequence[int],
    groups: Sequence[Sequence[int]],
) -> list[dict[str, Any]]:
    """One record per group: the share of probe tokens whose top-k holds the new row, next to the share whose top-k in
    the full model holds a member. `kept` and `groups` partition the experts of the layer.

    A group whose members all have zero selections gets no row (A0.29): its record says `no_row`, counts as a new-row
    share of 0, and keeps the share of its members in the full model."""
    experts, k = lw.num_experts, adapter.top_k
    members = [e for g in groups for e in g]
    if sorted([*kept, *members]) != list(range(experts)):
        raise FeasibilityError(
            f"layer {lw.layer}: the kept experts and the groups must partition the {experts} experts"
        )
    kept_ids = list(kept)
    if len(kept_ids) < k:
        raise FeasibilityError(
            f"layer {lw.layer}: {len(kept_ids)} kept rows, fewer than the {k} experts a token selects"
        )
    rows, bias, with_row = soup_rows(lw, counts, groups)
    all_rows = torch.cat([lw.router[kept_ids], rows])
    all_bias = None if lw.bias is None else torch.cat([lw.bias[kept_ids], bias])  # type: ignore[list-item]
    scores = adapter.scores_for_rows(probe, lw, all_rows, all_bias)
    index = torch.topk(scores, k, dim=-1).indices
    kept_scores = scores[:, : len(kept_ids)]
    kth_kept = torch.topk(kept_scores, k, dim=-1).values[:, -1]
    full = adapter.route(probe, lw)
    slot_of = {j: len(kept_ids) + i for i, j in enumerate(with_row)}
    out = []
    for j, group in enumerate(groups):
        stat = member_stats(full.index, full.gates, group)
        common = {
            "members": len(group),
            "share_members": stat["share"],
            "slots_members": stat["slots"],
            "gate_members": stat["gate"],
        }
        if j not in slot_of:
            out.append(
                {
                    **common,
                    "no_row": True,
                    "share_new": 0.0,
                    "mean_rank_among_kept": None,
                    "max_margin_over_kth_kept": None,
                }
            )
            continue
        new = scores[:, slot_of[j]]
        out.append(
            {
                **common,
                "no_row": False,
                "share_new": float((index == slot_of[j]).any(dim=-1).float().mean()),
                "mean_rank_among_kept": float(((kept_scores > new[:, None]).sum(dim=-1) + 1).float().mean()),
                "max_margin_over_kth_kept": float((new - kth_kept).max()),
            }
        )
    return out


def never_selected(stats: Any) -> list[int]:
    """The experts that no calibration token selected in a layer (A0.29)."""
    return [int(e) for e in (stats.counts() == 0).nonzero().flatten().tolist()]


def removal_record(adapter: Adapter, stats: Any, routing: Any, n_keep_by_rate: Mapping[int, int]) -> dict[str, Any]:
    """(b) for every rate: the REAP kept set, the shares on all calibration tokens and on the probe tokens."""
    experts = stats.num_experts
    reap = stats.reap_scores()
    never = set(never_selected(stats))
    record: dict[str, Any] = {}
    for rate, n_keep in n_keep_by_rate.items():
        kept = set(kept_by_reap(reap, n_keep))
        removed = [e for e in range(experts) if e not in kept]
        calibration = removed_shares_from_stats(stats, removed)
        probe = removed_shares_of_selection(routing.index, routing.gates, removed, experts)
        record[str(rate)] = {
            "experts_kept": n_keep,
            "experts_removed": experts - n_keep,
            "never_selected_removed": len(never & set(removed)),
            "shares": {
                "gate_calibration": calibration["gate"],
                "selection_calibration": calibration["selection"],
                "gate_probe": probe["gate"],
                "selection_probe": probe["selection"],
            },
        }
    return record


def n_keep_by_rate(experts: int) -> dict[int, int]:
    return {rate: experts - removed_per_layer(experts, rate) for rate in RATES}


def tier2_layer(
    adapter: Adapter,
    lw: LayerWeights,
    probe: torch.Tensor,
    stats: Any,
    *,
    chunk_tokens: int = 256,
    min_coselected: int = MIN_COSELECTED,
) -> tuple[LayerPairs, dict[str, Any]]:
    """Tier 2 on one layer: the pairs of (a) and the record of (b) and (c)."""
    experts = lw.num_experts
    keeps = n_keep_by_rate(experts)
    n_keep_pairs = keeps[SOUP_RATE]
    counts, reap, coselect = stats.counts(), stats.reap_scores(), stats.coselect_counts
    check_layer_inputs(lw.layer, experts, adapter.hidden_size, probe, counts, reap, coselect, n_keep_pairs)
    x = probe.float()
    routing = adapter.route(x, lw)
    expert_x = adapter.expert_input(x, lw)

    def outputs_of(chunk: torch.Tensor) -> torch.Tensor:
        return adapter.expert_outputs(chunk, lw)

    similarity = probe_similarity_from_outputs(outputs_of, expert_x, experts, chunk_tokens)
    sums, together = pair_cosine_sums_from_outputs(
        outputs_of, expert_x, experts, adapter.selection_mask(routing), chunk_tokens
    )
    pairs = layer_pairs_from_sums(
        lw.layer, similarity.double().numpy(), sums, together, probe_size=int(x.shape[0]), top_k=adapter.top_k,
        counts=counts, reap=reap, calibration_coselect=coselect, n_keep=n_keep_pairs, min_coselected=min_coselected,
    )  # fmt: skip
    rows: dict[str, Any] = {}
    for arm in SOUP_ARMS:
        try:
            plan = plan_layer(arm, lw.layer, experts, keeps[SOUP_RATE], counts=counts, reap=reap, similarity=similarity)
        except ValueError as error:
            raise FeasibilityError(f"layer {lw.layer}, arm {arm}: {error}") from error
        rows[arm] = new_row_shares(adapter, lw, x, counts, plan.kept, plan.groups)
        for j, group in enumerate(plan.groups):
            rows[arm][j]["member_ids"] = sorted(int(e) for e in group)
    record = {
        "layer": lw.layer,
        "experts": experts,
        "top_k": adapter.top_k,
        "tokens": {"probe": int(x.shape[0]), "calibration": int(stats.total_tokens)},
        "removal": removal_record(adapter, stats, routing, keeps),
        "never_selected": {"count": len(never_selected(stats)), "experts": never_selected(stats)},
        "rows": rows,
    }
    return pairs, record


# ---- Tier 2: the whole model --------------------------------------------------------------------------------------

DEFINITIONS = {
    "pair_cosine": (
        "Pair cosine (A0.9 d, A0.26): the cosine between the outputs of two experts of a layer on the probe, averaged "
        "over probe tokens (the A0.3 similarity). The outputs are those of the dequantized 4-bit experts in float32, "
        "on the expert input computed from the probe hidden states of the calibration run (the state that enters the "
        "router; for Gemma 4 the experts read its normalization)."
    ),
    "coselected_cosine": (
        "The same cosine averaged over the probe tokens whose top-k (the gate rule of the model, float32, on the probe "
        "hidden states) holds both experts, for the pairs with at least 20 such tokens."
    ),
    "similar_pair": "A pair with a cosine at or above 0.5 (A0.26).",
    "gate_share": (
        "Removed gate share: the sum over tokens of the gates that the model applies to the experts removed at that "
        "rate by the REAP kept set, divided by the sum of all applied gates (one set of k per token). Applied gate: "
        "the factor the expert output is multiplied by."
    ),
    "selection_share": (
        "Removed selection share: the number of top-k selections of the tokens that go to the removed experts, "
        "divided by the number of selections (k times the number of tokens)."
    ),
    "new_row_share": (
        "New-row selection share: the share of probe tokens whose top-k, over the kept rows and the new rows, holds "
        "the new row, by the ranking score of the gate. Members' share: the share of probe tokens whose top-k in the "
        "full model holds at least one member of the group."
    ),
}


def run_tier2_layers(
    adapter: Adapter, calibration: CalibrationFolder, *, announce: bool = True, min_coselected: int = MIN_COSELECTED
) -> tuple[list[LayerPairs], list[dict[str, Any]], dict[str, Any]]:
    results, records, seconds = [], [], {}
    for layer in adapter.layers:
        started = time.monotonic()
        lw = adapter.layer(layer)
        pairs, record = tier2_layer(
            adapter, lw, calibration.probe(layer).float(), calibration.layer_stats(layer), min_coselected=min_coselected
        )
        del lw
        results.append(pairs)
        records.append(record)
        seconds[str(layer)] = round(time.monotonic() - started, 3)
        if announce:
            print(f"tier 2, layer {layer}: {seconds[str(layer)]:.1f} s", flush=True)
    return results, records, seconds


def pair_shares(summary: Mapping[str, Any], total: int) -> dict[str, float | None]:
    """The counts at or above each threshold as shares of `total` pairs."""
    if total <= 0:
        return {f"ge_{t}": None for t in THRESHOLDS}
    return {f"ge_{t}": summary[f"ge_{t}"] / total for t in THRESHOLDS}


def no_row_report(records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """A0.29, per arm of (c): the layers, the groups and the experts of the groups that have no row."""
    arms = {}
    for arm in SOUP_ARMS:
        detail = [
            {"layer": int(key), "group": j, "members": g["member_ids"]}
            for key in sorted(records, key=int)
            for j, g in enumerate(records[key]["rows"][arm])
            if g["no_row"]
        ]
        arms[arm] = {
            "layers": sorted({d["layer"] for d in detail}),
            "groups": len(detail),
            "experts": sum(len(d["members"]) for d in detail),
            "detail": detail,
        }
    return {"rate_percent": SOUP_RATE, "arms": arms}


def never_selected_report(records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """A0.29: the experts that no calibration token selected, per layer, and how many of them each rate removes."""
    keys = sorted(records, key=int)
    per_layer = {key: dict(records[key]["never_selected"]) for key in keys}
    rates = sorted(records[keys[0]]["removal"], key=int)
    removed = {
        rate: {
            "per_layer": {key: records[key]["removal"][rate]["never_selected_removed"] for key in keys},
            "total": sum(records[key]["removal"][rate]["never_selected_removed"] for key in keys),
        }
        for rate in rates
    }
    return {
        "per_layer": per_layer,
        "total": sum(v["count"] for v in per_layer.values()),
        "layers_with_any": sum(1 for v in per_layer.values() if v["count"]),
        "removed_by_rate": removed,
    }


def build_tier2_document(
    results: Sequence[LayerPairs],
    records: Sequence[Mapping[str, Any]],
    *,
    adapter: Adapter,
    hf_repo: str,
    inputs: Mapping[str, Any],
    calibration_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """The whole Tier 2 result as one JSON-able object (no time, no path)."""
    by_layer = {str(r["layer"]): dict(r) for r in records}
    pooled = pool(results)
    pairs_total = pooled["pairs"]
    pooled["shares"] = {
        "all": pair_shares(pooled["all"], pairs_total),
        "coselected_of_all_pairs": pair_shares(pooled["coselected"], pairs_total),
        "coselected_of_eligible_pairs": pair_shares(pooled["coselected"], pooled["coselected"]["eligible_pairs"]),
    }
    experts = results[0].counts.shape[0]
    meta = {
        "model": adapter.name,
        "hf_repo": hf_repo,
        "settings": {
            "experts": experts,
            "pairs_per_layer": experts * (experts - 1) // 2,
            "probe_tokens": results[0].probe_size,
            "top_k": adapter.top_k,
            "thresholds": list(THRESHOLDS),
            "similar_pair_at": SIMILAR_AT,
            "min_coselected_tokens": MIN_COSELECTED,
            "percentiles": list(PERCENTILES),
            "top_pairs": TOP_PAIRS,
            "rates_percent": list(RATES),
            "experts_kept_by_rate": {str(r): k for r, k in n_keep_by_rate(experts).items()},
            "soup_arms": list(SOUP_ARMS),
            "soup_rate_percent": SOUP_RATE,
            "pair_rate_percent": SOUP_RATE,
        },
        "definitions": dict(DEFINITIONS),
        "choices": [*CHOICES],
        "deviations": [
            "the weights are the dequantized 4-bit weights; the full-precision files of these models are not on disk "
            "(A0.28)",
            "a new router row has no gate value: the per-expert scale of a new expert is not defined by A0.28",
        ],
        "calibration": {
            "prompts": calibration_meta["prompts"]["count"],
            "by_source": calibration_meta["prompts"]["by_source"],
            "prompt_tokens": calibration_meta["prompts"]["prompt_tokens"],
            "generated_tokens": calibration_meta["completions"]["generated_tokens"],
            "stopped_by_limit": calibration_meta["completions"]["stopped_by_limit"],
            "stopped_by_eos": calibration_meta["completions"]["stopped_by_eos"],
            "empty": calibration_meta["completions"]["empty"],
            "max_new_tokens": calibration_meta["settings"]["max_new_tokens"],
            "ties": {k: calibration_meta["ties"][k] for k in ("k", "examined", "count")},
        },
        "inputs": dict(inputs),
        "software": feas_state.software_versions(("torch", "numpy", "scipy", "safetensors", "mlx", "mlx-lm")),
        "script": feas_state.script_hashes(),
        **feas_state.git_state(),
    }
    return {
        "format": feas_state.FORMAT,
        "tier": 2,
        "model": adapter.name,
        "meta": meta,
        "pairs": {"layers": [r.record() for r in results], "pooled": pooled},
        "layers": by_layer,
        "no_row": no_row_report(by_layer),
        "never_selected": never_selected_report(by_layer),
    }


def run_tier2(
    model: str, folder: Path, out: Path, hf_repo: str, *, min_coselected: int = MIN_COSELECTED
) -> dict[str, Any]:
    """Tier 2 of a model whose calibration pass is in `out/calibration`; writes `tier2.json` and `tier2.md`."""
    adapter = adapter_for(model, folder)
    parity = require_parity(model, folder, out)
    try:
        calibration = CalibrationFolder(out / "calibration", draw=DRAW)
    except CalibrationError as error:
        raise ModelsError(str(error)) from error
    if tuple(calibration.layers) != tuple(adapter.layers):
        raise ModelsError(
            f"{out / 'calibration'}: the calibration run covers layers {calibration.layers}, "
            f"the model has {adapter.layers}"
        )
    results, records, seconds = run_tier2_layers(adapter, calibration, min_coselected=min_coselected)
    inputs = {
        "draw": DRAW,
        "calibration_meta_sha256": sha256_file(calibration.meta_path),
        "parity_sha256": sha256_file(out / "parity.json"),
        "parity_passed": parity["passed"],
        "model": adapter.folder.identity(),
    }
    doc = build_tier2_document(
        results, records, adapter=adapter, hf_repo=hf_repo, inputs=inputs, calibration_meta=calibration.meta
    )
    write_result(out / "tier2.json", canonical_json(doc))
    write_result(out / "tier2.md", render_tier2(doc))
    write_atomic(out / "tier2.resources.json", canonical_json({"note": feas_state_note(), "seconds_by_layer": seconds}))
    return doc


def feas_state_note() -> str:
    return "not deterministic: wall time of one run on one machine; not part of the result"


# ---- Tier 1: the whole model --------------------------------------------------------------------------------------


def run_tier1(
    model: str, folder: Path, out: Path, hf_repo: str, *, chunk_entries: int = CHUNK_ENTRIES
) -> dict[str, Any]:
    """Tier 1 of a model; writes `tier1.json` and `tier1.md`. Needs a passed `parity.json`."""
    adapter = adapter_for(model, folder)
    require_parity(model, folder, out)
    records, seconds = {}, {}
    for layer in adapter.layers:
        started = time.monotonic()
        lw = adapter.layer(layer)
        records[str(layer)] = tier1_record(adapter, lw, chunk_entries=chunk_entries)
        del lw
        seconds[str(layer)] = round(time.monotonic() - started, 3)
        print(f"tier 1, layer {layer}: {seconds[str(layer)]:.1f} s", flush=True)
    first = records[str(adapter.layers[0])]
    doc = {
        "format": feas_state.FORMAT,
        "tier": 1,
        "model": adapter.name,
        "meta": {
            "hf_repo": hf_repo,
            "layers": list(adapter.layers),
            "experts_per_layer": first["experts"],
            "pairs_per_layer": first["pairs"],
            "columns": {c: list(t) for c, t in adapter.tier1_groups.items()},
            "labels": dict(adapter.tier1_labels),
            "settings": {"chunk_entries": chunk_entries},
            "deviations": [
                "the weights are the dequantized 4-bit weights; the full-precision files of these models are not on "
                "disk (A0.28)",
                f"(b) is computed over all pairs of experts ({first['pairs']:,} per layer), as A0.9 says, not over a "
                "sample",
            ],
            "choices": [
                "the weight-matched alignment of Level 0 is not computed: A0.28 lists the four raw measures only",
                "an entry where both differences from the mean are exactly zero counts as sign agreement",
                "percentiles by linear interpolation",
            ],
            "identity": adapter.folder.identity(),
            "software": feas_state.software_versions(("torch", "numpy", "scipy", "safetensors", "mlx", "mlx-lm")),
            "script": feas_state.script_hashes(),
            **feas_state.git_state(),
        },
        "layers": records,
    }
    write_result(out / "tier1.json", canonical_json(doc))
    write_result(out / "tier1.md", render_tier1(doc))
    write_atomic(out / "tier1.resources.json", canonical_json({"note": feas_state_note(), "seconds_by_layer": seconds}))
    return doc


# ---- the text of Tier 2 -------------------------------------------------------------------------------------------


def _pct(x: float | None, digits: int = 4) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def _num(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def render_tier2(doc: Mapping[str, Any]) -> str:
    """The Markdown of Tier 2: a pure function of the JSON."""
    meta, pooled = doc["meta"], doc["pairs"]["pooled"]
    s = meta["settings"]
    cal = meta["calibration"]
    layers = {int(k): v for k, v in doc["layers"].items()}
    out = [
        f"# Feasibility look, A0.28 Tier 2: one calibration pass, {doc['model']}",
        "",
        "Exploratory (A0.28). It supports no claim of section 1 of the protocol and uses no validation or test item.",
        "",
        f"- Model: `{meta['hf_repo']}`, snapshot `{meta['inputs']['model']['revision']}`.",
        f"- Calibration: {cal['prompts']} prompts of draw D{meta['inputs']['draw']} ({cal['by_source']}), greedy "
        f"completions of at most {cal['max_new_tokens']} new tokens, {cal['prompt_tokens']:,} prompt tokens and "
        f"{cal['generated_tokens']:,} generated tokens, {cal['stopped_by_limit']} completions cut by the limit, "
        f"{cal['empty']} empty. Ties at the {cal['ties']['k']}-th place: {cal['ties']['count']} of "
        f"{cal['ties']['examined']:,} (layer, token) pairs.",
        f"- Layers: {len(layers)} MoE layers of {s['experts']} experts, top-{s['top_k']}, {s['pairs_per_layer']:,} "
        f"pairs per layer, {s['probe_tokens']:,} probe tokens per layer.",
        f"- Commit: {feas_render._provenance(meta)}.",
        "- Deviations and choices to be recorded by the author:",
        *[f"  - {d}" for d in meta["deviations"]],
        *[f"  - {c}" for c in meta["choices"]],
        "",
        "## Definitions",
        "",
        *[f"- {name}: {text}" for name, text in meta["definitions"].items()],
        "",
        f"## (a) Pairs of experts, pooled over the {pooled['layers']} layers ({pooled['pairs']:,} pairs)",
        "",
    ]
    header = ["tokens", "pairs", "max", "p99", "p99.9", "at or above 0.1", "at or above 0.2", "at or above 0.5"]
    rows = []
    shares = pooled["shares"]
    for label, summary, share in (
        ("all probe tokens", pooled["all"], shares["all"]),
        (
            f"co-selected tokens ({pooled['coselected']['eligible_pairs']:,} eligible pairs, shares of all pairs)",
            pooled["coselected"],
            shares["coselected_of_all_pairs"],
        ),
    ):
        rows.append(
            [label, f"{pooled['pairs']:,}", _num(summary["max"]), _num(summary["p99"]), _num(summary["p99_9"])]
            + [f"{summary[f'ge_{t}']:,} ({_pct(share[f'ge_{t}'])})" for t in THRESHOLDS]
        )
    out += feas_render.table(header, rows)
    sim = pooled["similar_pairs"]
    in_layers = pooled["layers_with_a_similar_pair"]
    out += [
        "",
        f"Pairs at or above {s['similar_pair_at']}: {sim['all']} on all probe tokens, in {in_layers['all']} layers; "
        f"{sim['coselected']} on the co-selected tokens, in {in_layers['coselected']} layers. On the co-selected "
        "tokens, shares of the eligible pairs: at or above 0.2 "
        f"{_pct(shares['coselected_of_eligible_pairs']['ge_0.2'])}, "
        f"at or above 0.5 {_pct(shares['coselected_of_eligible_pairs']['ge_0.5'])}.",
        "",
        "### The ten highest pairs, pooled, on all probe tokens",
        "",
    ]
    from expert_soup.feas_pairs import _pair_line

    for n, r in enumerate(pooled["top_pairs"], 1):
        out.append("- " + _pair_line("layer " + str(r["layer"]) + ", pair", r, n))
    out += ["", "## (b) Share of the routing that goes to the removed experts (REAP kept set)", ""]
    for source, label in (("calibration", "all calibration tokens"), ("probe", "the probe tokens")):
        out += [f"Mean over the layers of the row, on {label}.", ""]
        header = ["layers"] + [f"{r}%: {kind}" for r in RATES for kind in ("gate mass", "selections")]
        rows = []
        for group_label, group in feas_render.layer_groups(sorted(layers)):
            row = [group_label]
            for r in RATES:
                for kind in ("gate", "selection"):
                    values = [layers[layer]["removal"][str(r)]["shares"][f"{kind}_{source}"] for layer in group]
                    row.append(feas_render.f3(float(np.mean(values))))
            rows.append(row)
        out += [*feas_render.table(header, rows), ""]
    out += [
        f"## (c) Selection share of the new router rows at {SOUP_RATE}% removed",
        "",
        "Shares of the probe tokens. S1-avg: one soup of all removed experts, one new row. S4-avg: four soups, "
        "four new "
        "rows, in the order of their smallest member (a group number means nothing across layers). A mean over layers "
        "is a mean of per-layer shares.",
        "",
    ]
    header = [
        "arm",
        "group",
        "groups with no row",
        "new row share (mean)",
        "(layers min to max)",
        "members' share (mean)",
        "mean members in top-k",
    ]
    rows = []
    for arm in SOUP_ARMS:
        per_layer = {k: v["rows"][arm] for k, v in layers.items()}
        n_groups = len(per_layer[min(per_layer)])
        for j in range(n_groups):
            picked = [per_layer[layer][j] for layer in sorted(per_layer)]
            new = [p["share_new"] for p in picked]
            rows.append(
                [
                    arm, str(j), f"{sum(p['no_row'] for p in picked)} of {len(picked)} layers",
                    _pct(float(np.mean(new))), f"{_pct(min(new))} to {_pct(max(new))}",
                    _pct(float(np.mean([p["share_members"] for p in picked]))),
                    f"{float(np.mean([p['slots_members'] for p in picked])):.3f}",
                ]
            )  # fmt: skip
        every = [g for layer in sorted(per_layer) for g in per_layer[layer]]
        rows.append(
            [
                arm, "all rows", f"{sum(g['no_row'] for g in every)} of {len(every)} groups",
                _pct(float(np.mean([g["share_new"] for g in every]))),
                f"{_pct(min(g['share_new'] for g in every))} to {_pct(max(g['share_new'] for g in every))}",
                _pct(float(np.mean([g["share_members"] for g in every]))),
                f"{float(np.mean([g['slots_members'] for g in every])):.3f}",
            ]
        )  # fmt: skip
    out += feas_render.table(header, rows)
    out += [
        "",
        "A group none of whose members any calibration token selected gets no new row (A0.29): it counts as a new-row "
        "share of 0 in the means above, and its members' share in the full model is still reported.",
        "",
        "## Groups with no row and experts never selected (A0.29)",
        "",
    ]
    for arm, found in doc["no_row"]["arms"].items():
        if not found["groups"]:
            out.append(f"- {arm} at {doc['no_row']['rate_percent']}% removed: no group without a row.")
            continue
        out.append(
            f"- {arm} at {doc['no_row']['rate_percent']}% removed: {found['groups']} groups without a row in "
            f"{len(found['layers'])} layers ({', '.join(str(k) for k in found['layers'])}), {found['experts']} experts "
            "in them."
        )
        for d in found["detail"]:
            out.append(
                f"  - {arm}, layer {d['layer']}, group {d['group']}: no row: members never selected "
                f"({len(d['members'])} members)"
            )
    never = doc["never_selected"]
    out += [
        "",
        f"Experts never selected on the calibration run: {never['total']} in {never['layers_with_any']} of "
        f"{len(never['per_layer'])} layers. Per layer (layer: experts): "
        + ", ".join(f"{k}: {v['count']}" for k, v in never["per_layer"].items())
        + ".",
        "Of them, the experts that the REAP kept set removes: "
        + "; ".join(f"{rate}% removed: {v['total']}" for rate, v in never["removed_by_rate"].items())
        + ".",
    ]
    out += ["", "## Per layer, all pairs", ""]
    for r in doc["pairs"]["layers"]:
        a = r["all"]
        out.append(
            f"- layer {r['layer']}: max {_num(a['max'])}, p99 {_num(a['p99'])}, p99.9 {_num(a['p99_9'])}; at or "
            f"above 0.1: {a['ge_0.1']}, 0.2: {a['ge_0.2']}, 0.5: {a['ge_0.5']}"
        )
    return "\n".join(out) + "\n"
