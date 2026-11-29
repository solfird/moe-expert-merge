"""Step 1 of the closing round of the feasibility look (A0.26): do similar experts exist?

`python -m expert_soup.feas_pairs`.

No generated answer. For every MoE layer, the cosine of A0.3 between the outputs of every pair of the 256 experts on
the shared probe (32,640 pairs per layer): every expert of the layer runs on the 2,048 probe hidden states of the
calibration run, with the full-precision vendor weights in float32, and the cosines of the two outputs are averaged over
the tokens. It is `make_plan.layer_similarity`, the matrix the plans cluster on and the one Level 1 summarized
(`feas_level1.analyze_layer1`, "all pairs of the layer"), so the percentiles agree with `feasibility/level1.md`; the
output reports the agreement layer by layer.

Reported per layer and pooled over the layers (A0.26): the maximum, the 99th and 99.9th percentile, the number of pairs
at or above 0.1, 0.2 and 0.5 (a "similar pair" is a pair at or above 0.5), and the ten highest pairs with the frequency
rank of each member and whether REAP keeps or removes it at 50% removed. The same counts are reported next to them on
the tokens where both experts of a pair are selected, for the pairs that have at least 20 such tokens.

Choices the protocol does not fix (also in the output file, under `choices`):
- "pooled" is all the pairs of all the layers together; the percentiles of the pool are those of the concatenation. The
  mean over layers of the per-layer percentiles, which is what Level 1 printed, is in the Level 1 agreement block.
- The tokens of the co-selected variant are the probe tokens whose top-8 holds both experts. The top-8 is the one of the
  vendor router in float32 on the probe hidden states (as Level 1 and the selection shares do). The outputs of two
  experts on one token exist on the probe only, so the variant cannot use the calibration tokens that were not kept.
- The co-selected cosine of a pair is the mean over its co-selected probe tokens of the per-token cosine of the two
  outputs (0 when an output is the zero vector, as in A0.3).
- Frequency rank: 1 is the most selected expert of the layer over all calibration tokens (the diagonal of the
  co-selection counts); a tie goes to the lower expert index. REAP at 50%: the kept set of P-REAP and B-zero at 50%
  removed, `select.kept_by_reap` on the REAP scores of the calibration run (the lower index wins a tie).
- Percentiles by linear interpolation (numpy), as in Level 1. A count "at or above" a threshold counts the threshold
  itself; the cosines are float32 values read as float64.
- The ten highest pairs are ordered by cosine, then by the lower layer, then by the lower first and second expert.

Refusals: a calibration folder or vendor folder that is missing or changed, a layer whose inputs do not fit, a Level 1
file that lacks a layer or has another pair count, an output that exists: the command stops with a message that names
the file or the layer, and writes nothing. No time and no path in the output: two runs give the same bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from expert_soup.assemble import AssembleError, VendorFolder
from expert_soup.calibrate import CalibrationError, CalibrationFolder
from expert_soup.feas_level0 import distribution
from expert_soup.make_plan import MakePlanError, layer_similarity, removed_per_layer, write_plan_file
from expert_soup.reference import expert_forward, router_probabilities, select_top_k
from expert_soup.select import kept_by_reap
from expert_soup.weights import MoEWeights

MIN_COSELECTED = 20  # A0.26: a pair enters the co-selected variant from 20 tokens where both experts are selected
THRESHOLDS = (0.1, 0.2, 0.5)  # A0.26: pairs at or above
SIMILAR_AT = 0.5  # A0.26: a "similar pair" is a pair at or above 0.5
PERCENTILES = (99.0, 99.9)  # A0.26
TOP_PAIRS = 10  # A0.26: the ten highest pairs
RATE = 50  # A0.26: REAP keeps or removes each member at 50% removed
DRAW = 1  # A0.26: calibration D1
LEVEL1_KEYS = ("q05", "q25", "q50", "q75", "q95", "mean")

DEFINITIONS = {
    "pair_cosine": (
        "Cosine of A0.3 between the outputs of two experts of a layer: every expert runs on the probe hidden states of "
        "the calibration run, with the full-precision vendor weights cast to float32, and the cosine of the two "
        "outputs on one token is averaged over the probe tokens. The value of `make_plan.layer_similarity`."
    ),
    "coselected_cosine": (
        "The same cosine averaged over the probe tokens whose top-8 (vendor router, float32, on the probe hidden "
        "states) holds both experts, for the pairs with at least the minimum number of such tokens."
    ),
    "similar_pair": "A pair with a cosine at or above 0.5 (A0.26).",
    "frequency_rank": (
        "Rank of an expert by its number of selections over all calibration tokens in the layer, 1 for the most "
        "selected, the lower expert index first on a tie."
    ),
    "reap_at_50": "'kept' when the expert is in the P-REAP kept set at 50% removed (128 experts), 'removed' otherwise.",
}
CHOICES = (
    "pooled means all the pairs of all the layers together; the percentiles of the pool are those of the concatenation",
    "the tokens of the co-selected variant are the probe tokens whose top-8, from the vendor router in float32 on the "
    "probe hidden states, holds both experts",
    "the co-selected cosine of a pair is the mean over its co-selected probe tokens of the per-token cosine of the two "
    "outputs (0 when an output is the zero vector)",
    "frequency rank 1 is the most selected expert over all calibration tokens; the lower expert index wins a tie",
    "REAP at 50% is the kept set of select.kept_by_reap on the REAP scores of the calibration run",
    "percentiles by linear interpolation; a count at or above a threshold includes the threshold",
    "the ten highest pairs are ordered by cosine, then by the lower layer, the lower first and the lower second expert",
)


class PairsError(ValueError):
    """An input that step 1 cannot use as it is. The message names the file or the layer."""


# ---- the selection and the cosine sums ---------------------------------------------------------------------------


def probe_selection(probe: torch.Tensor, router: torch.Tensor, top_k: int) -> torch.Tensor:
    """(P, E) boolean: the experts of the top-k of each probe token under the vendor gate rule, float32."""
    index, _ = select_top_k(router_probabilities(probe.float(), router), top_k)
    return torch.zeros(probe.shape[0], router.shape[0], dtype=torch.bool).scatter_(1, index, True)


def pair_cosine_sums_from_outputs(
    outputs_of: Callable[[torch.Tensor], torch.Tensor],
    probe: torch.Tensor,
    experts: int,
    selected: torch.Tensor,
    chunk_tokens: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`pair_cosine_sums` for any expert form: `outputs_of(x)` gives the outputs of every expert on the chunk `x`
    (C, H), shape (E, C, H'), float32."""
    tokens = probe.shape[0]
    if tuple(selected.shape) != (tokens, experts) or selected.dtype != torch.bool:
        raise PairsError(
            f"the selection mask has shape {tuple(selected.shape)} and dtype {selected.dtype}: it must be boolean "
            f"with one row per probe token ({tokens}) and one column per expert ({experts})"
        )
    sums = torch.zeros(experts, experts, dtype=torch.float64)
    together = torch.zeros(experts, experts, dtype=torch.int64)
    tiny = torch.finfo(torch.float32).tiny
    for start in range(0, tokens, chunk_tokens):
        outs = outputs_of(probe[start : start + chunk_tokens])  # (E, C, H)
        norms = outs.norm(dim=-1, keepdim=True)
        unit = torch.where(norms > 0, outs / norms.clamp_min(tiny), torch.zeros_like(outs)).transpose(0, 1)  # (C, E, H)
        chosen = selected[start : start + chunk_tokens]
        both = chosen[:, :, None] & chosen[:, None, :]  # (C, E, E)
        sums += (torch.bmm(unit, unit.transpose(1, 2)) * both).sum(dim=0).double()
        together += both.sum(dim=0)
    return sums, together


def pair_cosine_sums(
    probe: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    act_fn: Any,
    selected: torch.Tensor,
    chunk_tokens: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """For every ordered pair of experts, the sum over the probe tokens where both are in `selected` of the cosine of
    their outputs (0 for a zero output), float64 (E, E), and the number of those tokens, int64 (E, E).

    With every token selected, the sums divided by the number of tokens are `stats.probe_similarity`."""
    experts = gate_up.shape[0]
    return pair_cosine_sums_from_outputs(
        lambda x: torch.stack([expert_forward(x, gate_up[i], down[i], act_fn) for i in range(experts)]),
        probe,
        experts,
        selected,
        chunk_tokens,
    )


# ---- ranks, summaries, top pairs ---------------------------------------------------------------------------------


def frequency_ranks(counts: torch.Tensor) -> np.ndarray:
    """Rank of each expert by selection count, 1 for the most selected; the lower expert index first on a tie."""
    values = counts.tolist()
    order = sorted(range(len(values)), key=lambda e: (-values[e], e))
    ranks = np.empty(len(values), dtype=np.int64)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def summarize(values: np.ndarray) -> dict[str, Any]:
    """The number, the maximum, the 99th and 99.9th percentile and the counts at or above each threshold."""
    v = np.asarray(values, dtype=np.float64).ravel()
    counts = {f"ge_{t}": int((v >= t).sum()) for t in THRESHOLDS}
    if v.size == 0:
        return {"n": 0, "max": None, "p99": None, "p99_9": None, **counts}
    p99, p99_9 = np.percentile(v, PERCENTILES, method="linear")
    return {"n": int(v.size), "max": float(v.max()), "p99": float(p99), "p99_9": float(p99_9), **counts}


def top_pairs(values: np.ndarray, first: np.ndarray, second: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest values, ordered by value, then by the lower first and the lower second expert."""
    return np.lexsort((second, first, -values))[:k]


# ---- one layer ---------------------------------------------------------------------------------------------------


@dataclass
class LayerPairs:
    """The pairs i < j of one layer: arrays of one entry per pair, and the per-expert facts a report needs."""

    layer: int
    first: np.ndarray
    second: np.ndarray
    cosine: np.ndarray  # A0.3 similarity, float64
    probe_tokens: np.ndarray  # probe tokens that select both experts
    cosine_coselected: np.ndarray  # mean cosine over those tokens (NaN when there are none)
    eligible: np.ndarray  # at least `min_coselected` such tokens
    counts: np.ndarray  # selections of each expert over all calibration tokens
    ranks: np.ndarray  # frequency rank of each expert
    kept: np.ndarray  # REAP keeps the expert at 50%
    calibration_coselect: np.ndarray  # (E, E) tokens where both are selected, all calibration tokens
    probe_size: int
    top_k: int

    def _row(self, k: int, *, coselected: bool) -> dict[str, Any]:
        i, j = int(self.first[k]), int(self.second[k])
        row: dict[str, Any] = {
            "first": i,
            "second": j,
            "cosine": float(self.cosine_coselected[k] if coselected else self.cosine[k]),
            "probe_coselected_tokens": int(self.probe_tokens[k]),
            "calibration_coselected_tokens": int(self.calibration_coselect[i, j]),
            "members": [
                {
                    "expert": e,
                    "frequency_rank": int(self.ranks[e]),
                    "calibration_selections": int(self.counts[e]),
                    "reap_at_50": "kept" if self.kept[e] else "removed",
                }
                for e in (i, j)
            ],
        }
        if coselected:
            row["cosine_all_tokens"] = float(self.cosine[k])
        return row

    def distribution(self) -> dict[str, float | int]:
        """The 5th, 25th, 50th, 75th and 95th percentile and the mean of the pair cosines, as Level 1 wrote them."""
        found = distribution(self.cosine)
        if found is None:
            raise PairsError(f"layer {self.layer}: the layer has no pair")
        return found

    def record(self, top: int = TOP_PAIRS) -> dict[str, Any]:
        """The JSON-able record of the layer (see the module text)."""
        eligible = np.flatnonzero(self.eligible)
        order = top_pairs(self.cosine_coselected[eligible], self.first[eligible], self.second[eligible], top)
        return {
            "layer": self.layer,
            "pairs": int(self.cosine.size),
            "all": summarize(self.cosine),
            "distribution": self.distribution(),
            "coselected": {"eligible_pairs": int(eligible.size), **summarize(self.cosine_coselected[eligible])},
            "top_pairs": [
                self._row(int(k), coselected=False) for k in top_pairs(self.cosine, self.first, self.second, top)
            ],
            "coselected_top_pairs": [self._row(int(k), coselected=True) for k in eligible[order]],
        }


def check_layer_inputs(
    layer: int,
    experts: int,
    hidden: int,
    probe: torch.Tensor,
    counts: torch.Tensor,
    reap: torch.Tensor,
    calibration_coselect: torch.Tensor,
    n_keep: int,
) -> None:
    """Refuse a probe or statistics that do not fit a layer of `experts` experts of hidden size `hidden`."""
    if probe.ndim != 2 or probe.shape[1] != hidden:
        raise PairsError(f"layer {layer}: the probe has shape {tuple(probe.shape)}, the layer has hidden size {hidden}")
    for name, value, shape in (
        ("selection counts", counts, (experts,)),
        ("REAP scores", reap, (experts,)),
        ("co-selection counts", calibration_coselect, (experts, experts)),
    ):
        if tuple(value.shape) != shape:
            raise PairsError(f"layer {layer}: the {name} have shape {tuple(value.shape)}, expected {shape}")
    if not 0 < n_keep < experts:
        raise PairsError(f"layer {layer}: the kept set of {n_keep} experts must hold between 1 and {experts - 1}")


def layer_pairs_from_sums(
    layer: int,
    similarity: np.ndarray,
    sums: torch.Tensor,
    together: torch.Tensor,
    *,
    probe_size: int,
    top_k: int,
    counts: torch.Tensor,
    reap: torch.Tensor,
    calibration_coselect: torch.Tensor,
    n_keep: int,
    min_coselected: int = MIN_COSELECTED,
) -> LayerPairs:
    """The pairs of one layer from the similarity matrix (E, E) float64 and the co-selected sums of
    `pair_cosine_sums`; the part of step 1 that does not depend on the form of the experts."""
    experts = similarity.shape[0]
    first, second = np.triu_indices(experts, 1)
    tokens = together.numpy()[first, second]
    with np.errstate(invalid="ignore", divide="ignore"):
        coselected = np.where(tokens > 0, sums.numpy()[first, second] / np.maximum(tokens, 1), np.nan)
    kept = np.zeros(experts, dtype=bool)
    kept[list(kept_by_reap(reap, n_keep))] = True
    return LayerPairs(
        layer=layer,
        first=first,
        second=second,
        cosine=similarity[first, second],
        probe_tokens=tokens,
        cosine_coselected=coselected,
        eligible=tokens >= min_coselected,
        counts=counts.numpy().astype(np.int64),
        ranks=frequency_ranks(counts),
        kept=kept,
        calibration_coselect=calibration_coselect.numpy().astype(np.int64),
        probe_size=probe_size,
        top_k=top_k,
    )


def analyze_layer(
    layer: int,
    w: MoEWeights,
    probe: torch.Tensor,
    counts: torch.Tensor,
    reap: torch.Tensor,
    calibration_coselect: torch.Tensor,
    *,
    n_keep: int,
    min_coselected: int = MIN_COSELECTED,
    chunk_tokens: int = 256,
) -> LayerPairs:
    """Step 1 on one layer. `counts`, `reap` and `calibration_coselect` are the statistics of the calibration run."""
    experts, hidden = w.num_experts, w.router.shape[1]
    check_layer_inputs(layer, experts, hidden, probe, counts, reap, calibration_coselect, n_keep)
    x = probe.float()
    similarity = layer_similarity(w, x).double().numpy()
    sums, together = pair_cosine_sums(
        x, w.gate_up_proj, w.down_proj, w.act_fn, probe_selection(x, w.router, w.top_k), chunk_tokens
    )
    return layer_pairs_from_sums(
        layer, similarity, sums, together, probe_size=int(x.shape[0]), top_k=int(w.top_k), counts=counts, reap=reap,
        calibration_coselect=calibration_coselect, n_keep=n_keep, min_coselected=min_coselected,
    )  # fmt: skip


# ---- pooled over the layers --------------------------------------------------------------------------------------


def pool(results: Sequence[LayerPairs], top: int = TOP_PAIRS) -> dict[str, Any]:
    """All the pairs of all the layers together: the same counts, the ten highest pairs, the similar pairs."""
    if not results:
        raise PairsError("no layer to pool")
    sizes = [r.cosine.size for r in results]
    cosine = np.concatenate([r.cosine for r in results])
    layers = np.concatenate([np.full(n, r.layer) for r, n in zip(results, sizes, strict=True)])
    first, second = np.concatenate([r.first for r in results]), np.concatenate([r.second for r in results])
    where = np.concatenate([np.arange(n) for n in sizes])
    owner = np.concatenate([np.full(n, o) for o, n in enumerate(sizes)])
    co_all = np.concatenate([r.cosine_coselected for r in results])
    ok = np.concatenate([r.eligible for r in results])

    def rows(indices: np.ndarray, *, coselected: bool) -> list[dict[str, Any]]:
        out = []
        for p in indices:
            row = results[int(owner[p])]._row(int(where[p]), coselected=coselected)
            out.append({"layer": int(layers[p]), **row})
        return out

    pairs_all = top_pairs_with_layer(cosine, layers, first, second, top)
    eligible = np.flatnonzero(ok)
    order = top_pairs_with_layer(co_all[eligible], layers[eligible], first[eligible], second[eligible], top)
    similar_layers = {
        "all": sum(bool((r.cosine >= SIMILAR_AT).any()) for r in results),
        "coselected": sum(bool((r.cosine_coselected[r.eligible] >= SIMILAR_AT).any()) for r in results),
    }
    return {
        "layers": len(results),
        "pairs": int(cosine.size),
        "all": summarize(cosine),
        "coselected": {"eligible_pairs": int(eligible.size), **summarize(co_all[eligible])},
        "similar_pairs": {
            "all": int((cosine >= SIMILAR_AT).sum()),
            "coselected": int((co_all[eligible] >= SIMILAR_AT).sum()),
        },
        "layers_with_a_similar_pair": similar_layers,
        "top_pairs": rows(pairs_all, coselected=False),
        "coselected_top_pairs": rows(eligible[order], coselected=True),
    }


def top_pairs_with_layer(
    values: np.ndarray, layers: np.ndarray, first: np.ndarray, second: np.ndarray, k: int
) -> np.ndarray:
    """Like `top_pairs`, across layers: by value, then the lower layer, the lower first and the lower second expert."""
    return np.lexsort((second, first, layers, -values))[:k]


# ---- agreement with Level 1 --------------------------------------------------------------------------------------


def level1_agreement(results: Sequence[LayerPairs], level1_layers: Mapping[str, Any]) -> dict[str, Any]:
    """Layer by layer, this run's distribution of the pair cosines against the one Level 1 stored (`pairs.all`)."""
    here: dict[str, list[float]] = {k: [] for k in LEVEL1_KEYS}
    there: dict[str, list[float]] = {k: [] for k in LEVEL1_KEYS}
    for r in results:
        entry = level1_layers.get(str(r.layer))
        if not isinstance(entry, Mapping):
            raise PairsError(f"Level 1 file: layer {r.layer} is missing")
        stored = (entry.get("pairs") or {}).get("all")
        if not isinstance(stored, Mapping):
            raise PairsError(f"Level 1 file: layer {r.layer} has no pairs.all")
        absent = [k for k in ("n", *LEVEL1_KEYS) if k not in stored]
        if absent:
            raise PairsError(f"Level 1 file: layer {r.layer}: pairs.all has no {', '.join(absent)}")
        if stored["n"] != r.cosine.size:
            raise PairsError(f"Level 1 file: layer {r.layer} has {stored['n']} pairs, this run has {r.cosine.size}")
        mine = r.distribution()
        for k in LEVEL1_KEYS:
            here[k].append(float(mine[k]))
            there[k].append(float(stored[k]))
    keys = {}
    for k in LEVEL1_KEYS:
        mean_here, mean_there = float(np.mean(here[k])), float(np.mean(there[k]))
        keys[k] = {
            "max_abs_difference": float(np.max(np.abs(np.array(here[k]) - np.array(there[k])))),
            "mean_over_layers_here": mean_here,
            "mean_over_layers_level_1": mean_there,
            "mean_over_layers_here_3_decimals": f"{mean_here:.3f}",
            "mean_over_layers_level_1_3_decimals": f"{mean_there:.3f}",
        }
    return {"layers": len(results), "keys": keys}


# ---- the document and the text -----------------------------------------------------------------------------------


def build_document(
    results: Sequence[LayerPairs],
    *,
    inputs: Mapping[str, Any],
    n_keep: int,
    level1: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """The whole result as one JSON-able object (no time, no path)."""
    if not results:
        raise PairsError("no layer in the result")
    for name in ("probe_size", "top_k"):
        if len({getattr(r, name) for r in results}) != 1:
            raise PairsError(f"the layers disagree on {name}: {sorted({getattr(r, name) for r in results})}")
    experts = len(results[0].counts)
    return {
        "tool": "expert_soup.feas_pairs",
        "amendment": "A0.26 step 1: do similar experts exist? Exploratory, no generated answer, supports no claim.",
        "definitions": dict(DEFINITIONS),
        "choices": list(CHOICES),
        "settings": {
            "experts": experts,
            "pairs_per_layer": experts * (experts - 1) // 2,
            "probe_tokens": results[0].probe_size,
            "top_k": results[0].top_k,
            "thresholds": list(THRESHOLDS),
            "similar_pair_at": SIMILAR_AT,
            "min_coselected_tokens": MIN_COSELECTED,
            "percentiles": list(PERCENTILES),
            "top_pairs": TOP_PAIRS,
            "rate_percent": RATE,
            "experts_kept_at_rate": n_keep,
        },
        "inputs": dict(inputs),
        "layers": [r.record() for r in results],
        "pooled": pool(results),
        "level1_agreement": None if level1 is None else level1_agreement(results, level1),
    }


def dumps(doc: Mapping[str, Any]) -> str:
    """The JSON text of a document: sorted keys, two spaces, a final newline, no NaN."""
    return json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _summary_line(label: str, s: Mapping[str, Any]) -> str:
    return (
        f"{label}: max {_num(s['max'])}, p99 {_num(s['p99'])}, p99.9 {_num(s['p99_9'])}; pairs at or above "
        f"0.1: {s['ge_0.1']}, 0.2: {s['ge_0.2']}, 0.5: {s['ge_0.5']} (similar pairs: {s['ge_0.5']})"
    )


def _pair_line(prefix: str, row: Mapping[str, Any], rank: int) -> str:
    members = "; ".join(
        f"expert {m['expert']} frequency rank {m['frequency_rank']} ({m['calibration_selections']} selections), "
        f"REAP {m['reap_at_50']} at 50%"
        for m in row["members"]
    )
    extra = (
        f", cosine on all probe tokens {_num(row['cosine_all_tokens'])}" if "cosine_all_tokens" in row else ""
    ) + f", probe tokens with both selected {row['probe_coselected_tokens']}"
    return f"{prefix} {rank}: experts ({row['first']}, {row['second']}), cosine {_num(row['cosine'])}{extra}; {members}"


def render_text(doc: Mapping[str, Any]) -> str:
    """The text file: settings, the pooled lines, the Level 1 agreement, then every layer."""
    s, pooled = doc["settings"], doc["pooled"]
    out = [
        doc["amendment"],
        "",
        f"{s['experts']} experts, top-{s['top_k']}, {s['pairs_per_layer']} pairs per layer, {pooled['layers']} layers, "
        f"{s['probe_tokens']} probe tokens per layer. A pair enters the co-selected variant from "
        f"{s['min_coselected_tokens']} probe tokens where both experts are selected. REAP at {s['rate_percent']}% "
        f"removed keeps {s['experts_kept_at_rate']} experts per layer.",
        "",
    ]
    out += [f"- {name}: {text}" for name, text in doc["definitions"].items()]
    out += ["", "Choices the protocol does not fix:", *[f"- {c}" for c in doc["choices"]], ""]
    out += [f"## Pooled over the {pooled['layers']} layers ({pooled['pairs']} pairs)", ""]
    out.append(_summary_line("pooled, all pairs", pooled["all"]))
    co = pooled["coselected"]
    out.append(
        _summary_line(f"pooled, co-selected variant ({co['eligible_pairs']} eligible pairs)", co)
        if co["eligible_pairs"]
        else "pooled, co-selected variant: no pair has the minimum number of co-selected tokens"
    )
    sim = pooled["similar_pairs"]
    layers_with = pooled["layers_with_a_similar_pair"]
    out.append(
        f"pooled similar pair count (at or above {s['similar_pair_at']}): {sim['all']} on all probe tokens, in "
        f"{layers_with['all']} layers; {sim['coselected']} on the co-selected tokens, in "
        f"{layers_with['coselected']} layers"
    )
    out += ["", "The ten highest pairs, pooled, on all probe tokens:"]
    out += [_pair_line(f"pooled top pair (layer {r['layer']})", r, n) for n, r in enumerate(pooled["top_pairs"], 1)]
    out += ["", "The ten highest pairs, pooled, among the pairs of the co-selected variant:"]
    out += [
        _pair_line(f"pooled co-selected top pair (layer {r['layer']})", r, n)
        for n, r in enumerate(pooled["coselected_top_pairs"], 1)
    ]
    out += ["", "## Agreement with Level 1 (`feasibility/level1.json`, pairs.all of each layer)", ""]
    agreement = doc["level1_agreement"]
    if agreement is None:
        out.append("no Level 1 file was given: the agreement with Level 1 is not checked")
    else:
        for key, v in agreement["keys"].items():
            out.append(
                f"{key}: largest difference over the {agreement['layers']} layers {v['max_abs_difference']:.3e}; "
                f"mean over layers here {v['mean_over_layers_here_3_decimals']}, in Level 1 "
                f"{v['mean_over_layers_level_1_3_decimals']}"
            )
    out += ["", "## Per layer", ""]
    for layer in doc["layers"]:
        out.append(f"layer {layer['layer']}: {layer['pairs']} pairs")
        out.append("  " + _summary_line("all pairs", layer["all"]))
        c = layer["coselected"]
        out.append(
            "  " + _summary_line(f"co-selected ({c['eligible_pairs']} eligible pairs)", c)
            if c["eligible_pairs"]
            else "  co-selected: no eligible pair"
        )
        out += ["  " + _pair_line("top pair", r, n) for n, r in enumerate(layer["top_pairs"], 1)]
        out += ["  " + _pair_line("co-selected top pair", r, n) for n, r in enumerate(layer["coselected_top_pairs"], 1)]
    return "\n".join(out) + "\n"


# ---- command line ------------------------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_level1(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise PairsError(f"{path} not found")
    try:
        layers = json.loads(path.read_text())["layers"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise PairsError(f"{path}: not a Level 1 file with a `layers` object ({error})") from error
    if not isinstance(layers, dict):
        raise PairsError(f"{path}: `layers` must be an object keyed by layer")
    return layers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m expert_soup.feas_pairs", description=__doc__.split("\n\n")[0])
    parser.add_argument("--vendor", required=True, help="vendor folder of full-precision safetensors (read lazily)")
    parser.add_argument("--calibration", required=True, help="calibration folder written by expert_soup.calibrate")
    parser.add_argument("--draw", type=int, default=DRAW, help=f"calibration draw (A0.26: D{DRAW})")
    parser.add_argument("--level1", default=None, help="feasibility/level1.json: the agreement with Level 1")
    parser.add_argument("--out-json", required=True, help="JSON to create; must not exist")
    parser.add_argument("--out-txt", required=True, help="text to create; must not exist")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as stop:
        return int(stop.code) if isinstance(stop.code, int) else 2
    out_json, out_txt = Path(args.out_json), Path(args.out_txt)
    try:
        for out in (out_json, out_txt):
            if out.exists():
                raise FileExistsError(out)
        level1 = None if args.level1 is None else read_level1(Path(args.level1))
        vendor = VendorFolder(args.vendor)
        folder = CalibrationFolder(args.calibration, draw=args.draw)
        if tuple(folder.layers) != tuple(vendor.layers):
            raise PairsError(
                f"the calibration run covers layers {tuple(folder.layers)}, the vendor folder has {vendor.layers}"
            )
        n_keep = vendor.num_experts - removed_per_layer(vendor.num_experts, RATE)
        results = []
        for layer in vendor.layers:
            stats = folder.layer_stats(layer)
            results.append(
                analyze_layer(
                    layer,
                    vendor.layer(layer),
                    folder.probe(layer),
                    stats.counts(),
                    stats.reap_scores(),
                    stats.coselect_counts,
                    n_keep=n_keep,
                    min_coselected=MIN_COSELECTED,
                )
            )
            print(f"layer {layer} done", file=sys.stderr, flush=True)
        index = vendor.folder / "model.safetensors.index.json"
        inputs = {
            "draw": args.draw,
            "calibration_meta_sha256": _sha256(folder.meta_path),
            "vendor_config_sha256": _sha256(vendor.folder / "config.json"),
            "vendor_index_sha256": _sha256(index) if index.is_file() else None,
            "level1_sha256": None if args.level1 is None else _sha256(Path(args.level1)),
        }
        doc = build_document(results, inputs=inputs, n_keep=n_keep, level1=level1)
        text_json, text = dumps(doc), render_text(doc)
        write_plan_file(out_json, text_json)
        write_plan_file(out_txt, text)
    except (PairsError, CalibrationError, AssembleError, MakePlanError, FileExistsError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{out_json}, {out_txt}: {len(results)} layers, {doc['pooled']['pairs']} pairs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
