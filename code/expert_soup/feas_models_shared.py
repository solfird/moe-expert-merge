"""The shared-component check of A0.30, on Qwen full precision, Qwen 4-bit, Gemma 4 and Nemotron.

    python -m expert_soup.feas_models_shared model --model gemma4 --folder <snapshot> --out feasibility/models/gemma4
    python -m expert_soup.feas_models_shared qwen --weights vendor --folder <vendor> \
        --calibration feasibility/calibration \
        --name "Qwen full" --raw-pairs feasibility/level2/pairs.json --out feasibility/models/qwen-full

Gemma's experts are unrelated in their weights and related in their outputs. A distribution that has moved as a
whole can come from one direction that every expert's output shares on a token. On the 2,048 probe tokens, on
the expert inputs of A0.28 (the state the experts read), three measures per layer:

1. the mean output over all experts of the layer, token by token, and the pair counts of A0.26 step 1 recomputed on the
   outputs minus that mean ("centered pairs"): the cosine of every pair averaged over the probe tokens, and over the
   tokens that select both experts, the maximum, the 99th and 99.9th percentile, the counts at or above 0.1, 0.2 and
   0.5, the ten highest pairs. Same code as the raw pair counts (`feas_pairs`), fed with centered outputs;
2. per expert, the mean over the probe tokens of the cosine between its output and the mean output (0 on a token where
   either is the zero vector, as in A0.3), as a distribution over the experts of the layer;
3. the share of the summed squared norm of the outputs that the mean output carries, `E * sum_t |m_t|^2 / sum_t sum_e
   |f_e,t|^2`. The centered outputs add up to zero over the experts, so the summed squared norm is `E |m|^2` plus the
   summed squared norm of the centered outputs and the share lies between 0 and 1.

The reading convention of A0.28 is applied to the centered pairs in its own line (`feas_models_summary`). No reading is
fixed for (2) and (3).

Inputs. Gemma 4 and Nemotron: the adapter (dequantized 4-bit weights in float32), the calibration run of the model,
and a passed `parity.json`. Qwen: the weights as for A0.26 step 1, either the vendor folder (full precision, `--weights
vendor`) or the dequantized 4-bit folder (`--weights mlx-4bit`), and the D1 calibration folder. With `--raw-pairs` the
raw pair counts of the same model are read from their file and printed next to the centered ones; for the vendor folder
the file must have been made from the same vendor config and index and the same calibration run.

Choices the protocol does not fix (also in the output): the share of (3) counts the mean output E times, as the part of
the summed squared norm that the mean direction accounts for; a layer with outputs of norm zero has a share of 0; the
centering uses every expert of the layer, selected or not (A0.30: "the mean output over all experts of the layer").
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from expert_soup import feas_render, feas_state
from expert_soup.calibrate import CalibrationError, CalibrationFolder
from expert_soup.feas_defs import FeasibilityError
from expert_soup.feas_level0 import distribution
from expert_soup.feas_models import DRAW, ModelsError, adapter_for, require_parity
from expert_soup.feas_models_summary import AGREE_AT_02, AGREE_AT_05
from expert_soup.feas_models_tiers import _num, _pct, pair_shares
from expert_soup.feas_pairs import (
    MIN_COSELECTED,
    PERCENTILES,
    SIMILAR_AT,
    THRESHOLDS,
    TOP_PAIRS,
    LayerPairs,
    _pair_line,
    check_layer_inputs,
    layer_pairs_from_sums,
    pair_cosine_sums_from_outputs,
    pool,
    probe_selection,
)
from expert_soup.feas_reader import sha256_file
from expert_soup.feas_state import canonical_json, write_atomic, write_result
from expert_soup.make_plan import removed_per_layer
from expert_soup.models import NAMES
from expert_soup.models.base import ModelError
from expert_soup.reference import expert_forward
from expert_soup.stats import probe_similarity_from_outputs

RATE = 50  # the REAP flags of the top pairs, as in A0.26 step 1
WEIGHTS = ("vendor", "mlx-4bit")

DEFINITIONS = {
    "centered_pairs": (
        "Centered pairs (A0.30 1): for each probe token, the output of every expert of the layer minus the mean output "
        "over all experts of the layer; then the pair counts of A0.26 step 1 on those centered outputs: the cosine of "
        "the centered outputs of two experts, averaged over the probe tokens (and over the tokens where both are "
        "selected), counts at or above 0.1, 0.2 and 0.5."
    ),
    "expert_cosine": (
        "Cosine of each expert's output with the mean output (A0.30 2): per expert of a layer, the mean over the probe "
        "tokens of the cosine between its output and the mean output over all experts of the layer, 0 on a token "
        "where either is the zero vector, shown as a distribution over the experts of the layer."
    ),
    "norm_share": (
        "Norm share of the mean output (A0.30 3): per layer, E times the sum over the probe tokens of the squared norm "
        "of the mean output, divided by the sum over the probe tokens and the experts of the squared norm of the "
        "outputs. The centered outputs add up to zero, so this is the part of the summed squared norm that the mean "
        "output accounts for."
    ),
}
CHOICES = (
    "the share of (3) counts the mean output E times (the part of the summed squared norm that the mean direction "
    "accounts for); the mean output counted once would not be a share",
    "a layer whose outputs all have norm zero has a norm share of 0",
    "the centering uses every expert of the layer, selected or not",
    "the probe tokens, the expert inputs, the selection of the co-selected variant and the REAP flags of the top pairs "
    "are those of the raw pair counts (A0.28 Tier 2 (a), A0.26 step 1)",
)


class SharedError(FeasibilityError):
    """An input of the shared-component check that does not fit. The message names the file."""


@dataclass
class SharedLayer:
    """The three measures of one layer."""

    pairs: LayerPairs  # the centered pairs
    expert_cosine: np.ndarray  # (E,) float64
    norm_share: float
    mean_energy: float  # E * sum_t |m_t|^2
    total_energy: float  # sum_t sum_e |f_e,t|^2


def centered(outputs_of: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
    """The outputs of every expert minus the mean over all the experts of the layer, token by token."""

    def outputs(chunk: torch.Tensor) -> torch.Tensor:
        raw = outputs_of(chunk)
        return raw - raw.mean(dim=0, keepdim=True)

    return outputs


def mean_output_statistics(
    outputs_of: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, experts: int, chunk_tokens: int
) -> tuple[np.ndarray, float, float]:
    """(2) and (3): the mean over tokens of the cosine of each expert's output with the mean output, and the two
    energies of the share."""
    cosine = torch.zeros(experts, dtype=torch.float64)
    mean_energy, total_energy = 0.0, 0.0
    for start in range(0, x.shape[0], chunk_tokens):
        outs = outputs_of(x[start : start + chunk_tokens])  # (E, C, H)
        mean = outs.mean(dim=0)  # (C, H)
        norms, mean_norm = outs.norm(dim=-1), mean.norm(dim=-1)  # (E, C), (C,)
        dot = torch.einsum("ech,ch->ec", outs, mean)
        scale = norms * mean_norm[None]
        cosine += (
            torch.where(scale > 0, dot / scale.clamp_min(torch.finfo(torch.float32).tiny), torch.zeros_like(dot))
            .double()
            .sum(dim=1)
        )
        mean_energy += float(experts * (mean.double() ** 2).sum())
        total_energy += float((outs.double() ** 2).sum())
    return (cosine / x.shape[0]).numpy(), mean_energy, total_energy


def adapter_outputs(adapter: Any, lw: Any) -> Callable[[torch.Tensor], torch.Tensor]:
    """The outputs of every expert of a layer of an adapter on a chunk of expert inputs."""
    return lambda chunk: adapter.expert_outputs(chunk, lw)


def weights_outputs(w: Any) -> Callable[[torch.Tensor], torch.Tensor]:
    """The outputs of every expert of a Qwen layer (`MoEWeights`) on a chunk of expert inputs."""
    experts = w.num_experts
    return lambda chunk: torch.stack(
        [expert_forward(chunk, w.gate_up_proj[e], w.down_proj[e], w.act_fn) for e in range(experts)]
    )


def shared_layer(
    outputs_of: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    selected: torch.Tensor,
    *,
    layer: int,
    experts: int,
    probe_size: int,
    top_k: int,
    counts: torch.Tensor,
    reap: torch.Tensor,
    calibration_coselect: torch.Tensor,
    n_keep: int,
    min_coselected: int = MIN_COSELECTED,
    chunk_tokens: int = 256,
) -> SharedLayer:
    """The three measures of one layer. `outputs_of(chunk)` gives the outputs of every expert (E, C, H) on the expert
    inputs `chunk` (C, D); `x` (P, D) are the probe's expert inputs; `selected` (P, E) the tokens' top-k mask."""
    check_layer_inputs(layer, experts, x.shape[1], x, counts, reap, calibration_coselect, n_keep)
    similarity = probe_similarity_from_outputs(centered(outputs_of), x, experts, chunk_tokens)
    sums, together = pair_cosine_sums_from_outputs(centered(outputs_of), x, experts, selected, chunk_tokens)
    pairs = layer_pairs_from_sums(
        layer, similarity.double().numpy(), sums, together, probe_size=probe_size, top_k=top_k, counts=counts,
        reap=reap, calibration_coselect=calibration_coselect, n_keep=n_keep, min_coselected=min_coselected,
    )  # fmt: skip
    cosine, mean_energy, total_energy = mean_output_statistics(outputs_of, x, experts, chunk_tokens)
    share = mean_energy / total_energy if total_energy > 0 else 0.0
    return SharedLayer(pairs, cosine, share, mean_energy, total_energy)


# ---- the document ---------------------------------------------------------------------------------------------------


def read_raw(path: Path | None) -> dict[str, Any] | None:
    """The pooled raw pair counts of a result file (a Tier 2 file, the control file or `level2/pairs.json`)."""
    if path is None:
        return None
    if not Path(path).is_file():
        raise SharedError(f"{path} not found")
    doc = json.loads(Path(path).read_text())
    pooled = doc["pairs"]["pooled"] if "pairs" in doc and "pooled" in doc["pairs"] else doc.get("pooled")
    if not isinstance(pooled, Mapping):
        raise SharedError(f"{path}: no pooled pair counts")
    return {
        "sha256": sha256_file(Path(path)),
        "pairs": pooled["pairs"],
        "all": {k: pooled["all"][k] for k in ("max", "p99", "p99_9", "ge_0.1", "ge_0.2", "ge_0.5")},
        "coselected": {k: pooled["coselected"][k] for k in ("eligible_pairs", "ge_0.1", "ge_0.2", "ge_0.5")},
        "shares": {"all": pair_shares(pooled["all"], pooled["pairs"])},
    }


def build_document(
    name: str,
    results: Sequence[SharedLayer],
    *,
    settings: Mapping[str, Any],
    inputs: Mapping[str, Any],
    raw: Mapping[str, Any] | None,
) -> dict[str, Any]:
    pairs = [r.pairs for r in results]
    pooled = pool(pairs)
    total = pooled["pairs"]
    pooled["shares"] = {
        "all": pair_shares(pooled["all"], total),
        "coselected_of_all_pairs": pair_shares(pooled["coselected"], total),
        "coselected_of_eligible_pairs": pair_shares(pooled["coselected"], pooled["coselected"]["eligible_pairs"]),
    }
    layers = {
        str(r.pairs.layer): {
            "layer": r.pairs.layer,
            "experts": int(r.expert_cosine.size),
            "tokens": r.pairs.probe_size,
            "expert_cosine": distribution(r.expert_cosine),
            "norm_share": r.norm_share,
            "mean_energy": r.mean_energy,
            "total_energy": r.total_energy,
        }
        for r in results
    }
    shares = [r.norm_share for r in results]
    experts = int(results[0].expert_cosine.size)
    return {
        "format": feas_state.FORMAT,
        "tool": "expert_soup.feas_models_shared",
        "amendment": "A0.30 shared-component check: centered pairs, cosine with the mean output, norm share",
        "model": name,
        "meta": {
            "settings": {
                **settings,
                "experts": experts,
                "pairs_per_layer": experts * (experts - 1) // 2,
                "probe_tokens": results[0].pairs.probe_size,
                "top_k": results[0].pairs.top_k,
                "thresholds": list(THRESHOLDS),
                "similar_pair_at": SIMILAR_AT,
                "min_coselected_tokens": MIN_COSELECTED,
                "percentiles": list(PERCENTILES),
                "top_pairs": TOP_PAIRS,
                "pair_rate_percent": RATE,
                "reading_convention": {
                    "share_at_or_above_0.5_under": AGREE_AT_05,
                    "share_at_or_above_0.2_under": AGREE_AT_02,
                },
            },
            "definitions": dict(DEFINITIONS),
            "choices": list(CHOICES),
            "inputs": dict(inputs),
            "software": feas_state.software_versions(("torch", "numpy", "scipy", "safetensors", "mlx", "mlx-lm")),
            "script": feas_state.script_hashes(),
            **feas_state.git_state(),
        },
        "layers": layers,
        "pairs": {"layers": [p.record() for p in pairs], "pooled": pooled},
        "expert_cosine": distribution(np.concatenate([r.expert_cosine for r in results])),
        "norm_share": {"mean": float(np.mean(shares)), "min": min(shares), "max": max(shares)},
        "raw_pairs": None if raw is None else dict(raw),
    }


def render_shared(doc: Mapping[str, Any]) -> str:
    meta, pooled = doc["meta"], doc["pairs"]["pooled"]
    s = meta["settings"]
    layers = {int(k): v for k, v in doc["layers"].items()}
    out = [
        f"# Shared-component check of A0.30: {doc['model']}",
        "",
        "Exploratory (A0.30). It supports no claim of section 1 of the protocol and uses no validation or test item.",
        "",
        f"- Layers: {len(layers)} MoE layers of {s['experts']} experts, top-{s['top_k']}, "
        f"{s['pairs_per_layer']:,} pairs per "
        f"layer, {s['probe_tokens']:,} probe tokens per layer; weights: {s.get('weights', 'dequantized 4-bit')}.",
        f"- Commit: {feas_render._provenance(meta)}.",
        "- Choices to be recorded by the author:",
        *[f"  - {c}" for c in meta["choices"]],
        "",
        "## Definitions",
        "",
        *[f"- {text}" for text in meta["definitions"].values()],
        "",
        f"## Centered pairs, pooled over the {pooled['layers']} layers ({pooled['pairs']:,} pairs)",
        "",
    ]
    header = [
        "pairs on",
        "tokens",
        "pairs",
        "max",
        "p99",
        "p99.9",
        "at or above 0.1",
        "at or above 0.2",
        "at or above 0.5",
    ]
    rows = []
    raw = doc["raw_pairs"]
    if raw is not None:
        rows.append(
            [
                "raw outputs",
                "all probe tokens",
                f"{raw['pairs']:,}",
                _num(raw["all"]["max"]),
                _num(raw["all"]["p99"]),
                _num(raw["all"]["p99_9"]),
            ]
            + [f"{raw['all'][f'ge_{t}']:,} ({_pct(raw['shares']['all'][f'ge_{t}'])})" for t in THRESHOLDS]
        )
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
            [
                "centered outputs",
                label,
                f"{pooled['pairs']:,}",
                _num(summary["max"]),
                _num(summary["p99"]),
                _num(summary["p99_9"]),
            ]
            + [f"{summary[f'ge_{t}']:,} ({_pct(share[f'ge_{t}'])})" for t in THRESHOLDS]
        )
    out += feas_render.table(header, rows)
    sim = pooled["similar_pairs"]
    out += [
        "",
        f"Centered pairs at or above {s['similar_pair_at']}: {sim['all']} on all probe tokens, in "
        f"{pooled['layers_with_a_similar_pair']['all']} layers; {sim['coselected']} on the co-selected tokens.",
        "",
        "### The ten highest centered pairs, pooled, on all probe tokens",
        "",
    ]
    for n, r in enumerate(pooled["top_pairs"], 1):
        out.append("- " + _pair_line(f"layer {r['layer']}, pair", r, n))
    ec = doc["expert_cosine"]
    out += [
        "",
        "## Cosine of each expert's output with the mean output",
        "",
        f"Over all {ec['n']:,} experts of all layers: q05 {ec['q05']:.3f}, q25 {ec['q25']:.3f}, q50 {ec['q50']:.3f}, "
        f"q75 {ec['q75']:.3f}, q95 {ec['q95']:.3f}, mean {ec['mean']:.3f}. Each cell below is the mean over the layers "
        "of the row of a per-layer statistic of the distribution over the experts.",
        "",
    ]
    getters = [lambda r, q=q: float(r["expert_cosine"][q]) for q in ("q05", "q50", "q95", "mean")]
    body = []
    for label, group in feas_render.layer_groups(sorted(layers)):
        body.append([label, *(feas_render.f3(float(np.mean([g(layers[k]) for k in group]))) for g in getters)])
    out += feas_render.table(["layers", "q05", "q50", "q95", "mean"], body)
    out += ["", "## Norm share of the mean output", ""]
    body = []
    for label, group in feas_render.layer_groups(sorted(layers)):
        values = [layers[k]["norm_share"] for k in group]
        body.append(
            [label, feas_render.f3(float(np.mean(values))), feas_render.f3(min(values)), feas_render.f3(max(values))]
        )
    out += feas_render.table(["layers", "mean norm share", "smallest layer", "largest layer"], body)
    ns = doc["norm_share"]
    out += [
        "",
        f"Over all layers: mean {ns['mean']:.3f}, smallest {ns['min']:.3f}, largest {ns['max']:.3f}.",
        "",
        "No reading is fixed for the cosine with the mean output and for the norm share (A0.30). The reading "
        "convention "
        "of A0.28 on the centered pairs is applied in the summary.",
        "",
        "## Per layer",
        "",
    ]
    for p in doc["pairs"]["layers"]:
        a, rec = p["all"], layers[p["layer"]]
        out.append(
            f"- layer {p['layer']}: centered pairs max {_num(a['max'])}, at or above 0.1: {a['ge_0.1']}, "
            f"0.2: {a['ge_0.2']}, "
            f"0.5: {a['ge_0.5']}; mean cosine with the mean output {rec['expert_cosine']['mean']:.3f}; norm share "
            f"{rec['norm_share']:.3f}"
        )
    return "\n".join(out) + "\n"


# ---- running it ---------------------------------------------------------------------------------------------------


def _write(out: Path, doc: Mapping[str, Any], seconds: Mapping[str, float]) -> None:
    write_result(out / "shared.json", canonical_json(doc))
    write_result(out / "shared.md", render_shared(doc))
    write_atomic(
        out / "shared.resources.json",
        canonical_json({"note": "not deterministic: wall time of one run", "seconds_by_layer": dict(seconds)}),
    )


def run_shared_model(
    model: str,
    folder: Path,
    out: Path,
    *,
    hf_repo: str | None = None,
    raw_pairs: Path | None = None,
    min_coselected: int = MIN_COSELECTED,
) -> dict[str, Any]:
    """Gemma 4 or Nemotron: the three measures on every MoE layer; writes `shared.json` and `shared.md` in `out`."""
    from expert_soup.feas_models import HF_REPOS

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
    raw_path = raw_pairs if raw_pairs is not None else (out / "tier2.json" if (out / "tier2.json").is_file() else None)
    raw = read_raw(raw_path)
    results, seconds = [], {}
    for layer in adapter.layers:
        started = time.monotonic()
        lw = adapter.layer(layer)
        probe, stats = calibration.probe(layer).float(), calibration.layer_stats(layer)
        x = adapter.expert_input(probe, lw)
        experts = lw.num_experts
        selected = adapter.selection_mask(adapter.route(probe, lw))
        results.append(
            shared_layer(
                adapter_outputs(adapter, lw),
                x,
                selected,
                layer=layer,
                experts=experts,
                probe_size=int(probe.shape[0]),
                top_k=adapter.top_k,
                counts=stats.counts(),
                reap=stats.reap_scores(),
                calibration_coselect=stats.coselect_counts,
                n_keep=experts - removed_per_layer(experts, RATE),
                min_coselected=min_coselected,
            )
        )
        del lw
        seconds[str(layer)] = round(time.monotonic() - started, 3)
        print(f"shared, layer {layer}: {seconds[str(layer)]:.1f} s", flush=True)
    inputs = {
        "model": adapter.folder.identity(),
        "calibration_meta_sha256": sha256_file(calibration.meta_path),
        "parity_sha256": sha256_file(out / "parity.json"),
        "parity_passed": parity["passed"],
    }
    doc = build_document(
        model,
        results,
        settings={"hf_repo": hf_repo or HF_REPOS[model], "weights": "dequantized 4-bit"},
        inputs=inputs,
        raw=raw,
    )
    _write(out, doc, seconds)
    return doc


def run_shared_qwen(
    weights: str, folder: Path, calibration_dir: Path, out: Path, *, name: str, raw_pairs: Path | None = None
) -> dict[str, Any]:
    """Qwen3.5-35B-A3B, vendor weights (full precision) or the dequantized 4-bit folder, with the D1 probe."""
    from expert_soup.assemble import AssembleError, VendorFolder
    from expert_soup.models.qwen4bit import Qwen4bitFolder

    if weights not in WEIGHTS:
        raise SharedError(f"weights kind {weights!r} is not one of {WEIGHTS}")
    try:
        source: Any = VendorFolder(folder) if weights == "vendor" else Qwen4bitFolder(folder)
        calibration = CalibrationFolder(calibration_dir, draw=DRAW)
    except (AssembleError, ModelError, CalibrationError, FileNotFoundError) as error:
        raise SharedError(str(error)) from error
    if tuple(calibration.layers) != tuple(source.layers):
        raise SharedError(
            f"{calibration_dir}: the calibration run covers layers {calibration.layers}, the folder has {source.layers}"
        )
    raw = read_raw(raw_pairs)
    identity: dict[str, Any] = {"calibration_meta_sha256": sha256_file(calibration.meta_path)}
    if weights == "vendor":
        identity["vendor_config_sha256"] = sha256_file(Path(folder) / "config.json")
        index = Path(folder) / "model.safetensors.index.json"
        identity["vendor_index_sha256"] = sha256_file(index) if index.is_file() else None
    else:
        identity["model"] = source.folder.identity()
    if raw_pairs is not None:
        raw_doc = json.loads(Path(raw_pairs).read_text())
        made_from = raw_doc.get("inputs") or raw_doc.get("meta", {}).get("inputs", {})
        if weights == "vendor" and any(
            made_from.get(k) != identity[k] for k in ("vendor_config_sha256", "vendor_index_sha256")
        ):
            raise SharedError(f"{raw_pairs}: made from another vendor folder than {folder}")
        if made_from.get("calibration_meta_sha256") != identity["calibration_meta_sha256"]:
            raise SharedError(f"{raw_pairs}: made from another calibration run than {calibration_dir}")
    results, seconds = [], {}
    for layer in source.layers:
        started = time.monotonic()
        w = source.layer(layer)
        probe, stats = calibration.probe(layer).float(), calibration.layer_stats(layer)
        experts = w.num_experts
        results.append(
            shared_layer(
                weights_outputs(w),
                probe,
                probe_selection(probe, w.router, w.top_k),
                layer=layer,
                experts=experts,
                probe_size=int(probe.shape[0]),
                top_k=int(w.top_k),
                counts=stats.counts(),
                reap=stats.reap_scores(),
                calibration_coselect=stats.coselect_counts,
                n_keep=experts - removed_per_layer(experts, RATE),
            )
        )
        del w
        seconds[str(layer)] = round(time.monotonic() - started, 3)
        print(f"shared, layer {layer}: {seconds[str(layer)]:.1f} s", flush=True)
    label = "full precision (vendor bf16)" if weights == "vendor" else "dequantized 4-bit"
    doc = build_document(name, results, settings={"weights": label}, inputs=identity, raw=raw)
    out.mkdir(parents=True, exist_ok=True)
    _write(out, doc, seconds)
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m expert_soup.feas_models_shared", description=__doc__.split("\n\n")[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("model", help="Gemma 4 or Nemotron (needs a passed parity.json)")
    p.add_argument("--model", required=True, choices=NAMES)
    p.add_argument("--folder", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--raw-pairs", default=None, help="default: tier2.json of the folder")
    p = sub.add_parser("qwen", help="Qwen3.5-35B-A3B, vendor or dequantized 4-bit weights")
    p.add_argument("--weights", required=True, choices=WEIGHTS)
    p.add_argument("--folder", required=True)
    p.add_argument("--calibration", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--raw-pairs", default=None)
    args = parser.parse_args(argv)
    try:
        raw = Path(args.raw_pairs) if args.raw_pairs else None
        if args.command == "model":
            run_shared_model(args.model, Path(args.folder), Path(args.out), raw_pairs=raw)
        else:
            run_shared_qwen(
                args.weights, Path(args.folder), Path(args.calibration), Path(args.out), name=args.name, raw_pairs=raw
            )
    except (FeasibilityError, FileExistsError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{args.out}: shared written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
