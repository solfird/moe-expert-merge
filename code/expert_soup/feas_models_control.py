"""The precision control of A0.28: the Level 0 weight measures and the pair counts of A0.26 step 1, recomputed from the
dequantized 4-bit weights of Qwen (`models/full-4bit`) and printed next to the full-precision values already on file
(`feasibility/level0.json`, `feasibility/level2/pairs.json`).

    python -m expert_soup.feas_models_control --folder models/full-4bit --calibration feasibility/calibration \
        --level0 feasibility/level0.json --pairs feasibility/level2/pairs.json --out feasibility/models

Same code as the full-precision runs: `feas_level0.h3_statistics` for the weights and `feas_pairs.analyze_layer` for
the pairs, on the same probe and the same calibration statistics of draw D1 (the probe and the statistics come from the
4-bit model in both runs). Only the weights differ: the vendor bf16 values in the earlier runs, the dequantized 4-bit
values (router and experts, float32) here. Level 0 is the raw table: A0.28 lists four measures and no alignment.

Refusals: a calibration run, a Level 0 file or a pairs file that does not fit the folder (layers, experts, pair counts),
an output that exists with other content.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from expert_soup import feas_render, feas_state
from expert_soup.calibrate import CalibrationError, CalibrationFolder
from expert_soup.feas_defs import FeasibilityError
from expert_soup.feas_level0 import _block, h3_statistics
from expert_soup.feas_models_tiers import _num, _pct, level0_means, pair_shares
from expert_soup.feas_pairs import MIN_COSELECTED, RATE, THRESHOLDS, analyze_layer, pool
from expert_soup.feas_reader import folder_identity, sha256_file
from expert_soup.feas_state import canonical_json, write_result
from expert_soup.make_plan import removed_per_layer
from expert_soup.models.base import ModelError
from expert_soup.models.qwen4bit import Qwen4bitFolder

DRAW = 1

CHOICES = (
    "Level 0 is the raw table only: A0.28 lists four measures and no alignment",
    "the router of the 4-bit conversion is 4 bits (the fixed recipe of A0.14), and the probe selections use its "
    "dequantized rows; the full-precision run used the vendor bf16 rows",
    "the calibration statistics, the probe and the REAP kept set are those of the earlier run (draw D1 of the 4-bit "
    "model); only the weights change",
    "the full-precision values are read from the files on file, not recomputed",
)


class ControlError(FeasibilityError):
    """An input of the control that does not fit. The message names the file."""


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ControlError(f"{path} not found")
    return json.loads(path.read_text())


def run_layers(
    qwen: Qwen4bitFolder, calibration: CalibrationFolder, *, chunk_entries: int
) -> tuple[dict[str, Any], list[Any], dict[str, float]]:
    """Per layer: the Level 0 raw record and the step 1 pairs from the dequantized weights."""
    n_keep = qwen.num_experts - removed_per_layer(qwen.num_experts, RATE)
    records, results, seconds = {}, [], {}
    for layer in qwen.layers:
        started = time.monotonic()
        w = qwen.layer(layer)
        stats = calibration.layer_stats(layer)
        stat = h3_statistics(w.gate_up_proj, w.down_proj, chunk_entries=chunk_entries, where=f"layer {layer}")
        records[str(layer)] = {
            "layer": layer,
            "experts": w.num_experts,
            "pairs": w.num_experts * (w.num_experts - 1) // 2,
            "raw": _block(stat),
        }
        results.append(
            analyze_layer(
                layer, w, calibration.probe(layer), stats.counts(), stats.reap_scores(), stats.coselect_counts,
                n_keep=n_keep, min_coselected=MIN_COSELECTED,
            )
        )  # fmt: skip
        del w
        seconds[str(layer)] = round(time.monotonic() - started, 3)
        print(f"control, layer {layer}: {seconds[str(layer)]:.1f} s", flush=True)
    return records, results, seconds


def full_precision_block(level0: Mapping[str, Any], pairs: Mapping[str, Any]) -> dict[str, Any]:
    """The values on file: Level 0 raw (means over layers of the per-layer medians) and the pooled pair counts."""
    layers = {int(k): v for k, v in level0["layers"].items()}
    pooled = {**pairs["pooled"], "shares": None}
    total = pooled["pairs"]
    pooled["shares"] = {
        "all": pair_shares(pooled["all"], total),
        "coselected_of_all_pairs": pair_shares(pooled["coselected"], total),
        "coselected_of_eligible_pairs": pair_shares(pooled["coselected"], pooled["coselected"]["eligible_pairs"]),
    }
    return {"level0": level0_means(layers), "pairs": {"pooled": pooled, "layers": pairs["layers"]}}


def build_control_document(
    records: Mapping[str, Any],
    results: Sequence[Any],
    *,
    full: Mapping[str, Any],
    inputs: Mapping[str, Any],
) -> dict[str, Any]:
    pooled = pool(results)
    total = pooled["pairs"]
    pooled["shares"] = {
        "all": pair_shares(pooled["all"], total),
        "coselected_of_all_pairs": pair_shares(pooled["coselected"], total),
        "coselected_of_eligible_pairs": pair_shares(pooled["coselected"], pooled["coselected"]["eligible_pairs"]),
    }
    layers = {int(k): v for k, v in records.items()}
    experts = results[0].counts.shape[0]
    layer_records = [r.record() for r in results]
    per_layer = {}
    for t in THRESHOLDS:
        key = f"ge_{t}"
        per_layer[key] = max(
            abs(a["all"][key] - b["all"][key]) for a, b in zip(layer_records, full["pairs"]["layers"], strict=True)
        )
    return {
        "format": feas_state.FORMAT,
        "tool": "expert_soup.feas_models_control",
        "amendment": "A0.28 precision control: Qwen3.5-35B-A3B, dequantized 4-bit weights against the values on file",
        "meta": {
            "settings": {
                "experts": experts,
                "layers": sorted(layers),
                "probe_tokens": results[0].probe_size,
                "top_k": results[0].top_k,
                "rate_percent": RATE,
                "thresholds": list(THRESHOLDS),
                "min_coselected_tokens": MIN_COSELECTED,
            },
            "choices": list(CHOICES),
            "inputs": dict(inputs),
            "software": feas_state.software_versions(("torch", "numpy", "scipy", "safetensors", "mlx", "mlx-lm")),
            "script": feas_state.script_hashes(),
            **feas_state.git_state(),
        },
        "tier1": {"layers": dict(records), "level0": level0_means(layers)},
        "pairs": {"layers": layer_records, "pooled": pooled},
        "full_precision": full,
        "comparison": {"largest_layer_difference_of_a_count": per_layer},
    }


def render_control(doc: Mapping[str, Any]) -> str:
    full, now = doc["full_precision"], doc["tier1"]["level0"]
    pooled, pooled_full = doc["pairs"]["pooled"], full["pairs"]["pooled"]
    s = doc["meta"]["settings"]
    out = [
        "# Precision control of A0.28: Qwen3.5-35B-A3B, dequantized 4-bit weights against the full-precision values",
        "",
        "Exploratory (A0.28). It supports no claim of section 1 of the protocol.",
        "",
        "The weights read here are the dequantized 4-bit weights of `models/full-4bit` (router and experts, float32). "
        "The full-precision values are those of `feasibility/level0.json` and `feasibility/level2/pairs.json`, read "
        "and not recomputed. The probe and the calibration statistics (draw D1) are the same in both.",
        "",
        f"- Layers: {len(s['layers'])} MoE layers of {s['experts']} experts, top-{s['top_k']}, {s['probe_tokens']:,} "
        "probe tokens per layer.",
        f"- Commit: {feas_render._provenance(doc['meta'])}.",
        "- Choices to be recorded by the author:",
        *[f"  - {c}" for c in doc["meta"]["choices"]],
        "",
        "## Level 0, raw weights",
        "",
        "Mean over the layers of the per-layer median (q50) of each statistic, to three decimals.",
        "",
    ]
    rows = [
        [name, f"{full['level0'][name]:.3f}", f"{now[name]:.3f}", f"{now[name] - full['level0'][name]:+.4f}"]
        for name in now
    ]
    out += feas_render.table(["measure", "full precision (on file)", "4-bit weights", "difference"], rows)
    out += ["", "## Pair counts of A0.26 step 1, all probe tokens and co-selected tokens", ""]
    header = [
        "tokens",
        "weights",
        "pairs",
        "max",
        "p99",
        "p99.9",
        "at or above 0.1",
        "at or above 0.2",
        "at or above 0.5",
    ]
    rows = []
    for label, key, shares_key in (
        ("all probe tokens", "all", "all"),
        ("co-selected tokens (shares of all pairs)", "coselected", "coselected_of_all_pairs"),
    ):
        for weights, block in (("full precision (on file)", pooled_full), ("4-bit weights", pooled)):
            summary, share = block[key], block["shares"][shares_key]
            rows.append(
                [
                    label,
                    weights,
                    f"{block['pairs']:,}",
                    _num(summary["max"]),
                    _num(summary["p99"]),
                    _num(summary["p99_9"]),
                ]
                + [f"{summary[f'ge_{t}']:,} ({_pct(share[f'ge_{t}'])})" for t in THRESHOLDS]
            )
    out += feas_render.table(header, rows)
    out += [
        "",
        "Eligible co-selected pairs (at least 20 tokens with both selected): "
        f"{pooled_full['coselected']['eligible_pairs']:,} with the full-precision weights, "
        f"{pooled['coselected']['eligible_pairs']:,} with the 4-bit weights.",
        f"Pairs at or above 0.5 (similar pairs): {pooled_full['similar_pairs']['all']} and "
        f"{pooled['similar_pairs']['all']} on all probe tokens; {pooled_full['similar_pairs']['coselected']} and "
        f"{pooled['similar_pairs']['coselected']} on the co-selected tokens.",
        "Largest difference, over the layers, of the count of a layer between the two weights: "
        + ", ".join(
            f"at or above {t}: {doc['comparison']['largest_layer_difference_of_a_count'][f'ge_{t}']}"
            for t in THRESHOLDS
        )
        + ".",
        "",
        "### The ten highest pairs on all probe tokens, 4-bit weights",
        "",
    ]
    from expert_soup.feas_pairs import _pair_line

    for n, r in enumerate(pooled["top_pairs"], 1):
        out.append("- " + _pair_line("layer " + str(r["layer"]) + ", pair", r, n))
    return "\n".join(out) + "\n"


def run_control(
    folder: Path, calibration_dir: Path, level0_path: Path, pairs_path: Path, out: Path, *, chunk_entries: int = 1 << 18
) -> dict[str, Any]:
    try:
        qwen = Qwen4bitFolder(folder)
        calibration = CalibrationFolder(calibration_dir, draw=DRAW)
    except (ModelError, CalibrationError) as error:
        raise ControlError(str(error)) from error
    level0, pairs = _read(level0_path), _read(pairs_path)
    if tuple(calibration.layers) != tuple(qwen.layers):
        raise ControlError(
            f"{calibration_dir}: the calibration run covers layers {calibration.layers}, the folder has {qwen.layers}"
        )
    if sorted(int(k) for k in level0["layers"]) != list(qwen.layers):
        raise ControlError(f"{level0_path}: its layers are not the MoE layers of {folder}")
    if [r["layer"] for r in pairs["layers"]] != list(qwen.layers) or pairs["settings"]["experts"] != qwen.num_experts:
        raise ControlError(f"{pairs_path}: its layers or its expert count are not those of {folder}")
    records, results, seconds = run_layers(qwen, calibration, chunk_entries=chunk_entries)
    inputs = {
        "model": folder_identity(Path(folder)),
        "calibration_meta_sha256": sha256_file(calibration.meta_path),
        "level0_sha256": sha256_file(level0_path),
        "pairs_sha256": sha256_file(pairs_path),
    }
    doc = build_control_document(records, results, full=full_precision_block(level0, pairs), inputs=inputs)
    write_result(out / "qwen-4bit-control.json", canonical_json(doc))
    write_result(out / "qwen-4bit-control.md", render_control(doc))
    feas_state.write_atomic(
        out / "qwen-4bit-control.resources.json",
        canonical_json({"note": "not deterministic: wall time of one run", "seconds_by_layer": seconds}),
    )
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m expert_soup.feas_models_control", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("--folder", required=True, help="models/full-4bit (read, never written)")
    parser.add_argument("--calibration", required=True, help="feasibility/calibration (draw D1)")
    parser.add_argument("--level0", required=True, help="feasibility/level0.json")
    parser.add_argument("--pairs", required=True, help="feasibility/level2/pairs.json")
    parser.add_argument("--out", required=True, help="feasibility/models")
    args = parser.parse_args(argv)
    try:
        run_control(Path(args.folder), Path(args.calibration), Path(args.level0), Path(args.pairs), Path(args.out))
    except (FeasibilityError, FileExistsError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{args.out}: qwen-4bit-control written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
