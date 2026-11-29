"""Feasibility look (amendment A0.17): Level 0 on the weights, Level 1 on one small calibration pass.

Status. Exploratory. It supports no claim of section 1 of the protocol, uses no validation or test item, and can stop
the study or remove arms only by a dated amendment. Reading rule of A0.17 for Level 1, which the summary repeats:
Level 1 measures a surrogate. A lower layer error for soups than for pruning is called "encouraging". A higher one is
called "discouraging". Neither is called a result. (A0.17)

Command lines. The lead runs them; nothing in this repository ran them on the real model.

    python -m expert_soup.feasibility level0 --vendor <vendor folder>
    python -m expert_soup.feasibility level1 --mlx-model <full 4-bit> --vendor <vendor folder> --max-new-tokens 256

`--out` defaults to `feasibility/` of the repository. `--stop-after` (level0), `--stop-after-prompts` and
`--stop-after-layers` (level1) stop cleanly after that many layers or prompts, to look at a first result; the next call
continues. `render <result.json>` prints a summary again.

Files in `--out`. `level<N>.json` (the numbers), `level<N>.md` (the summary), `level0/` or `level1/` (one file per
finished layer, each with the settings and the identity of the inputs it was made from), `level<N>.resources.json`
(seconds and peak resident memory of each layer: not deterministic, not part of the result), `level1.run.json` (the
settings and inputs of the first call), and for Level 1 `calibration/` (the files of `expert_soup/calibrate.py`,
among them `completions.D1.jsonl` in the format of the leakage audit, with the chosen prompts only). The two result
files exist only when every layer is done. A call whose settings or inputs differ from those of the files already
there is refused with a message that names the file and the setting; nothing is overwritten, nothing is recomputed.
Two runs give the same bytes (tests); a run that stopped and continued gives the bytes of one that did not. The
result files record the commit (`dirty` ignores untracked files), the SHA-256 of every source file of this tool, the
software versions and the identity of the input folders (hashes of config and index, sizes of the weight files).

What each statistic is. One sentence each; `expert_soup/feas_defs.py` holds them, a test compares them with this
docstring, and each summary repeats them in its header.

Level 0, on the full-precision weights of every MoE layer, in float32, over all pairs of experts of a layer:
- Every distribution is shown as its 5th, 25th, 50th, 75th and 95th percentiles (linear interpolation between order
  statistics) and its mean.
- Difference ratio (A0.9 a): for one expert of a layer, the norm of its weights minus the mean of the layer's experts,
  divided by the norm of its own weights, with norms taken over all entries of gate_up_proj, of down_proj, or of both
  together, in float32.
- Sign agreement (A0.9 b): for two experts of a layer, the share of weight entries where their two differences from
  the layer mean have the same sign, over all pairs of experts of the layer and over the entries of gate_up_proj, of
  down_proj, or of both; an entry where both differences are exactly zero counts as agreement and an entry where only
  one of them is zero counts as disagreement.
- Weight cosine: the cosine between the flattened weights of two experts of a layer, over all pairs of experts of the
  layer and over the entries of gate_up_proj, of down_proj, or of both.
- Mean-expert ratio: the norm of the layer's mean expert divided by the mean of the norms of the layer's experts,
  where a value far below 1 means that the experts cancel in the mean.
- Weight-matched alignment (not the probe alignment of A0.3): the hidden units of each expert are permuted by the
  Hungarian assignment that maximizes the summed Pearson correlation, between those units and the units of the
  reference expert, of the unit's input weights (its gate row followed by its up row, 2 x hidden size entries), after
  which the difference ratio, the sign agreement and the weight cosine are recomputed with the mean taken over the
  permuted experts.
- Matched correlation: for one expert, the mean over its hidden units of the Pearson correlation between a unit and
  the reference-expert unit it is paired with, before matching (unit u with unit u) and after matching.

Level 1, per layer, at 25% and 50% of the experts removed with the REAP kept set, on the probe hidden states of the
calibration pass of `expert_soup/calibrate.py`:
- Layer error: for one layer, one arm and one rate, the mean over probe tokens of the norm of the difference between
  the arm's routed output and the full layer's routed output, divided by the norm of the full layer's routed output,
  in float32 on the hidden states that the full model feeds to that layer.
- Layer cosine: the mean over probe tokens of the cosine between the arm's routed output and the full layer's routed
  output, taken as 0 for a token on which the arm's routed output is the zero vector.
- Removed gate share: the sum over probe tokens of the top-8 gates that the original router gives to the experts
  removed at that rate by the REAP kept set, divided by the sum of all top-8 gates (one per probe token).
- Removed selection share: the number of top-8 selections of the probe tokens that go to the removed experts, divided
  by the number of selections (8 times the number of probe tokens).
- Expert-output cosine (A0.9 d): the cosine between the outputs of two experts of a layer on the probe hidden states,
  averaged over probe tokens (the A0.3 similarity), shown as a distribution over pairs; within counts the pairs of
  removed experts in the same soup group of S4-avg or of B-soup4, across counts the pairs of removed experts in
  different groups.
- Spearman agreement (R1 a): the Spearman rank correlation, with average ranks for ties, between the REAP score of
  each expert and the diagonal of HOPE's F matrix, over the experts of one layer, and pooled over all experts of all
  layers taken together.
- Routing entropy ratio (arXiv 2609.04453): the mean over probe tokens of the Shannon entropy, in bits, of the
  router's softmax over all experts, divided by log2 of the number of experts.
- Beats count: the number of layers in which the layer error of a soup arm is lower than the layer error of P-REAP,
  and lower than the layer error of its control arm or arms.

Arms of Level 1 (A0.2 with the gate rules of A0.13: stock format takes the top-k over the router rows that exist and
divides the gates by their sum; redirect format keeps the original router and does not renormalize), built by
`plan.py`, `select.py` and `build.py`:
- P-REAP: the N experts with the best REAP score stay and the others are deleted; stock format, so the router keeps N
  rows, and the top-8 of the softmax over those rows gets its gates divided by their sum.
- S1-avg: N-1 experts by REAP score plus one soup, the uniform average of all removed experts, behind one new router
  row; stock format.
- S1-rep: as S1-avg with the best-REAP removed expert, unchanged, in place of the soup; same new router row.
- S4-avg: N-4 experts by REAP score plus four soups, one per group of removed experts (average-linkage clustering of
  the probe similarity), uniform average, each behind a new router row; stock format.
- S4-rep: as S4-avg with the best-REAP member of each group, unchanged; same new router rows.
- S4-align: as S4-avg after the hidden units of each member are matched to those of the group's best member on the
  probe (Hungarian assignment of activation correlations).
- B-zero: the P-REAP kept set with the original router over all rows: a selected removed expert adds nothing and the
  gates are not renormalized.
- B-const: as B-zero, and a selected removed expert adds its gate times its constant, its mean output over the
  calibration tokens that selected it.
- B-rep4: as B-zero, and a selected removed expert is answered by the best-REAP member of its group (four groups of
  the removed set), unchanged, with the sum of the gates that point to the group.
- B-soup1: as B-zero, and all removed experts are answered by one soup, the uniform average of the removed experts,
  with the sum of the selected gates.
- B-soup4: as B-rep4 with the uniform-average soup of the group in place of its best member.

Caveat. The probe hidden states come from the full model, so the error is measured one layer at a time with correct
inputs; the accumulation of error across layers is not measured.

Choices the protocol does not fix (also in the `choices` and `deviations` of the result files):
- Level 0 aligns each expert to expert 0 (`--reference-expert`); A0.9 names no reference.
- Level 0 matches hidden units by the Pearson correlation of the concatenated gate and up rows only, not of the
  columns of `down_proj`.
- Level 0 uses all pairs, not a sample: the sign agreement is a count that two matrix products give for every pair
  at once, and A0.9 says "over all pairs". The size of a sample is therefore not a choice.
- A tie rule for signs: an entry where both differences are exactly zero counts as agreement.
- Level 1 takes "the first 96 prompts (32 per source)" as the first 32 of each of the three sources, in item file
  order. The token limit has no default; the provisional value of section 2.2 is 256.
- The layer error is the mean over tokens of the per-token ratio; a zero arm output has cosine 0 and is counted.
- Controls of the beats count: S1-rep for S1-avg, S4-rep for S4-avg and S4-align, B-const for B-soup1, B-rep4 and
  B-const for B-soup4. The groups of B-rep4 and B-soup4 are the clusters of the removed set of the P-REAP kept set.
- Pooled Spearman is one correlation over all experts of all layers with the raw scores (Amazon's Figure S4).
- The routing entropy is taken on the probe tokens; its 0.85 line is the soft guideline of arXiv 2609.04453.
- A group of removed experts that no calibration token selected stops the run with the layer, the rate and the arm
  (A0.13 defines no fallback); the finished layers stay.
- The statistics of the calibration run come from the 4-bit model, the layer outputs from the vendor weights in
  float32, as the similarity of A0.18.

Memory and run time on the real model (40 layers, 256 experts, hidden size 2,048, expert width 512). Estimates.
Each layer prints its seconds, the resident memory now and the high-water mark of the process; in Level 1 that mark
includes the calibration pass.
Level 0: one layer is 256 x 1,024 x 2,048 + 256 x 2,048 x 512 = 805 M entries, 1.61 GB in bf16 and 3.22 GB in float32;
the run holds the float32 layer, a float32 copy for the aligned pass and about 1 GB of chunk temporaries, so about
7.5 GB. Measured on random tensors of this shape on an M3 Max: peak 7.3 GiB, one pass of statistics 1.1 s, a whole
layer (both passes and 255 assignments of 512 x 512) 4.3 s; add 1 to 4 s to read and convert a layer from disk, so
about 4 to 8 minutes for the 40 layers. Level 1: the calibration pass holds the 4-bit model (19.5 GB), the statistics
(0.2 GB), the probe (0.7 GB) and the buffers of a prompt (2.6 MB per token), about 22 to 26 GB, and takes the time of
96 greedy completions of at most 256 tokens, up to 24,576 generated tokens, at an unmeasured 5 to 20 tokens per
second with the taps on, so 20 to 80 minutes, plus 1 to 3 minutes for the 96 checkpoints of about 0.9 GB that
`calibrate.py` writes, one after each prompt. The model is released before the analysis. The analysis of a layer on
random tensors of the real shape took 3.0 s for the similarity and 7.1 s for the 22 arm builds and the statistics,
peak 14.1 GiB of the process, so about 7 to 10 minutes for 40 layers with the reads.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from expert_soup import feas_level0, feas_level1, feas_render, feas_state
from expert_soup.feas_defs import CONTROLS, FeasibilityError
from expert_soup.feas_reader import VendorReader, current_rss_bytes, folder_identity, peak_rss_bytes, sha256_file
from expert_soup.feas_state import REPO_ROOT, LayerStore, canonical_json, write_atomic, write_result

DEFAULT_OUT = REPO_ROOT / "feasibility"
DEFAULT_ITEMS = REPO_ROOT / "items"
_GIB = 1 << 30
_RESOURCE_NOTE = (
    "not deterministic: wall time and peak resident memory of one run on one machine; not part of the result"
)


def _load_resources(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"note": _RESOURCE_NOTE, "layers": {}}


def _record_layer_resources(path: Path, resources: dict[str, Any], layer: int, started: float, level: int) -> None:
    seconds, peak, now = time.monotonic() - started, peak_rss_bytes(), current_rss_bytes()
    resources["layers"][str(layer)] = {"seconds": round(seconds, 3), "peak_rss_bytes": peak, "rss_bytes": now}
    write_atomic(path, canonical_json(resources))
    resident = "n/a" if now is None else f"{now / _GIB:.2f} GiB"
    print(
        f"level {level}, layer {layer}: {seconds:.1f} s, resident memory now {resident}, "
        f"peak of the process so far {peak / _GIB:.2f} GiB",
        flush=True,
    )


# ---- Level 0 -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Level0Config:
    vendor: Path
    out: Path = DEFAULT_OUT
    reference_expert: int = 0
    stop_after: int | None = None  # stop cleanly after this many layers of this call; the next call continues
    chunk_entries: int = feas_level0.CHUNK_ENTRIES


@dataclass(frozen=True)
class Level0Outcome:
    folder: Path
    done: int
    total: int
    complete: bool


def run_level0(cfg: Level0Config) -> Level0Outcome:
    """Compute the H3 statistics of every MoE layer, one layer at a time, and write the result when all are done."""
    reader = VendorReader(cfg.vendor)
    if not 0 <= cfg.reference_expert < reader.num_experts:
        raise FeasibilityError(
            f"reference expert {cfg.reference_expert} is not an expert of a layer of {reader.num_experts} experts"
        )
    settings = {"reference_expert": cfg.reference_expert, "chunk_entries": cfg.chunk_entries}
    identity = reader.identity()
    store = LayerStore(cfg.out / "level0", {"level": 0, "settings": settings, "identity": identity})
    finished = set(store.done())
    resources_path = cfg.out / "level0.resources.json"
    resources = _load_resources(resources_path)
    processed = 0
    for layer in reader.layers:
        if layer in finished:
            continue
        if cfg.stop_after is not None and processed >= cfg.stop_after:
            break
        started = time.monotonic()
        names = reader.names(layer)
        reader.check_layer_shapes(layer)
        gate_up = reader.read_float32(names["gate_up_proj"])
        down = reader.read_float32(names["down_proj"])
        record = feas_level0.analyze_layer0(
            gate_up, down, layer=layer, reference=cfg.reference_expert, chunk_entries=cfg.chunk_entries
        )
        del gate_up, down
        gc.collect()
        store.save(layer, record)
        finished.add(layer)
        processed += 1
        _record_layer_resources(resources_path, resources, layer, started, 0)
    complete = all(layer in finished for layer in reader.layers)
    if complete:
        records = {layer: store.load(layer) for layer in reader.layers}
        data = assemble_level0(records, settings, identity)
        write_result(cfg.out / "level0.json", canonical_json(data))
        write_result(cfg.out / "level0.md", feas_render.render_level0(data))
    print(
        f"level 0: {len(finished)} of {len(reader.layers)} layers done, "
        f"peak resident memory of this run {peak_rss_bytes() / _GIB:.2f} GiB",
        flush=True,
    )
    return Level0Outcome(cfg.out, len(finished), len(reader.layers), complete)


def assemble_level0(
    records: dict[int, dict[str, Any]], settings: dict[str, Any], identity: dict[str, Any]
) -> dict[str, Any]:
    first = records[min(records)]
    reference = settings["reference_expert"]
    meta = {
        "layers": sorted(records),
        "experts_per_layer": first["experts"],
        "pairs_per_layer": first["pairs"],
        "settings": settings,
        "deviations": [
            "(c) uses weight-matched alignment, not the probe alignment of A0.3: Level 0 has no probe, so hidden "
            "units are matched by Hungarian assignment on the Pearson correlation of their input weights",
            f"(b) is computed over all pairs of experts ({first['pairs']:,} per layer), as A0.9 says, not over a "
            "sample",
        ],
        "choices": [
            f"reference expert of the alignment: expert {reference}; A0.9 names none",
            "an entry where both differences from the mean are exactly zero counts as sign agreement",
            "percentiles by linear interpolation",
        ],
        "identity": identity,
        "software": feas_state.software_versions(("torch", "numpy", "scipy", "safetensors")),
        "script": feas_state.script_hashes(),
        **feas_state.git_state(),
    }
    return {
        "format": feas_state.FORMAT,
        "level": 0,
        "meta": meta,
        "layers": {str(layer): records[layer] for layer in sorted(records)},
    }


# ---- Level 1 -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Level1Config:
    mlx_model: Path
    vendor: Path
    out: Path
    max_new_tokens: int
    per_source: int = 32
    draw: int = 1
    items_dir: Path | None = None
    probe_size: int = 2048
    stop_after_prompts: int | None = None
    stop_after_layers: int | None = None
    rates: tuple[int, ...] = feas_level1.RATES


@dataclass(frozen=True)
class Level1Outcome:
    folder: Path
    prompts_done: int
    prompts_total: int
    layers_done: int
    layers_total: int
    complete: bool


def select_calibration_ids(items_dir: Path, draw: int, per_source: int, skip: int = 0) -> list[tuple[str, int]]:
    """(source, id) of the first `per_source` prompts of each source of the draw, in item file order (A0.17), after
    the first `skip` of each source (A0.32: a second calibration draw takes the next unused prompts)."""
    if per_source < 1:
        raise FeasibilityError(f"per_source must be at least 1, got {per_source}")
    if skip < 0:
        raise FeasibilityError(f"skip must not be negative, got {skip}")
    path = Path(items_dir) / f"calibration.D{draw}.json"
    if not path.is_file():
        raise FeasibilityError(f"item file {path} not found")
    chosen = []
    for block in json.loads(path.read_text())["sources"]:
        if skip + per_source > len(block["items"]):
            after = f" after {skip} skipped" if skip else ""
            raise FeasibilityError(
                f"{path.name}: source {block['name']} has {len(block['items'])} items, {per_source} asked{after}"
            )
        chosen += [(block["name"], item["id"]) for item in block["items"][skip : skip + per_source]]
    return chosen


def _check_run_file(path: Path, record: dict[str, Any]) -> None:
    """The first call writes the settings and the identity of the inputs; a later call must match them exactly."""
    if not path.is_file():
        write_atomic(path, canonical_json(record))
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    for name, value in record["settings"].items():
        if saved["settings"].get(name) != value:
            raise FeasibilityError(
                f"{path}: started with {name} = {saved['settings'].get(name)!r}, this run has {value!r}"
            )
    if saved != json.loads(canonical_json(record)):
        raise FeasibilityError(
            f"{path}: started with other inputs than this run (the model folder, the vendor folder or the item file "
            "is not the same)"
        )


def _run_calibration(
    cfg: Level1Config, items_dir: Path, ids: list[tuple[str, int]], identity: dict[str, Any], calib_dir: Path,
    source: Any, tokenizer: Any,
) -> tuple[int, int]:  # fmt: skip
    """Greedy completions of the chosen prompts with the taps on; resumes per prompt. Returns (done, total)."""
    from expert_soup import calibrate
    from expert_soup.mlx_side import load_folder
    from expert_soup.mlx_taps import eos_ids_of

    if source is None:
        from soup_eval.items import pinned_source

        blocks = json.loads((items_dir / f"calibration.D{cfg.draw}.json").read_text())["sources"]
        source = pinned_source({b["dataset"]: b["revision"] for b in blocks})
    by_key = {(t.source, t.id): t for t in calibrate.load_calibration_texts(items_dir, cfg.draw, source)}
    loaded = load_folder(cfg.mlx_model)
    tok = tokenizer if tokenizer is not None else loaded.tokenizer
    prompts = calibrate.prompts_from_texts(tok, [by_key[key] for key in ids])
    settings = calibrate.CalibrationSettings(cfg.draw, cfg.max_new_tokens, probe_size=cfg.probe_size)
    result = calibrate.calibrate_draw(
        loaded.model,
        prompts,
        settings,
        calib_dir,
        eos_ids=eos_ids_of(tok, loaded.config),
        decode=tok.decode,
        identity=identity,
        extra_meta=calibrate.item_file_meta(items_dir, cfg.draw),
        stop_after=cfg.stop_after_prompts,
    )
    del loaded
    gc.collect()
    import mlx.core as mx

    mx.clear_cache()
    return result.done, result.total


def run_level1(cfg: Level1Config, *, source: Any = None, tokenizer: Any = None) -> Level1Outcome:
    """Calibration pass on a subset of draw D<n>, then the analysis of every MoE layer; resumable at both steps.

    `source` (a dataset source of `tools/draw_items.py`) and `tokenizer` replace the pinned hub source and the tokenizer
    of the MLX folder; the tests use them, a real run does not.
    """
    from expert_soup.calibrate import CalibrationError, CalibrationFolder

    items_dir = Path(cfg.items_dir) if cfg.items_dir else DEFAULT_ITEMS
    ids = select_calibration_ids(items_dir, cfg.draw, cfg.per_source)
    reader = VendorReader(cfg.vendor)
    identity = {
        "mlx_model": folder_identity(Path(cfg.mlx_model)),
        "vendor": reader.identity(),
        "items_sha256": sha256_file(items_dir / f"calibration.D{cfg.draw}.json"),
    }
    settings = {
        "draw": cfg.draw,
        "per_source": cfg.per_source,
        "max_new_tokens": cfg.max_new_tokens,
        "probe_size": cfg.probe_size,
        "rates": list(cfg.rates),
    }
    _check_run_file(cfg.out / "level1.run.json", {"settings": settings, "identity": identity})
    calib_dir = cfg.out / "calibration"
    meta_path = calib_dir / f"meta.D{cfg.draw}.json"
    resources_path = cfg.out / "level1.resources.json"
    resources = _load_resources(resources_path)
    if meta_path.is_file():
        done = total = len(ids)
    else:
        print(
            f"level 1: calibration of {len(ids)} prompts, up to {cfg.max_new_tokens} new tokens each; "
            f"progress in {calib_dir / '_state' / 'progress.json'}",
            flush=True,
        )
        started = time.monotonic()
        done, total = _run_calibration(
            cfg, items_dir, ids, {"mlx_model": identity["mlx_model"], "items_sha256": identity["items_sha256"]},
            calib_dir, source, tokenizer,
        )  # fmt: skip
        resources["calibration"] = {"seconds": round(time.monotonic() - started, 3), "peak_rss_bytes": peak_rss_bytes()}
        write_atomic(resources_path, canonical_json(resources))
        print(f"level 1: calibration {done} of {total} prompts", flush=True)
    if done < total:
        return Level1Outcome(cfg.out, done, total, 0, len(reader.layers), False)
    try:
        folder = CalibrationFolder(calib_dir, cfg.draw)
    except CalibrationError as error:
        raise FeasibilityError(str(error)) from error
    if tuple(reader.layers) != tuple(folder.layers):
        raise FeasibilityError(
            f"the vendor folder {cfg.vendor} has MoE layers {tuple(reader.layers)}, the calibration run in "
            f"{calib_dir} has {tuple(folder.layers)}"
        )
    store = LayerStore(
        cfg.out / "level1",
        {"level": 1, "settings": settings, "identity": {**identity, "calibration_meta_sha256": sha256_file(meta_path)}},
    )
    finished = set(store.done())
    processed = 0
    for layer in reader.layers:
        if layer in finished:
            continue
        if cfg.stop_after_layers is not None and processed >= cfg.stop_after_layers:
            break
        started = time.monotonic()
        weights = reader.moe_weights(layer)
        record = feas_level1.analyze_layer1(
            weights,
            folder.layer_stats(layer),
            folder.probe(layer),
            folder.constants(layer),
            layer=layer,
            rates=cfg.rates,
        )
        del weights
        gc.collect()
        store.save(layer, record)
        finished.add(layer)
        processed += 1
        _record_layer_resources(resources_path, resources, layer, started, 1)
    complete = all(layer in finished for layer in reader.layers)
    if complete:
        records = {layer: store.load(layer) for layer in reader.layers}
        data = assemble_level1(records, settings, identity, json.loads(meta_path.read_text()), sha256_file(meta_path))
        write_result(cfg.out / "level1.json", canonical_json(data))
        write_result(cfg.out / "level1.md", feas_render.render_level1(data))
    print(
        f"level 1: {len(finished)} of {len(reader.layers)} layers done, "
        f"peak resident memory of this run {peak_rss_bytes() / _GIB:.2f} GiB",
        flush=True,
    )
    return Level1Outcome(cfg.out, done, total, len(finished), len(reader.layers), complete)


def assemble_level1(
    records: dict[int, dict[str, Any]],
    settings: dict[str, Any],
    identity: dict[str, Any],
    calibration: dict[str, Any],
    calibration_sha256: str,
) -> dict[str, Any]:
    layers = sorted(records)
    pooled = feas_level1.pooled_spearman([records[layer]["r1"] for layer in layers])
    stripped = {
        str(layer): {
            **records[layer],
            "r1": {k: v for k, v in records[layer]["r1"].items() if k not in ("f_diag", "reap")},
        }
        for layer in layers
    }
    meta = {
        "layers": layers,
        "settings": settings,
        "calibration": {
            "prompts": calibration["prompts"]["count"],
            "by_source": calibration["prompts"]["by_source"],
            "prompt_tokens": calibration["prompts"]["prompt_tokens"],
            "generated_tokens": calibration["completions"]["generated_tokens"],
            "stopped_by_limit": calibration["completions"]["stopped_by_limit"],
            "stopped_by_eos": calibration["completions"]["stopped_by_eos"],
            "empty": calibration["completions"]["empty"],
            "ties": {k: calibration["ties"][k] for k in ("k", "examined", "count")},
            "meta_sha256": calibration_sha256,
            "files": calibration["files"],
        },
        "controls": {soup: list(controls) for soup, controls in CONTROLS.items()},
        "deviations": [
            f"prompts: the first {settings['per_source']} prompts of each source of draw D{settings['draw']} in item "
            "file order, as A0.17 says (32 per source); the completions file holds these prompts only",
            "the REAP kept set and the hidden states come from the 4-bit model (A0.19: our own conversion of the "
            "full model); the layer outputs are computed from the full-precision vendor weights in float32 (A0.18 "
            "does the same for the similarity)",
        ],
        "choices": [
            "layer error is the mean over probe tokens of the per-token ratio of norms, not a ratio of summed norms",
            "the cosine of a zero routed output with the full output is 0, and the tokens concerned are counted",
            "controls of the beats count: S1-avg against S1-rep, S4-avg and S4-align against S4-rep, B-soup1 against "
            "B-const, B-soup4 against B-rep4 and B-const",
            "pooled Spearman: one correlation over the experts of all layers with the raw scores, as in Amazon's "
            "Figure S4",
            "routing entropy is measured on the probe tokens, not on all calibration tokens",
            f"token limit of the completions: {settings['max_new_tokens']}, given on the command line",
            "ties in the beats count are not counted as lower",
        ],
        "identity": identity,
        "software": feas_state.software_versions(("torch", "numpy", "scipy", "safetensors", "mlx", "mlx-lm")),
        "script": feas_state.script_hashes(),
        **feas_state.git_state(),
    }
    return {"format": feas_state.FORMAT, "level": 1, "meta": meta, "layers": stripped, "pooled": pooled}


# ---- command line --------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m expert_soup.feasibility", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    out_help = "result folder (default: feasibility/ of the repository)"
    level0 = sub.add_parser("level0", help="H3 diagnostic on the full-precision weights, no inference")
    level0.add_argument("--vendor", required=True, help="the vendor's full-precision safetensors folder")
    level0.add_argument("--out", default=str(DEFAULT_OUT), help=out_help)
    level0.add_argument("--reference-expert", type=int, default=0, help="expert the others are aligned to")
    level0.add_argument("--stop-after", type=int, default=None, help="stop cleanly after this many layers")
    level1 = sub.add_parser("level1", help="one small calibration pass, then the layer-by-layer analysis")
    level1.add_argument("--mlx-model", required=True, help="the Full model's 4-bit MLX folder")
    level1.add_argument("--vendor", required=True, help="the vendor's full-precision safetensors folder")
    level1.add_argument("--out", default=str(DEFAULT_OUT), help=out_help)
    level1.add_argument("--max-new-tokens", required=True, type=int, help="token limit of each completion")
    level1.add_argument("--per-source", type=int, default=32, help="prompts per source (A0.17: 32)")
    level1.add_argument("--draw", type=int, default=1, help="calibration draw (A0.17: 1)")
    level1.add_argument("--items", default=None, help="item files folder (default: items/ of the repository)")
    level1.add_argument("--probe-size", type=int, default=2048, help="probe tokens per layer (A0.14: 2,048)")
    level1.add_argument("--stop-after-prompts", type=int, default=None, help="stop cleanly after this many prompts")
    level1.add_argument("--stop-after-layers", type=int, default=None, help="stop cleanly after this many layers")
    render = sub.add_parser("render", help="print the Markdown summary of a level0.json or level1.json")
    render.add_argument("result", help="path of the JSON result")
    return parser


def _render_command(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("level") == 0:
        return feas_render.render_level0(data)
    if data.get("level") == 1:
        return feas_render.render_level1(data)
    raise FeasibilityError(f"{path}: level {data.get('level')!r} is not 0 or 1")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    errors: tuple[type[BaseException], ...] = (FeasibilityError, FileExistsError)
    if args.command == "level1":
        from expert_soup.calibrate import CalibrationError
        from soup_eval.items import ItemError

        errors += (CalibrationError, ItemError)
    try:
        if args.command == "render":
            print(_render_command(Path(args.result)), end="")
            return 0
        if args.command == "level0":
            outcome0 = run_level0(
                Level0Config(Path(args.vendor), Path(args.out), args.reference_expert, args.stop_after)
            )
            complete, done, total = outcome0.complete, outcome0.done, outcome0.total
            folder, unit = outcome0.folder, "layers"
        else:
            outcome1 = run_level1(
                Level1Config(
                    Path(args.mlx_model), Path(args.vendor), Path(args.out), args.max_new_tokens, args.per_source,
                    args.draw, Path(args.items) if args.items else None, args.probe_size, args.stop_after_prompts,
                    args.stop_after_layers,
                )
            )  # fmt: skip
            complete, done, total = outcome1.complete, outcome1.layers_done, outcome1.layers_total
            folder, unit = outcome1.folder, f"layers ({outcome1.prompts_done} of {outcome1.prompts_total} prompts)"
    except errors as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{folder}: {'complete' if complete else 'stopped'}, {done} of {total} {unit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
