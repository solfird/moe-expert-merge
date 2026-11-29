"""Calibration runner: one calibration draw through the 4-bit model (PROTOCOL 2.2, A0.14).

For each prompt of `items/calibration.D<n>.json` the model generates greedily, up to a token limit, with the taps of
`mlx_taps` on. The statistics cover the prompt and the generated tokens, as the model computed them in 4 bits.

Prompts. The texts are read through `tools/draw_items.py` (`CALIBRATION`, `text_sha256`, a `Source`), as
`soup_eval/items.py` reads the evaluation items, and each text is checked against the hash the draw recorded. A
prompt is the raw text in one user turn of the chat template of the evaluation (`soup_eval.prompts.chat_prompt_ids`,
thinking off, no system prompt, no task template). Prompts run in the order of the item file (code, math, general).

Files written to the output folder, for draw n (a run folder holds one or more draws):

    completions.D<n>.jsonl      the leakage-audit format of `tools/leakage_audit.py`: {"source", "id", "text"} per line
    hope.D<n>.h5                HOPE's observation file, from `stats.write_hope_file`
    layer_stats.D<n>.safetensors  every field of `stats.LayerStats`, names `layer<L>.<field>` for each MoE layer L:
                                `coselect_counts` (E, E) int64, `norm_prod_sums` (E, E) float64, `gate_sums`,
                                `norm_sums`, `norm_square_sums`, `gate_norm_sums`, `gate_norm_square_sums` (E,) float64,
                                `output_sums` (E, H) float64 (the sum of the output of each expert over the tokens that
                                selected it), `total_tokens` (1,) int64. Selection counts are the diagonal of
                                `coselect_counts`.
    constants.D<n>.safetensors  `layer<L>.constants` (E, H) float32: mean output of each expert (B-const); an expert
                                that was never selected has the zero vector
    probe.D<n>.safetensors      `layer<L>.probe` (P, H) float32, the hidden states that enter the MoE block at the P
                                token positions of the shared probe, and `layer<L>.positions` (P,) int64, the positions
                                in the stream of tokens (prompts and completions in run order). P = 2,048, sampled with
                                seed = the draw number (A0.14); every layer reads the same positions
    meta.D<n>.json              settings, counts, the count of ties, identity of the inputs, SHA-256 of the files above;
                                written last: its presence means the run is complete. No time, no duration: two runs
                                give the same bytes.

Ties (A0.14). A tie at the k-th place is equality of the k-th and the (k+1)-th largest router probability of a token at
a layer, in the dtype the model computes them in (bf16 for the 4-bit model). k is the model's top-k (8). The count is
over (layer, token) pairs; `examined` is the number of pairs. The router is re-evaluated from the hidden state that the
tap sees, with the lines of `mlx_side.block_parts`.

Resumption. After every `checkpoint_every` prompts (default 1) the state is written to `<out>/_state/`: a snapshot of
the statistics, of the probe and of the tie counts (`snapshot.<done>.safetensors`), and `progress.json` with the
fingerprint of the run (settings, identity, prompts) and the records of the finished prompts. A new call with the same
fingerprint continues after the last finished prompt. Anything else is refused. The buffers of the statistics are
flushed at the end of every prompt, so the order of the float additions is the same with or without a stop, and the
resumed run equals the uninterrupted one byte for byte (tests).

Memory (estimate, real model). The 4-bit model 20.4 GB; statistics 40 layers x (256 x 256 x 16 + 256 x 2,048 x 8 B) =
40 x 5.2 MB = 0.21 GB; probe 40 x 2,048 x 2,048 x 4 B = 0.67 GB; one snapshot is built beside them (about 0.9 GB);
per-prompt buffers hold T x 8 x 2,048 x 4 B per layer before they are added, 65 KB per token and layer, so 2.6 MB per
token over 40 layers: a prompt of 800 tokens needs 2 GB. About 25 GB in all. Disk: one snapshot (0.9 GB) at a time,
the finished run 1.0 GB.

Choices the protocol does not fix (also in `meta`): prompt order; the chat template of the evaluation for the prompt;
`reap` handed to a build is float64 (the type of the sums; a float32 copy could tie two scores that differ);
`checkpoint_every`; the tie is counted on the probabilities of the model's own dtype.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file

from expert_soup.build import LayerInputs
from expert_soup.mlx_side import BlockParts, moe_blocks
from expert_soup.mlx_taps import (
    CALIBRATION_SOURCES,
    CalibrationPrompt,
    CompletionRecord,
    ProbeSampler,
    StatsCollector,
    greedy_generate,
    tapped,
    write_completions,
)
from expert_soup.stats import LayerStats, write_hope_file

PROBE_SIZE = 2048  # A0.14
DEFAULT_FLUSH_TOKENS = 256  # the default of `StatsCollector`
META_VERSION = 1
STATE_DIR = "_state"
PROMPT_ORDER = "item file order: code, math, general"
_STATS_FIELDS = (
    "coselect_counts",
    "norm_prod_sums",
    "gate_sums",
    "norm_sums",
    "norm_square_sums",
    "gate_norm_sums",
    "gate_norm_square_sums",
    "output_sums",
)


class CalibrationError(ValueError):
    """An item file, a folder or a request that the calibration cannot use as it is."""


def probe_seed(draw: int) -> int:
    """A0.14: the seed of the shared probe is the draw number."""
    return draw


@dataclass(frozen=True)
class CalibrationSettings:
    draw: int
    max_new_tokens: int
    probe_size: int = PROBE_SIZE
    flush_tokens: int = DEFAULT_FLUSH_TOKENS
    checkpoint_every: int = 1  # prompts between two snapshots; it changes no result

    def __post_init__(self) -> None:
        for name, low in (("draw", 1), ("max_new_tokens", 0), ("probe_size", 1), ("flush_tokens", 1)):
            if getattr(self, name) < low:
                raise CalibrationError(f"{name} must be at least {low}, got {getattr(self, name)}")
        if self.checkpoint_every < 1:
            raise CalibrationError(f"checkpoint_every must be at least 1, got {self.checkpoint_every}")


@dataclass(frozen=True)
class CalibrationText:
    source: str
    id: int
    text: str


# ---- the item file -------------------------------------------------------------------------------------------


def load_calibration_texts(items_dir: str | Path, draw: int, source: Any) -> list[CalibrationText]:
    """The prompts of one draw as raw texts, in the order of the item file, each checked against its recorded hash.

    `source` is a `Source` of `tools/draw_items.py` (the hub in a real run, small tables in the tests).
    """
    from soup_eval.items import draw_items

    di = draw_items()
    path = Path(items_dir) / f"calibration.D{draw}.json"
    if not path.is_file():
        raise CalibrationError(f"item file {path} not found")
    content = json.loads(path.read_text())
    name = path.name
    for key, expected in (("role", "calibration"), ("draw", draw)):
        if content.get(key) != expected:
            raise CalibrationError(f"{name}: {key} is {content.get(key)!r}, expected {expected!r}")
    specs = {s.name: s for s in di.CALIBRATION}
    blocks = content.get("sources")
    if not isinstance(blocks, list) or [b.get("name") for b in blocks] != list(CALIBRATION_SOURCES):
        raise CalibrationError(
            f"{name}: sources must be {list(CALIBRATION_SOURCES)}, found "
            f"{[b.get('name') for b in blocks] if isinstance(blocks, list) else blocks!r}"
        )
    if content.get("count") != sum(len(b["items"]) for b in blocks):
        raise CalibrationError(f"{name}: count {content.get('count')} is not the number of items")
    texts: list[CalibrationText] = []
    for block in blocks:
        texts.extend(_source_texts(di, source, specs[block["name"]], block, name))
    return texts


def _source_texts(di: Any, source: Any, spec: Any, block: Mapping[str, Any], file_name: str) -> list[CalibrationText]:
    where = f"{file_name}: source {spec.name}"
    for key, expected in (("dataset", spec.repo), ("config", spec.config), ("split", spec.split)):
        if block.get(key) != expected:
            raise CalibrationError(f"{where}: {key} is {block.get(key)!r}, the protocol has {expected!r}")
    items = block["items"]
    if block.get("count") != len(items):
        raise CalibrationError(f"{where}: count {block.get('count')} but {len(items)} items")
    if block.get("ids") != [it["id"] for it in items]:
        raise CalibrationError(f"{where}: the ids list and the ids of the items differ")
    if source.revision(spec.repo) != block["revision"]:
        raise CalibrationError(f"{where}: the source reads {spec.repo} at another revision than the file pins")
    columns = [spec.text_column, *([spec.keep_where[0]] if spec.keep_where else [])]
    table = source.load(spec.repo, spec.config, spec.split, list(dict.fromkeys(columns)))
    if spec.keep_where:
        column, value = spec.keep_where
        rows = [r for r, v in enumerate(table[column]) if v == value]
    else:
        rows = list(range(len(table[spec.text_column])))
    texts = []
    for item in items:
        item_id = item["id"]
        if not 0 <= item_id < len(rows):
            raise CalibrationError(f"{where} item {item_id}: outside the {len(rows)} rows of the split")
        row = rows[item_id]
        if "row" in item and item["row"] != row:
            raise CalibrationError(f"{where} item {item_id}: the recorded row {item['row']} is row {row} of the split")
        text = str(table[spec.text_column][row])
        if di.text_sha256(text) != item["sha256"]:
            raise CalibrationError(
                f"{where} item {item_id}: the text does not match the recorded hash (wrong revision or row)"
            )
        texts.append(CalibrationText(spec.name, int(item_id), text))
    return texts


def item_file_meta(items_dir: str | Path, draw: int) -> dict[str, Any]:
    """What the meta file records about the item file: its name and SHA-256 and the Dolly category counts (A0.1)."""
    path = Path(items_dir) / f"calibration.D{draw}.json"
    if not path.is_file():
        raise CalibrationError(f"item file {path} not found")
    blocks = json.loads(path.read_text())["sources"]
    return {
        "item_file": {"name": path.name, "sha256": _sha256(path)},
        "category_counts": {b["name"]: b["category_counts"] for b in blocks if "category_counts" in b},
    }


def prompts_from_texts(tokenizer: Any, texts: Sequence[CalibrationText]) -> list[CalibrationPrompt]:
    """Chat-template the raw texts with the call of the evaluation (`soup_eval.prompts.chat_prompt_ids`)."""
    from soup_eval.prompts import chat_prompt_ids

    return [CalibrationPrompt(t.source, t.id, tuple(chat_prompt_ids(tokenizer, t.text))) for t in texts]


# ---- ties at the k-th place --------------------------------------------------------------------------------------


def tie_count(probs: mx.array, k: int) -> tuple[int, int]:
    """(tokens, ties): the number of rows of `probs` (..., E) and how many have the k-th and (k+1)-th largest equal."""
    if probs.shape[-1] <= k:
        raise ValueError(f"a tie at place {k} needs more than {k} experts, got {probs.shape[-1]}")
    ordered = mx.sort(probs, axis=-1)
    tie = ordered[..., -k] == ordered[..., -(k + 1)]
    return int(tie.size), int(mx.sum(tie).item())


class TieCounter:
    """Counts the ties at the k-th place of the top-k, per MoE layer, from the sink of `mlx_taps.tapped`."""

    def __init__(self, model: nn.Module, scores: Mapping[int, Callable[[mx.array], mx.array]] | None = None) -> None:
        """`scores` (layer -> function of the hidden state that gives the values the top-k ranks) is given for a model
        whose gate is not the softmax gate of Qwen3.5 (A0.28); the default is that softmax."""
        if scores is None:
            scores = {
                i: (lambda x, gate=block.gate: mx.softmax(gate(x), axis=-1, precise=True))  # the line of `block_parts`
                for i, block in moe_blocks(model).items()
            }
        self._scores = dict(scores)
        self.examined = dict.fromkeys(self._scores, 0)
        self.ties = dict.fromkeys(self._scores, 0)
        self.k: int | None = None

    def sink(self, layer: int, x: mx.array, parts: BlockParts) -> None:
        probs = self._scores[layer](x)
        k = int(parts.index.shape[-1])
        if self.k not in (None, k):
            raise CalibrationError(f"layers select {self.k} and {k} experts: no single top-k")
        self.k = k
        examined, ties = tie_count(probs, k)
        self.examined[layer] += examined
        self.ties[layer] += ties


# ---- collector with a state ----------------------------------------------------------------------------------


class ResumableProbe(ProbeSampler):
    """`ProbeSampler` whose state can be written and read back (the tokens it holds, with their keys)."""

    def state(self) -> dict[int, dict[str, np.ndarray]]:
        return {
            layer: {
                "seen": np.array([self._seen[layer]], dtype=np.int64),
                "keys": self._keys[layer].astype(np.uint64, copy=False),
                "index": self._index[layer].astype(np.int64, copy=False),
                "rows": self._rows[layer],
            }
            for layer in self._seen
            if layer in self._keys
        }

    def restore(self, layer: int, seen: int, keys: np.ndarray, index: np.ndarray, rows: np.ndarray) -> None:
        self._seen[layer] = seen
        self._keys[layer], self._index[layer], self._rows[layer] = keys.copy(), index.copy(), rows.copy()


class PromptCollector(StatsCollector):
    """`StatsCollector` that flushes at the end of every prompt, counts the ties, and has a state.

    The flush at each prompt end makes the float additions depend on the prompts only, so a run that stops and resumes
    at a prompt boundary gives the same sums as one that does not.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        probe_size: int,
        probe_seed: int,
        flush_tokens: int = DEFAULT_FLUSH_TOKENS,
        experts: Mapping[int, int] | None = None,
        tie_scores: Mapping[int, Callable[[mx.array], mx.array]] | None = None,
    ) -> None:
        super().__init__(
            model, probe_size=probe_size, probe_seed=probe_seed, flush_tokens=flush_tokens, experts=experts
        )
        self._probe = ResumableProbe(probe_size, probe_seed)
        self.ties = TieCounter(model, tie_scores)

    def sink(self, layer: int, x: mx.array, parts: BlockParts) -> None:
        super().sink(layer, x, parts)
        self.ties.sink(layer, x, parts)

    @property
    def layers(self) -> list[int]:
        """The MoE layers, in order."""
        return sorted(self._experts)

    def end_prompt(self) -> None:
        """Add what the prompt left in the buffers."""
        for layer in self._experts:
            if self._buffer[layer]:
                self._flush(layer, self._buffer[layer][0][2].shape[-1])

    def state(self) -> dict[str, np.ndarray]:
        """Everything the run has accumulated, as named arrays. Empty before the first prompt has ended."""
        out: dict[str, np.ndarray] = {}
        probe = self._probe.state()  # type: ignore[attr-defined]
        for layer, stats in self._stats.items():
            for field in _STATS_FIELDS:
                out[f"layer{layer}.stats.{field}"] = getattr(stats, field).numpy()
            out[f"layer{layer}.stats.total_tokens"] = np.array([stats.total_tokens], dtype=np.int64)
            for name, array in probe.get(layer, {}).items():
                out[f"layer{layer}.probe.{name}"] = array
            out[f"layer{layer}.ties.examined"] = np.array([self.ties.examined[layer]], dtype=np.int64)
            out[f"layer{layer}.ties.count"] = np.array([self.ties.ties[layer]], dtype=np.int64)
        return out

    def restore(self, state: Mapping[str, np.ndarray]) -> None:
        for layer, experts in self._experts.items():
            if f"layer{layer}.stats.total_tokens" not in state:
                raise CalibrationError(f"the snapshot has no statistics for layer {layer}")
            counts = state[f"layer{layer}.stats.coselect_counts"]
            if counts.shape[0] != experts:
                raise CalibrationError(f"the snapshot holds {counts.shape[0]} experts at layer {layer}, not {experts}")
            stats = LayerStats(experts, state[f"layer{layer}.stats.output_sums"].shape[1])
            for field in _STATS_FIELDS:
                setattr(stats, field, torch.from_numpy(state[f"layer{layer}.stats.{field}"].copy()))
            stats.total_tokens = int(state[f"layer{layer}.stats.total_tokens"][0])
            self._stats[layer] = stats
            self._probe.restore(  # type: ignore[attr-defined]
                layer,
                int(state[f"layer{layer}.probe.seen"][0]),
                state[f"layer{layer}.probe.keys"],
                state[f"layer{layer}.probe.index"],
                state[f"layer{layer}.probe.rows"],
            )
            self.ties.examined[layer] = int(state[f"layer{layer}.ties.examined"][0])
            self.ties.ties[layer] = int(state[f"layer{layer}.ties.count"][0])


# ---- files ------------------------------------------------------------------------------------------------------


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    _write_json(tmp, obj)
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _final_names(draw: int) -> dict[str, str]:
    return {
        "completions": f"completions.D{draw}.jsonl",
        "hope": f"hope.D{draw}.h5",
        "layer_stats": f"layer_stats.D{draw}.safetensors",
        "constants": f"constants.D{draw}.safetensors",
        "probe": f"probe.D{draw}.safetensors",
        "meta": f"meta.D{draw}.json",
    }


def _record_json(record: CompletionRecord, n_prompt: int, n_generated: int, stopped: str) -> dict[str, Any]:
    return {
        "source": record.source,
        "id": record.id,
        "text": record.text,
        "n_prompt": n_prompt,
        "n_generated": n_generated,
        "stopped": stopped,
    }


def _fingerprint(
    settings: CalibrationSettings, identity: Mapping[str, Any], prompts: Sequence[CalibrationPrompt]
) -> Any:
    fields = asdict(settings)
    del fields["checkpoint_every"]  # when snapshots are written changes no result
    prompt_hash = hashlib.sha256(
        json.dumps([(p.source, p.id, list(p.token_ids)) for p in prompts]).encode()
    ).hexdigest()
    return {"settings": fields, "identity": dict(identity), "prompts": prompt_hash}


def _check_fingerprint(path: Path, saved: Mapping[str, Any], now: Mapping[str, Any]) -> None:
    for key in ("settings", "identity", "prompts"):
        if saved[key] == now[key]:
            continue
        if key == "settings":
            for name, value in now[key].items():
                if saved[key].get(name) != value:
                    raise CalibrationError(
                        f"{path}: the folder was started with setting {name} = {saved[key].get(name)!r}, "
                        f"this run has {value!r}"
                    )
        raise CalibrationError(f"{path}: the folder was started with other {key} than this run")


@dataclass(frozen=True)
class CalibrationResult:
    folder: Path
    done: int  # prompts finished
    total: int
    complete: bool


def calibrate_draw(
    model: nn.Module,
    prompts: Sequence[CalibrationPrompt],
    settings: CalibrationSettings,
    out_dir: str | Path,
    *,
    eos_ids: Collection[int],
    decode: Any,
    identity: Mapping[str, Any],
    extra_meta: Mapping[str, Any] | None = None,
    stop_after: int | None = None,
    adapter: Any = None,
) -> CalibrationResult:
    """Run one draw and write the files of the module docstring into `out_dir`, or continue the run that began there.

    `identity` names what the results depend on besides the settings and the prompts (the model folder); it is part
    of the fingerprint. `extra_meta` is copied into the meta file. `stop_after` stops cleanly after that many prompts
    of this call, with the state written; the next call continues.

    `adapter` (None for Qwen3.5) is the per-model adapter of A0.28 (`expert_soup/models/`): it gives the expert count
    of each MoE layer (`expert_counts(model)`), the functions the ties are counted on (`tie_scores(model)`) and the
    taps (`tapped(model, sink)`); the files written are the same.
    """
    if not prompts:
        raise CalibrationError("no prompt to run")
    keys = [(p.source, p.id) for p in prompts]
    if len(set(keys)) != len(keys):
        raise CalibrationError("a prompt appears twice (same source and id)")
    out = Path(out_dir)
    names = _final_names(settings.draw)
    state_dir = out / STATE_DIR
    progress_path = state_dir / "progress.json"
    if not progress_path.exists():
        for name in (names["meta"], *(n for k, n in names.items() if k != "meta")):
            if (out / name).exists():
                raise FileExistsError(out / name)
    elif (out / names["meta"]).exists():
        raise FileExistsError(out / names["meta"])
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = _fingerprint(settings, identity, prompts)
    collector = PromptCollector(
        model,
        probe_size=settings.probe_size,
        probe_seed=probe_seed(settings.draw),
        flush_tokens=settings.flush_tokens,
        experts=None if adapter is None else adapter.expert_counts(model),
        tie_scores=None if adapter is None else adapter.tie_scores(model),
    )
    done, saved_records = 0, []
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        _check_fingerprint(progress_path, progress["fingerprint"], fingerprint)
        done, saved_records = progress["done"], progress["records"]
        if done:
            with safe_open(str(state_dir / progress["snapshot"]), framework="numpy") as handle:
                collector.restore({name: handle.get_tensor(name) for name in handle.keys()})  # noqa: SIM118
    state_dir.mkdir(exist_ok=True)

    def save_state() -> None:
        snapshot = f"snapshot.{done:06d}.safetensors"
        tmp = state_dir / f".{snapshot}.tmp"
        save_file(collector.state(), str(tmp), metadata={"format": "np"})
        os.replace(tmp, state_dir / snapshot)
        _atomic_json(
            progress_path, {"version": META_VERSION, "fingerprint": fingerprint, "done": done, "snapshot": snapshot,
                            "records": saved_records},
        )  # fmt: skip
        for old in state_dir.glob("snapshot.*.safetensors"):
            if old.name != snapshot:
                old.unlink()

    processed = 0
    with (tapped if adapter is None else adapter.tapped)(model, collector.sink):
        for prompt in prompts[done:]:
            if stop_after is not None and processed >= stop_after:
                break
            generated = greedy_generate(model, prompt.token_ids, settings.max_new_tokens, eos_ids)
            text = decode(generated)
            collector.end_prompt()
            stopped = "limit" if len(generated) >= settings.max_new_tokens else "eos"
            saved_records.append(
                _record_json(
                    CompletionRecord(prompt.source, prompt.id, text), len(prompt.token_ids), len(generated), stopped
                )
            )
            done += 1
            processed += 1
            if done % settings.checkpoint_every == 0 or done == len(prompts):
                save_state()
    if done < len(prompts):
        save_state()
        return CalibrationResult(out, done, len(prompts), False)
    _finalize(out, names, settings, collector, saved_records, identity, extra_meta or {}, prompts)
    shutil.rmtree(state_dir)
    return CalibrationResult(out, done, len(prompts), True)


def _finalize(
    out: Path,
    names: Mapping[str, str],
    settings: CalibrationSettings,
    collector: PromptCollector,
    records: Sequence[Mapping[str, Any]],
    identity: Mapping[str, Any],
    extra_meta: Mapping[str, Any],
    prompts: Sequence[CalibrationPrompt],
) -> None:
    stats = collector.finish()
    layers = collector.layers
    probes = {layer: collector.probe(layer) for layer in layers}  # refuses a probe larger than the tokens seen
    positions = {layer: collector.probe_indices(layer) for layer in layers}
    temp = {key: out / f".{name}.tmp" for key, name in names.items()}
    for path in temp.values():
        path.unlink(missing_ok=True)
    write_completions(
        temp["completions"],
        [CompletionRecord(r["source"], r["id"], r["text"]) for r in records],
    )
    write_hope_file(temp["hope"], stats)
    stat_arrays: dict[str, np.ndarray] = {}
    constants: dict[str, np.ndarray] = {}
    probe_arrays: dict[str, np.ndarray] = {}
    for layer, layer_stats in zip(layers, stats, strict=True):
        for field in _STATS_FIELDS:
            stat_arrays[f"layer{layer}.{field}"] = getattr(layer_stats, field).numpy()
        stat_arrays[f"layer{layer}.total_tokens"] = np.array([layer_stats.total_tokens], dtype=np.int64)
        constants[f"layer{layer}.constants"] = layer_stats.constants().numpy()
        probe_arrays[f"layer{layer}.probe"] = probes[layer].numpy()
        probe_arrays[f"layer{layer}.positions"] = positions[layer].astype(np.int64)
    save_file(stat_arrays, str(temp["layer_stats"]), metadata={"format": "np"})
    save_file(constants, str(temp["constants"]), metadata={"format": "np"})
    save_file(probe_arrays, str(temp["probe"]), metadata={"format": "np"})
    for key in ("completions", "hope", "layer_stats", "constants", "probe"):
        os.replace(temp[key], out / names[key])
    meta = _meta(out, names, settings, collector, records, identity, extra_meta, prompts, layers)
    _atomic_json(out / names["meta"], meta)


def _meta(
    out: Path,
    names: Mapping[str, str],
    settings: CalibrationSettings,
    collector: PromptCollector,
    records: Sequence[Mapping[str, Any]],
    identity: Mapping[str, Any],
    extra_meta: Mapping[str, Any],
    prompts: Sequence[CalibrationPrompt],
    layers: Sequence[int],
) -> dict[str, Any]:
    ties = collector.ties
    by_source = {s: sum(1 for p in prompts if p.source == s) for s in CALIBRATION_SOURCES}
    return {
        "version": META_VERSION,
        "draw": settings.draw,
        "settings": asdict(settings),
        "probe": {
            "size": settings.probe_size,
            "seed": probe_seed(settings.draw),
            "positions_per_layer": settings.probe_size,
        },
        "layers": list(layers),
        "prompts": {
            "count": len(prompts),
            "by_source": by_source,
            "order": PROMPT_ORDER,
            "prompt_tokens": sum(r["n_prompt"] for r in records),
            "template": "soup_eval.prompts.chat_prompt_ids: one user turn, thinking off, no system prompt",
        },
        "completions": {
            "generated_tokens": sum(r["n_generated"] for r in records),
            "stopped_by_limit": sum(1 for r in records if r["stopped"] == "limit"),
            "stopped_by_eos": sum(1 for r in records if r["stopped"] == "eos"),
            "empty": sum(1 for r in records if r["n_generated"] == 0),
        },
        "tokens_per_layer": {str(layer): s.total_tokens for layer, s in zip(layers, collector.finish(), strict=True)},
        "ties": {
            "definition": "the k-th and the (k+1)-th largest router probability of a token at a layer are equal, in "
            "the dtype the model computes them in",
            "k": ties.k,
            "examined": sum(ties.examined.values()),
            "count": sum(ties.ties.values()),
            "per_layer": {str(i): {"examined": ties.examined[i], "ties": ties.ties[i]} for i in layers},
        },
        "identity": dict(identity),
        "files": {
            names[k]: _sha256(out / names[k]) for k in ("completions", "hope", "layer_stats", "constants", "probe")
        },
        "choices": [
            "prompts run in item file order",
            "the prompt is the raw text in one user turn of the evaluation chat template",
            "reap handed to a build is float64",
            "ties are counted on the probabilities of the model's own dtype",
        ],
        **dict(extra_meta),
    }


# ---- reading a run back --------------------------------------------------------------------------------------


class CalibrationFolder:
    """A finished calibration run: statistics, constants and probe of each layer, read lazily."""

    def __init__(self, folder: str | Path, draw: int | None = None) -> None:
        self.folder = Path(folder)
        metas = sorted(self.folder.glob("meta.D*.json"))
        if draw is None:
            if len(metas) != 1:
                found = [m.name for m in metas]
                raise CalibrationError(
                    f"{self.folder}: expected one meta file, found {found}: name the draw"
                    if metas
                    else f"{self.folder}: no meta file (meta.D<n>.json): the run is not finished or this is not a run"
                )
            meta_path = metas[0]
        else:
            meta_path = self.folder / f"meta.D{draw}.json"
            if not meta_path.is_file():
                raise CalibrationError(f"{meta_path} not found: no finished run for draw D{draw}")
        self.meta_path = meta_path
        self.meta: dict[str, Any] = json.loads(meta_path.read_text())
        self.draw: int = self.meta["draw"]
        self.layers: tuple[int, ...] = tuple(self.meta["layers"])
        for name, digest in self.meta["files"].items():
            path = self.folder / name
            if not path.is_file() or _sha256(path) != digest:
                raise CalibrationError(
                    f"{path} was changed after the run (its SHA-256 is not the one in {meta_path.name})"
                )
        names = _final_names(self.draw)
        self._stats_path = self.folder / names["layer_stats"]
        self._constants_path = self.folder / names["constants"]
        self._probe_path = self.folder / names["probe"]

    def _check(self, layer: int) -> None:
        if layer not in self.layers:
            raise CalibrationError(f"layer {layer} is not in {self.folder}; the MoE layers are {self.layers}")

    def layer_stats(self, layer: int) -> LayerStats:
        self._check(layer)
        with safe_open(str(self._stats_path), framework="numpy") as handle:
            counts = handle.get_tensor(f"layer{layer}.coselect_counts")
            output_sums = handle.get_tensor(f"layer{layer}.output_sums")
            stats = LayerStats(counts.shape[0], output_sums.shape[1])
            for field in _STATS_FIELDS:
                setattr(stats, field, torch.from_numpy(handle.get_tensor(f"layer{layer}.{field}").copy()))
            stats.total_tokens = int(handle.get_tensor(f"layer{layer}.total_tokens")[0])
        return stats

    def probe(self, layer: int) -> torch.Tensor:
        self._check(layer)
        with safe_open(str(self._probe_path), framework="numpy") as handle:
            return torch.from_numpy(handle.get_tensor(f"layer{layer}.probe").copy())

    def probe_positions(self, layer: int) -> np.ndarray:
        self._check(layer)
        with safe_open(str(self._probe_path), framework="numpy") as handle:
            return handle.get_tensor(f"layer{layer}.positions")

    def constants(self, layer: int) -> torch.Tensor:
        self._check(layer)
        with safe_open(str(self._constants_path), framework="numpy") as handle:
            return torch.from_numpy(handle.get_tensor(f"layer{layer}.constants").copy())

    def layer_inputs(self, layer: int) -> LayerInputs:
        """What a build reads: selection counts (int64), REAP scores (float64), probe and constants (float32)."""
        stats = self.layer_stats(layer)
        return LayerInputs(
            counts=stats.counts(), reap=stats.reap_scores(), probe=self.probe(layer), constants=self.constants(layer)
        )


# ---- command line --------------------------------------------------------------------------------------------


def _model_identity(model_dir: Path) -> dict[str, Any]:
    identity: dict[str, Any] = {"config_sha256": _sha256(model_dir / "config.json")}
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        identity["index_sha256"] = _sha256(index)
    identity["folder"] = model_dir.name
    for package in ("mlx", "mlx-lm", "torch", "transformers"):
        identity[package] = metadata.version(package)
    return identity


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m expert_soup.calibrate", description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="the Full model's 4-bit MLX folder")
    parser.add_argument("--draw", required=True, type=int, help="calibration draw number (1 to 5)")
    parser.add_argument(
        "--max-new-tokens", required=True, type=int, help="token limit of each completion (fixed by amendment A1)"
    )
    parser.add_argument("--out", required=True, help="run folder; an unfinished run in it is continued")
    parser.add_argument("--items", default=None, help="item files folder (default: items/ of the repository)")
    parser.add_argument("--checkpoint-every", type=int, default=1, help="prompts between two snapshots")
    parser.add_argument("--stop-after", type=int, default=None, help="stop cleanly after this many prompts")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from expert_soup.mlx_side import load_folder
    from expert_soup.mlx_taps import eos_ids_of
    from soup_eval.items import DEFAULT_ITEMS, ItemError, pinned_source

    args = build_parser().parse_args(argv)
    items_dir = Path(args.items) if args.items else DEFAULT_ITEMS
    try:
        settings = CalibrationSettings(args.draw, args.max_new_tokens, checkpoint_every=args.checkpoint_every)
        item_path = items_dir / f"calibration.D{args.draw}.json"
        if not item_path.is_file():
            raise CalibrationError(f"item file {item_path} not found")
        blocks = json.loads(item_path.read_text())["sources"]
        source = pinned_source({b["dataset"]: b["revision"] for b in blocks})
        texts = load_calibration_texts(items_dir, args.draw, source)
        loaded = load_folder(args.model)
        prompts = prompts_from_texts(loaded.tokenizer, texts)
        identity = {**_model_identity(Path(args.model)), "items_sha256": _sha256(item_path)}
        result = calibrate_draw(
            loaded.model,
            prompts,
            settings,
            args.out,
            eos_ids=eos_ids_of(loaded.tokenizer, loaded.config),
            decode=loaded.tokenizer.decode,
            identity=identity,
            extra_meta=item_file_meta(items_dir, args.draw),
            stop_after=args.stop_after,
        )
    except (CalibrationError, ItemError, FileExistsError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    state = "complete" if result.complete else "stopped"
    print(f"{result.folder}: {state}, {result.done} of {result.total} prompts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
