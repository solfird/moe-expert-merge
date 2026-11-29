"""MLX side, part 2: taps on the MoE blocks, statistics collection, greedy generation, the shared probe of A0.3 and
the soup-traffic diagnostic.

Taps. The router of the earlier study (`adapters.py`) sits at `layer.mlp.gate`, the experts at `layer.mlp.switch_mlp`.
A tap needs the hidden state that enters the block, the selected experts and their gates, so `TapBlock` replaces
`layer.mlp` by a block with the same children (the parameter tree does not change) whose forward pass is
`mlx_side.block_parts`, the stock block's own lines, and hands `(layer, hidden, parts)` to a sink. `tapped` puts the
taps on and takes them off, also on an exception.

Statistics. `StatsCollector` feeds `stats.LayerStats.update_from_outputs` with the top-k indices, the top-k gates and
the output of each selected expert that the model itself produced, so a 4-bit model is measured as it computes and no
expert weight is dequantized. The PyTorch hook of `stats.py` recomputes the same outputs from float weights; the tests
compare the two on the same tokens. Tokens are buffered per layer and added in batches of `flush_tokens`; the sums
do not depend on the batching beyond float rounding.

Generation (`greedy_generate`, the loop of the earlier study's `segroute.py`): one prefill call, then one token at a
time, argmax, stop at an end-of-sequence id, which is neither returned nor fed. Every returned token is fed, so
statistics cover the prompt and all generated tokens and nothing else.

Probe (A0.3). Each token gets a 64-bit key that depends only on the seed and on its position in the stream; the probe of
a layer is the `n` tokens with the smallest keys, which is a uniform sample without replacement whatever the batching.
Every layer sees the same token positions, so the probe is one set of tokens read at each layer.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from mlx_lm.models.cache import make_prompt_cache

from expert_soup.mlx_side import BlockParts, block_parts, moe_blocks, num_experts
from expert_soup.plan import LayerPlan
from expert_soup.stats import LayerStats

Sink = Callable[[int, mx.array, BlockParts], None]

CALIBRATION_SOURCES = ("code", "math", "general")  # the three sources of `calibration/completions.D<n>.jsonl`


# ---- taps -------------------------------------------------------------------------------------------------------


class TapBlock(nn.Module):
    """A MoE block with the children of `block` and a sink that sees `(layer, hidden, parts)` on every forward."""

    def __init__(self, block: nn.Module, layer: int, sink: Sink) -> None:
        super().__init__()
        self.gate = block.gate
        self.switch_mlp = block.switch_mlp
        self.shared_expert = block.shared_expert
        self.shared_expert_gate = block.shared_expert_gate
        self.top_k = block.top_k
        self.norm_topk_prob = block.norm_topk_prob
        self.num_experts = block.num_experts
        self.sharding_group = block.sharding_group
        self._layer = layer
        self._sink = sink

    def __call__(self, x: mx.array) -> mx.array:
        parts = block_parts(self, x)
        self._sink(self._layer, x, parts)
        return parts.output


@contextmanager
def tapped(model: nn.Module, sink: Sink) -> Iterator[None]:
    """Put a `TapBlock` on every MoE layer of `model` for the duration of the block, then put the originals back."""
    originals = moe_blocks(model)
    for i, block in originals.items():
        model.layers[i].mlp = TapBlock(block, i, sink)
    try:
        yield
    finally:
        for i, block in originals.items():
            model.layers[i].mlp = block


def selection_counts(model: nn.Module, ids: mx.array) -> dict[int, np.ndarray]:
    """How often each expert of each layer is selected in one forward pass over `ids` (batch, tokens). int64 (E,)."""
    experts = {i: num_experts(b) for i, b in moe_blocks(model).items()}
    counts = {i: np.zeros(e, dtype=np.int64) for i, e in experts.items()}

    def sink(layer: int, x: mx.array, parts: BlockParts) -> None:
        counts[layer] += np.bincount(np.array(parts.index).reshape(-1), minlength=experts[layer])

    with tapped(model, sink):
        mx.eval(model(ids))
    return counts


# ---- the probe of A0.3 --------------------------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


def _token_keys(seed: int, index: np.ndarray) -> np.ndarray:
    """A 64-bit key per token position: the splitmix64 finalizer of `index * golden + f(seed)`."""
    base = np.uint64((seed * _GOLDEN + 0x632BE59BD9B4E019) & _MASK64)
    with np.errstate(over="ignore"):
        z = index.astype(np.uint64) * np.uint64(_GOLDEN) + base
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


class ProbeSampler:
    """`n` hidden states per layer drawn without replacement from the stream of tokens, seeded (A0.3: n = 2,048)."""

    def __init__(self, n: int, seed: int) -> None:
        if n <= 0:
            raise ValueError(f"the probe size must be positive, got {n}")
        self.n, self.seed = n, seed
        self._seen: dict[int, int] = {}
        self._keys: dict[int, np.ndarray] = {}
        self._index: dict[int, np.ndarray] = {}
        self._rows: dict[int, np.ndarray] = {}

    def add(self, layer: int, hidden: np.ndarray) -> None:
        """Offer the next `T` tokens of a layer, `hidden` (T, H) in stream order."""
        start = self._seen.get(layer, 0)
        self._seen[layer] = start + hidden.shape[0]
        index = np.arange(start, start + hidden.shape[0], dtype=np.int64)
        keys = _token_keys(self.seed, index)
        if layer in self._keys and len(self._keys[layer]) >= self.n:
            accept = keys < self._keys[layer].max()  # only a smaller key can enter the n smallest
            keys, index, hidden = keys[accept], index[accept], hidden[accept]
        if len(keys) == 0:
            return
        if layer in self._keys:
            keys = np.concatenate([self._keys[layer], keys])
            index = np.concatenate([self._index[layer], index])
            hidden = np.concatenate([self._rows[layer], hidden])
        keep = np.lexsort((index, keys))[: self.n]
        self._keys[layer], self._index[layer] = keys[keep], index[keep]
        self._rows[layer] = np.ascontiguousarray(hidden[keep], dtype=np.float32)

    def _check(self, layer: int) -> None:
        have = self._seen.get(layer, 0)
        if have < self.n:
            raise ValueError(f"probe of {self.n} rows asked from {have} hidden states at layer {layer}")

    def indices(self, layer: int) -> np.ndarray:
        """Stream positions of the probe tokens, ascending."""
        self._check(layer)
        return np.sort(self._index[layer])

    def rows(self, layer: int) -> np.ndarray:
        """The probe, (n, H) float32, in the order of `indices`."""
        self._check(layer)
        return self._rows[layer][np.argsort(self._index[layer])]


# ---- statistics -------------------------------------------------------------------------------------------------


class StatsCollector:
    """Per-layer `LayerStats` and the shared probe, fed by the sink of `tapped`."""

    def __init__(
        self,
        model: nn.Module,
        *,
        probe_size: int = 2048,
        probe_seed: int = 0,
        flush_tokens: int = 256,
        experts: Mapping[int, int] | None = None,
    ) -> None:
        # `experts` (layer -> expert count) is given for a model whose MoE blocks are not those of Qwen3.5: A0.28
        self._experts = (
            dict(experts) if experts is not None else {i: num_experts(b) for i, b in moe_blocks(model).items()}
        )
        self._flush_tokens = flush_tokens
        self._buffer: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {i: [] for i in self._experts}
        self._buffered = dict.fromkeys(self._experts, 0)
        self._stats: dict[int, LayerStats] = {}
        self._probe = ProbeSampler(probe_size, probe_seed)
        self._result: list[LayerStats] | None = None

    def sink(self, layer: int, x: mx.array, parts: BlockParts) -> None:
        """Take one forward pass of one layer: `x` is the hidden state that enters the block."""
        if self._result is not None:
            raise RuntimeError("the collector is finished: it takes no more tokens")
        width, k = x.shape[-1], parts.index.shape[-1]
        hidden = x.astype(mx.float32).reshape(-1, width)
        index = parts.index.astype(mx.int64).reshape(-1, k)
        gates = parts.gates.astype(mx.float32).reshape(-1, k)
        outputs = parts.expert_outputs.astype(mx.float32).reshape(-1, k, width)
        mx.eval(hidden, index, gates, outputs)
        hidden_np = np.array(hidden)
        self._probe.add(layer, hidden_np)
        self._buffer[layer].append((np.array(index), np.array(gates), np.array(outputs)))
        self._buffered[layer] += hidden_np.shape[0]
        if self._buffered[layer] >= self._flush_tokens:
            self._flush(layer, width)

    def _flush(self, layer: int, width: int) -> None:
        if not self._buffer[layer]:
            return
        index, gates, outputs = (np.concatenate(part) for part in zip(*self._buffer[layer], strict=True))
        stats = self._stats.setdefault(layer, LayerStats(self._experts[layer], width))
        stats.update_from_outputs(torch.from_numpy(index), torch.from_numpy(gates), torch.from_numpy(outputs))
        self._buffer[layer], self._buffered[layer] = [], 0

    def finish(self) -> list[LayerStats]:
        """Add what is buffered and return the statistics of every MoE layer in layer order. Idempotent."""
        if self._result is None:
            for layer in self._experts:
                if self._buffer[layer]:
                    self._flush(layer, self._buffer[layer][0][2].shape[-1])
            missing = sorted(set(self._experts) - set(self._stats))
            if missing:
                raise RuntimeError(f"no tokens were collected for layers {missing}")
            self._result = [self._stats[i] for i in sorted(self._stats)]
        return self._result

    def layer_stats(self) -> list[LayerStats]:
        if self._result is None:
            raise RuntimeError("call finish() before reading the statistics")
        return self._result

    def probe(self, layer: int) -> torch.Tensor:
        """The shared probe at `layer`: (n, H) float32 hidden states of the probe tokens, in stream order."""
        return torch.from_numpy(self._probe.rows(layer))

    def probe_indices(self, layer: int) -> np.ndarray:
        return self._probe.indices(layer)


# ---- generation and calibration records ---------------------------------------------------------------------------


def eos_ids_of(tokenizer: Any, config: dict[str, Any] | None = None) -> set[int]:
    """Every id that ends a generation: the tokenizer's set, its single eos id and the config's `eos_token_id`."""
    ids = set(getattr(tokenizer, "eos_token_ids", None) or ())
    single = getattr(tokenizer, "eos_token_id", None)
    if single is not None:
        ids.add(single)
    from_config = (config or {}).get("eos_token_id")
    if from_config is not None:
        ids.update(from_config if isinstance(from_config, list) else [from_config])
    return ids


def greedy_generate(
    model: nn.Module, prompt_ids: Sequence[int], max_new_tokens: int, eos_ids: Collection[int]
) -> list[int]:
    """Greedy decoding: argmax at each step, at most `max_new_tokens` tokens, stop before an id of `eos_ids`."""
    if not len(prompt_ids):
        raise ValueError("the prompt must not be empty")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must not be negative, got {max_new_tokens}")
    cache = make_prompt_cache(model)
    logits = model(mx.array(list(prompt_ids))[None], cache=cache)
    out: list[int] = []
    for _ in range(max_new_tokens):
        nxt = mx.argmax(logits[:, -1, :], axis=-1)
        token = int(nxt.item())
        if token in eos_ids:
            break
        out.append(token)
        logits = model(nxt[None], cache=cache)  # every returned token is fed, so it is tapped
    return out


@dataclass(frozen=True)
class CalibrationPrompt:
    """A calibration prompt as token ids (the chat template is applied by the caller), with its id in the draw."""

    source: str  # "code", "math" or "general"
    id: int  # id of the prompt in items/calibration.D<n>.json
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class CompletionRecord:
    """One line of `calibration/completions.D<n>.jsonl` (format of the docstring of `tools/leakage_audit.py`)."""

    source: str
    id: int
    text: str  # the text the full model generated for this prompt


def run_calibration(
    model: nn.Module,
    prompts: Sequence[CalibrationPrompt],
    *,
    max_new_tokens: int,
    eos_ids: Collection[int],
    decode: Callable[[list[int]], str],
    collector: StatsCollector,
) -> list[CompletionRecord]:
    """Generate greedily for each prompt with the taps on: the collector sees the prompt and the generated tokens.

    Returns one record per prompt, in order. The collector is not finished here.
    """
    records = []
    with tapped(model, collector.sink):
        for prompt in prompts:
            generated = greedy_generate(model, prompt.token_ids, max_new_tokens, eos_ids)
            records.append(CompletionRecord(prompt.source, prompt.id, decode(generated)))
    return records


def write_completions(path: str | Path, records: Sequence[CompletionRecord]) -> None:
    """Write `calibration/completions.D<n>.jsonl`: one JSON object per line, `source`, `id`, `text`.

    Refuses an existing file and what the audit refuses (unknown source, id that is not an integer, a prompt twice),
    before writing anything. The three characters that `str.splitlines` treats as line ends but JSON does not escape
    (U+0085, U+2028, U+2029) are written as escapes, so a reader that splits lines the Python way sees one line per
    record.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    seen: set[tuple[str, int]] = set()
    lines = []
    for r in records:
        if r.source not in CALIBRATION_SOURCES:
            raise ValueError(f"source {r.source!r} must be one of {CALIBRATION_SOURCES}")
        if not isinstance(r.id, int) or isinstance(r.id, bool):
            raise ValueError(f"id {r.id!r} must be an integer")
        if not isinstance(r.text, str):
            raise ValueError("text must be a string")
        if (r.source, r.id) in seen:
            raise ValueError(f"{r.source} id {r.id} appears twice")
        seen.add((r.source, r.id))
        line = json.dumps({"source": r.source, "id": r.id, "text": r.text}, ensure_ascii=False)
        lines.append(line.replace("\x85", "\\u0085").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8", newline="\n")


# ---- the soup-traffic diagnostic (A0.3) -------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerTraffic:
    """Share of the top-k selections of one layer, over `selections` = tokens x k, for each new expert of a build."""

    layer: int
    selections: int
    new_share: tuple[float, ...]  # built model: selections that go to each new expert
    member_share: tuple[float, ...]  # full model: selections that go to the members of the same group, added


def soup_traffic(full: nn.Module, built: nn.Module, plans: Sequence[LayerPlan], ids: mx.array) -> list[LayerTraffic]:
    """For a stock build, the share of selections that reach each new expert against the summed share of its members
    in the full model, per layer, from one forward pass of each model over `ids` (batch, tokens)."""
    if any(p.family != "A" for p in plans):
        raise ValueError("the soup-traffic diagnostic is for stock-format (family A) builds")
    full_counts, built_counts = selection_counts(full, ids), selection_counts(built, ids)
    result = []
    for plan in plans:
        selections = int(full_counts[plan.layer].sum())
        if int(built_counts[plan.layer].sum()) != selections:
            raise ValueError("the two models did not see the same number of selections")
        new = ()
        member = ()
        if plan.new_experts:
            n_kept = len(plan.kept)
            new = tuple(float(built_counts[plan.layer][n_kept + g]) / selections for g in range(len(plan.groups)))
            member = tuple(
                float(sum(int(full_counts[plan.layer][m]) for m in group)) / selections for group in plan.groups
            )
        result.append(LayerTraffic(plan.layer, selections, new, member))
    return result
