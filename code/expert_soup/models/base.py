"""What every per-model adapter of A0.28 shares: the reader of a local MLX folder, the shapes the adapters return,
the explicit formulas of the slow references, and the interface the generic measures use.

The folder reader. A local snapshot of an `mlx-community` model holds `config.json`, `model.safetensors.index.json` and
the shards. A quantized module `p` is stored as `p.weight` (uint32, `bits` bits per field, the last axis packed),
`p.scales` and `p.biases` (one pair per `group_size` columns), and `config["quantization"]` gives the default width and
group size and, for a module the model quantizes differently, an entry named by the module path (the 8-bit router of
Gemma 4). `QuantizedFolder.linear` returns the float32 values `scale * field + bias`, one chunk of the first axis at a
time, so a stack of 128 experts never exists twice in memory. The width is read from the config and checked against the
shapes; a disagreement stops the read. Nothing is written, nothing is downloaded.

Precision (A0.28). The weights of these models are the dequantized 4-bit (or, for the Nemotron gate, bf16) values; the
full-precision files are not on disk. Every reference below computes in float32 from those values.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

INDEX_NAME = "model.safetensors.index.json"
SINGLE_FILE = "model.safetensors"
_SNAPSHOT = re.compile(r"[0-9a-f]{40}")


class ModelError(ValueError):
    """A folder, a config or a request an adapter cannot serve as it is. The message names the item."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class QuantizedFolder:
    """A local MLX model folder: config, tensor index, lazy tensors, dequantization to float32."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        config_path = self.folder / "config.json"
        if not config_path.is_file():
            raise ModelError(f"{config_path} not found: {self.folder} is not a model folder")
        self.config: dict[str, Any] = json.loads(config_path.read_text())
        self._where = self._tensor_files()
        self._arrays: dict[Path, dict[str, Any]] = {}
        parts = self.folder.absolute().parts
        self.revision: str | None = None
        for i, part in enumerate(parts[:-1]):
            if part == "snapshots" and _SNAPSHOT.fullmatch(parts[i + 1]):
                self.revision = parts[i + 1]

    # ---- the folder ---------------------------------------------------------------------------------------------

    def _tensor_files(self) -> dict[str, Path]:
        index = self.folder / INDEX_NAME
        if index.is_file():
            files = {}
            for name, file_name in json.loads(index.read_text())["weight_map"].items():
                path = self.folder / file_name
                if not path.is_file():
                    raise ModelError(f"{index} names {file_name} for {name}, and {path} is missing")
                files[name] = path
            return files
        single = self.folder / SINGLE_FILE
        if not single.is_file():
            raise ModelError(f"{self.folder}: no {INDEX_NAME} and no {SINGLE_FILE}")
        import mlx.core as mx

        return dict.fromkeys(mx.load(str(single)), single)

    def has(self, name: str) -> bool:
        return name in self._where

    def names(self) -> list[str]:
        return sorted(self._where)

    def identity(self) -> dict[str, Any]:
        """What identifies the folder without a path: hashes of config and index, sizes of the shards, the revision."""
        index = self.folder / INDEX_NAME
        return {
            "config_sha256": _sha256(self.folder / "config.json"),
            "index_sha256": _sha256(index) if index.is_file() else None,
            "files": {p.name: p.stat().st_size for p in sorted(self.folder.glob("*.safetensors"))},
            "revision": self.revision,
        }

    # ---- tensors ------------------------------------------------------------------------------------------------

    def array(self, name: str) -> Any:
        """The tensor `name` as an MLX array, lazily: nothing is read until it is evaluated."""
        if name not in self._where:
            raise ModelError(f"{self.folder}: tensor {name} is not in the index")
        import mlx.core as mx

        path = self._where[name]
        if path not in self._arrays:
            self._arrays[path] = mx.load(str(path))
        return self._arrays[path][name]

    def tensor(self, name: str) -> torch.Tensor:
        """A plain (not quantized) tensor by its full name, float32."""
        import mlx.core as mx

        return torch.from_numpy(np.array(self.array(name).astype(mx.float32)))

    def quantization(self, prefix: str) -> tuple[int, int]:
        """(bits, group size) of the quantized module `prefix`: its own entry of the config, else the default."""
        quant = self.config.get("quantization")
        if not isinstance(quant, dict):
            raise ModelError(f"{self.folder}: {prefix} has scales but the config has no `quantization` block")
        mode = quant.get("mode", "affine")
        if mode != "affine":
            raise ModelError(f"{self.folder}: quantization mode {mode!r}, only affine is read")
        entry = quant.get(prefix)
        own = entry if isinstance(entry, dict) else quant
        try:
            return int(own["bits"]), int(own["group_size"])
        except KeyError as error:
            raise ModelError(f"{self.folder}: the quantization of {prefix} has no {error.args[0]!r}") from error

    def linear(self, prefix: str, chunk: int = 16) -> torch.Tensor:
        """The float32 values of the module `prefix` (`.weight`, and `.scales`/`.biases` when it is quantized).

        The first axis is processed `chunk` rows at a time. A tensor with no scales is returned as stored."""
        import mlx.core as mx

        if chunk < 1:
            raise ModelError(f"chunk must be at least 1, got {chunk}")
        weight_name = f"{prefix}.weight"
        weight = self.array(weight_name)
        if f"{prefix}.scales" not in self._where:
            return torch.from_numpy(np.array(weight.astype(mx.float32)))
        scales, biases = self.array(f"{prefix}.scales"), self.array(f"{prefix}.biases")
        bits, group = self.quantization(prefix)
        inferred = weight.shape[-1] * 32 / (scales.shape[-1] * group)
        if inferred != bits:
            raise ModelError(
                f"{self.folder}: {weight_name} has shape {tuple(weight.shape)} and {tuple(scales.shape)} scales of "
                f"group {group}, which is {inferred:g} bits; the config says {bits} bits"
            )
        columns = scales.shape[-1] * group
        out = torch.empty((*weight.shape[:-1], columns), dtype=torch.float32)
        for start in range(0, weight.shape[0], chunk):
            stop = min(start + chunk, weight.shape[0])
            # scales and biases are cast first: with bf16 scales `mx.dequantize` rounds `scale * field + bias` to bf16,
            # which is not the value the affine map gives (a relative error up to 2^-8 on a 4-bit step)
            piece = mx.dequantize(
                weight[start:stop], scales[start:stop].astype(mx.float32), biases[start:stop].astype(mx.float32),
                group_size=group, bits=bits,
            )  # fmt: skip
            out[start:stop] = torch.from_numpy(np.array(piece))
        mx.clear_cache()
        return out


# ---- what an adapter returns --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerWeights:
    """The tensors of one MoE layer, float32. `experts` are stacked along the first axis (E); `extras` hold the small
    tensors a reference needs (norm weights, the dense branch of Gemma, the shared expert of Nemotron)."""

    layer: int
    router: torch.Tensor  # (E, H): the rows the router scores
    bias: torch.Tensor | None  # (E,): a bias that is added to the score before the top-k ranks it
    experts: dict[str, torch.Tensor]
    extras: dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def num_experts(self) -> int:
        return int(self.router.shape[0])


@dataclass(frozen=True)
class Routing:
    """What a gate gives for T tokens and k slots: the selected experts, their gates, the ranking scores (T, E)."""

    index: torch.Tensor  # (T, k) long
    gates: torch.Tensor  # (T, k) float32, the factor each expert output is multiplied by
    scores: torch.Tensor  # (T, E) float32, the value the top-k ranks


@dataclass(frozen=True)
class BlockReference:
    """The slow reference of one layer: routing, the output of each selected expert before its gate, the routed sum,
    the always-on branch and the sum the block hands on."""

    index: torch.Tensor  # (T, k)
    gates: torch.Tensor  # (T, k)
    expert_outputs: torch.Tensor  # (T, k, H)
    routed: torch.Tensor  # (T, H) gate-weighted sum of the selected experts
    shared: torch.Tensor  # (T, H) the always-on branch
    output: torch.Tensor  # (T, H) what the block returns


@dataclass(frozen=True)
class RoutedParts:
    """What a tap sees on one forward pass of one MoE layer: (..., k) index and gates, (..., k, H) expert outputs
    before the gate, (..., H) routed sum. The statistics collector reads `index`, `gates` and `expert_outputs`."""

    index: Any
    gates: Any
    expert_outputs: Any
    routed: Any


# ---- explicit formulas of the references --------------------------------------------------------------------------


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """`mx.fast.rms_norm`: x / sqrt(mean(x^2) + eps) times the weight, float32."""
    y = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    return y if weight is None else y * weight.float()


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """`mlx.nn.gelu_approx` (and `gelu_pytorch_tanh`): 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))."""
    x = x.float()
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def relu2(x: torch.Tensor) -> torch.Tensor:
    """`mlx.nn.relu2`: max(0, x) squared."""
    return torch.clamp(x.float(), min=0).square()


def sort_by_expert(index: torch.Tensor, gates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Selections ordered by expert id, so that two runtimes that order a token's slots differently compare equal."""
    order = torch.sort(index, dim=-1).indices
    return torch.gather(index, -1, order), torch.gather(gates, -1, order)


# ---- the interface ----------------------------------------------------------------------------------------------


class Adapter(ABC):
    """One model for the measures of A0.28. Every method that takes hidden states takes the (T, H) float32 states
    that enter the router of the layer (the "probe" of A0.14), and every float is float32."""

    name: str
    folder: QuantizedFolder
    layers: tuple[int, ...]  # the MoE layers, by their index in the model
    num_experts: int
    top_k: int
    hidden_size: int
    # The columns of the Tier 1 tables: column -> the expert tensors it adds up. `both` is every tensor.
    tier1_groups: Mapping[str, Sequence[str]]
    # Label of each column for a reader (the first table of the facts sheet names the tensors)
    tier1_labels: Mapping[str, str]

    @abstractmethod
    def layer(self, layer: int) -> LayerWeights:
        """Dequantized float32 tensors of one MoE layer (a few GB: one layer at a time)."""

    @abstractmethod
    def expert_input(self, hidden: torch.Tensor, lw: LayerWeights) -> torch.Tensor:
        """What the experts receive for router-input states `hidden` (the same states, or a normalization of them)."""

    @abstractmethod
    def scores_for_rows(
        self, hidden: torch.Tensor, lw: LayerWeights, rows: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        """The ranking scores (T, R) that router rows `rows` (R, H) with selection bias `bias` (R,) would get."""

    @abstractmethod
    def route(self, hidden: torch.Tensor, lw: LayerWeights) -> Routing:
        """The gate rule, vectorized: selected experts, gates, ranking scores."""

    @abstractmethod
    def expert_outputs(self, x: torch.Tensor, lw: LayerWeights) -> torch.Tensor:
        """The output of every expert on expert inputs `x` (C, H), shape (E, C, H), float32."""

    @abstractmethod
    def reference(self, hidden: torch.Tensor, lw: LayerWeights) -> BlockReference:
        """The slow reference of the layer, one token and one slot at a time, written from the vendor code."""

    @abstractmethod
    def mlx_module(self, lw: LayerWeights) -> Callable[[Any], dict[str, Any]]:
        """The model's own mlx-lm modules for this layer with the float32 weights `lw`: a function of an MLX array of
        hidden states that returns `index`, `gates`, `routed`, `shared` and `output` as MLX arrays."""

    @abstractmethod
    def tapped(self, model: Any, sink: Callable[[int, Any, RoutedParts], None]) -> AbstractContextManager[None]:
        """Put the taps on every MoE layer of a loaded mlx-lm `model` for the length of the block."""

    @abstractmethod
    def expert_counts(self, model: Any) -> dict[int, int]:
        """layer -> expert count of the MoE layers of a loaded model."""

    @abstractmethod
    def tie_scores(self, model: Any) -> dict[int, Callable[[Any], Any]]:
        """layer -> function of the router-input states that gives the values the top-k ranks, in the model's dtype."""

    def selection_mask(self, routing: Routing) -> torch.Tensor:
        """(T, E) boolean: the experts of the top-k of each token."""
        return torch.zeros(routing.scores.shape, dtype=torch.bool).scatter_(1, routing.index, True)

    def iter_layers(self) -> Iterator[LayerWeights]:
        for layer in self.layers:
            yield self.layer(layer)
