"""Lazy reader of the vendor's full-precision safetensors folder, for the feasibility look (A0.17).

The real model is 71.9 GB in 14 shards on a 48 GB machine, so nothing here loads a shard. A tensor is read through the
safetensors slice API (`get_slice`), which maps the file and copies only the rows asked for, and a stacked expert tensor
is converted to float32 chunk by chunk into one preallocated array. The only tensors read are the ones a caller names:
Level 0 names `experts.gate_up_proj` and `experts.down_proj` of one layer, Level 1 names the seven tensors of one MoE
block (`MoEWeights`).

Two layouts are known, as in the tiny fixture and the vendor checkpoint: `model.language_model.layers.N...` (vendor, a
`text_config` in the config) and the flat `model.layers.N...` of `save_pretrained(save_original_format=False)`. One
tensor per expert is refused. The naming rules are the same as those of `VendorFolder` in `expert_soup/assemble.py`;
they are repeated here because that module is another agent's work in progress and imports MLX.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from expert_soup.feas_defs import FeasibilityError
from expert_soup.weights import MoEWeights

INDEX_NAME = "model.safetensors.index.json"
_SINGLE_FILE = "model.safetensors"


class FeasReaderError(FeasibilityError):
    """A folder or a request that the reader cannot serve as it is. The message names the folder and the item."""


def peak_rss_bytes() -> int:
    """Highest resident memory of this process so far in bytes (`ru_maxrss` is bytes on macOS, kilobytes on Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


def current_rss_bytes() -> int | None:
    """Resident memory of this process now, in bytes, from `ps`; None when `ps` is not available."""
    try:
        done = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return int(done.stdout.strip()) * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def folder_identity(folder: Path) -> dict[str, Any]:
    """What identifies a model folder without reading its weights: hashes of config and index, sizes of the files."""
    index = folder / INDEX_NAME
    return {
        "config_sha256": sha256_file(folder / "config.json"),
        "index_sha256": sha256_file(index) if index.is_file() else None,
        "files": {p.name: p.stat().st_size for p in sorted(folder.glob("*.safetensors"))},
    }


class VendorReader:
    """The vendor folder: its config, its tensor index, and lazy reads by tensor name."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        config_path = self.folder / "config.json"
        if not config_path.is_file():
            raise FeasReaderError(f"{config_path} not found: {self.folder} is not a model folder")
        self.config: dict[str, Any] = json.loads(config_path.read_text())
        text = self.config.get("text_config", self.config)
        try:
            self.top_k = int(text["num_experts_per_tok"])
            self.num_experts = int(text["num_experts"])
            activation = text["hidden_act"]
        except KeyError as error:
            raise FeasReaderError(f"{config_path}: {error.args[0]!r} is missing") from error
        if activation != "silu":
            raise FeasReaderError(f"{config_path}: hidden_act {activation!r}, only silu is known")
        self._files = self._tensor_files()
        self.prefix = self._detect_prefix()
        self.layers = self._moe_layers()

    # ---- the folder ---------------------------------------------------------------------------------------------

    def _tensor_files(self) -> dict[str, Path]:
        index = self.folder / INDEX_NAME
        if index.is_file():
            files = {}
            for name, file_name in json.loads(index.read_text())["weight_map"].items():
                path = self.folder / file_name
                if not path.is_file():
                    raise FeasReaderError(f"{index} names {file_name} for {name}, and {path} is missing")
                files[name] = path
            return files
        single = self.folder / _SINGLE_FILE
        if not single.is_file():
            raise FeasReaderError(f"{self.folder}: no {INDEX_NAME} and no {_SINGLE_FILE}")
        with safe_open(str(single), framework="pt") as handle:
            return dict.fromkeys(handle.keys(), single)

    def _detect_prefix(self) -> str:
        prefixes = {
            n[: n.index("layers.")] for n in self._files if n.endswith(".mlp.experts.gate_up_proj") and "layers." in n
        }
        if len(prefixes) > 1:
            raise FeasReaderError(f"{self.folder}: stacked experts under several prefixes {sorted(prefixes)}")
        if prefixes:
            return prefixes.pop()
        if any(".mlp.experts.0.gate_proj.weight" in n and not n.startswith("mtp.") for n in self._files):
            raise FeasReaderError(
                f"{self.folder} holds one tensor per expert; the reader takes the stacked layout of the vendor "
                "checkpoint (experts.gate_up_proj, experts.down_proj)"
            )
        raise FeasReaderError(f"{self.folder}: no stacked MoE experts found")

    def _moe_layers(self) -> tuple[int, ...]:
        found = sorted(
            int(n[len(self.prefix) :].split(".")[1])
            for n in self._files
            if n.startswith(f"{self.prefix}layers.") and n.endswith(".mlp.experts.gate_up_proj")
        )
        self.layers = tuple(found)
        for layer in found:
            for name in self.names(layer).values():
                if name not in self._files:
                    raise FeasReaderError(f"{self.folder}: MoE layer {layer} has no tensor {name}")
        return tuple(found)

    def names(self, layer: int) -> dict[str, str]:
        """The seven tensor names of the MoE block of one layer, by the field of `MoEWeights` they fill."""
        if layer not in self.layers:
            raise FeasReaderError(f"{self.folder}: layer {layer} is not a MoE layer; the MoE layers are {self.layers}")
        base = f"{self.prefix}layers.{layer}.mlp."
        return {
            "router": base + "gate.weight",
            "gate_up_proj": base + "experts.gate_up_proj",
            "down_proj": base + "experts.down_proj",
            "shared_gate_proj": base + "shared_expert.gate_proj.weight",
            "shared_up_proj": base + "shared_expert.up_proj.weight",
            "shared_down_proj": base + "shared_expert.down_proj.weight",
            "shared_expert_gate": base + "shared_expert_gate.weight",
        }

    def identity(self) -> dict[str, Any]:
        """`folder_identity` of the vendor folder."""
        return folder_identity(self.folder)

    # ---- tensors ------------------------------------------------------------------------------------------------

    def tensor_info(self, name: str) -> tuple[str, tuple[int, ...]]:
        """Dtype tag (`BF16`, `F32`) and shape of one tensor from the file header; no data is read."""
        with safe_open(str(self._files[name]), framework="pt") as handle:
            piece = handle.get_slice(name)
            return piece.get_dtype(), tuple(piece.get_shape())

    def read_rows(self, name: str, start: int, stop: int) -> torch.Tensor:
        """Rows `start` to `stop` (exclusive) of a tensor along its first axis, in the stored dtype, by lazy slice."""
        rows = self.tensor_info(name)[1][0]
        if not 0 <= start < stop <= rows:
            raise FeasReaderError(f"{name}: rows {start} to {stop} asked from a tensor of {rows} rows")
        with safe_open(str(self._files[name]), framework="pt") as handle:
            return handle.get_slice(name)[start:stop]

    def read_float32(self, name: str, chunk_rows: int = 16) -> torch.Tensor:
        """A tensor converted to float32 `chunk_rows` rows at a time into one preallocated array.

        The peak is the float32 tensor plus one stored-dtype chunk, never a second full copy.
        """
        if chunk_rows < 1:
            raise ValueError(f"chunk_rows must be at least 1, got {chunk_rows}")
        _, shape = self.tensor_info(name)
        out = torch.empty(shape, dtype=torch.float32)
        for start in range(0, shape[0], chunk_rows):
            stop = min(start + chunk_rows, shape[0])
            out[start:stop] = self.read_rows(name, start, stop).float()
        return out

    def check_layer_shapes(self, layer: int) -> tuple[int, int, int]:
        """(experts, hidden size, expert width) of one layer from the headers; an error names tensor and layer."""
        names = self.names(layer)
        e, h = self.tensor_info(names["router"])[1]
        if e != self.num_experts:
            raise FeasReaderError(
                f"{self.folder}: layer {layer} has {e} router rows, the config says {self.num_experts} experts"
            )
        width = self.tensor_info(names["down_proj"])[1][2]
        expected = {"gate_up_proj": (e, 2 * width, h), "down_proj": (e, h, width)}
        for field, shape in expected.items():
            got = self.tensor_info(names[field])[1]
            if got != shape:
                raise FeasReaderError(
                    f"{self.folder}: layer {layer} {names[field]} has shape {got}, the router says {shape}"
                )
        return e, h, width

    def moe_weights(self, layer: int, chunk_rows: int = 16) -> MoEWeights:
        """The seven tensors of the MoE block of one layer in float32, shapes checked against the headers first."""
        self.check_layer_shapes(layer)
        tensors = {}
        for field, name in self.names(layer).items():
            tensors[field] = self.read_float32(name, chunk_rows)
        return MoEWeights(top_k=self.top_k, **tensors)
