"""Assemble the 4-bit MLX folder of a family A arm without writing a full-precision checkpoint (A0.3, A0.14).

Why. The tested path (`build.py`, `save_pretrained`, `mlx_side.convert_checkpoint`) writes the whole model in full
precision for each arm: 71.9 GB for Qwen3.5-35B-A3B, more than the free disk. MLX quantizes each expert, each row and
each group of 64 columns alone (`tests/test_mlx_convert.py`, `mx.quantize` test), so the packed bytes of an expert
depend on that expert's bf16 values only. A kept expert therefore has the same packed bytes in the Full model's own
4-bit conversion and in a built model, and only the new experts and the new router rows have to be quantized.

Inputs: the vendor's full-precision safetensors folder (read lazily, the 7 MoE tensors of one layer at a time, nothing
else), the folder of the Full model's 4-bit conversion, the plan of the whole model (family A) and a function from a
layer number to its `LayerInputs` (selection counts, REAP scores, probe, constants).

Output, per MoE layer (12 tensors `switch_mlp.{gate,up,down}_proj.{weight,scales,biases}` and
`gate.{weight,scales,biases}`):
- the kept experts and their router rows are the packed bytes of the Full conversion, sliced along the expert axis;
- every other slot (soups, representatives, folded anchors, new router rows) is built by `build.py` in float32, stored
  in the dtype of the vendor tensors, cast to bf16 and quantized with the recipe of A0.14 (4 bits, group size 64,
  affine) by `mx.quantize`, the call that `mlx-lm` makes.
Every other tensor of the model, the tokenizer files and the README are copied from the Full conversion. The config is
the Full conversion's with the new expert count. The order of the tensors, the shard rule (5 GiB, in tensor order) and
the file names are those of `mlx_lm.utils.save_model`, so for the tiny fixture the folder is identical to
`convert(save_pretrained(build))` file by file (tests/test_assemble.py). One extra file, `assembly.json`, records the
inputs and the choices below.

Check that the copy is sound. A kept expert is copied from a conversion that this module did not make. Each layer
re-quantizes every copied expert and router row from the vendor tensors and compares the result with the copy. If the
Full conversion was made from other weights, or the independence of the quantization failed on real weights, the
assembly stops and names the layer, the expert and the tensor. This costs one quantization of the kept experts per
layer on the GPU.

Memory and disk. One layer at a time: the 7 tensors of a layer (256 experts, bf16: 1.07 GB gate_up, 0.54 GB down, 2.1
MB router, 6.3 MB shared expert), the float32 working copies of the merge, the 12 packed tensors of the layer (at most
0.45 GB), and the output shard being written (at most 5 GiB, then released). Estimates for the real model, from the
shapes (hidden 2048, expert width 512, 256 experts, 40 layers): a group of m removed experts needs about
m x 3.1 M x (2 + 4) bytes during its merge (the largest group is the single soup of S1: m = 129 to 192, 2.4 to 3.5
GB), TIES holds about six float32 copies of a group of 30 to 60 experts (1 to 2 GB). Peak resident memory is expected
between 8 and 14 GiB (shard 5 GiB + vendor layer 1.6 GiB + merge 2 to 4 GiB + packed layer 0.5 GiB). Output size,
exact for a plan (`planned_total_size`, which the command line prints before it starts, and checked against the free
disk before the first byte is written): Full 20.39 GB (public conversion, measured by its
index) minus 40 x (256 - N) x 1,769,472 bytes (one packed expert) minus 40 x (256 - N) x 1,152 (one packed router
row): N = 192 gives 15.9 GB, N = 128 gives 11.3 GB. The temporary folder is on the same volume as the result.

Choices the protocol does not fix (recorded in `assembly.json` under `choices`):
- the order of the tensors and the shard layout follow `mlx_lm.utils.save_model`; the file order is read from the
  parameter tree of the Full conversion loaded lazily by `mlx_lm.utils.load_model`;
- the integrity check above;
- a copy of a representative (S1-rep, S4-rep) is quantized from the build and not sliced from the Full conversion;
  the two are equal bit for bit (tested), A0.3 lists representatives among the new experts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import shutil
import struct
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import torch
from mlx.utils import tree_flatten
from mlx_lm.utils import MAX_FILE_SIZE_GB, load_model
from safetensors import safe_open

from expert_soup.build import LayerInputs, StockLayer, build_stock_layer
from expert_soup.mlx_side import PUBLIC_QUANTIZATION
from expert_soup.plan import LayerPlan, PlanError, plans_to_json
from expert_soup.weights import MoEWeights

DEFAULT_MAX_SHARD_BYTES = MAX_FILE_SIZE_GB << 30  # the rule of mlx-lm 0.32.2: 5 GiB
MANIFEST_NAME = "assembly.json"
INDEX_NAME = "model.safetensors.index.json"
_CHECK_CHUNK = 16  # experts quantized at a time in the integrity check and for the new experts
_SAFETENSORS_DTYPES = {mx.bfloat16: "BF16", mx.float16: "F16", mx.float32: "F32", mx.uint32: "U32"}
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_PARTS = ("weight", "scales", "biases")

CHOICES = (
    "the order of the tensors and the shard layout follow mlx_lm.utils.save_model; the order is the parameter tree "
    "of the Full conversion loaded lazily by mlx_lm.utils.load_model",
    "every kept expert and router row copied from the Full conversion is compared with a fresh quantization of the "
    "vendor tensors before it is used",
    "a representative copy (S1-rep, S4-rep) is quantized from the build, not sliced from the Full conversion",
    "files of the Full conversion other than the weights, the index and the config (tokenizer, README, generation "
    "config) are copied unchanged",
)


class AssembleError(ValueError):
    """An input that the assembler cannot use as it is. The message names the folder and the item."""


# ---- the vendor folder ------------------------------------------------------------------------------------------


class VendorFolder:
    """The vendor's full-precision safetensors folder. Tensors are read one at a time, by name, on request.

    Two layouts are known: the vendor checkpoint (`model.language_model.layers.N...`, stacked experts, a `text_config`
    in the config) and the flat text-only layout of `save_pretrained` with `save_original_format=False`
    (`model.layers.N...`). One tensor per expert is refused.
    """

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        config_path = self.folder / "config.json"
        if not config_path.is_file():
            raise AssembleError(f"{config_path} not found: {self.folder} is not a model folder")
        self.config: dict[str, Any] = json.loads(config_path.read_text())
        text = self.config.get("text_config", self.config)
        try:
            self.top_k = int(text["num_experts_per_tok"])
            self.num_experts = int(text["num_experts"])
            activation = text["hidden_act"]
        except KeyError as error:
            raise AssembleError(f"{config_path}: {error.args[0]!r} is missing") from error
        if activation != "silu":
            raise AssembleError(f"{config_path}: hidden_act {activation!r}, only silu is known")
        self._files = self._tensor_files()
        self.prefix = self._detect_prefix()
        self.layers = self._moe_layers()

    def _tensor_files(self) -> dict[str, Path]:
        index = self.folder / INDEX_NAME
        if index.is_file():
            files = {}
            for name, file_name in json.loads(index.read_text())["weight_map"].items():
                path = self.folder / file_name
                if not path.is_file():
                    raise AssembleError(
                        f"{self.folder}: {INDEX_NAME} names {file_name} for {name}, the file is missing"
                    )
                files[name] = path
            return files
        single = self.folder / "model.safetensors"
        if not single.is_file():
            raise AssembleError(f"{self.folder}: no {INDEX_NAME} and no model.safetensors")
        with safe_open(str(single), framework="pt") as handle:
            return dict.fromkeys(handle.keys(), single)

    def _detect_prefix(self) -> str:
        prefixes = {
            n[: n.index("layers.")] for n in self._files if n.endswith(".mlp.experts.gate_up_proj") and "layers." in n
        }
        if len(prefixes) == 1:
            return prefixes.pop()
        if len(prefixes) > 1:
            raise AssembleError(f"{self.folder}: stacked experts under several prefixes {sorted(prefixes)}")
        if any(".mlp.experts.0.gate_proj.weight" in n and not n.startswith("mtp.") for n in self._files):
            raise AssembleError(
                f"{self.folder} holds one tensor per expert; the assembler reads the stacked layout of the vendor "
                "checkpoint (experts.gate_up_proj, experts.down_proj)"
            )
        raise AssembleError(f"{self.folder}: no stacked MoE experts found")

    def names(self, layer: int) -> dict[str, str]:
        """The 7 tensor names of the MoE block of one layer, by the field of `MoEWeights` they fill."""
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

    def _moe_layers(self) -> tuple[int, ...]:
        found = sorted(
            int(n[len(self.prefix) :].split(".")[1])
            for n in self._files
            if n.startswith(f"{self.prefix}layers.") and n.endswith(".mlp.experts.gate_up_proj")
        )
        for layer in found:
            for name in self.names(layer).values():
                if name not in self._files:
                    raise AssembleError(f"{self.folder}: tensor {name} of MoE layer {layer} is not in the folder")
        return tuple(found)

    def tensor_info(self, name: str) -> tuple[str, tuple[int, ...]]:
        """Dtype tag (`F32`, `BF16`) and shape of one tensor from the file header; no data is read."""
        with safe_open(str(self._files[name]), framework="pt") as handle:
            piece = handle.get_slice(name)
            return piece.get_dtype(), tuple(piece.get_shape())

    def layer(self, layer: int) -> MoEWeights:
        """The tensors of the MoE block of one layer, in the dtype stored in the folder."""
        if layer not in self.layers:
            raise AssembleError(f"{self.folder}: layer {layer} is not a MoE layer; the MoE layers are {self.layers}")
        tensors = {}
        for field_name, name in self.names(layer).items():
            with safe_open(str(self._files[name]), framework="pt") as handle:
                tensors[field_name] = handle.get_tensor(name)
        w = MoEWeights(top_k=self.top_k, **tensors)
        e, h = w.router.shape
        i = w.down_proj.shape[2]
        expected = {"gate_up_proj": (e, 2 * i, h), "down_proj": (e, h, i)}
        for field_name, shape in expected.items():
            if tuple(getattr(w, field_name).shape) != shape:
                raise AssembleError(
                    f"{self.folder}: layer {layer} {self.names(layer)[field_name]} has shape "
                    f"{tuple(getattr(w, field_name).shape)}, the router says {shape}"
                )
        if e != self.num_experts:
            raise AssembleError(
                f"{self.folder}: layer {layer} has {e} router rows, the config says {self.num_experts} experts"
            )
        return w


# ---- the Full conversion ----------------------------------------------------------------------------------------


class FullFolder:
    """The 4-bit conversion of the Full model.

    `meta` holds the dtype and shape of every tensor, read from the headers. A tensor is loaded by `tensor(name)`: a
    new lazy array on each call, so that what one use evaluates is freed when the use ends. A lazy array that is kept
    and evaluated keeps its data for as long as it is kept, and the whole conversion (20 GB) would sit in memory.
    """

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        config_path = self.folder / "config.json"
        if not config_path.is_file():
            raise AssembleError(f"{config_path} not found: {self.folder} is not a model folder")
        self.config: dict[str, Any] = json.loads(config_path.read_text())
        if self.config.get("quantization") != PUBLIC_QUANTIZATION:
            raise AssembleError(
                f"{config_path}: the quantization block is {self.config.get('quantization')!r}; the fixed recipe is "
                f"{PUBLIC_QUANTIZATION!r} with no per-layer entry (A0.14)"
            )
        index_path = self.folder / INDEX_NAME
        if not index_path.is_file():
            raise AssembleError(f"{index_path} not found")
        self.index: dict[str, Any] = json.loads(index_path.read_text())
        for entry in self.folder.iterdir():
            if not entry.is_file():
                raise AssembleError(f"{self.folder}: {entry.name} is not a file; only files are copied")
        self.files: dict[str, Path] = {}
        self.meta: dict[str, tuple[mx.Dtype, tuple[int, ...]]] = {}
        for path in sorted(self.folder.glob("model*.safetensors")):
            for name, array in mx.load(str(path)).items():  # lazy: only the headers are read
                if name in self.files:
                    raise AssembleError(f"{self.folder}: tensor {name} is in {self.files[name].name} and {path.name}")
                self.files[name], self.meta[name] = path, (array.dtype, tuple(array.shape))
        if not self.meta:
            raise AssembleError(f"{self.folder}: no model*.safetensors")
        self.layer_keys = self._layer_keys()
        self.num_experts = self._expert_count()

    def tensor(self, name: str) -> mx.array:
        """A new lazy array of one tensor."""
        return mx.load(str(self.files[name]))[name]

    def _layer_keys(self) -> dict[int, str]:
        found: dict[int, str] = {}
        suffix = ".mlp.switch_mlp.gate_proj.weight"
        for name in self.meta:
            if name.endswith(suffix) and ".layers." in name:
                head = name[: -len(suffix)]
                found[int(head.rsplit(".layers.", 1)[1])] = head + ".mlp."
        for layer, prefix in found.items():
            for key in self.layer_tensor_names(prefix):
                if key not in self.meta:
                    raise AssembleError(f"{self.folder}: layer {layer} has no tensor {key}")
        return dict(sorted(found.items()))

    @staticmethod
    def layer_tensor_names(prefix: str) -> list[str]:
        """The 12 tensors of one MoE layer that the assembler rebuilds, in the order of `mlx-lm`."""
        names = [f"{prefix}gate.{part}" for part in _PARTS]
        for projection in _PROJECTIONS:
            names += [f"{prefix}switch_mlp.{projection}.{part}" for part in _PARTS]
        return names

    def _expert_count(self) -> int:
        counts = {self.meta[p + "switch_mlp.gate_proj.weight"][1][0] for p in self.layer_keys.values()} | {
            self.meta[p + "gate.weight"][1][0] for p in self.layer_keys.values()
        }
        if len(counts) != 1:
            raise AssembleError(f"{self.folder}: the layers do not hold one expert count, found {sorted(counts)}")
        return counts.pop()

    def parameter_order(self) -> list[str]:
        """The tensor names in the order of `tree_flatten(model.parameters())` of the model `mlx-lm` loads from the
        folder, which is the order `mlx_lm.utils.save_model` writes. They must be the tensors of the folder."""
        try:
            model, _ = load_model(self.folder, lazy=True)
        except (ValueError, FileNotFoundError, KeyError) as error:
            raise AssembleError(f"{self.folder}: mlx-lm cannot load this folder: {error}") from error
        order = [name for name, _ in tree_flatten(model.parameters())]
        # strict loading refuses a tensor the model lacks, but not one that mlx-lm drops when it loads (its
        # `sanitize`): such a tensor would be missing from the output without a word
        if set(order) != set(self.meta):
            extra = sorted(set(self.meta) - set(order))[:3]
            absent = sorted(set(order) - set(self.meta))[:3]
            raise AssembleError(
                f"{self.folder}: the tensors of the folder and the parameters of the model mlx-lm loads from it "
                f"differ: in the folder only {extra}, in the model only {absent}"
            )
        return order


# ---- shards ---------------------------------------------------------------------------------------------------


def plan_shards(sizes: Mapping[str, int], max_bytes: int) -> list[list[str]]:
    """Tensor names into shards, in order, by the rule of `mlx_lm.utils.make_shards`: a tensor opens a new shard when
    it would not fit; one that is larger than the limit has a shard of its own. Tested against `make_shards`."""
    shards: list[list[str]] = []
    used = 0
    for name, size in sizes.items():
        if not shards or used + size > max_bytes:
            shards.append([])
            used = 0
        shards[-1].append(name)
        used += size
    return shards


def shard_file_names(count: int) -> list[str]:
    """`model.safetensors` for one shard, `model-00001-of-00003.safetensors` for several, as `mlx-lm` names them."""
    if count == 1:
        return ["model.safetensors"]
    return [f"model-{i + 1:05d}-of-{count:05d}.safetensors" for i in range(count)]


def read_header(path: Path) -> dict[str, Any]:
    """The JSON header of a safetensors file."""
    with open(path, "rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(size))
    header.pop("__metadata__", None)
    return header


# ---- packing one layer ------------------------------------------------------------------------------------------


def _to_bf16(t: torch.Tensor) -> mx.array:
    return mx.array(t.detach().float().numpy()).astype(mx.bfloat16)


def _quantize(t: torch.Tensor, quantization: Mapping[str, Any]) -> tuple[mx.array, mx.array, mx.array]:
    weight, scales, biases = mx.quantize(
        _to_bf16(t),
        group_size=quantization["group_size"],
        bits=quantization["bits"],
        mode=quantization["mode"],
    )
    return weight, scales, biases


def _projections(gate_up: torch.Tensor, down: torch.Tensor) -> dict[str, torch.Tensor]:
    """The three expert matrices as MLX-LM stores them: gate is the first half of the rows of `gate_up`, up the rest."""
    width = down.shape[2]
    return {"gate_proj": gate_up[:, :width], "up_proj": gate_up[:, width:], "down_proj": down}


def _first_difference(a: mx.array, b: mx.array) -> int | None:
    """Index along axis 0 of the first row where `a` and `b` differ in a bit, None when they are equal bit for bit.

    The arrays are compared as bytes, so -0.0 differs from 0.0 and a NaN equals itself."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return 0
    raw_a, raw_b = a.view(mx.uint8), b.view(mx.uint8)
    if mx.array_equal(raw_a, raw_b).item():
        return None
    differs = mx.any(raw_a != raw_b, axis=tuple(range(1, raw_a.ndim))) if raw_a.ndim > 1 else raw_a != raw_b
    return next(i for i, d in enumerate(differs.tolist()) if d)


class _Packer:
    """Builds the 12 packed tensors of one layer from a layer plan, the vendor tensors and the Full conversion."""

    def __init__(self, full: FullFolder, quantization: Mapping[str, Any]) -> None:
        self.full, self.quantization = full, quantization
        self.checked = 0

    def pack(self, layer: int, plan: LayerPlan, w: MoEWeights, inputs: LayerInputs) -> dict[str, mx.array]:
        built = build_stock_layer(plan, w, inputs)
        prefix = self.full.layer_keys[layer]
        copy_slots = [s for s in range(len(plan.kept)) if built.origins[s] == (plan.kept[s],)]
        copied = set(copy_slots)
        new_slots = [s for s in range(plan.target_experts) if s not in copied]
        copy_ids = [plan.kept[s] for s in copy_slots]
        self._check_copies(layer, prefix, w, copy_ids)
        order = [0] * plan.target_experts
        for position, slot in enumerate(copy_slots + new_slots):
            order[slot] = position
        out: dict[str, mx.array] = {}
        new = self._quantize_slots(built, new_slots)
        for key in FullFolder.layer_tensor_names(prefix):
            pieces = []
            if copy_ids:
                pieces.append(mx.take(self.full.tensor(key), mx.array(copy_ids), axis=0))
            if new_slots:
                pieces.append(new[key[len(prefix) :]])
            joined = pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=0)
            out[key] = joined if order == sorted(order) else mx.take(joined, mx.array(order), axis=0)
        mx.eval(*out.values())
        return out

    def _quantize_slots(self, built: StockLayer, slots: list[int]) -> dict[str, mx.array]:
        """Packed tensors of the given slots, keyed by the name under the layer prefix, in slot order."""
        if not slots:
            return {}
        pieces: dict[str, list[mx.array]] = {}
        for start in range(0, len(slots), _CHECK_CHUNK):
            chunk = torch.tensor(slots[start : start + _CHECK_CHUNK], dtype=torch.long)
            rows = {"gate": built.router[chunk]}
            matrices = _projections(built.gate_up_proj[chunk], built.down_proj[chunk])
            for name, tensor in {**{f"switch_mlp.{k}": v for k, v in matrices.items()}, **rows}.items():
                for part, array in zip(_PARTS, _quantize(tensor, self.quantization), strict=True):
                    mx.eval(array)
                    pieces.setdefault(f"{name}.{part}", []).append(array)
        return {k: v[0] if len(v) == 1 else mx.concatenate(v, axis=0) for k, v in pieces.items()}

    def _check_copies(self, layer: int, prefix: str, w: MoEWeights, ids: list[int]) -> None:
        """Compare each copied expert and router row with a fresh quantization of the vendor tensors."""
        for start in range(0, len(ids), _CHECK_CHUNK):
            chunk_ids = ids[start : start + _CHECK_CHUNK]
            index = torch.tensor(chunk_ids, dtype=torch.long)
            matrices = _projections(w.gate_up_proj[index], w.down_proj[index])
            targets = {f"switch_mlp.{k}": v for k, v in matrices.items()}
            targets["gate"] = w.router[index]
            for name, tensor in targets.items():
                fresh = _quantize(tensor, self.quantization)
                for part, new in zip(_PARTS, fresh, strict=True):
                    key = f"{prefix}{name}.{part}"
                    held = mx.take(self.full.tensor(key), mx.array(chunk_ids), axis=0)
                    row = _first_difference(held, new)
                    if row is not None:
                        raise AssembleError(
                            f"{self.full.folder}: layer {layer}, expert {chunk_ids[row]}, {name}.{part}: the Full "
                            "conversion does not hold the quantization of the vendor tensors of that expert; it was "
                            "not made from the vendor folder given, or per-expert quantization failed on these weights"
                        )
                    self.checked += len(chunk_ids)


# ---- the assembly -----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AssembleReport:
    out: Path
    arm: str
    num_experts: int
    layers: tuple[int, ...]
    shards: tuple[tuple[str, int], ...]  # (file name, tensor bytes)
    total_size: int
    kept_tensors_checked: int  # (expert or router row, tensor, part) triples compared with the vendor tensors
    peak_mlx_bytes: int
    peak_rss_bytes: int


def _check_plans(plans: Sequence[LayerPlan], vendor: VendorFolder, full: FullFolder) -> None:
    """Refuse a plan that cannot be assembled from these two folders, before anything is written."""
    if not plans:
        raise AssembleError("the plan holds no layer")
    try:
        plans_to_json(plans)  # one arm, one expert count, one target in every layer, no layer twice (I3)
    except PlanError as error:
        raise AssembleError(f"plan: {error}") from error
    for plan in plans:
        if plan.family != "A":
            raise AssembleError(
                f"layer {plan.layer}: arm {plan.arm} is family B (redirect format); the assembler builds stock-format "
                "(family A) folders only"
            )
    layers = tuple(sorted(p.layer for p in plans))
    if layers != vendor.layers or layers != tuple(full.layer_keys):
        raise AssembleError(
            f"the plan covers layers {layers}, the vendor folder has MoE layers {vendor.layers} and the Full "
            f"conversion has {tuple(full.layer_keys)}"
        )
    experts = plans[0].num_experts
    if experts != full.num_experts or experts != vendor.num_experts:
        raise AssembleError(
            f"the plan is for {experts} experts per layer, the model has {full.num_experts} experts (Full conversion) "
            f"and {vendor.num_experts} (vendor config)"
        )
    if plans[0].target_experts < vendor.top_k:
        raise AssembleError(f"{plans[0].target_experts} experts per layer is below top_k={vendor.top_k}")


def _new_config(full: FullFolder, experts: int) -> dict[str, Any]:
    config = json.loads(json.dumps(full.config))
    holder = config.get("text_config", config)
    holder["num_experts"] = experts  # mlx-lm loaded the Full folder with its own count, so the key exists
    return config


def _expert_params_delta(full: FullFolder, experts: int) -> int:
    """Change of `get_total_parameters` of mlx-lm: a quantized layer counts `weight.size * 32 // bits`."""
    bits = PUBLIC_QUANTIZATION["bits"]
    delta = 0
    for prefix in full.layer_keys.values():
        for key in FullFolder.layer_tensor_names(prefix):
            if key.endswith(".weight"):
                shape = full.meta[key][1]
                per_expert = _count(shape[1:])
                delta += (experts - shape[0]) * per_expert * 32 // bits
    return delta


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def planned_total_size(full_dir: str | Path, experts: int) -> int:
    """Bytes of tensor data of the folder for `experts` experts per layer, from the headers of the Full conversion:
    what `assemble_folder` will write, known before it writes anything."""
    full = FullFolder(full_dir)
    in_layers = {name for p in full.layer_keys.values() for name in FullFolder.layer_tensor_names(p)}
    return sum(
        _count([experts, *shape[1:]] if name in in_layers else shape) * dtype.size
        for name, (dtype, shape) in full.meta.items()
    )


def _existing_ancestor(path: Path) -> Path:
    path = path.resolve()
    while not path.exists():
        path = path.parent
    return path


def assemble_folder(
    vendor_dir: str | Path,
    full_dir: str | Path,
    plans: Sequence[LayerPlan],
    layer_inputs: Callable[[int], LayerInputs],
    out: str | Path,
    *,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
) -> AssembleReport:
    """Build the 4-bit MLX folder `out` of the family A arm of `plans`. See the module docstring.

    `out` must not exist. The folder is built in a sibling folder and renamed at the end; a failure removes the
    sibling and leaves nothing under the final name.
    """
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    vendor, full = VendorFolder(vendor_dir), FullFolder(full_dir)
    _check_plans(plans, vendor, full)
    by_layer = {p.layer: p for p in plans}
    experts = plans[0].target_experts
    order = full.parameter_order()
    quantization = dict(PUBLIC_QUANTIZATION)
    layer_of = {name: layer for layer, p in full.layer_keys.items() for name in FullFolder.layer_tensor_names(p)}
    sizes, shapes = {}, {}
    for name in order:
        dtype, shape = full.meta[name]
        shapes[name] = [experts, *shape[1:]] if name in layer_of else list(shape)
        sizes[name] = _count(shapes[name]) * dtype.size
    shards = plan_shards(sizes, max_shard_bytes)
    file_names = shard_file_names(len(shards))
    total_size = sum(sizes.values())
    free = shutil.disk_usage(_existing_ancestor(out.parent)).free
    if free < total_size:
        raise AssembleError(f"the folder needs {total_size} bytes, {free} are free where {out} would be written")

    mx.reset_peak_memory()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.assemble-", dir=out.parent))
    packer = _Packer(full, quantization)
    try:
        cache: dict[int, dict[str, mx.array]] = {}

        def fetch(name: str) -> mx.array:
            if name not in layer_of:
                return full.tensor(name)
            layer = layer_of[name]
            if layer not in cache:
                cache.clear()
                mx.clear_cache()
                cache[layer] = packer.pack(layer, by_layer[layer], vendor.layer(layer), layer_inputs(layer))
            return cache[layer][name]

        weight_map: dict[str, str] = {}
        for file_name, names in zip(file_names, shards, strict=True):
            tensors = {name: fetch(name) for name in names}
            mx.save_safetensors(str(tmp / file_name), tensors, metadata={"format": "mlx"})
            weight_map.update(dict.fromkeys(names, file_name))
            del tensors
            mx.clear_cache()
        cache.clear()
        metadata = dict(full.index.get("metadata", {}))
        metadata["total_size"] = total_size
        if "total_parameters" in metadata:
            metadata["total_parameters"] = metadata["total_parameters"] + _expert_params_delta(full, experts)
        index = {"metadata": metadata, "weight_map": {k: weight_map[k] for k in sorted(weight_map)}}
        (tmp / INDEX_NAME).write_text(json.dumps(index, indent=4))
        (tmp / "config.json").write_text(json.dumps(_new_config(full, experts), indent=4))
        for path in sorted(full.folder.iterdir()):
            if not (path.name.startswith("model") and path.suffix == ".safetensors") and path.name not in (
                INDEX_NAME,
                "config.json",
            ):
                shutil.copyfile(path, tmp / path.name)
        _verify(tmp, file_names, shards, full, sizes, shapes)
        report = AssembleReport(
            out=out,
            arm=plans[0].arm,
            num_experts=experts,
            layers=tuple(sorted(by_layer)),
            shards=tuple((f, sum(sizes[n] for n in names)) for f, names in zip(file_names, shards, strict=True)),
            total_size=total_size,
            kept_tensors_checked=packer.checked,
            peak_mlx_bytes=int(mx.get_peak_memory()),
            peak_rss_bytes=_peak_rss(),
        )
        (tmp / MANIFEST_NAME).write_text(
            json.dumps(_manifest(vendor, full, plans, report, quantization), indent=2, sort_keys=True) + "\n"
        )
        if out.exists():
            raise FileExistsError(out)
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return report


def _count(shape: Sequence[int]) -> int:
    count = 1
    for d in shape:
        count *= int(d)
    return count


def _peak_rss() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)  # bytes on macOS, kilobytes on Linux


def _verify(
    folder: Path,
    file_names: list[str],
    shards: list[list[str]],
    full: FullFolder,
    sizes: Mapping[str, int],
    shapes: Mapping[str, list[int]],
) -> None:
    """Read back the headers of what was written: every tensor once, in its shard, with its planned dtype, shape and
    size. The shapes carry the expert count of every MoE layer (I3)."""
    for file_name, names in zip(file_names, shards, strict=True):
        header = read_header(folder / file_name)
        if sorted(header) != sorted(names):
            raise AssembleError(f"{folder / file_name}: holds {len(header)} tensors, {len(names)} were planned")
        for name, entry in header.items():
            start, end = entry["data_offsets"]
            if end - start != sizes[name]:
                raise AssembleError(f"{folder / file_name}: {name} holds {end - start} bytes, {sizes[name]} planned")
            if entry["dtype"] != _SAFETENSORS_DTYPES[full.meta[name][0]]:
                raise AssembleError(f"{folder / file_name}: {name} has dtype {entry['dtype']}")
            if entry["shape"] != shapes[name]:
                raise AssembleError(f"{folder / file_name}: {name} has shape {entry['shape']}, {shapes[name]} planned")


def _manifest(
    vendor: VendorFolder, full: FullFolder, plans: Sequence[LayerPlan], report: AssembleReport, quantization: dict
) -> dict[str, Any]:
    origins = {}
    for plan in plans:
        origins[str(plan.layer)] = {
            "kept": list(plan.kept),
            "new": [list(g) for g in plan.groups] if plan.arm != "M-fold" else [],
            "anchors": list(plan.anchors),
        }
    return {
        "tool": "expert_soup.assemble",
        "arm": report.arm,
        "num_experts": report.num_experts,
        "layers": list(report.layers),
        "plan_sha256": hashlib.sha256(plans_to_json(plans).encode()).hexdigest(),
        "layer_origins": origins,
        "quantization": quantization,
        "vendor": {
            "folder": str(vendor.folder.resolve()),
            "config_sha256": _sha256(vendor.folder / "config.json"),
        },
        "full": {
            "folder": str(full.folder.resolve()),
            "config_sha256": _sha256(full.folder / "config.json"),
            "index_sha256": _sha256(full.folder / INDEX_NAME),
        },
        "shards": [{"file": f, "bytes": n} for f, n in report.shards],
        "total_size": report.total_size,
        "kept_tensors_checked": report.kept_tensors_checked,
        "choices": list(CHOICES),
    }


# ---- command line -----------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m expert_soup.assemble", description=__doc__.split("\n\n")[0])
    parser.add_argument("--vendor", required=True, help="vendor folder of full-precision safetensors (read lazily)")
    parser.add_argument("--full", required=True, help="folder of the Full model's 4-bit MLX conversion")
    parser.add_argument("--plan", required=True, help="plan file of the whole model (plans_to_json)")
    parser.add_argument("--calibration", required=True, help="calibration folder written by expert_soup.calibrate")
    parser.add_argument("--out", required=True, help="folder to create; must not exist")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from expert_soup.calibrate import CalibrationFolder
    from expert_soup.plan import plans_from_json

    args = build_parser().parse_args(argv)
    plans = plans_from_json(Path(args.plan).read_text())
    inputs = CalibrationFolder(Path(args.calibration)).layer_inputs
    try:
        planned = planned_total_size(args.full, plans[0].target_experts)
        print(f"will write {planned} bytes ({planned / 2**30:.2f} GiB) to {args.out}", flush=True)
        report = assemble_folder(args.vendor, args.full, plans, inputs, args.out)
    except (AssembleError, FileExistsError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(
        f"{report.out}: arm {report.arm}, {report.num_experts} experts, {report.total_size / 2**30:.2f} GiB in "
        f"{len(report.shards)} files; {report.kept_tensors_checked} kept tensors checked against the vendor; "
        f"peak MLX {report.peak_mlx_bytes / 2**30:.2f} GiB, peak resident {report.peak_rss_bytes / 2**30:.2f} GiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
