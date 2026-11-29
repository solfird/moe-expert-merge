"""MLX side of the study, part 1: the one fixed conversion recipe, loading, and what MLX-LM stores.

Versions read for this module (pins in `pyproject.toml`, extra `mlx`): `mlx==0.32.4`, `mlx-lm==0.32.2`. The model class
is `mlx_lm.models.qwen3_5_moe.Model` (file `mlx_lm/models/qwen3_5_moe.py`), built on `mlx_lm.models.qwen3_5.Model`;
its MoE block is `mlx_lm.models.qwen3_next.Qwen3NextSparseMoeBlock`, its experts `switch_layers.SwitchGLU`.

How MLX-LM stores the experts (read in `qwen3_5_moe.Model.sanitize` and `switch_layers.py`, proved in the tests):
- `experts.gate_up_proj` (E, 2*I, H) of transformers becomes `switch_mlp.gate_proj.weight` (E, I, H) from its first I
  rows and `switch_mlp.up_proj.weight` (E, I, H) from its last I rows; `experts.down_proj` (E, H, I) becomes
  `switch_mlp.down_proj.weight`. Every key sits under `language_model.model.layers.<n>.mlp.`.
- 4-bit (`mx.quantize`, affine): the tensors are quantized along their LAST axis in groups of 64 columns. The expert
  axis and the row axis are batch axes: each (expert, row, group) has its own scale and bias and nothing is shared
  across experts. `weight` is uint32 (E, rows, columns * 4 / 32); `scales` and `biases` are (E, rows, columns / 64)
  in the storage dtype. So the packed form of an expert depends on that expert's bf16 values only (invariant I7).

Differences between the transformers checkpoint of `tiny.py` and the folder MLX-LM reads, bridged by
`convert_checkpoint` (the vendor checkpoint `Qwen/Qwen3.5-35B-A3B` needs none of them):
- `save_pretrained` of the text-only class writes `model_type` `qwen3_5_moe_text`, which MLX-LM has no class for; the
  vendor checkpoint has `qwen3_5_moe` with a `text_config`. The flat config is renamed.
- MLX-LM places full-attention layers by `full_attention_interval` and ignores `layer_types`; the tiny config does not
  carry the interval, so it is derived from `layer_types` and refused when the layers have no regular period.
- `save_pretrained` writes one tensor per expert (`experts.0.gate_proj.weight`, ...); MLX-LM reads the stacked tensors
  only. The per-expert tensors are stacked, losslessly, for a single-file checkpoint.

The 4-bit recipe is the `quantization` block of the public `mlx-community/Qwen3.5-35B-A3B-4bit` config.json
(fetched with curl): group size 64, 4 bits, affine, no per-layer entry, so the router and the shared-expert gate are
4-bit too. mlx-lm 0.32.2 applies its own predicate for this model class when none is given (8 bits for `mlp.gate`
and `shared_expert_gate`); the fixed recipe overrides it with "quantize everything the same way". `router_bits=8`
restores the model-class default and is not used.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import torch
from mlx_lm.convert import convert
from mlx_lm.utils import load as mlx_lm_load
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from expert_soup.plan import LayerPlan

PUBLIC_QUANTIZATION: dict[str, Any] = {"group_size": 64, "bits": 4, "mode": "affine"}
"""`quantization` block of mlx-community/Qwen3.5-35B-A3B-4bit/config.json (no per-layer entry)."""

_DTYPES = ("bfloat16", "float16", "float32")
_GROUP_SIZES = (32, 64, 128)
_BITS = (4, 8)

FLAT_MODEL_TYPE = "qwen3_5_moe_text"  # written by transformers for the text-only class
MLX_MODEL_TYPE = "qwen3_5_moe"  # the model type MLX-LM has a class for (vendor checkpoints use it)


class ConversionError(ValueError):
    """A checkpoint that cannot be converted to an MLX folder as the recipe requires."""


@dataclass(frozen=True)
class ConvertRecipe:
    """One MLX-LM conversion. `quantize=False` stores `dtype`; `quantize=True` also packs every layer MLX-LM can.

    `router_bits` None (the fixed recipe) quantizes `mlp.gate` and `shared_expert_gate` like every other layer, as the
    public config does; 8 gives them 8 bits, the default of mlx-lm 0.32.2 for this model class.
    """

    quantize: bool
    dtype: str = "bfloat16"
    group_size: int = 64
    bits: int = 4
    mode: str = "affine"
    router_bits: int | None = None

    def __post_init__(self) -> None:
        if self.dtype not in _DTYPES:
            raise ValueError(f"dtype {self.dtype!r} not in {_DTYPES}")
        if self.group_size not in _GROUP_SIZES:
            raise ValueError(f"group_size {self.group_size} not in {_GROUP_SIZES}")
        if self.bits not in _BITS:
            raise ValueError(f"bits {self.bits} not in {_BITS}")
        if self.mode != "affine":
            raise ValueError(f"mode {self.mode!r}: only affine is supported, as in the public config")
        if self.router_bits not in (None, *_BITS):
            raise ValueError(f"router_bits {self.router_bits} not in {(None, *_BITS)}")


RECIPE_FULL = ConvertRecipe(quantize=False)
RECIPE_4BIT = ConvertRecipe(quantize=True)


# ---- the config and the tensors that MLX-LM reads ----------------------------------------------------------


def _full_attention_interval(layer_types: list[str]) -> int:
    """The `full_attention_interval` that places the full-attention layers exactly where `layer_types` does."""
    full = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    if not full:
        raise ConversionError("layer_types has no full_attention layer: MLX-LM cannot be told where they are")
    interval = full[0] + 1
    expected = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(len(layer_types))]
    if list(layer_types) != expected:
        raise ConversionError(f"layer_types has no regular period (first full-attention layer gives {interval})")
    return interval


def mlx_lm_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """The config MLX-LM reads for a transformers config; the input is not modified.

    Flat text config (`qwen3_5_moe_text`): renamed `qwen3_5_moe`. Vendor layout (`qwen3_5_moe` with `text_config`):
    kept. In both, `full_attention_interval` is derived from `layer_types` and must agree with a value already there.
    """
    cfg = copy.deepcopy(dict(config))
    if "text_config" in cfg:
        if cfg.get("model_type") != MLX_MODEL_TYPE:
            raise ConversionError(f"model_type {cfg.get('model_type')!r} with a text_config is not {MLX_MODEL_TYPE!r}")
        text = cfg["text_config"]
    else:
        if cfg.get("model_type") != FLAT_MODEL_TYPE:
            raise ConversionError(f"model_type {cfg.get('model_type')!r} is not {FLAT_MODEL_TYPE!r}")
        cfg["model_type"] = MLX_MODEL_TYPE
        text = cfg
    layer_types = text.get("layer_types")
    if layer_types is None:
        if "text_config" in config:
            return cfg  # the vendor layout carries the interval itself
        raise ConversionError("config has no layer_types: MLX-LM cannot be told where the full-attention layers are")
    interval = _full_attention_interval(layer_types)
    if text.get("full_attention_interval", interval) != interval:
        raise ConversionError(
            f"full_attention_interval {text['full_attention_interval']} contradicts layer_types (period {interval})"
        )
    text["full_attention_interval"] = interval
    return cfg


_PER_EXPERT = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<expert>\d+)\.(?P<name>gate_proj|up_proj|down_proj)\.weight$"
)


def stack_per_expert_tensors(tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Stack the per-expert tensors of `save_pretrained` into `experts.gate_up_proj` and `experts.down_proj`.

    Exact: `gate_up_proj[e]` is `cat([gate_proj, up_proj])` of expert e, as in the transformers class. Tensors of the
    multi-token-prediction head (`mtp.`) are left alone; MLX-LM drops them.
    """
    groups: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
    out: dict[str, torch.Tensor] = {}
    for name, tensor in tensors.items():
        match = None if name.startswith("mtp.") else _PER_EXPERT.match(name)
        if match is None:
            out[name] = tensor
        else:
            groups.setdefault(match["prefix"], {}).setdefault(int(match["expert"]), {})[match["name"]] = tensor
    for prefix, by_expert in groups.items():
        for e in range(len(by_expert)):
            if set(by_expert.get(e, ())) != {"gate_proj", "up_proj", "down_proj"}:
                raise ConversionError(f"{prefix}: expert {e} is missing or incomplete")
        out[f"{prefix}.gate_up_proj"] = torch.stack(
            [torch.cat([by_expert[e]["gate_proj"], by_expert[e]["up_proj"]]) for e in range(len(by_expert))]
        )
        out[f"{prefix}.down_proj"] = torch.stack([by_expert[e]["down_proj"] for e in range(len(by_expert))])
    return out


def _tensor_names(src: Path) -> list[str]:
    index = src / "model.safetensors.index.json"
    if index.exists():
        return list(json.loads(index.read_text())["weight_map"])
    if (src / "model.safetensors").exists():
        with safe_open(src / "model.safetensors", "pt") as f:
            return list(f.keys())
    raise ConversionError(f"no model.safetensors in {src}")


def _has_per_expert_tensors(names: list[str]) -> bool:
    return any(not n.startswith("mtp.") and _PER_EXPERT.match(n) for n in names)


def check_quantizable(config: Mapping[str, Any], recipe: ConvertRecipe) -> None:
    """MLX-LM leaves a layer whose input size is not a multiple of the group size unquantized, without a message."""
    text = config.get("text_config", config)
    for key in ("hidden_size", "moe_intermediate_size", "shared_expert_intermediate_size"):
        if text[key] % recipe.group_size:
            raise ConversionError(
                f"{key} = {text[key]} is not a multiple of {recipe.group_size}: MLX-LM would leave the "
                "experts, the router or the shared expert unquantized"
            )


def _prepare_source(src: Path, work: Path, config: dict[str, Any], stack: bool) -> None:
    """A folder MLX-LM reads: the files of `src` (linked), the fixed config, and stacked tensors when needed."""
    replaced = {"config.json"}
    if stack:
        replaced |= {p.name for p in src.glob("model*.safetensors*")}
    for path in src.iterdir():
        if path.name not in replaced:
            (work / path.name).symlink_to(path.resolve())
    (work / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True))
    if stack:
        if not (src / "model.safetensors").exists():
            raise ConversionError("per-expert tensors are stacked for a single-file checkpoint only")
        save_file(
            stack_per_expert_tensors(load_file(src / "model.safetensors")),
            work / "model.safetensors",
            metadata={"format": "pt"},
        )


def _quant_predicate(recipe: ConvertRecipe) -> Callable[[str, nn.Module], bool | dict[str, Any]]:
    router = {"group_size": recipe.group_size, "bits": recipe.router_bits, "mode": recipe.mode}

    def predicate(path: str, module: nn.Module) -> bool | dict[str, Any]:
        if recipe.router_bits is not None and path.endswith(("mlp.gate", "shared_expert_gate")):
            return dict(router)
        return True

    return predicate


def convert_checkpoint(src: str | Path, dst: str | Path, recipe: ConvertRecipe = RECIPE_4BIT) -> Path:
    """Convert a transformers checkpoint folder to an MLX folder with `mlx_lm.convert.convert` and `recipe`.

    `src` is a `save_pretrained` folder (either expert layout) or a vendor-layout folder, with its tokenizer files.
    `dst` must not exist. Nothing is left beside the result.
    """
    src, dst = Path(src), Path(dst)
    if dst.exists():
        raise FileExistsError(dst)
    config = json.loads((src / "config.json").read_text())
    fixed = mlx_lm_config(config)
    if recipe.quantize:
        check_quantizable(fixed, recipe)
    stack = _has_per_expert_tensors(_tensor_names(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    work: Path | None = None
    source = src
    if fixed != config or stack:
        work = Path(tempfile.mkdtemp(prefix=".mlx_prepare_", dir=dst.parent))
        source = work
    try:
        if work is not None:
            _prepare_source(src, work, fixed, stack)
        with contextlib.redirect_stdout(io.StringIO()):  # mlx-lm prints progress lines
            convert(
                str(source),
                str(dst),
                quantize=recipe.quantize,
                q_group_size=recipe.group_size if recipe.quantize else None,
                q_bits=recipe.bits if recipe.quantize else None,
                q_mode=recipe.mode,
                dtype=recipe.dtype,
                quant_predicate=_quant_predicate(recipe) if recipe.quantize else None,
            )
    finally:
        if work is not None:
            shutil.rmtree(work)
    return dst


@dataclass(frozen=True)
class LoadedModel:
    """A model folder loaded with stock MLX-LM."""

    model: nn.Module
    tokenizer: Any
    config: dict[str, Any]


def load_folder(path: str | Path) -> LoadedModel:
    """`mlx_lm.load` of a converted folder: no custom code."""
    model, tokenizer, config = mlx_lm_load(str(path), return_config=True)
    return LoadedModel(model, tokenizer, config)


def folder_weights(folder: str | Path) -> dict[str, mx.array]:
    """Every tensor of a converted folder, lazily, by name."""
    weights: dict[str, mx.array] = {}
    for path in sorted(Path(folder).glob("model*.safetensors")):
        weights.update(mx.load(str(path)))
    return weights


# ---- the MoE block of the stock model ---------------------------------------------------------------------------


class GateRuleError(ValueError):
    """The block does not follow the trained gate rule of Qwen3.5, or cannot be decomposed here."""


@dataclass(frozen=True)
class BlockParts:
    """What the forward pass of one MoE block produces, tokens T (or batch and tokens), slots k, hidden size H."""

    index: mx.array  # (..., k) selected experts, in the order of MLX's `argpartition` (not sorted)
    gates: mx.array  # (..., k) top-k probabilities divided by their sum
    expert_outputs: mx.array  # (..., k, H) output of each selected expert before the gate
    routed: mx.array  # (..., H) gate-weighted sum of the selected experts
    shared: mx.array  # (..., H) sigmoid-gated shared expert
    output: mx.array  # (..., H) routed + shared


def moe_blocks(model: nn.Module) -> dict[int, nn.Module]:
    """The MoE block of each decoder layer that has one, by layer index."""
    return {i: layer.mlp for i, layer in enumerate(model.layers) if hasattr(layer.mlp, "switch_mlp")}


def num_experts(block: nn.Module) -> int:
    """Expert count of a stock MoE block: the first axis of its stacked tensors, packed or not."""
    return int(block.switch_mlp.gate_proj.weight.shape[0])


def hidden_size(block: nn.Module) -> int:
    """Hidden size H of a stock MoE block (the input size of its experts, also when they are packed)."""
    return int(block.switch_mlp.gate_proj.input_dims)


def expert_width(block: nn.Module) -> int:
    """Width I of one expert of a stock MoE block."""
    return int(block.switch_mlp.gate_proj.output_dims)


def check_gate_rule(block: Any) -> None:
    """The trained gate rule of Qwen3.5 (A0.13): softmax over all rows, top-k, gates divided by their sum.

    The stock MLX block does that when `norm_topk_prob` is true (the default of the Qwen3.5 config); a block that does
    not, or a block split over several processes, is refused because `block_parts` would not repeat it.
    """
    if not block.norm_topk_prob:
        raise GateRuleError("norm_topk_prob is false: the block does not renormalize the top-k gates as Qwen3.5 does")
    if block.sharding_group is not None:
        raise GateRuleError(
            "the block is sharded over several processes, which the taps and the redirect do not support"
        )


def block_dtype(block: nn.Module) -> mx.Dtype:
    """The dtype the block computes in: the weight dtype, or the dtype of the scales when the weights are packed."""
    layer = block.shared_expert.gate_proj
    return layer.scales.dtype if isinstance(layer, nn.QuantizedLinear) else layer.weight.dtype


def block_parts(block: nn.Module, x: mx.array) -> BlockParts:
    """One forward pass of a stock `Qwen3NextSparseMoeBlock`, with its parts kept.

    These are the lines of `mlx_lm/models/qwen3_next.py`, `Qwen3NextSparseMoeBlock.__call__` (mlx-lm 0.32.2), unchanged
    in order and in operations; the tests assert that `output` equals `block(x)` bit for bit.
    """
    check_gate_rule(block)
    probs = mx.softmax(block.gate(x), axis=-1, precise=True)
    k = block.top_k
    index = mx.stop_gradient(mx.argpartition(probs, kth=-k, axis=-1)[..., -k:])
    gates = mx.take_along_axis(probs, index, axis=-1)
    gates = gates / gates.sum(axis=-1, keepdims=True)
    expert_outputs = block.switch_mlp(x, index)
    routed = (expert_outputs * gates[..., None]).sum(axis=-2)
    shared = mx.sigmoid(block.shared_expert_gate(x)) * block.shared_expert(x)
    return BlockParts(index, gates, expert_outputs, routed, shared, routed + shared)


# ---- invariant I7 in packed form ----------------------------------------------------------------------------------

_PACKED_TENSORS = ("switch_mlp.gate_proj", "switch_mlp.up_proj", "switch_mlp.down_proj", "gate")
_PACKED_PARTS = ("weight", "scales", "biases")


@dataclass(frozen=True)
class PackedMismatch:
    """A kept expert (or its router row) whose packed tensor differs between the full and the built conversion."""

    layer: int
    expert: int  # id in the full model
    slot: int  # position in the built model
    tensor: str  # name under `language_model.model.layers.<layer>.mlp.`


@dataclass(frozen=True)
class KeptComparison:
    compared: int  # (expert or row, tensor) pairs compared
    mismatches: list[PackedMismatch]


def compare_kept_experts(full: str | Path, built: str | Path, plans: Sequence[LayerPlan]) -> KeptComparison:
    """Compare, tensor by tensor and bit by bit, each kept expert of a stock build with the same expert in the
    conversion of the full model: `weight`, `scales` and `biases` of its gate, up and down projections and of its router
    row. M-fold anchors are skipped (they change by design, A0.13). A tensor present in one folder only is a mismatch.
    """
    full_w, built_w = folder_weights(full), folder_weights(built)
    compared, mismatches = 0, []
    for plan in plans:
        if plan.family != "A":
            raise ValueError(f"arm {plan.arm}: I7 in packed form is checked on stock-format (family A) builds")
        prefix = f"language_model.model.layers.{plan.layer}.mlp."
        for slot, expert in enumerate(plan.kept):
            if expert in plan.anchors:
                continue
            for tensor in _PACKED_TENSORS:
                for part in _PACKED_PARTS:
                    key = f"{prefix}{tensor}.{part}"
                    if key not in full_w and key not in built_w:
                        continue  # an unquantized folder has no scales and no biases
                    if key not in full_w or key not in built_w:
                        mismatches.append(PackedMismatch(plan.layer, expert, slot, f"{tensor}.{part}"))
                        continue
                    compared += 1
                    if not mx.array_equal(full_w[key][expert], built_w[key][slot]):
                        mismatches.append(PackedMismatch(plan.layer, expert, slot, f"{tensor}.{part}"))
    return KeptComparison(compared, mismatches)


def kept_experts_identical(full: str | Path, built: str | Path, plans: Sequence[LayerPlan]) -> list[PackedMismatch]:
    """The mismatches of `compare_kept_experts`; an empty list means invariant I7 holds for the kept experts."""
    return compare_kept_experts(full, built, plans).mismatches
