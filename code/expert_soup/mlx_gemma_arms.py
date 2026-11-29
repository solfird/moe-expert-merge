"""MLX side of the Gemma 4 arms of A0.32: the router and the experts of a layer with an arm put on them.

The model on disk is the Full model. `ArmRouter` and `ArmExperts` replace `router` and `experts` of a decoder layer
(`gemma4_text.DecoderLayer.__call__`, lines 360-363: `top_k_indices, top_k_weights = router(h)`, then
`experts(pre_feedforward_layernorm_2(h), top_k_indices, top_k_weights)`); they have the children of the originals, so a
layer that removes nothing computes what the original computes, bit for bit (a test).

- Stock arm. The router scores the 128 rows and the new rows of the soups, sets the score of a removed expert to minus
  infinity, takes the top-k, the softmax over the k selected scores, and multiplies by the `per_expert_scale` of the
  rows that exist (the scale of a new expert is its own). The experts run the kept originals through the model's own
  gather; a new expert, id `E + k`, is a dense expert that runs on every token and is weighted by its gate (a token
  that does not select it gives it gate 0).
- Redirect arm. The router is the original one. The gather of the original experts gets gate 0 for a removed expert; the
  gates of the slots that point to the same soup are added, and the soup runs once per token with the sum.

Quantization (A0.3, A0.14): the soups and the new rows are stored in bf16 and quantized here with the group size, bits
and mode of what they sit beside, the 4-bit experts and the 8-bit router of the model (`quantize=True`). The parity
check builds the same modules without quantization (`quantize=False`) on float32 weights.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

from expert_soup.gemma_arms import REDIRECT, STOCK, ArmError, ArmSpec, LayerArm, load_arm_spec


def _to_mx(tensor: torch.Tensor, dtype: mx.Dtype) -> mx.array:
    return mx.array(tensor.detach().float().numpy()).astype(dtype)


def _dtype_of(switch_linear: Any) -> mx.Dtype:
    """The dtype the model computes in: the scales of a quantized module, the weight of a plain one."""
    return switch_linear.scales.dtype if hasattr(switch_linear, "scales") else switch_linear.weight.dtype


class _Expert(nn.Module):
    """A dense expert, `down(gelu_approx(gate(x)) * up(x))` (`gemma4_text.geglu`), for a soup."""

    def __init__(self, gate_up: torch.Tensor, down: torch.Tensor, like: Any, dtype: mx.Dtype, quantize: bool) -> None:
        super().__init__()
        width, hidden = down.shape[1], gate_up.shape[1]
        self.gate_proj = nn.Linear(hidden, width, bias=False)
        self.up_proj = nn.Linear(hidden, width, bias=False)
        self.down_proj = nn.Linear(width, hidden, bias=False)
        self.gate_proj.weight = _to_mx(gate_up[:width], dtype)
        self.up_proj.weight = _to_mx(gate_up[width:], dtype)
        self.down_proj.weight = _to_mx(down, dtype)
        if quantize and hasattr(like, "bits"):
            nn.quantize(self, group_size=like.group_size, bits=like.bits, mode=like.mode)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.gelu_approx(self.gate_proj(x)) * self.up_proj(x))


class ArmRouter(nn.Module):
    """`gemma4_text.Router` (lines 129-145) with the removed rows masked and the rows of the soups added."""

    def __init__(self, router: Any, la: LayerArm, mode: str, *, quantize: bool) -> None:
        super().__init__()
        self.proj, self.scale, self.per_expert_scale = router.proj, router.scale, router.per_expert_scale
        self.config, self.eps, self._root_size = router.config, router.eps, router._root_size
        new = la.extras if mode == STOCK and la.new_rows is not None else 0
        self._new = new
        self._scale_all = None
        if new:
            assert la.new_rows is not None and la.new_scale is not None
            proj = nn.Linear(la.new_rows.shape[1], new, bias=False)
            proj.weight = _to_mx(la.new_rows, self.scale.dtype)
            if quantize and isinstance(router.proj, nn.QuantizedLinear):
                proj = nn.QuantizedLinear.from_linear(
                    proj, group_size=router.proj.group_size, bits=router.proj.bits, mode=router.proj.mode
                )
            self.new_proj = proj
            self._scale_all = mx.concatenate([self.per_expert_scale, _to_mx(la.new_scale, self.per_expert_scale.dtype)])
        keep = np.ones(la.experts + new, dtype=bool)
        keep[list(la.removed)] = False
        self._keep = mx.array(keep) if mode == STOCK and la.removed else None

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        x = mx.fast.rms_norm(x, self.scale * self._root_size, self.eps)
        scores = self.proj(x)
        if self._new:
            scores = mx.concatenate([scores, self.new_proj(x)], axis=-1)
        if self._keep is not None:
            scores = mx.where(self._keep, scores, -mx.inf)
        k = self.config.top_k_experts
        top_k_indices = mx.stop_gradient(mx.argpartition(scores, kth=-k, axis=-1)[..., -k:])
        top_k_weights = mx.softmax(mx.take_along_axis(scores, top_k_indices, axis=-1), axis=-1)
        scale = self.per_expert_scale if self._scale_all is None else self._scale_all
        return top_k_indices, top_k_weights * scale[top_k_indices]


class ArmExperts(nn.Module):
    """`gemma4_text.Experts` (lines 169-175) that serves the removed experts and the new experts of an arm."""

    def __init__(self, experts: Any, la: LayerArm, mode: str, *, quantize: bool) -> None:
        super().__init__()
        self.switch_glu = experts.switch_glu
        stock = la.extras if mode == STOCK else 0
        own = np.ones(la.experts + stock, dtype=bool)
        own[list(la.removed)] = False
        own[la.experts :] = False
        target = np.full(la.experts + stock, -1, dtype=np.int32)
        if mode == STOCK:
            target[la.experts :] = np.arange(la.extras, dtype=np.int32)
        else:
            for k, group in enumerate(la.groups):
                target[list(group)] = k
        self._own, self._target, self._k = mx.array(own), mx.array(target), la.extras
        like = self.switch_glu.gate_proj
        dtype = _dtype_of(like)
        self.extras = []
        for k in range(la.extras):
            assert la.extra_gate_up is not None and la.extra_down is not None
            self.extras.append(_Expert(la.extra_gate_up[k], la.extra_down[k], like, dtype, quantize))

    def __call__(self, x: mx.array, top_k_indices: mx.array, top_k_weights: mx.array) -> mx.array:
        own = self._own[top_k_indices]
        y = self.switch_glu(x, mx.where(own, top_k_indices, 0))
        routed = (mx.expand_dims(mx.where(own, top_k_weights, 0), -1) * y).sum(-2)
        if self._k:
            hit = (mx.expand_dims(self._target[top_k_indices], -1) == mx.arange(self._k)).astype(top_k_weights.dtype)
            gates = (hit * mx.expand_dims(top_k_weights, -1)).sum(-2)  # (..., K): the summed gates of each soup
            for j, expert in enumerate(self.extras):
                routed = routed + gates[..., j : j + 1] * expert(x)
        return routed


def wrap_arm(la: LayerArm, mode: str, *, quantize: bool) -> Callable[[Any, Any], tuple[ArmRouter, ArmExperts]]:
    """A function of the router and the experts of a layer that gives the same two modules with the arm on them."""
    if mode not in (STOCK, REDIRECT):
        raise ArmError(f"mode {mode!r} is not {STOCK!r} or {REDIRECT!r}")
    return lambda router, experts: (
        ArmRouter(router, la, mode, quantize=quantize),
        ArmExperts(experts, la, mode, quantize=quantize),
    )


# ---- on a loaded model --------------------------------------------------------------------------------------------


def install_arm(model: Any, spec: ArmSpec, *, quantize: bool = True) -> dict[int, tuple[Any, Any]]:
    """Put the arm on every MoE layer of a loaded mlx-lm model. Everything is built before anything is installed, so a
    spec that does not fit leaves the model as it was. Returns the original modules for `restore_arm`."""
    blocks = {i: layer for i, layer in enumerate(model.layers) if getattr(layer, "enable_moe", False)}
    if set(spec.layers) != set(blocks):
        raise ArmError(f"the spec describes layers {sorted(spec.layers)}, the model has MoE layers {sorted(blocks)}")
    new = {}
    for i, la in spec.layers.items():
        held = int(blocks[i].experts.switch_glu.gate_proj.weight.shape[0])
        if held != la.experts:
            raise ArmError(f"layer {i}: the spec is for {la.experts} experts, the model holds {held}")
        new[i] = wrap_arm(la, spec.mode, quantize=quantize)(blocks[i].router, blocks[i].experts)
    originals = {i: (blocks[i].router, blocks[i].experts) for i in new}
    for i, (router, experts) in new.items():
        blocks[i].router, blocks[i].experts = router, experts
    return originals


def restore_arm(model: Any, originals: Mapping[int, tuple[Any, Any]]) -> None:
    for i, (router, experts) in originals.items():
        model.layers[i].router, model.layers[i].experts = router, experts


@contextmanager
def armed(model: Any, spec: ArmSpec, *, quantize: bool = True) -> Iterator[None]:
    """The arm on the model for the length of the block, taken off also on an exception."""
    originals = install_arm(model, spec, quantize=quantize)
    try:
        yield
    finally:
        restore_arm(model, originals)


@contextmanager
def open_arm_generator(model_dir: Path, spec_path: Path, **kwargs: Any) -> Iterator[Any]:
    """The generator of the harness on a Gemma folder with the arm of `spec_path` installed. Refuses an arm whose
    parity check (I6, A0.32) has not passed for this spec, this model and this calibration."""
    from expert_soup.gemma_arms_parity import require_arm_parity
    from soup_eval import mlx_generator

    spec = load_arm_spec(spec_path)
    require_arm_parity(spec_path, model_dir)
    with mlx_generator.open_loaded_generator(model_dir, lambda model: armed(model, spec), **kwargs) as generator:
        yield generator
