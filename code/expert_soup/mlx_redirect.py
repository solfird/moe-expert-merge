"""MLX side, part 3: the redirect format (family B) as a custom forward on a loaded MLX model.

The model on disk is the full model: 256 experts and 256 router rows per layer, stock format. `RedirectMoE` replaces a
`Qwen3NextSparseMoeBlock` and does what `reference.redirect_reference` does (invariant I11):
- the ORIGINAL router and top-k run over every row, with the gates of the trained rule (softmax, top-k, divided by their
  sum); the gates are not renormalized after a removal, so B-zero loses the gates that pointed to removed experts;
- a selected removed expert is answered by its replacement: nothing (`zero`), `gate * constant` (`const`), an expert of
  the block that stays in memory (`original`), or a new expert (`extra`: soup or copied representative);
- the gates of the slots that point to the same target are added and the target runs once per token with the sum. A
  kept expert that is selected itself and is also the target of an `original` replacement counts as one target.

Layout. Targets in the block's own stack and targets among the extras are two gathers: `switch_mlp` (the stock experts,
packed or not) and `extra_mlp`, a `SwitchGLU` holding the extras. A slot that does not belong to a gather points at
expert 0 with gate 0 and adds exactly nothing; the cost is that every slot is evaluated in both gathers. Extras are
quantized with the group size, bits and mode of the block's own experts, so a 4-bit model keeps 4-bit evaluation.

Parameters: the redirect block has the children of the stock block (same parameter names) and, when there are extras,
`extra_mlp`. Tables are underscore attributes and are not parameters.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU

from expert_soup.mlx_side import block_dtype, check_gate_rule, expert_width, hidden_size, moe_blocks, num_experts
from expert_soup.reference import RedirectSpec


@dataclass(frozen=True)
class RedirectParts:
    """Forward of one redirect block: tokens (..., k) slots, hidden size H."""

    index: mx.array  # (..., k) selected experts over ALL original rows, MLX's `argpartition` order
    gates: mx.array  # (..., k) gates of the original router
    routed: mx.array  # (..., H)
    shared: mx.array  # (..., H)
    output: mx.array  # (..., H)


def _tables(spec: RedirectSpec, e: int, h: int, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per expert: the target in the block's stack (-1 none), the target among the extras (-1 none), the constant row
    as a (E, H) table and a flag. Raises ValueError when the spec does not fit a block of `e` experts."""
    original = np.arange(e, dtype=np.int32)
    extra = np.full(e, -1, dtype=np.int32)
    constants = np.zeros((e, h), dtype=np.float32)
    is_const = np.zeros(e, dtype=bool)
    for expert, rep in spec.replacements.items():
        if not 0 <= expert < e:
            raise ValueError(f"replaced expert {expert} is not an expert of the layer (0..{e - 1})")
        original[expert] = -1
        if rep.kind == "original":
            if not 0 <= rep.index < e:  # type: ignore[operator]
                raise ValueError(f"original expert {rep.index} is not an expert of the layer")
            if rep.index in spec.replacements:
                raise ValueError(f"original expert {rep.index} is itself replaced, so not in memory")
            original[expert] = rep.index  # type: ignore[assignment]
        elif rep.kind == "const":
            c = spec.constants
            if c is None or c.ndim != 2 or c.shape[1] != h:
                raise ValueError(f"const replacement needs `constants` of shape (R, {h})")
            if not 0 <= rep.index < c.shape[0]:  # type: ignore[operator]
                raise ValueError(f"constant row {rep.index} out of range")
            constants[expert] = c[rep.index].float().numpy()  # type: ignore[index]
            is_const[expert] = True
        elif rep.kind == "extra":
            gu, dn = spec.extra_gate_up, spec.extra_down
            if gu is None or dn is None:
                raise ValueError("extra replacement needs `extra_gate_up` and `extra_down`")
            if tuple(gu.shape[1:]) != (2 * i, h) or tuple(dn.shape[1:]) != (h, i) or gu.shape[0] != dn.shape[0]:
                raise ValueError(
                    f"extra experts must be (K, {2 * i}, {h}) and (K, {h}, {i}), "
                    f"got {tuple(gu.shape)} and {tuple(dn.shape)}"
                )
            if not 0 <= rep.index < gu.shape[0]:  # type: ignore[operator]
                raise ValueError(f"extra expert {rep.index} out of range")
            extra[expert] = rep.index  # type: ignore[assignment]
    return original, extra, constants, is_const


def _to_mx(t: torch.Tensor, dtype: mx.Dtype) -> mx.array:
    return mx.array(t.detach().float().numpy()).astype(dtype)


def _extra_experts(spec: RedirectSpec, block: nn.Module, dtype: mx.Dtype) -> SwitchGLU:
    """The extra experts as a `SwitchGLU`, quantized like the block's own experts when those are packed."""
    assert spec.extra_gate_up is not None and spec.extra_down is not None
    h, i, k = hidden_size(block), expert_width(block), spec.extra_gate_up.shape[0]
    mlp = SwitchGLU(h, i, k)
    gate_up = _to_mx(spec.extra_gate_up, dtype)
    mlp.gate_proj.weight = gate_up[:, :i]
    mlp.up_proj.weight = gate_up[:, i:]
    mlp.down_proj.weight = _to_mx(spec.extra_down, dtype)
    reference = block.switch_mlp.gate_proj
    if isinstance(reference, QuantizedSwitchLinear):
        nn.quantize(mlp, group_size=reference.group_size, bits=reference.bits, mode=reference.mode)
    return mlp


def _route(table: mx.array, index: mx.array, gates: mx.array) -> tuple[mx.array, mx.array]:
    """Targets and gates of one gather. `table[e]` is the target of expert e (-1: not in this gather). The gates of
    the slots with the same target are added and given to the first of them; the others get gate 0."""
    target = table[index]
    same = target[..., :, None] == target[..., None, :]  # (..., k, k)
    merged = (same.astype(gates.dtype) * gates[..., None, :]).sum(axis=-1)
    first = ~mx.tril(same, k=-1).any(axis=-1)  # no earlier slot has this target
    keep = (target >= 0) & first
    return mx.maximum(target, 0), mx.where(keep, merged, mx.zeros_like(merged))


class RedirectMoE(nn.Module):
    """A stock MoE block that serves the experts replaced by `spec` from their replacement (redirect format)."""

    def __init__(self, block: nn.Module, spec: RedirectSpec) -> None:
        super().__init__()
        check_gate_rule(block)
        e, h, i = num_experts(block), hidden_size(block), expert_width(block)
        original, extra, constants, is_const = _tables(spec, e, h, i)
        dtype = block_dtype(block)
        self.gate = block.gate
        self.switch_mlp = block.switch_mlp
        self.shared_expert = block.shared_expert
        self.shared_expert_gate = block.shared_expert_gate
        self.top_k = block.top_k
        self.norm_topk_prob = block.norm_topk_prob
        self.num_experts = block.num_experts
        self.sharding_group = block.sharding_group
        self._original = mx.array(original)
        self._extra = mx.array(extra)
        self._has_extra = bool((extra >= 0).any())
        self._has_const = bool(is_const.any())
        self._constants = mx.array(constants).astype(dtype)
        if self._has_extra:
            self.extra_mlp = _extra_experts(spec, block, dtype)

    def parts(self, x: mx.array) -> RedirectParts:
        probs = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        index = mx.stop_gradient(mx.argpartition(probs, kth=-k, axis=-1)[..., -k:])
        gates = mx.take_along_axis(probs, index, axis=-1)
        gates = gates / gates.sum(axis=-1, keepdims=True)
        own_index, own_gates = _route(self._original, index, gates)
        routed = (self.switch_mlp(x, own_index) * own_gates[..., None]).sum(axis=-2)
        if self._has_extra:
            extra_index, extra_gates = _route(self._extra, index, gates)
            routed = routed + (self.extra_mlp(x, extra_index) * extra_gates[..., None]).sum(axis=-2)
        if self._has_const:
            # the rows of experts without a constant are zero, so every slot can be gathered
            routed = routed + (mx.take(self._constants, index, axis=0) * gates[..., None]).sum(axis=-2)
        shared = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return RedirectParts(index, gates, routed, shared, routed + shared)

    def __call__(self, x: mx.array) -> mx.array:
        return self.parts(x).output


def install_redirect(model: nn.Module, specs: Mapping[int, RedirectSpec]) -> dict[int, nn.Module]:
    """Put a `RedirectMoE` on each layer of `specs`; the other layers stay stock. Returns the original blocks for
    `restore_blocks`. Every spec is checked before anything is installed."""
    blocks = moe_blocks(model)
    for layer in specs:
        if layer not in blocks:
            raise ValueError(f"layer {layer} is not a MoE layer; the MoE layers are {sorted(blocks)}")
    new = {layer: RedirectMoE(blocks[layer], spec) for layer, spec in specs.items()}
    for layer, block in new.items():
        model.layers[layer].mlp = block
    return {layer: blocks[layer] for layer in specs}


def restore_blocks(model: nn.Module, originals: Mapping[int, nn.Module]) -> None:
    """Put the original blocks back."""
    for layer, block in originals.items():
        model.layers[layer].mlp = block


@contextmanager
def redirected(model: nn.Module, specs: Mapping[int, RedirectSpec]) -> Iterator[None]:
    """The redirect on the layers of `specs` for the duration of the block, taken off also on an exception."""
    originals = install_redirect(model, specs)
    try:
        yield
    finally:
        restore_blocks(model, originals)
