"""MLX side of the Nemotron arms of A0.36: the MoE mixer of a layer with an arm put on it.

The model on disk is the Full model. `ArmMoE` replaces the `mixer` of a MoE block (`nemotron_h.NemotronHBlock`, lines
465-477: `x + mixer(norm(x))`); it has the children of the original `NemotronHMoE` (`gate`, `switch_mlp`,
`shared_experts`, lines 430-446), so a layer that removes nothing computes what the original computes, bit for bit (a
test).

- Stock arm (P-REAP). The ranking value of a removed expert is minus infinity before the top 6: the model's own
  `group_expert_select` (lines 334-366) is called with `e_score_correction_bias` set to minus infinity at the removed
  experts and unchanged elsewhere, so the selection and the gates (the plain scores of the six selected experts divided
  by their sum plus 1e-20, times 2.5) are those of a model without them. The experts run through the model's own
  gather; no removed expert is ever selected.
- Redirect arm (B-zero, B-soup1, B-soup4-align). The router is the original one, run by the model's own gate. The gather
  of the original experts gets gate 0 for a removed expert; the gates of the slots that point to the same soup are
  added, and the soup runs once per token with the sum. A soup is a dense two-matrix expert, `fc2(relu2(fc1(x)))`, in
  the format of the model's own experts.

Quantization (A0.3, A0.14, A0.36): the soups are stored in bf16 and quantized here with the group size, bits and mode of
the experts they sit beside (`quantize=True`). The parity check builds the same modules without quantization
(`quantize=False`) on float32 weights.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from mlx_lm.models.nemotron_h import NemotronHMoE, group_expert_select

from expert_soup.nemotron_arms import REDIRECT, STOCK, STOP_IDS, ArmError, ArmSpec, LayerArm, load_arm_spec


def _to_mx(tensor: torch.Tensor, dtype: mx.Dtype) -> mx.array:
    return mx.array(tensor.detach().float().numpy()).astype(dtype)


def _dtype_of(switch_linear: Any) -> mx.Dtype:
    """The dtype the model computes in: the scales of a quantized module, the weight of a plain one."""
    return switch_linear.scales.dtype if hasattr(switch_linear, "scales") else switch_linear.weight.dtype


class _Soup(nn.Module):
    """A dense expert, `fc2(relu2(fc1(x)))` (`switch_layers.SwitchMLP`, lines 249-251), for a soup."""

    def __init__(self, fc1: torch.Tensor, fc2: torch.Tensor, like: Any, dtype: mx.Dtype, quantize: bool) -> None:
        super().__init__()
        width, hidden = fc1.shape
        self.fc1 = nn.Linear(hidden, width, bias=False)
        self.fc2 = nn.Linear(width, hidden, bias=False)
        self.fc1.weight = _to_mx(fc1, dtype)
        self.fc2.weight = _to_mx(fc2, dtype)
        if quantize and hasattr(like, "bits"):
            nn.quantize(self, group_size=like.group_size, bits=like.bits, mode=like.mode)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.relu2(self.fc1(x)))


class ArmMoE(nn.Module):
    """`nemotron_h.NemotronHMoE` that serves the removed experts of an arm (see the module text)."""

    def __init__(self, moe: Any, la: LayerArm, mode: str, *, quantize: bool) -> None:
        super().__init__()
        if mode not in (STOCK, REDIRECT):
            raise ArmError(f"mode {mode!r} is not {STOCK!r} or {REDIRECT!r}")
        if mode == STOCK and la.groups:
            raise ArmError(f"layer {la.layer}: a stock arm has no soup; S1-avg and S1-rep are not built (A0.36)")
        self.gate, self.switch_mlp, self.shared_experts, self.config = (
            moe.gate, moe.switch_mlp, moe.shared_experts, moe.config,
        )  # fmt: skip
        own = np.ones(la.experts, dtype=bool)
        own[list(la.removed)] = False
        target = np.full(la.experts, -1, dtype=np.int32)
        for k, group in enumerate(la.groups):
            target[list(group)] = k
        self._own, self._target, self._k = mx.array(own), mx.array(target), la.extras
        self._bias = None
        if mode == STOCK and la.removed:
            # the ranking value of a removed expert is minus infinity; the entries of the kept experts are unchanged
            self._bias = mx.where(mx.array(own), self.gate.e_score_correction_bias, -mx.inf)
        like = self.switch_mlp.fc1
        dtype = _dtype_of(like)
        self.soups = []
        for k in range(la.extras):
            assert la.extra_fc1 is not None and la.extra_fc2 is not None
            self.soups.append(_Soup(la.extra_fc1[k], la.extra_fc2[k], like, dtype, quantize))

    def _select(self, x: mx.array) -> tuple[mx.array, mx.array]:
        if self._bias is None:
            return self.gate(x)  # type: ignore[no-any-return]
        g = self.gate
        return group_expert_select(  # type: ignore[no-any-return]
            x @ g.weight.T, self._bias, g.top_k, g.n_group, g.topk_group, g.routed_scaling_factor, g.norm_topk_prob
        )

    def parts(self, x: mx.array) -> dict[str, mx.array]:
        """Lines 430-446 for the arm: the selected experts and gates, the routed sum, the shared expert, the output."""
        index, gates = self._select(x)
        own = self._own[index]
        y = self.switch_mlp(x, mx.where(own, index, 0))
        routed = (y * mx.where(own, gates, 0)[..., None]).sum(axis=-2)
        if self._k:
            hit = (self._target[index][..., None] == mx.arange(self._k)).astype(gates.dtype)  # (..., k, K)
            summed = (hit * gates[..., None]).sum(axis=-2)  # (..., K): the summed gates of each soup
            for j, soup in enumerate(self.soups):
                g = summed[..., j : j + 1]
                routed = routed + mx.where(g > 0, g * soup(x), 0)  # a token that selects none gets exactly 0
        routed = routed.astype(y.dtype)
        shared = self.shared_experts(x)
        return {"index": index, "gates": gates, "routed": routed, "shared": shared, "output": routed + shared}

    def __call__(self, x: mx.array) -> mx.array:
        return self.parts(x)["output"]


def wrap_arm(la: LayerArm, mode: str, *, quantize: bool) -> Callable[[Any], ArmMoE]:
    """A function of the MoE module of a layer that gives the same module with the arm on it."""
    if mode not in (STOCK, REDIRECT):
        raise ArmError(f"mode {mode!r} is not {STOCK!r} or {REDIRECT!r}")
    return lambda moe: ArmMoE(moe, la, mode, quantize=quantize)


# ---- on a loaded model ------------------------------------------------------------------------------------------


def install_arm(model: Any, spec: ArmSpec, *, quantize: bool = True) -> dict[int, Any]:
    """Put the arm on every MoE layer of a loaded mlx-lm model. Everything is built before anything is installed, so a
    spec that does not fit leaves the model as it was. Returns the original mixers for `restore_arm`."""
    blocks = {i: layer for i, layer in enumerate(model.layers) if isinstance(layer.mixer, NemotronHMoE)}
    if set(spec.layers) != set(blocks):
        raise ArmError(f"the spec describes layers {sorted(spec.layers)}, the model has MoE layers {sorted(blocks)}")
    new = {}
    for i, la in spec.layers.items():
        held = int(blocks[i].mixer.switch_mlp.fc1.weight.shape[0])
        if held != la.experts:
            raise ArmError(f"layer {i}: the spec is for {la.experts} experts, the model holds {held}")
        new[i] = wrap_arm(la, spec.mode, quantize=quantize)(blocks[i].mixer)
    originals = {i: blocks[i].mixer for i in new}
    for i, mixer in new.items():
        blocks[i].mixer = mixer
    return originals


def restore_arm(model: Any, originals: Mapping[int, Any]) -> None:
    for i, mixer in originals.items():
        model.layers[i].mixer = mixer


@contextmanager
def armed(model: Any, spec: ArmSpec, *, quantize: bool = True) -> Iterator[None]:
    """The arm on the model for the length of the block, taken off also on an exception."""
    originals = install_arm(model, spec, quantize=quantize)
    try:
        yield
    finally:
        restore_arm(model, originals)


@contextmanager
def open_arm_generator(
    model_dir: Path, spec_path: Path, *, stop_ids: Collection[int] | None = None, **kwargs: Any
) -> Iterator[Any]:
    """The generator of the harness on a Nemotron folder with the arm of `spec_path` installed. Refuses an arm whose
    parity check (I6, A0.36) has not passed for this spec and this model, and a model whose generation would not stop
    before the ids 2 and 11 (`STOP_IDS`, A0.36)."""
    from expert_soup.nemotron_arms_parity import require_arm_parity
    from soup_eval import mlx_generator

    spec = load_arm_spec(spec_path)
    require_arm_parity(spec_path, model_dir)
    wanted = sorted(STOP_IDS if stop_ids is None else stop_ids)
    with mlx_generator.open_loaded_generator(model_dir, lambda model: armed(model, spec), **kwargs) as generator:
        found = sorted(generator._eos)
        if found != wanted:
            raise ArmError(f"{model_dir}: generation stops before the stop ids {found}, A0.36 says {wanted}")
        yield generator
