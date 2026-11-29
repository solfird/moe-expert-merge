"""Adapter for NVIDIA Nemotron 3.5 Lightning 30B A3B (`mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit`),
amendment A0.28.

Source of truth for every rule below: the mlx-lm model code of the repository's `.venv`,
`mlx_lm/models/nemotron_h.py` (mlx-lm 0.32.2) and `mlx_lm/models/switch_layers.py`. Lines are those of those files;
`feasibility/models/nemotron/facts.md` repeats them with the quoted text.

- `NemotronHBlock.__call__`, lines 465-477, and `NemotronHMoE.__call__`, lines 430-446: the MoE layer is a residual
  block, `x + mixer(norm(x))`; the router, the experts and the shared expert all read the same normalized state.
- `group_expert_select`, lines 334-366, and `MoEGate.__call__`, lines 382-391: `scores = sigmoid(x W^T)` (345); the
  ranking value is `scores + e_score_correction_bias` (346); the group branch (347-355) is taken only when
  `n_group > 1`; the top-k of the ranking value (357-359); the gates are the plain `scores` of the selected experts
  (360), divided by their sum plus 1e-20 when `top_k > 1` and `norm_topk_prob` (361-363), times
  `routed_scaling_factor` (364). The top-k ranks a score per expert, with a bias per expert that ranks and does not
  gate.
- `SwitchMLP`, `switch_layers.py` lines 223-256, and `NemotronHMoE.__init__`, lines 407-412: expert `e` is
  `fc2[e](relu2(fc1[e](x)))`, a two-matrix expert with no gate projection; `nn.relu2` is `max(0, x)^2`.
- `NemotronHMoE.__init__` lines 415-419 and `__call__` line 444: the shared expert, `down(relu2(up(x)))` with an
  intermediate size of `moe_shared_expert_intermediate_size`, is added to the routed sum for every token.

Precision. The experts and the shared expert are the dequantized 4-bit values in float32. The gate weight is stored
unquantized in bf16 and `e_score_correction_bias` in float32; both are read as stored.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, ClassVar

import torch

from expert_soup.models.base import (
    Adapter,
    BlockReference,
    LayerWeights,
    ModelError,
    QuantizedFolder,
    RoutedParts,
    Routing,
    relu2,
)

PREFIX = "backbone.layers."
ACTIVATION = "relu2"


def _f32(tensor: torch.Tensor) -> Any:
    import mlx.core as mx

    return mx.array(tensor.float().numpy())


class NemotronAdapter(Adapter):
    name = "nemotron"
    tier1_groups: ClassVar[Mapping[str, Sequence[str]]] = {"fc1": ("fc1",), "fc2": ("fc2",)}
    tier1_labels: ClassVar[Mapping[str, str]] = {
        "fc1": "fc1 (the up projection; the expert has no gate projection)",
        "fc2": "fc2 (the down projection)",
    }

    def __init__(self, folder: str | Path) -> None:
        from mlx_lm.models import nemotron_h

        self.folder = QuantizedFolder(folder)
        where = f"{self.folder.folder}/config.json"
        self.config: dict[str, Any] = self.folder.config
        c = self.config
        try:
            self.num_experts = int(c["n_routed_experts"])
            self.top_k = int(c["num_experts_per_tok"])
            self.hidden_size = int(c["hidden_size"])
            self.norm_topk_prob = bool(c["norm_topk_prob"])
            self.routed_scaling_factor = float(c["routed_scaling_factor"])
        except KeyError as error:
            raise ModelError(f"{where}: {error.args[0]!r} is missing") from error
        if c.get("n_group") not in (None, 1):
            raise ModelError(f"{where}: n_group {c['n_group']}: the grouped selection of lines 347-355 is not covered")
        if c.get("moe_latent_size") is not None:
            raise ModelError(f"{where}: moe_latent_size {c['moe_latent_size']}: latent projections are not covered")
        if c.get("mlp_hidden_act") != ACTIVATION:
            raise ModelError(f"{where}: mlp_hidden_act {c.get('mlp_hidden_act')!r} is not {ACTIVATION!r}")
        if c.get("n_shared_experts") is None:
            raise ModelError(f"{where}: n_shared_experts None: a layer with no shared expert is not covered")
        pattern = nemotron_h.ModelArgs.from_dict(dict(c)).hybrid_override_pattern
        self.layers = tuple(i for i, kind in enumerate(pattern) if kind == "E")
        if not self.layers:
            raise ModelError(f"{where}: no MoE layer in the layer pattern")

    # ---- weights ------------------------------------------------------------------------------------------------

    def layer(self, layer: int) -> LayerWeights:
        if layer not in self.layers:
            raise ModelError(f"{self.folder.folder}: layer {layer} is not a MoE layer; they are {self.layers}")
        p = f"{PREFIX}{layer}.mixer."
        f = self.folder
        experts = {"fc1": f.linear(p + "switch_mlp.fc1"), "fc2": f.linear(p + "switch_mlp.fc2")}
        extras = {
            "shared_up": f.linear(p + "shared_experts.up_proj"),
            "shared_down": f.linear(p + "shared_experts.down_proj"),
        }
        lw = LayerWeights(layer, f.linear(p + "gate"), f.tensor(p + "gate.e_score_correction_bias"), experts, extras)
        shape = (self.num_experts, self.hidden_size)
        if tuple(lw.router.shape) != shape:
            raise ModelError(f"{f.folder}: layer {layer} gate.weight has shape {tuple(lw.router.shape)}, not {shape}")
        for name, tensor in experts.items():
            if tensor.shape[0] != self.num_experts:
                raise ModelError(f"{f.folder}: layer {layer} {name} holds {tensor.shape[0]} experts, not {shape[0]}")
        return lw

    # ---- the gate rule and the experts, vectorized --------------------------------------------------------------

    def expert_input(self, hidden: torch.Tensor, lw: LayerWeights) -> torch.Tensor:
        """The experts read the state the router reads (line 437)."""
        return hidden.float()

    def scores_for_rows(
        self, hidden: torch.Tensor, lw: LayerWeights, rows: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        """Lines 345-346: `sigmoid(x W^T)` plus the selection bias."""
        scores = torch.sigmoid(hidden.float() @ rows.float().T)
        return scores if bias is None else scores + bias.float()

    def route(self, hidden: torch.Tensor, lw: LayerWeights) -> Routing:
        """Lines 345-364: rank `sigmoid + bias`, gate with the plain sigmoid scores of the selected experts."""
        original = torch.sigmoid(hidden.float() @ lw.router.float().T)
        ranking = original if lw.bias is None else original + lw.bias.float()
        index = torch.topk(ranking, self.top_k, dim=-1).indices
        gates = torch.gather(original, 1, index)
        if self.top_k > 1 and self.norm_topk_prob:
            gates = gates / (gates.sum(dim=-1, keepdim=True) + 1e-20)
        return Routing(index, gates * self.routed_scaling_factor, ranking)

    def expert_outputs(self, x: torch.Tensor, lw: LayerWeights) -> torch.Tensor:
        fc1, fc2 = lw.experts["fc1"], lw.experts["fc2"]
        x = x.float()
        return torch.stack([relu2(x @ fc1[e].T) @ fc2[e].T for e in range(fc1.shape[0])])

    # ---- the slow reference -------------------------------------------------------------------------------------

    def reference(self, hidden: torch.Tensor, lw: LayerWeights) -> BlockReference:
        """Lines 430-446 for each token, one token and one slot at a time, float32."""
        fc1, fc2 = lw.experts["fc1"].float(), lw.experts["fc2"].float()
        tokens = hidden.shape[0]
        indices, gates_out = torch.zeros(tokens, self.top_k, dtype=torch.long), torch.zeros(tokens, self.top_k)
        outputs = torch.zeros(tokens, self.top_k, self.hidden_size)
        routed, shared = torch.zeros(tokens, self.hidden_size), torch.zeros(tokens, self.hidden_size)
        for t in range(tokens):
            x = hidden[t].float()
            original = torch.sigmoid(lw.router.float() @ x)  # line 345
            ranking = original + lw.bias.float()  # line 346
            index = torch.topk(ranking, self.top_k).indices  # lines 357-359
            weights = original[index]  # line 360
            if self.top_k > 1 and self.norm_topk_prob:
                weights = weights / (weights.sum() + 1e-20)  # lines 361-363
            weights = weights * self.routed_scaling_factor  # line 364
            for s in range(self.top_k):
                e = int(index[s])
                outputs[t, s] = fc2[e] @ relu2(fc1[e] @ x)  # `SwitchMLP`: fc1, relu2, fc2
                routed[t] += weights[s] * outputs[t, s]  # line 438
            indices[t], gates_out[t] = index, weights
            shared[t] = lw.extras["shared_down"].float() @ relu2(lw.extras["shared_up"].float() @ x)  # lines 331, 444
        return BlockReference(indices, gates_out, outputs, routed, shared, routed + shared)

    # ---- the model's own modules, for the parity check ------------------------------------------------------------

    def mlx_module(self, lw: LayerWeights, wrap: Callable[[Any], Any] | None = None) -> Callable[[Any], dict[str, Any]]:
        """The model's own modules for this layer with the weights `lw`. `wrap(moe)` may give another module in its
        place (the arms of A0.36 put theirs on the layer this way): it must have a method `parts(h)` that returns the
        dict below. The default runs the originals."""
        from mlx_lm.models import nemotron_h

        moe = nemotron_h.NemotronHMoE(nemotron_h.ModelArgs.from_dict(dict(self.config)))
        moe.gate.weight = _f32(lw.router)
        moe.gate.e_score_correction_bias = _f32(lw.bias)  # type: ignore[arg-type]
        moe.switch_mlp.fc1.weight, moe.switch_mlp.fc2.weight = _f32(lw.experts["fc1"]), _f32(lw.experts["fc2"])
        moe.shared_experts.up_proj.weight = _f32(lw.extras["shared_up"])
        moe.shared_experts.down_proj.weight = _f32(lw.extras["shared_down"])

        arm = None if wrap is None else wrap(moe)

        def run(h: Any) -> dict[str, Any]:
            if arm is not None:
                return arm.parts(h)  # type: ignore[no-any-return]
            index, gates = moe.gate(h)
            routed = (moe.switch_mlp(h, index) * gates[..., None]).sum(axis=-2)
            return {"index": index, "gates": gates, "routed": routed, "shared": moe.shared_experts(h), "output": moe(h)}

        return run

    # ---- taps ---------------------------------------------------------------------------------------------------

    def expert_counts(self, model: Any) -> dict[int, int]:
        return {i: int(m.switch_mlp.fc1.weight.shape[0]) for i, m in _moe_mixers(model).items()}

    def tie_scores(self, model: Any) -> dict[int, Callable[[Any], Any]]:
        import mlx.core as mx

        def scores(x: Any, gate: Any) -> Any:
            return mx.sigmoid((x @ gate.weight.T).astype(mx.float32)) + gate.e_score_correction_bias  # lines 345-346

        return {i: (lambda x, gate=m.gate: scores(x, gate)) for i, m in _moe_mixers(model).items()}

    def tapped(self, model: Any, sink: Callable[[int, Any, RoutedParts], None]) -> AbstractContextManager[None]:
        return _tapped(model, sink)


def _moe_mixers(model: Any) -> dict[int, Any]:
    from mlx_lm.models.nemotron_h import NemotronHMoE

    return {i: layer.mixer for i, layer in enumerate(model.layers) if isinstance(layer.mixer, NemotronHMoE)}


@contextmanager
def _tapped(model: Any, sink: Callable[[int, Any, RoutedParts], None]) -> Iterator[None]:
    """Replace the `mixer` of every MoE layer by a wrapper with the same children and the lines 430-446 of
    `NemotronHMoE.__call__`, the per-expert outputs kept, handing `(layer, hidden, parts)` to `sink`."""
    import mlx.nn as nn

    class MoeTap(nn.Module):
        def __init__(self, moe: Any, layer: int) -> None:
            super().__init__()
            self.switch_mlp, self.gate, self.shared_experts = moe.switch_mlp, moe.gate, moe.shared_experts
            self.config, self._layer = moe.config, layer

        def __call__(self, x: Any) -> Any:
            index, scores = self.gate(x)
            y = self.switch_mlp(x, index)
            routed = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)
            sink(self._layer, x, RoutedParts(index, scores, y, routed))
            return routed + self.shared_experts(x)

    originals = _moe_mixers(model)
    for i, moe in originals.items():
        model.layers[i].mixer = MoeTap(moe, i)
    try:
        yield
    finally:
        for i, moe in originals.items():
            model.layers[i].mixer = moe
