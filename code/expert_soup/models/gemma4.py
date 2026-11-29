"""Adapter for Gemma 4 26B A4B (`mlx-community/gemma-4-26b-a4b-it-4bit`), amendment A0.28.

Source of truth for every rule below: the mlx-lm model code of the repository's `.venv`,
`mlx_lm/models/gemma4_text.py` (mlx-lm 0.32.2). Lines are those of that file; `feasibility/models/gemma4/facts.md`
repeats them with the quoted text.

- `DecoderLayer.__call__`, lines 353-371: the feed-forward half of a layer with the MoE block on. The dense MLP and the
  MoE branch both read the residual `h` that leaves the attention: `h1 = post_feedforward_layernorm_1(mlp(
  pre_feedforward_layernorm(h)))` (356-358, an always-on dense branch), `top_k_indices, top_k_weights = router(h)`
  (360), `h2 = post_feedforward_layernorm_2(experts(pre_feedforward_layernorm_2(h), indices, weights))` (361-363), and
  `h = h1 + h2` (365). The router reads `h`; the experts read `pre_feedforward_layernorm_2(h)`: two different inputs.
- `Router.__call__`, lines 129-145: `rms_norm(h, scale * hidden_size^-0.5, eps)` (130), `scores = proj(x)` (132), the
  top-k of the raw scores (134-139), `softmax` over the k selected scores (141-142), times `per_expert_scale` of each
  selected expert (143). The top-k ranks a score per expert; the gates are a softmax over the selected scores times a
  per-expert factor (a factor on the gate, not a bias on the score).
- `Experts.__call__`, lines 169-175, and `switch_layers.SwitchGLU`, lines 193-215: expert `e` is
  `down_proj[e](gelu_approx(gate_proj[e](x)) * up_proj[e](x))`; the output is `sum_k gate_k * expert_k(x)`.
- `MLP`, lines 99-114: the dense branch `down(gelu_approx(gate(x)) * up(x))`.
- `Model.sanitize`, lines 640-644: the vendor stores the experts as one `experts.gate_up_proj` (E, 2I, H) whose first
  half of the rows is the gate and whose second half is the up projection; MLX stores them apart. Tier 1 reads a
  column "gate_up" that adds the entries of `gate_proj` and `up_proj`, which is the vendor tensor.

Precision. Weights are the dequantized 4-bit values (the router 8-bit, config.json) in float32; the norm weights,
`router.scale`, `router.per_expert_scale` and `layer_scalar` are stored in bf16 and read as stored.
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
    gelu_tanh,
    rms_norm,
)

PREFIX = "language_model.model.layers."
ACTIVATION = "gelu_pytorch_tanh"


def _f32(tensor: torch.Tensor) -> Any:
    import mlx.core as mx

    return mx.array(tensor.float().numpy())


class Gemma4Adapter(Adapter):
    name = "gemma4"
    tier1_groups: ClassVar[Mapping[str, Sequence[str]]] = {"gate_up": ("gate_proj", "up_proj"), "down": ("down_proj",)}
    tier1_labels: ClassVar[Mapping[str, str]] = {
        "gate_up": "gate_proj and up_proj together (the vendor's gate_up_proj)",
        "down": "down_proj",
    }

    def __init__(self, folder: str | Path) -> None:
        self.folder = QuantizedFolder(folder)
        config = self.folder.config
        self.text: dict[str, Any] = config.get("text_config", config)
        text = self.text
        try:
            self.num_experts = int(text["num_experts"])
            self.top_k = int(text["top_k_experts"])
            self.hidden_size = int(text["hidden_size"])
            self.eps = float(text.get("rms_norm_eps", 1e-6))
            n_layers = int(text["num_hidden_layers"])
        except KeyError as error:
            raise ModelError(f"{self.folder.folder}/config.json: {error.args[0]!r} is missing") from error
        if not text.get("enable_moe_block"):
            raise ModelError(
                f"{self.folder.folder}/config.json: enable_moe_block is false: the layers have no MoE block"
            )
        if text.get("hidden_activation") != ACTIVATION:
            raise ModelError(
                f"{self.folder.folder}/config.json: hidden_activation {text.get('hidden_activation')!r} is not "
                f"{ACTIVATION!r}, the only activation the reference covers"
            )
        self.layers = tuple(i for i in range(n_layers) if self.folder.has(f"{PREFIX}{i}.router.proj.weight"))
        if not self.layers:
            raise ModelError(f"{self.folder.folder}: no MoE layer (no `{PREFIX}<n>.router.proj.weight`)")

    # ---- weights ------------------------------------------------------------------------------------------------

    def layer(self, layer: int) -> LayerWeights:
        if layer not in self.layers:
            raise ModelError(f"{self.folder.folder}: layer {layer} is not a MoE layer; they are {self.layers}")
        p = f"{PREFIX}{layer}."
        f = self.folder
        extras = {
            "router_scale": f.tensor(p + "router.scale"),
            "per_expert_scale": f.tensor(p + "router.per_expert_scale"),
            "pre_ff": f.tensor(p + "pre_feedforward_layernorm.weight"),
            "post_ff1": f.tensor(p + "post_feedforward_layernorm_1.weight"),
            "pre_ff2": f.tensor(p + "pre_feedforward_layernorm_2.weight"),
            "post_ff2": f.tensor(p + "post_feedforward_layernorm_2.weight"),
            "mlp_gate": f.linear(p + "mlp.gate_proj"),
            "mlp_up": f.linear(p + "mlp.up_proj"),
            "mlp_down": f.linear(p + "mlp.down_proj"),
        }
        experts = {name: f.linear(f"{p}experts.switch_glu.{name}") for name in ("gate_proj", "up_proj", "down_proj")}
        lw = LayerWeights(layer, f.linear(p + "router.proj"), None, experts, extras)
        shape = (self.num_experts, self.hidden_size)
        if tuple(lw.router.shape) != shape:
            raise ModelError(f"{f.folder}: layer {layer} router.proj has shape {tuple(lw.router.shape)}, not {shape}")
        for name, tensor in experts.items():
            if tensor.shape[0] != self.num_experts:
                raise ModelError(f"{f.folder}: layer {layer} {name} holds {tensor.shape[0]} experts, not {shape[0]}")
        return lw

    # ---- the gate rule and the experts, vectorized --------------------------------------------------------------

    def expert_input(self, hidden: torch.Tensor, lw: LayerWeights) -> torch.Tensor:
        """`pre_feedforward_layernorm_2(h)`, line 362."""
        return rms_norm(hidden, lw.extras["pre_ff2"], self.eps)

    def scores_for_rows(
        self, hidden: torch.Tensor, lw: LayerWeights, rows: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        """Lines 130 and 132: `rms_norm(h, scale * H^-0.5)` then the projection onto the rows. Gemma has no bias."""
        if bias is not None:
            raise ModelError("the Gemma 4 router has no selection bias")
        x = rms_norm(hidden, lw.extras["router_scale"] * self.hidden_size**-0.5, self.eps)
        return x @ rows.float().T

    def route(self, hidden: torch.Tensor, lw: LayerWeights) -> Routing:
        """Lines 134-143: top-k of the raw scores, softmax over the k, times the per-expert scale."""
        scores = self.scores_for_rows(hidden, lw, lw.router, None)
        values, index = torch.topk(scores, self.top_k, dim=-1)
        gates = torch.softmax(values, dim=-1) * lw.extras["per_expert_scale"].float()[index]
        return Routing(index, gates, scores)

    def expert_outputs(self, x: torch.Tensor, lw: LayerWeights) -> torch.Tensor:
        gate, up, down = (lw.experts[k] for k in ("gate_proj", "up_proj", "down_proj"))
        x = x.float()
        return torch.stack([(gelu_tanh(x @ gate[e].T) * (x @ up[e].T)) @ down[e].T for e in range(gate.shape[0])])

    # ---- the slow reference -------------------------------------------------------------------------------------

    def reference(self, hidden: torch.Tensor, lw: LayerWeights) -> BlockReference:
        """Lines 356-365 for each token, one token and one slot at a time, float32."""
        ex = lw.extras
        gate, up, down = (lw.experts[k].float() for k in ("gate_proj", "up_proj", "down_proj"))
        tokens = hidden.shape[0]
        indices, gates_out = torch.zeros(tokens, self.top_k, dtype=torch.long), torch.zeros(tokens, self.top_k)
        outputs = torch.zeros(tokens, self.top_k, self.hidden_size)
        routed, shared = torch.zeros(tokens, self.hidden_size), torch.zeros(tokens, self.hidden_size)
        for t in range(tokens):
            h = hidden[t].float()
            r = rms_norm(h, ex["router_scale"] * self.hidden_size**-0.5, self.eps)  # line 130
            scores = lw.router.float() @ r  # line 132
            values, index = torch.topk(scores, self.top_k)  # lines 134-139
            weights = torch.softmax(values, dim=-1) * ex["per_expert_scale"].float()[index]  # lines 141-143
            x2 = rms_norm(h, ex["pre_ff2"], self.eps)  # line 362
            for s in range(self.top_k):
                e = int(index[s])
                outputs[t, s] = down[e] @ (gelu_tanh(gate[e] @ x2) * (up[e] @ x2))
                routed[t] += weights[s] * outputs[t, s]  # lines 172-175
            indices[t], gates_out[t] = index, weights
            d = rms_norm(h, ex["pre_ff"], self.eps)  # line 356
            dense = ex["mlp_down"].float() @ (gelu_tanh(ex["mlp_gate"].float() @ d) * (ex["mlp_up"].float() @ d))  # 114
            shared[t] = rms_norm(dense, ex["post_ff1"], self.eps)  # line 358
        output = shared + rms_norm(routed, ex["post_ff2"], self.eps)  # lines 363 and 365
        return BlockReference(indices, gates_out, outputs, routed, shared, output)

    # ---- the model's own modules, for the parity check ------------------------------------------------------------

    def mlx_module(
        self, lw: LayerWeights, wrap: Callable[[Any, Any], tuple[Any, Any]] | None = None
    ) -> Callable[[Any], dict[str, Any]]:
        """The model's own modules for this layer with the weights `lw`. `wrap(router, experts)` may give two other
        modules in their place (the arms of A0.32 put theirs on the layer this way); the default runs the originals."""
        import mlx.nn as nn
        from mlx_lm.models import gemma4_text

        args = gemma4_text.ModelArgs.from_dict(dict(self.text))
        ex = lw.extras
        router, experts, mlp = gemma4_text.Router(args), gemma4_text.Experts(args), gemma4_text.MLP(args)
        router.proj.weight = _f32(lw.router)
        router.scale = _f32(ex["router_scale"])
        router.per_expert_scale = _f32(ex["per_expert_scale"])
        for name in ("gate_proj", "up_proj", "down_proj"):
            getattr(experts.switch_glu, name).weight = _f32(lw.experts[name])
        mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight = (
            _f32(ex["mlp_gate"]), _f32(ex["mlp_up"]), _f32(ex["mlp_down"]),
        )  # fmt: skip
        if wrap is not None:
            router, experts = wrap(router, experts)
        norms = {}
        for key in ("pre_ff", "post_ff1", "pre_ff2", "post_ff2"):
            norm = nn.RMSNorm(self.hidden_size, eps=self.eps)
            norm.weight = _f32(ex[key])
            norms[key] = norm

        def run(h: Any) -> dict[str, Any]:
            # the lines of `DecoderLayer.__call__` 356-365, with the modules of the model
            h1 = norms["post_ff1"](mlp(norms["pre_ff"](h)))
            index, gates = router(h)
            routed = experts(norms["pre_ff2"](h), index, gates)
            h2 = norms["post_ff2"](routed)
            return {"index": index, "gates": gates, "routed": routed, "shared": h1, "output": h1 + h2}

        return run

    # ---- taps ---------------------------------------------------------------------------------------------------

    def expert_counts(self, model: Any) -> dict[int, int]:
        return {
            i: int(layer.experts.switch_glu.gate_proj.weight.shape[0])
            for i, layer in enumerate(model.layers)
            if getattr(layer, "enable_moe", False)
        }

    def tie_scores(self, model: Any) -> dict[int, Callable[[Any], Any]]:
        import mlx.core as mx

        def scores(x: Any, router: Any) -> Any:
            return router.proj(mx.fast.rms_norm(x, router.scale * router._root_size, router.eps))  # lines 130 and 132

        return {
            i: (lambda x, router=layer.router: scores(x, router))
            for i, layer in enumerate(model.layers)
            if getattr(layer, "enable_moe", False)
        }

    def tapped(self, model: Any, sink: Callable[[int, Any, RoutedParts], None]) -> AbstractContextManager[None]:
        return _tapped(model, sink)


class _Held:
    """A reference to a module that MLX does not take for a child of the module that holds it."""

    def __init__(self, obj: Any) -> None:
        self.obj = obj


@contextmanager
def _tapped(model: Any, sink: Callable[[int, Any, RoutedParts], None]) -> Iterator[None]:
    """Replace `router` and `experts` of every MoE layer by wrappers with the same children and the same arithmetic:
    the router wrapper keeps the hidden state it was called with, the experts wrapper computes the lines of
    `Experts.__call__` (169-175) with the per-expert outputs kept and hands `(layer, hidden, parts)` to `sink`."""
    import mlx.core as mx
    import mlx.nn as nn

    held: dict[int, Any] = {}

    class RouterTap(nn.Module):
        def __init__(self, router: Any, layer: int) -> None:
            super().__init__()
            self.proj, self.scale, self.per_expert_scale = router.proj, router.scale, router.per_expert_scale
            self.config, self.eps, self._root_size = router.config, router.eps, router._root_size
            self._router, self._layer = _Held(router), layer  # an object that is not a container: outside the tree

        def __call__(self, x: Any) -> Any:
            held[self._layer] = x
            return self._router.obj(x)

    class ExpertsTap(nn.Module):
        def __init__(self, experts: Any, layer: int) -> None:
            super().__init__()
            self.switch_glu, self._layer = experts.switch_glu, layer

        def __call__(self, x: Any, top_k_indices: Any, top_k_weights: Any) -> Any:
            w = mx.expand_dims(top_k_weights, -1)
            y = self.switch_glu(x, top_k_indices)
            routed = (w * y).sum(-2)
            sink(self._layer, held[self._layer], RoutedParts(top_k_indices, top_k_weights, y, routed))
            return routed

    originals = {i: (layer.router, layer.experts) for i, layer in enumerate(model.layers) if layer.enable_moe}
    for i, (router, experts) in originals.items():
        model.layers[i].router, model.layers[i].experts = RouterTap(router, i), ExpertsTap(experts, i)
    try:
        yield
    finally:
        for i, (router, experts) in originals.items():
            model.layers[i].router, model.layers[i].experts = router, experts
