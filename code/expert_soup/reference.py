"""Slow, explicit forward pass of ONE Qwen3.5 MoE block, and the redirect-format forward of the study.

Written by reading the vendor code of the pinned `transformers==5.2.0`, file
`transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py`:

- lines 850-866, `Qwen3_5MoeTopKRouter.forward`: `F.linear(hidden, weight)` (860), softmax over ALL experts in
  float32 (861, the variable is named `router_logits` but holds probabilities), `torch.topk` of those
  probabilities (862), then the top-k values are divided by their own sum (863) with no `norm_topk_prob` switch.
  Trained gate rule: softmax over all experts, top-k, renormalize so the k gates sum to 1.
- lines 810-847, `Qwen3_5MoeExperts.forward`: for each selected expert `F.linear(x, gate_up_proj[e]).chunk(2, -1)`
  gives `gate, up` (841, gate is the FIRST half of the 2*I rows), `act_fn(gate) * up` (842), `F.linear(., down_proj[e])`
  (843), multiplied by the gate of that slot (844), added into the token row (845).
- lines 869-888, `Qwen3_5MoeSparseMoeBlock.forward`: shared expert `down(act(gate_proj x) * up_proj x)` (880, MLP at
  794-807), multiplied by `sigmoid(shared_expert_gate(x))` (884), added to the routed output (886).
- `transformers/integrations/moe.py` lines 340-384 and `modeling_utils.py` lines 1896-1914: the experts forward is
  dispatched through `use_experts_implementation`; the default is `grouped_mm` when it can dispatch, else the
  loop above (`eager`). Both are compared with this reference in the tests.

Every quantity is computed in float32 whatever the input dtype (amendment A0.3). The loops over tokens and slots
are deliberate: this module is the independent check of the fast code, not a fast code.

Redirect format (A0.2, A0.3): the router and the top-k run over all original rows. A selected removed expert is
answered by its replacement with the gate rule below, and the replacement runs once per token:
- `zero`: nothing, the slot adds 0 (the other gates are not renormalized);
- `const`: `gate * constant` of that removed expert;
- `original`: an original expert that stays in memory, with the sum of the gates that point to it;
- `extra`: a new or copied expert (soup or representative), with the sum of the gates that point to it.
A kept expert that is selected itself and is also the target of an `original` replacement counts once, with the
sum of both gates.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

from expert_soup.weights import MoEWeights

_KINDS = ("zero", "const", "original", "extra")


def router_probabilities(hidden: torch.Tensor, router: torch.Tensor) -> torch.Tensor:
    """Softmax over all experts of `hidden @ router.T`, float32. Vendor lines 860-861."""
    logits = hidden.float() @ router.float().T
    return torch.softmax(logits, dim=-1)


def select_top_k(probs: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k of the probabilities and gates renormalized to sum to 1. Vendor lines 862-863."""
    if not 0 < top_k <= probs.shape[-1]:
        raise ValueError(f"top_k={top_k} must be between 1 and the number of experts {probs.shape[-1]}")
    values, index = torch.topk(probs, top_k, dim=-1)
    return index, values / values.sum(dim=-1, keepdim=True)


def expert_activations(
    x: torch.Tensor, gate_up: torch.Tensor, act_fn: Callable[[torch.Tensor], torch.Tensor], gated: bool = True
) -> torch.Tensor:
    """Hidden layer of one expert, `act(gate) * up`, float32, shape (T, I). Vendor lines 841-842. An expert with no gate
    projection (`gated` False, Nemotron: `gate_up` is its first matrix, (I, H)) has `act(x fc1^T)`."""
    if not gated:
        return act_fn(x.float() @ gate_up.float().T)
    gate_up32 = gate_up.float()
    width = gate_up32.shape[0] // 2
    projected = x.float() @ gate_up32.T
    gate, up = projected[:, :width], projected[:, width:]
    return act_fn(gate) * up


def expert_forward(
    x: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
    gated: bool = True,
) -> torch.Tensor:
    """Output of one expert before the gate, float32. `gate_up` (2*I, H), `down` (H, I), `x` (T, H); with `gated` False
    `gate_up` is the first matrix (I, H)."""
    return expert_activations(x, gate_up, act_fn, gated) @ down.float().T


def shared_expert_output(hidden: torch.Tensor, w: MoEWeights) -> torch.Tensor:
    """Sigmoid-gated shared expert, float32. Vendor lines 880 and 884."""
    x = hidden.float()
    inner = w.act_fn(x @ w.shared_gate_proj.float().T) * (x @ w.shared_up_proj.float().T)
    shared = inner @ w.shared_down_proj.float().T
    return torch.sigmoid(x @ w.shared_expert_gate.float().T) * shared


@dataclass(frozen=True)
class MoEReference:
    """Everything the forward pass of one block produces, tokens T, slots k, hidden size H."""

    router_probabilities: torch.Tensor  # (T, E)
    top_k_index: torch.Tensor  # (T, k) selected experts, best first
    top_k_weights: torch.Tensor  # (T, k) gates, sum to 1
    expert_outputs: torch.Tensor  # (T, k, H) output of each selected expert before the gate
    routed: torch.Tensor  # (T, H) gate-weighted sum of the selected experts
    shared: torch.Tensor  # (T, H) gated shared expert
    output: torch.Tensor  # (T, H) routed + shared


def moe_block_reference(hidden: torch.Tensor, w: MoEWeights) -> MoEReference:
    """Forward of one MoE block with the vendor gate rule: one token and one slot at a time."""
    x = hidden.float()
    probs = router_probabilities(x, w.router)
    index, gates = select_top_k(probs, w.top_k)
    tokens, slots = index.shape
    outputs = torch.zeros(tokens, slots, x.shape[1])
    for t in range(tokens):
        for s in range(slots):
            e = int(index[t, s])
            outputs[t, s] = expert_forward(x[t : t + 1], w.gate_up_proj[e], w.down_proj[e], w.act_fn)[0]
    routed = torch.zeros_like(x)
    for s in range(slots):
        routed = routed + gates[:, s : s + 1] * outputs[:, s]
    shared = shared_expert_output(x, w)
    return MoEReference(probs, index, gates, outputs, routed, shared, routed + shared)


@dataclass(frozen=True)
class Replacement:
    """What answers a selected removed expert. `index` is a row of the spec's tensors, see `RedirectSpec`."""

    kind: str
    index: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"replacement kind {self.kind!r} not in {_KINDS}")
        if (self.kind == "zero") != (self.index is None):
            raise ValueError(f"replacement kind {self.kind!r}: index must be None for zero and set otherwise")


@dataclass(frozen=True)
class RedirectSpec:
    """Redirect-format description of one layer.

    `replacements` maps a removed expert to its replacement; an expert that is not a key keeps its own weights.
    `constants` (R, H) holds the rows that `const` replacements point to. `extra_gate_up` (K, 2*I, H) and
    `extra_down` (K, H, I) hold the experts that `extra` replacements point to (soups, copied representatives).
    An `original` replacement points to an expert of the layer's own tensors that is not itself replaced.
    """

    replacements: Mapping[int, Replacement]
    constants: torch.Tensor | None = None
    extra_gate_up: torch.Tensor | None = None
    extra_down: torch.Tensor | None = None


def validate_redirect(spec: RedirectSpec, w: MoEWeights) -> None:
    """Raise ValueError when the spec does not fit the weights of the layer."""
    hidden = w.router.shape[1]
    for expert, rep in spec.replacements.items():
        if not 0 <= expert < w.num_experts:
            raise ValueError(f"replaced expert {expert} is not an expert of the layer")
        if rep.kind == "const":
            if spec.constants is None or spec.constants.shape[1] != hidden:
                raise ValueError("const replacement needs `constants` of shape (R, H)")
            if not 0 <= rep.index < spec.constants.shape[0]:  # type: ignore[operator]
                raise ValueError(f"constant row {rep.index} out of range")
        elif rep.kind == "extra":
            if spec.extra_gate_up is None or spec.extra_down is None:
                raise ValueError("extra replacement needs `extra_gate_up` and `extra_down`")
            if spec.extra_gate_up.shape[0] != spec.extra_down.shape[0]:
                raise ValueError("extra_gate_up and extra_down hold different numbers of experts")
            if not 0 <= rep.index < spec.extra_gate_up.shape[0]:  # type: ignore[operator]
                raise ValueError(f"extra expert {rep.index} out of range")
        elif rep.kind == "original":
            if not 0 <= rep.index < w.num_experts:  # type: ignore[operator]
                raise ValueError(f"original expert {rep.index} is not an expert of the layer")
            if rep.index in spec.replacements:
                raise ValueError(f"original expert {rep.index} is itself replaced, so not in memory")


def redirect_routed(
    hidden: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    w: MoEWeights,
    spec: RedirectSpec,
) -> torch.Tensor:
    """Routed output of the redirect format for given selections: gates are those of the original router.

    Per token the gates that point to the same target are summed and the target runs once.
    """
    validate_redirect(spec, w)
    x = hidden.float()
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        gate_by_target: dict[tuple[str, int], torch.Tensor] = {}
        constant_part = torch.zeros(x.shape[1])
        for s in range(top_k_index.shape[1]):
            expert, gate = int(top_k_index[t, s]), top_k_weights[t, s].float()
            rep = spec.replacements.get(expert)
            if rep is None:
                target = ("original", expert)
            elif rep.kind == "zero":
                continue
            elif rep.kind == "const":
                constant_part = constant_part + gate * spec.constants[rep.index].float()  # type: ignore[index]
                continue
            else:
                target = (rep.kind, rep.index)  # type: ignore[assignment]
            gate_by_target[target] = gate_by_target.get(target, torch.zeros(())) + gate
        total = constant_part
        for (kind, i), gate in gate_by_target.items():
            gate_up, down = (
                (w.gate_up_proj[i], w.down_proj[i])
                if kind == "original"
                else (spec.extra_gate_up[i], spec.extra_down[i])  # type: ignore[index]
            )
            total = total + gate * expert_forward(x[t : t + 1], gate_up, down, w.act_fn, w.gated)[0]
        out[t] = total
    return out


@dataclass(frozen=True)
class RedirectReference:
    """Forward of one block in redirect format."""

    top_k_index: torch.Tensor  # (T, k) over all original rows
    top_k_weights: torch.Tensor  # (T, k) gates of the original router
    routed: torch.Tensor  # (T, H)
    shared: torch.Tensor  # (T, H)
    output: torch.Tensor  # (T, H)


def redirect_reference(hidden: torch.Tensor, w: MoEWeights, spec: RedirectSpec) -> RedirectReference:
    """Original router and top-k over all rows, removed experts answered by their replacement."""
    x = hidden.float()
    index, gates = select_top_k(router_probabilities(x, w.router), w.top_k)
    routed = redirect_routed(x, index, gates, w, spec)
    shared = shared_expert_output(x, w)
    return RedirectReference(index, gates, routed, shared, routed + shared)
