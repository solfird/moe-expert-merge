"""The tensors of one MoE block, in the layout of the vendor's stacked-expert module."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

ACTIVATIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "silu": F.silu,
    "gelu_tanh": lambda x: F.gelu(x, approximate="tanh"),  # Gemma 4 (A0.32): `gelu_pytorch_tanh`, mlx `gelu_approx`
    "relu2": lambda x: F.relu(x).square(),  # Nemotron (A0.36): `mlx.nn.relu2`, max(0, x) squared
}


@dataclass(frozen=True)
class MoEWeights:
    """Router, stacked experts, shared expert and its gate of one MoE block.

    Shapes, E experts, hidden size H, expert width I, shared width S:
    `router` (E, H); `gate_up_proj` (E, 2*I, H), first I rows gate and last I rows up;
    `down_proj` (E, H, I); `shared_gate_proj` and `shared_up_proj` (S, H); `shared_down_proj` (H, S);
    `shared_expert_gate` (1, H).

    `gated` is False for an expert with two matrices and no gate projection (Nemotron, A0.36): then `gate_up_proj`
    holds the first matrix, `fc1` (E, I, H), and `down_proj` the second, `fc2` (E, H, I); the hidden units of an expert
    are the I rows of `fc1` and the I columns of `fc2`, and the expert is `fc2 act(fc1 x)`.
    """

    router: torch.Tensor
    gate_up_proj: torch.Tensor
    down_proj: torch.Tensor
    shared_gate_proj: torch.Tensor
    shared_up_proj: torch.Tensor
    shared_down_proj: torch.Tensor
    shared_expert_gate: torch.Tensor
    top_k: int
    act: str = "silu"
    gated: bool = True

    @property
    def num_experts(self) -> int:
        return self.router.shape[0]

    @property
    def act_fn(self) -> Callable[[torch.Tensor], torch.Tensor]:
        return ACTIVATIONS[self.act]
