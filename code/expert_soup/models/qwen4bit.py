"""The dequantized 4-bit weights of Qwen3.5-35B-A3B (`models/full-4bit`), for the precision control of A0.28.

The folder is the MLX conversion of the study (A0.19): `language_model.model.layers.<n>.mlp.` holds `gate` (the router,
4 bits like every module of the fixed recipe, A0.14), `switch_mlp.{gate_proj,up_proj,down_proj}` (E stacked experts,
the gate and the up projection apart) and `shared_expert.*`, `shared_expert_gate`. This reader returns what the
feasibility tools of Level 0 and of A0.26 step 1 take, a `MoEWeights` in float32 with `gate_up_proj` = the gate rows
followed by the up rows of each expert (the vendor's layout, `mlx_side` docstring), from the dequantized values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from expert_soup.models.base import ModelError, QuantizedFolder
from expert_soup.weights import MoEWeights

PREFIX = "language_model.model.layers."


class Qwen4bitFolder:
    def __init__(self, folder: str | Path) -> None:
        self.folder = QuantizedFolder(folder)
        config = self.folder.config
        text: dict[str, Any] = config.get("text_config", config)
        try:
            self.num_experts = int(text["num_experts"])
            self.top_k = int(text["num_experts_per_tok"])
        except KeyError as error:
            raise ModelError(f"{self.folder.folder}/config.json: {error.args[0]!r} is missing") from error
        if text.get("hidden_act") != "silu":
            raise ModelError(
                f"{self.folder.folder}/config.json: hidden_act {text.get('hidden_act')!r}, only silu is known"
            )
        suffix = ".mlp.switch_mlp.gate_proj.weight"
        self.layers = tuple(
            sorted(
                int(name[len(PREFIX) :].split(".")[0])
                for name in self.folder.names()
                if name.startswith(PREFIX) and name.endswith(suffix)
            )
        )
        if not self.layers:
            raise ModelError(f"{self.folder.folder}: no MoE layer (no `{PREFIX}<n>{suffix}`)")

    def layer(self, layer: int) -> MoEWeights:
        """The seven tensors of one MoE block, dequantized, float32, one layer at a time (about 3.5 GB)."""
        if layer not in self.layers:
            raise ModelError(f"{self.folder.folder}: layer {layer} is not a MoE layer; they are {self.layers}")
        p, f = f"{PREFIX}{layer}.mlp.", self.folder
        gate = f.linear(p + "switch_mlp.gate_proj")
        up = f.linear(p + "switch_mlp.up_proj")
        gate_up = torch.cat([gate, up], dim=1)  # (E, 2I, H): the first I rows are the gate (vendor layout)
        del gate, up
        w = MoEWeights(
            router=f.linear(p + "gate"),
            gate_up_proj=gate_up,
            down_proj=f.linear(p + "switch_mlp.down_proj"),
            shared_gate_proj=f.linear(p + "shared_expert.gate_proj"),
            shared_up_proj=f.linear(p + "shared_expert.up_proj"),
            shared_down_proj=f.linear(p + "shared_expert.down_proj"),
            shared_expert_gate=f.linear(p + "shared_expert_gate"),
            top_k=self.top_k,
        )
        if w.router.shape[0] != self.num_experts or w.gate_up_proj.shape[0] != self.num_experts:
            raise ModelError(
                f"{f.folder}: layer {layer} holds {w.router.shape[0]} router rows and {w.gate_up_proj.shape[0]} "
                f"experts, the config says {self.num_experts}"
            )
        return w
