"""The facts sheet of A0.28, one per model: structure and gate rule, each fact with the file and line of the model code
that states it, written before any number of the amendment is computed.

A citation is resolved against the files of the installed mlx-lm (`mlx_lm/models/<file>.py`) or of the snapshot
(`chat_template.jinja`): it names a snippet that must appear on a line, and the sheet prints the line number and the
text found there. A snippet that is not found stops the sheet with the file and the snippet: a line number is never
typed by hand, so it cannot go stale or be wrong.

The values (numbers of layers, experts, shapes, widths) are read from `config.json` and from the headers of the
safetensors files (names, dtypes, shapes: no weight is read).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from expert_soup.models.base import Adapter, ModelError


@dataclass(frozen=True)
class Cite:
    """A span of lines of one file: the first line holds `start`, the last holds `end` (default: the first line)."""

    file: str  # "mlx_lm/models/gemma4_text.py" or "chat_template.jinja"
    start: str
    end: str | None = None
    after: str | None = None  # the search starts at the first line that holds this snippet


def mlx_lm_file(name: str) -> Path:
    """The installed mlx-lm source file `mlx_lm/models/<name>`."""
    import mlx_lm

    return Path(mlx_lm.__file__).parent / "models" / name


def resolve(cite: Cite, snapshot: Path) -> tuple[str, int, int, list[str]]:
    """(label, first line, last line, the lines) of a citation; `ModelError` when a snippet is not found."""
    path = snapshot / cite.file if cite.file == "chat_template.jinja" else mlx_lm_file(Path(cite.file).name)
    if not path.is_file():
        raise ModelError(f"{path} not found: a citation points to it")
    lines = path.read_text().splitlines()
    begin = 0
    if cite.after is not None:
        found = next((i for i, text in enumerate(lines) if cite.after in text), None)
        if found is None:
            raise ModelError(f"{path}: the anchor {cite.after!r} of a citation is not in the file")
        begin = found
    first = next((i for i in range(begin, len(lines)) if cite.start in lines[i]), None)
    if first is None:
        raise ModelError(f"{path}: the snippet {cite.start!r} is not in the file")
    last = first
    if cite.end is not None:
        found_last = next((i for i in range(first, len(lines)) if cite.end in lines[i]), None)
        if found_last is None:
            raise ModelError(f"{path}: the snippet {cite.end!r} is not in the file after line {first + 1}")
        last = found_last
    label = cite.file if cite.file == "chat_template.jinja" else f"mlx_lm/models/{Path(cite.file).name}"
    return label, first + 1, last + 1, lines[first : last + 1]


def safetensors_header(path: Path) -> dict[str, Any]:
    """The JSON header of a safetensors file: tensor names, dtypes and shapes. No tensor data is read."""
    with open(path, "rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        return json.loads(handle.read(size))


def tensor_info(adapter: Adapter, name: str) -> tuple[str, tuple[int, ...]]:
    """(dtype tag, shape) of a tensor of the folder from the header of its shard."""
    folder = adapter.folder
    if not folder.has(name):
        raise ModelError(f"{folder.folder}: tensor {name} is not in the index")
    entry = safetensors_header(folder._where[name])[name]
    return entry["dtype"], tuple(entry["shape"])


def _cite_lines(cites: list[Cite], snapshot: Path) -> list[str]:
    out = []
    for cite in cites:
        label, first, last, text = resolve(cite, snapshot)
        where = f"{label}:{first}" if first == last else f"{label}:{first}-{last}"
        quoted = " / ".join(t.strip() for t in text if t.strip())
        out.append(f"`{where}`: `{quoted}`" if len(quoted) <= 220 else f"`{where}`: `{quoted[:217]}...`")
    return out


def _bits(adapter: Adapter, prefix: str) -> str:
    """'4 bits' or '8 bits' of a quantized module, 'not quantized' for a tensor stored with no scales."""
    if not adapter.folder.has(f"{prefix}.scales"):
        return "not quantized"
    bits, group = adapter.folder.quantization(prefix)
    return f"{bits} bits, group {group}"


def prompt_statements(adapter: Adapter) -> list[str]:
    """How the chat template of the snapshot renders a one-line user turn with the harness options, and the ids that end
    a generation (`eos_ids_of`): read with the tokenizer files of the snapshot, no weight is loaded."""
    from mlx_lm.utils import load_config, load_tokenizer

    from expert_soup.mlx_taps import eos_ids_of
    from soup_eval.prompts import CHAT_OPTIONS, chat_prompt_ids

    folder = adapter.folder.folder
    config = load_config(folder)
    tokenizer = load_tokenizer(folder, eos_token_ids=config.get("eos_token_id"))
    message = "What is 2 + 2?"
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": message}], **CHAT_OPTIONS, tokenize=False)
    ids = chat_prompt_ids(tokenizer, message)
    eos = sorted(eos_ids_of(tokenizer, config))
    return [
        f"The message {message!r} renders as `{rendered!r}` and encodes, with the special tokens of the text kept and "
        f"none added, to {len(ids)} ids (first id {ids[0]}).",
        f"Generation stops before any of the ids {eos} ({', '.join(repr(tokenizer.decode([i])) for i in eos)}): the "
        "union of the tokenizer's ids and the `eos_token_id` of `config.json`.",
    ]


def gemma4_facts(adapter: Adapter) -> list[tuple[str, list[str], list[Cite]]]:
    c = adapter.text  # type: ignore[attr-defined]
    layer = adapter.layers[0]
    p = f"language_model.model.layers.{layer}."
    shapes = {
        n: tensor_info(adapter, p + f"experts.switch_glu.{n}.weight")[1] for n in ("gate_proj", "up_proj", "down_proj")
    }
    quant_shapes = {n: tensor_info(adapter, p + f"experts.switch_glu.{n}.scales")[1] for n in shapes}
    width, hidden = c["moe_intermediate_size"], c["hidden_size"]
    dense = tensor_info(adapter, p + "mlp.gate_proj.scales")[1]
    return [
        (
            "Number of MoE layers",
            [
                f"{len(adapter.layers)} of {c['num_hidden_layers']} decoder layers (layers "
                f"{adapter.layers[0]} to {adapter.layers[-1]}); `enable_moe_block` is {c['enable_moe_block']} in "
                "`config.json`. Every layer has the MoE branch and the dense branch below."
            ],
            [
                Cite(
                    "mlx_lm/models/gemma4_text.py",
                    "self.enable_moe = config.enable_moe_block",
                    after="class DecoderLayer",
                ),
                Cite("mlx_lm/models/gemma4_text.py", "self.router = Router(config)", "self.experts = Experts(config)"),
            ],
        ),
        (
            "Experts per layer",
            [
                f"{adapter.num_experts} routed experts (`num_experts` in `config.json`); the router has one row per "
                "expert."
            ],
            [
                Cite("mlx_lm/models/gemma4_text.py", "self.proj = nn.Linear(config.hidden_size, config.num_experts"),
                Cite("mlx_lm/models/gemma4_text.py", "num_experts=config.num_experts", after="class Experts"),
            ],
        ),
        (
            "Experts selected per token",
            [f"{adapter.top_k} (`top_k_experts` in `config.json`)."],
            [
                Cite(
                    "mlx_lm/models/gemma4_text.py",
                    "expert_scores, kth=-self.config.top_k_experts",
                    after="class Router",
                )
            ],
        ),
        (
            "Shared or always-on experts",
            [
                "No shared expert inside the MoE block. Each layer runs a dense MLP in parallel with the MoE branch, "
                f"on every token: `mlp.gate_proj`, `mlp.up_proj` of width {dense[0]} and `mlp.down_proj` "
                f"(`intermediate_size` {c['intermediate_size']}, {_bits(adapter, p + 'mlp.gate_proj')}). The two "
                "branches are added after their own normalizations: `h = h1 + h2`."
            ],
            [
                Cite("mlx_lm/models/gemma4_text.py", "h1 = self.pre_feedforward_layernorm(h)", "h = h1 + h2"),
                Cite(
                    "mlx_lm/models/gemma4_text.py", "return self.down_proj(geglu(self.gate_proj(x), self.up_proj(x)))"
                ),
            ],
        ),
        (
            "Tensors of one expert",
            [
                f"Three matrices, stacked over the {adapter.num_experts} experts and stored apart in MLX: "
                f"`experts.switch_glu.gate_proj` {shapes['gate_proj']} and `up_proj` {shapes['up_proj']} (packed "
                f"uint32, {quant_shapes['gate_proj']} scales: {hidden} inputs, {width} outputs) and `down_proj` "
                f"{shapes['down_proj']} ({width} inputs, {hidden} outputs), "
                f"{_bits(adapter, p + 'experts.switch_glu.gate_proj')}. Expert `e` is `down_proj[e](gelu_approx("
                f"gate_proj[e](x)) * up_proj[e](x))`, `gelu_approx` being the tanh form (`hidden_activation` "
                f"`{c['hidden_activation']}`). The vendor checkpoint stores `gate_up_proj` (E, 2 x {width}, "
                f"{hidden}): the first {width} rows are the gate, the last {width} rows the up projection."
            ],
            [
                Cite(
                    "mlx_lm/models/gemma4_text.py", "self.switch_glu = SwitchGLU(", "bias=False,", after="class Experts"
                ),
                Cite(
                    "mlx_lm/models/switch_layers.py",
                    "self.gate_proj = SwitchLinear(",
                    "self.down_proj = SwitchLinear(",
                    after="class SwitchGLU",
                ),
                Cite(
                    "mlx_lm/models/switch_layers.py",
                    "x_up = self.up_proj(",
                    "self.activation(x_up, x_gate)",
                    after="class SwitchGLU",
                ),
                Cite("mlx_lm/models/gemma4_text.py", "return nn.gelu_approx(gate) * x"),
                Cite(
                    "mlx_lm/models/gemma4_text.py",
                    'if k.endswith(".experts.gate_up_proj"):',
                    'sanitized[f"{base}.switch_glu.up_proj.weight"] = up',
                ),
            ],
        ),
        (
            "Gate rule",
            [
                "`x = rms_norm(h, scale * hidden_size^-0.5, eps)`; `scores = proj(x)` (one raw score per expert); the "
                f"top-{adapter.top_k} of the raw scores; the gates are the softmax over the {adapter.top_k} selected "
                "scores times `per_expert_scale` of each selected expert. `per_expert_scale` multiplies the gate "
                "after the selection; it does not enter the ranking.",
                f"The gate ranks a score per expert and has no selection bias. Router precision: `router.proj` "
                f"{_bits(adapter, p + 'router.proj')} (per-module entry of `config.json`); `router.scale`, "
                "`router.per_expert_scale` and the norm weights are stored in bf16.",
            ],
            [
                Cite(
                    "mlx_lm/models/gemma4_text.py",
                    "x = mx.fast.rms_norm(x, self.scale * self._root_size, self.eps)",
                    "return top_k_indices, top_k_weights",
                )
            ],
        ),
        (
            "Input of the router and input of the experts",
            [
                "Different. The router reads `h`, the residual that leaves the attention. The experts read "
                "`pre_feedforward_layernorm_2(h)`. The probe of the calibration pass stores `h`; the experts' input is "
                "computed from it with the norm weight of the layer."
            ],
            [
                Cite(
                    "mlx_lm/models/gemma4_text.py",
                    "top_k_indices, top_k_weights = self.router(h)",
                    "h2 = self.post_feedforward_layernorm_2(h2)",
                )
            ],
        ),
        (
            "Calibration prompt",
            [
                "The chat template of the snapshot, one user turn, no system prompt, `enable_thinking` false "
                "(`soup_eval.prompts.CHAT_OPTIONS`, as for Qwen): with thinking off the template ends the "
                "generation prompt with an empty thought channel.",
                *prompt_statements(adapter),
            ],
            [Cite("chat_template.jinja", "if not enable_thinking | default(false)", "<channel|>")],
        ),
        (
            "Does an A0.28 measure not fit?",
            [
                "Tier 1 and Tier 2 (a), (b): fit (a set of parallel experts in every layer, a three-matrix gated "
                "expert, the experts' output has the hidden size). Tier 2 (c): fits, because the gate ranks a score "
                "per expert and "
                "has no bias; the new row of a soup is built from the rows of `router.proj` by the rule of A0.3, and "
                "the selection share is read from the ranking score. The gate of a new row is not computed "
                "(`per_expert_scale` of a new expert is not defined by A0.28), so (c) reports selection shares only."
            ],
            [],
        ),
    ]


def nemotron_facts(adapter: Adapter) -> list[tuple[str, list[str], list[Cite]]]:
    c = adapter.config  # type: ignore[attr-defined]
    layer = adapter.layers[0]
    p = f"backbone.layers.{layer}.mixer."
    fc1 = tensor_info(adapter, p + "switch_mlp.fc1.weight")[1]
    fc2 = tensor_info(adapter, p + "switch_mlp.fc2.weight")[1]
    fc1_scales = tensor_info(adapter, p + "switch_mlp.fc1.scales")[1]
    gate_dtype, gate_shape = tensor_info(adapter, p + "gate.weight")
    bias_dtype, bias_shape = tensor_info(adapter, p + "gate.e_score_correction_bias")
    up = tensor_info(adapter, p + "shared_experts.up_proj.scales")[1]
    kinds = c["layers_block_type"]
    counts = {k: kinds.count(k) for k in dict.fromkeys(kinds)}
    return [
        (
            "Number of MoE layers",
            [
                f"{len(adapter.layers)} of {c['num_hidden_layers']} layers (layers {list(adapter.layers)}); the other "
                f"layers are {', '.join(f'{n} {k}' for k, n in counts.items() if k != 'moe')} blocks "
                "(`layers_block_type` in `config.json`). A `moe` entry becomes the block type `E`, whose mixer is "
                "`NemotronHMoE`."
            ],
            [
                Cite("mlx_lm/models/nemotron_h.py", '"moe": "E",'),
                Cite("mlx_lm/models/nemotron_h.py", 'elif self.block_type == "E":', "self.mixer = NemotronHMoE(args)"),
            ],
        ),
        (
            "Experts per layer",
            [
                f"{adapter.num_experts} routed experts (`n_routed_experts` in `config.json`); the gate has one row per "
                "expert."
            ],
            [
                Cite("mlx_lm/models/nemotron_h.py", "self.n_routed_experts = config.n_routed_experts"),
                Cite("mlx_lm/models/nemotron_h.py", "self.switch_mlp = SwitchMLP(", ")", after="class NemotronHMoE"),
            ],
        ),
        (
            "Experts selected per token",
            [f"{adapter.top_k} (`num_experts_per_tok` in `config.json`)."],
            [
                Cite("mlx_lm/models/nemotron_h.py", "self.top_k = config.num_experts_per_tok"),
                Cite("mlx_lm/models/nemotron_h.py", "inds = mx.argpartition(-scores, kth=k - 1, axis=-1)[..., :k]"),
            ],
        ),
        (
            "Shared or always-on experts",
            [
                f"{c['n_shared_experts']} shared expert in every MoE layer: a two-matrix MLP `shared_experts.up_proj` "
                f"(width {c['moe_shared_expert_intermediate_size']}, {_bits(adapter, p + 'shared_experts.up_proj')}) "
                f"and `shared_experts.down_proj`, `down(relu2(up(x)))`, added to the routed sum for every token "
                f"(`moe_shared_expert_intermediate_size` {c['moe_shared_expert_intermediate_size']}, scales {up})."
            ],
            [
                Cite(
                    "mlx_lm/models/nemotron_h.py",
                    "if config.n_shared_experts is not None:",
                    "intermediate_size=intermediate_size",
                    after="class NemotronHMoE",
                ),
                Cite("mlx_lm/models/nemotron_h.py", "y = y + self.shared_experts(residuals)"),
                Cite("mlx_lm/models/nemotron_h.py", "return self.down_proj(nn.relu2(self.up_proj(x)))"),
            ],
        ),
        (
            "Tensors of one expert",
            [
                f"Two matrices, stacked over the {adapter.num_experts} experts: `switch_mlp.fc1` {fc1} (packed "
                f"uint32, {fc1_scales} scales: {c['hidden_size']} inputs, {c['moe_intermediate_size']} outputs, "
                f"{_bits(adapter, p + 'switch_mlp.fc1')}) and `switch_mlp.fc2` {fc2} "
                f"({c['moe_intermediate_size']} inputs, {c['hidden_size']} outputs). There is no gate projection: "
                f"expert `e` is `fc2[e](relu2(fc1[e](x)))`, `relu2(x) = max(0, x)^2` (`mlp_hidden_act` "
                f"`{c['mlp_hidden_act']}`). `moe_latent_size` is {c['moe_latent_size']}: the experts read the hidden "
                "state itself."
            ],
            [
                Cite(
                    "mlx_lm/models/switch_layers.py",
                    "self.fc1 = SwitchLinear(",
                    "self.fc2 = SwitchLinear(",
                    after="class SwitchMLP",
                ),
                Cite(
                    "mlx_lm/models/switch_layers.py",
                    "x = self.fc1(x, idx",
                    "x = self.fc2(x, idx",
                    after="class SwitchMLP",
                ),
                Cite("mlx_lm/models/nemotron_h.py", "activation=nn.ReLU2(),"),
            ],
        ),
        (
            "Gate rule",
            [
                "`scores = sigmoid(x W^T)` in float32; the ranking value is `scores + e_score_correction_bias`; the "
                f"top-{adapter.top_k} of the ranking value; the gates are the plain `scores` of the selected experts, "
                f"divided by their sum plus 1e-20 (`norm_topk_prob` is {c['norm_topk_prob']}), times "
                f"`routed_scaling_factor` ({c['routed_scaling_factor']}). The group-limited branch runs only when "
                f"`n_group` > 1; `n_group` is {c['n_group']}, so it does not run.",
                f"The gate ranks a score per expert, with a bias per expert that ranks and does not gate. Gate "
                f"precision: `gate.weight` {gate_dtype} {gate_shape} not quantized, "
                f"`gate.e_score_correction_bias` {bias_dtype} {bias_shape}.",
            ],
            [
                Cite(
                    "mlx_lm/models/nemotron_h.py",
                    "orig_scores = scores = mx.sigmoid(",
                    "scores = scores * routed_scaling_factor",
                ),
                Cite("mlx_lm/models/nemotron_h.py", "if n_group > 1:", "scores = mx.flatten(scores, -2, -1)"),
                Cite("mlx_lm/models/nemotron_h.py", "return group_expert_select(", ")", after="class MoEGate"),
            ],
        ),
        (
            "Input of the router and input of the experts",
            [
                "The same. The block applies its own RMS norm to the residual, and the gate, the routed experts and "
                "the shared expert all read that normalized state (`mixer(hidden_states)`). The probe stores it."
            ],
            [
                Cite(
                    "mlx_lm/models/nemotron_h.py",
                    "hidden_states = self.norm(x)",
                    "return x + hidden_states",
                    after="class NemotronHBlock",
                ),
                Cite("mlx_lm/models/nemotron_h.py", "inds, scores = self.gate(x)", "y = self.switch_mlp(x, inds)"),
            ],
        ),
        (
            "Calibration prompt",
            [
                "The chat template of the snapshot, one user turn, no system prompt, `enable_thinking` false "
                "(`soup_eval.prompts.CHAT_OPTIONS`, as for Qwen): with thinking off the template ends the "
                "generation prompt with an empty `<think></think>`. The template adds an empty system turn when none "
                "is given.",
                *prompt_statements(adapter),
            ],
            [Cite("chat_template.jinja", "{%- if enable_thinking %}", "<think></think>'")],
        ),
        (
            "Does an A0.28 measure not fit?",
            [
                "Tier 1 and Tier 2 (a), (b): fit (a set of parallel experts in every layer, a two-matrix expert whose "
                "output has the hidden size). Tier 1 columns are `fc1`, `fc2` and both (the Qwen columns `gate_up` "
                "and `down`; Nemotron has no gate projection to add to the up projection). Tier 2 (c): fits, "
                "because the gate ranks a score per expert; the new bias of a soup is the mean of its members' "
                "`e_score_correction_bias` with the weights of the new row (A0.28)."
            ],
            [],
        ),
    ]


FACTS = {"gemma4": gemma4_facts, "nemotron": nemotron_facts}


def render_facts(adapter: Adapter, hf_repo: str) -> str:
    """The facts sheet as Markdown. Raises `ModelError` when a citation does not resolve."""
    if adapter.name not in FACTS:
        raise ModelError(f"no facts sheet for {adapter.name!r}")
    snapshot = adapter.folder.folder
    identity = adapter.folder.identity()
    sheet = FACTS[adapter.name](adapter)
    import mlx_lm

    out = [
        f"# Facts sheet, {hf_repo} (A0.28)",
        "",
        "Written before any number of A0.28 is computed. Values come from `config.json` and the headers of the "
        "safetensors files; every rule comes from the mlx-lm model code named below, at the file and line given. Line "
        "numbers are found by the tool from the text it quotes.",
        "",
        f"- Snapshot revision: `{identity['revision']}`.",
        f"- `config.json` SHA-256: `{identity['config_sha256']}`.",
        f"- Weight files: {', '.join(f'`{n}` {s:,} bytes' for n, s in identity['files'].items())}.",
        f"- mlx-lm {_version('mlx-lm')} (the code cited), mlx {_version('mlx')}; model code in "
        f"`{Path(mlx_lm.__file__).parent.name}/models/`.",
        "",
    ]
    for title, statements, cites in sheet:
        out += [f"## {title}", "", *[f"- {s}" for s in statements]]
        out += [f"- Code: {line}" for line in _cite_lines(cites, snapshot)]
        out.append("")
    return "\n".join(out)


def _version(package: str) -> str:
    from importlib import metadata

    return metadata.version(package)
