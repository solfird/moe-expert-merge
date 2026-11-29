# Facts sheet, mlx-community/gemma-4-26b-a4b-it-4bit (A0.28)

Written before any number of A0.28 is computed. Values come from `config.json` and the headers of the safetensors files; every rule comes from the mlx-lm model code named below, at the file and line given. Line numbers are found by the tool from the text it quotes.

- Snapshot revision: `0d77464eeb233a2da68ebf9d7dc4edaac7db956d`.
- `config.json` SHA-256: `419e13a27ec359654c1ce7dd06d1a87149fd07d0c8af9f770494185e62e1b2ba`.
- Weight files: `model-00001-of-00003.safetensors` 5,320,218,487 bytes, `model-00002-of-00003.safetensors` 5,363,328,422 bytes, `model-00003-of-00003.safetensors` 4,657,658,867 bytes.
- mlx-lm 0.32.2 (the code cited), mlx 0.32.4; model code in `mlx_lm/models/`.

## Number of MoE layers

- 30 of 30 decoder layers (layers 0 to 29); `enable_moe_block` is True in `config.json`. Every layer has the MoE branch and the dense branch below.
- Code: `mlx_lm/models/gemma4_text.py:301`: `self.enable_moe = config.enable_moe_block`
- Code: `mlx_lm/models/gemma4_text.py:303-304`: `self.router = Router(config) / self.experts = Experts(config)`

## Experts per layer

- 128 routed experts (`num_experts` in `config.json`); the router has one row per expert.
- Code: `mlx_lm/models/gemma4_text.py:124`: `self.proj = nn.Linear(config.hidden_size, config.num_experts, bias=False)`
- Code: `mlx_lm/models/gemma4_text.py:164`: `num_experts=config.num_experts,`

## Experts selected per token

- 8 (`top_k_experts` in `config.json`).
- Code: `mlx_lm/models/gemma4_text.py:135`: `expert_scores, kth=-self.config.top_k_experts, axis=-1`

## Shared or always-on experts

- No shared expert inside the MoE block. Each layer runs a dense MLP in parallel with the MoE branch, on every token: `mlp.gate_proj`, `mlp.up_proj` of width 2112 and `mlp.down_proj` (`intermediate_size` 2112, 4 bits, group 64). The two branches are added after their own normalizations: `h = h1 + h2`.
- Code: `mlx_lm/models/gemma4_text.py:356-365`: `h1 = self.pre_feedforward_layernorm(h) / h1 = self.mlp(h1) / h1 = self.post_feedforward_layernorm_1(h1) / top_k_indices, top_k_weights = self.router(h) / h2 = self.pre_feedforward_layernorm_2(h) / h2 = self.experts(h2...`
- Code: `mlx_lm/models/gemma4_text.py:114`: `return self.down_proj(geglu(self.gate_proj(x), self.up_proj(x)))`

## Tensors of one expert

- Three matrices, stacked over the 128 experts and stored apart in MLX: `experts.switch_glu.gate_proj` (128, 704, 352) and `up_proj` (128, 704, 352) (packed uint32, (128, 704, 44) scales: 2816 inputs, 704 outputs) and `down_proj` (128, 2816, 88) (704 inputs, 2816 outputs), 4 bits, group 64. Expert `e` is `down_proj[e](gelu_approx(gate_proj[e](x)) * up_proj[e](x))`, `gelu_approx` being the tanh form (`hidden_activation` `gelu_pytorch_tanh`). The vendor checkpoint stores `gate_up_proj` (E, 2 x 704, 2816): the first 704 rows are the gate, the last 704 rows the up projection.
- Code: `mlx_lm/models/gemma4_text.py:161-166`: `self.switch_glu = SwitchGLU( / input_dims=config.hidden_size, / hidden_dims=config.moe_intermediate_size, / num_experts=config.num_experts, / activation=GeGLU(), / bias=False,`
- Code: `mlx_lm/models/switch_layers.py:193-195`: `self.gate_proj = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias) / self.up_proj = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias) / self.down_proj = SwitchLinear(hidden_dims, input_dims, nu...`
- Code: `mlx_lm/models/switch_layers.py:209-212`: `x_up = self.up_proj(x, idx, sorted_indices=do_sort) / x_gate = self.gate_proj(x, idx, sorted_indices=do_sort) / x = self.down_proj( / self.activation(x_up, x_gate),`
- Code: `mlx_lm/models/gemma4_text.py:96`: `return nn.gelu_approx(gate) * x`
- Code: `mlx_lm/models/gemma4_text.py:640-644`: `if k.endswith(".experts.gate_up_proj"): / base = k.removesuffix(".gate_up_proj") / gate, up = map(mx.contiguous, mx.split(v, 2, axis=-2)) / sanitized[f"{base}.switch_glu.gate_proj.weight"] = gate / sanitized[f"{base}....`

## Gate rule

- `x = rms_norm(h, scale * hidden_size^-0.5, eps)`; `scores = proj(x)` (one raw score per expert); the top-8 of the raw scores; the gates are the softmax over the 8 selected scores times `per_expert_scale` of each selected expert. `per_expert_scale` multiplies the gate after the selection; it does not enter the ranking.
- The gate ranks a score per expert and has no selection bias. Router precision: `router.proj` 8 bits, group 64 (per-module entry of `config.json`); `router.scale`, `router.per_expert_scale` and the norm weights are stored in bf16.
- Code: `mlx_lm/models/gemma4_text.py:130-145`: `x = mx.fast.rms_norm(x, self.scale * self._root_size, self.eps) / expert_scores = self.proj(x) / top_k_indices = mx.argpartition( / expert_scores, kth=-self.config.top_k_experts, axis=-1 / ) / top_k_indices = mx.stop_...`

## Input of the router and input of the experts

- Different. The router reads `h`, the residual that leaves the attention. The experts read `pre_feedforward_layernorm_2(h)`. The probe of the calibration pass stores `h`; the experts' input is computed from it with the norm weight of the layer.
- Code: `mlx_lm/models/gemma4_text.py:360-363`: `top_k_indices, top_k_weights = self.router(h) / h2 = self.pre_feedforward_layernorm_2(h) / h2 = self.experts(h2, top_k_indices, top_k_weights) / h2 = self.post_feedforward_layernorm_2(h2)`

## Calibration prompt

- The chat template of the snapshot, one user turn, no system prompt, `enable_thinking` false (`soup_eval.prompts.CHAT_OPTIONS`, as for Qwen): with thinking off the template ends the generation prompt with an empty thought channel.
- The message 'What is 2 + 2?' renders as `'<bos><|turn>user\nWhat is 2 + 2?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>'` and encodes, with the special tokens of the text kept and none added, to 21 ids (first id 2).
- Generation stops before any of the ids [1, 50, 106] ('<eos>', '<|tool_response>', '<turn|>'): the union of the tokenizer's ids and the `eos_token_id` of `config.json`.
- Code: `chat_template.jinja:359-360`: `{%- if not enable_thinking | default(false) -%} / {{- '<|channel>thought\n<channel|>' -}}`

## Does an A0.28 measure not fit?

- Tier 1 and Tier 2 (a), (b): fit (a set of parallel experts in every layer, a three-matrix gated expert, the experts' output has the hidden size). Tier 2 (c): fits, because the gate ranks a score per expert and has no bias; the new row of a soup is built from the rows of `router.proj` by the rule of A0.3, and the selection share is read from the ranking score. The gate of a new row is not computed (`per_expert_scale` of a new expert is not defined by A0.28), so (c) reports selection shares only.
