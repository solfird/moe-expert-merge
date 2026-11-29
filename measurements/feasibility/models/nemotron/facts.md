# Facts sheet, mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit (A0.28)

Written before any number of A0.28 is computed. Values come from `config.json` and the headers of the safetensors files; every rule comes from the mlx-lm model code named below, at the file and line given. Line numbers are found by the tool from the text it quotes.

- Snapshot revision: `55ac8c89261109b36c04371cd3f479a4594208c8`.
- `config.json` SHA-256: `2d4bdc543efd8ccd68fccbf1231b1d1216ab2a0482229ea5638d448127973b27`.
- Weight files: `model-00001-of-00004.safetensors` 5,118,631,442 bytes, `model-00002-of-00004.safetensors` 5,291,568,433 bytes, `model-00003-of-00004.safetensors` 5,291,568,429 bytes, `model-00004-of-00004.safetensors` 2,073,657,055 bytes.
- mlx-lm 0.32.2 (the code cited), mlx 0.32.4; model code in `mlx_lm/models/`.

## Number of MoE layers

- 23 of 52 layers (layers [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]); the other layers are 23 mamba, 6 attention blocks (`layers_block_type` in `config.json`). A `moe` entry becomes the block type `E`, whose mixer is `NemotronHMoE`.
- Code: `mlx_lm/models/nemotron_h.py:65`: `"moe": "E",`
- Code: `mlx_lm/models/nemotron_h.py:462-463`: `elif self.block_type == "E": / self.mixer = NemotronHMoE(args)`

## Experts per layer

- 128 routed experts (`n_routed_experts` in `config.json`); the gate has one row per expert.
- Code: `mlx_lm/models/nemotron_h.py:375`: `self.n_routed_experts = config.n_routed_experts`
- Code: `mlx_lm/models/nemotron_h.py:407-411`: `self.switch_mlp = SwitchMLP( / expert_input_dim, / config.moe_intermediate_size, / config.n_routed_experts, / activation=nn.ReLU2(),`

## Experts selected per token

- 6 (`num_experts_per_tok` in `config.json`).
- Code: `mlx_lm/models/nemotron_h.py:373`: `self.top_k = config.num_experts_per_tok`
- Code: `mlx_lm/models/nemotron_h.py:358`: `inds = mx.argpartition(-scores, kth=k - 1, axis=-1)[..., :k]`

## Shared or always-on experts

- 1 shared expert in every MoE layer: a two-matrix MLP `shared_experts.up_proj` (width 3712, 4 bits, group 64) and `shared_experts.down_proj`, `down(relu2(up(x)))`, added to the routed sum for every token (`moe_shared_expert_intermediate_size` 3712, scales (3712, 42)).
- Code: `mlx_lm/models/nemotron_h.py:415-418`: `if config.n_shared_experts is not None: / intermediate_size = config.moe_shared_expert_intermediate_size / self.shared_experts = NemotronHMLP( / config, intermediate_size=intermediate_size`
- Code: `mlx_lm/models/nemotron_h.py:444`: `y = y + self.shared_experts(residuals)`
- Code: `mlx_lm/models/nemotron_h.py:331`: `return self.down_proj(nn.relu2(self.up_proj(x)))`

## Tensors of one expert

- Two matrices, stacked over the 128 experts: `switch_mlp.fc1` (128, 1856, 336) (packed uint32, (128, 1856, 42) scales: 2688 inputs, 1856 outputs, 4 bits, group 64) and `switch_mlp.fc2` (128, 2688, 232) (1856 inputs, 2688 outputs). There is no gate projection: expert `e` is `fc2[e](relu2(fc1[e](x)))`, `relu2(x) = max(0, x)^2` (`mlp_hidden_act` `relu2`). `moe_latent_size` is None: the experts read the hidden state itself.
- Code: `mlx_lm/models/switch_layers.py:234-235`: `self.fc1 = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias) / self.fc2 = SwitchLinear(hidden_dims, input_dims, num_experts, bias=bias)`
- Code: `mlx_lm/models/switch_layers.py:249-251`: `x = self.fc1(x, idx, sorted_indices=do_sort) / x = self.activation(x) / x = self.fc2(x, idx, sorted_indices=do_sort)`
- Code: `mlx_lm/models/nemotron_h.py:411`: `activation=nn.ReLU2(),`

## Gate rule

- `scores = sigmoid(x W^T)` in float32; the ranking value is `scores + e_score_correction_bias`; the top-6 of the ranking value; the gates are the plain `scores` of the selected experts, divided by their sum plus 1e-20 (`norm_topk_prob` is True), times `routed_scaling_factor` (2.5). The group-limited branch runs only when `n_group` > 1; `n_group` is 1, so it does not run.
- The gate ranks a score per expert, with a bias per expert that ranks and does not gate. Gate precision: `gate.weight` BF16 (128, 2688) not quantized, `gate.e_score_correction_bias` F32 (128,).
- Code: `mlx_lm/models/nemotron_h.py:345-364`: `orig_scores = scores = mx.sigmoid(gates.astype(mx.float32)) / scores = scores + e_score_correction_bias / if n_group > 1: / scores = mx.unflatten(scores, axis=-1, shape=(n_group, -1)) / group_scores = mx.topk(scores, ...`
- Code: `mlx_lm/models/nemotron_h.py:347-355`: `if n_group > 1: / scores = mx.unflatten(scores, axis=-1, shape=(n_group, -1)) / group_scores = mx.topk(scores, 2, axis=-1).sum(axis=-1, keepdims=True) / k = n_group - topk_group / group_idx = mx.argpartition(group_sco...`
- Code: `mlx_lm/models/nemotron_h.py:383-391`: `return group_expert_select( / x @ self.weight.T, / self.e_score_correction_bias, / self.top_k, / self.n_group, / self.topk_group, / self.routed_scaling_factor, / self.norm_topk_prob, / )`

## Input of the router and input of the experts

- The same. The block applies its own RMS norm to the residual, and the gate, the routed experts and the shared expert all read that normalized state (`mixer(hidden_states)`). The probe stores it.
- Code: `mlx_lm/models/nemotron_h.py:471-477`: `hidden_states = self.norm(x) / if self.block_type == "M" or self.block_type == "*": / hidden_states = self.mixer(hidden_states, mask=mask, cache=cache) / else: / hidden_states = self.mixer(hidden_states) / return x + ...`
- Code: `mlx_lm/models/nemotron_h.py:432-437`: `inds, scores = self.gate(x) / if self.moe_latent_size is not None: / x = self.fc1_latent_proj(x) / y = self.switch_mlp(x, inds)`

## Calibration prompt

- The chat template of the snapshot, one user turn, no system prompt, `enable_thinking` false (`soup_eval.prompts.CHAT_OPTIONS`, as for Qwen): with thinking off the template ends the generation prompt with an empty `<think></think>`. The template adds an empty system turn when none is given.
- The message 'What is 2 + 2?' renders as `'<|im_start|>system\n<|im_end|>\n<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think></think>'` and encodes, with the special tokens of the text kept and none added, to 24 ids (first id 10).
- Generation stops before any of the ids [2, 11] ('</s>', '<|im_end|>'): the union of the tokenizer's ids and the `eos_token_id` of `config.json`.
- Code: `chat_template.jinja:185-188`: `{%- if enable_thinking %} / {{- '<|im_start|>assistant\n<think>\n' }} / {%- else %} / {{- '<|im_start|>assistant\n<think></think>' }}`

## Does an A0.28 measure not fit?

- Tier 1 and Tier 2 (a), (b): fit (a set of parallel experts in every layer, a two-matrix expert whose output has the hidden size). Tier 1 columns are `fc1`, `fc2` and both (the Qwen columns `gate_up` and `down`; Nemotron has no gate projection to add to the up projection). Tier 2 (c): fits, because the gate ranks a score per expert; the new bias of a soup is the mean of its members' `e_score_correction_bias` with the weights of the new row (A0.28).
