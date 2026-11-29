"""Options of the tiny fixture that the MLX side needs: dimensions that MLX can quantize, and a tokenizer folder."""

import torch
from transformers import AutoTokenizer

from expert_soup.tiny import make_tiny_model, save_tiny_tokenizer, tiny_config

GROUP_SIZE = 64  # the group size of the fixed MLX recipe


def test_default_config_is_unchanged_by_the_option():
    assert tiny_config() == tiny_config(quantizable=False)
    assert tiny_config().hidden_size == 16 and tiny_config().moe_intermediate_size == 8


def test_quantizable_config_keeps_the_i12_structure_and_widens_every_matrix():
    cfg = tiny_config(quantizable=True)
    assert cfg.num_hidden_layers == 2 and cfg.num_experts == 8 and cfg.num_experts_per_tok == 2
    assert cfg.layer_types == ["linear_attention", "full_attention"]
    assert cfg.hidden_size % GROUP_SIZE == 0
    assert cfg.moe_intermediate_size % GROUP_SIZE == 0
    assert cfg.shared_expert_intermediate_size % GROUP_SIZE == 0
    assert cfg.num_attention_heads * cfg.head_dim % GROUP_SIZE == 0
    assert cfg.linear_num_value_heads * cfg.linear_value_head_dim % GROUP_SIZE == 0


def test_every_matrix_of_the_quantizable_model_has_an_input_size_divisible_by_the_group_size():
    model = make_tiny_model(quantizable=True)
    bad = []
    for name, p in model.named_parameters():
        if p.ndim >= 2 and "conv1d" not in name and p.shape[-1] % GROUP_SIZE:
            bad.append((name, tuple(p.shape)))
    assert not bad, bad


def test_quantizable_model_is_deterministic_for_a_seed_and_runs():
    a, b = make_tiny_model(seed=3, quantizable=True), make_tiny_model(seed=3, quantizable=True)
    ids = torch.randint(0, 64, (1, 12), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.equal(a(ids).logits, b(ids).logits)
    assert a.config.num_experts == 8


def test_tiny_tokenizer_folder_loads_with_the_stock_tokenizer_class(tmp_path):
    save_tiny_tokenizer(tmp_path, vocab_size=64)
    tok = AutoTokenizer.from_pretrained(tmp_path)
    assert len(tok) == 64
    ids = tok("t5 t7 t9")["input_ids"]
    assert ids == [5, 7, 9]
    assert tok.eos_token_id == 1


def test_mrope_option_gives_the_rope_parameters_of_the_vendor_config():
    """The vendor model sets `mrope_interleaved` and a `mrope_section` that adds up to half the rotary size."""
    plain = tiny_config(quantizable=True)
    cfg = tiny_config(quantizable=True, mrope=True)
    params = cfg.rope_parameters
    assert params["mrope_interleaved"] is True
    rotary_half = int(cfg.head_dim * params["partial_rotary_factor"]) // 2
    assert sum(params["mrope_section"]) == rotary_half
    assert "mrope_section" not in plain.rope_parameters
    ids = torch.randint(0, 64, (1, 10), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert make_tiny_model(quantizable=True, mrope=True)(ids).logits.shape == (1, 10, 64)
