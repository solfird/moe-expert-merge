"""Conversion of a transformers checkpoint to an MLX folder with the one fixed MLX-LM recipe, in two variants."""

import json
from pathlib import Path

import numpy as np
import pytest
from mlx_support import save_checkpoint, tree_hashes

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
mlx_lm = pytest.importorskip("mlx_lm")

from expert_soup.mlx_side import (  # noqa: E402
    PUBLIC_QUANTIZATION,
    RECIPE_4BIT,
    RECIPE_FULL,
    ConversionError,
    ConvertRecipe,
    check_quantizable,
    convert_checkpoint,
    mlx_lm_config,
)

PREFIX = "language_model.model.layers.{}.mlp."
FP32 = ConvertRecipe(quantize=False, dtype="float32")


@pytest.fixture(scope="module")
def narrow_src(tmp_path_factory, tiny_model) -> Path:
    return save_checkpoint(tiny_model, tmp_path_factory.mktemp("narrow") / "hf")


@pytest.fixture(scope="module")
def wide_src(tmp_path_factory, wide_model) -> Path:
    return save_checkpoint(wide_model, tmp_path_factory.mktemp("wide") / "hf")


@pytest.fixture(scope="module")
def narrow_fp32(tmp_path_factory, narrow_src) -> Path:
    out = tmp_path_factory.mktemp("narrow_mlx") / "fp32"
    convert_checkpoint(narrow_src, out, FP32)
    return out


@pytest.fixture(scope="module")
def wide_q4(tmp_path_factory, wide_src) -> Path:
    out = tmp_path_factory.mktemp("wide_mlx") / "q4"
    convert_checkpoint(wide_src, out, RECIPE_4BIT)
    return out


def weights_of(folder: Path) -> dict:
    return mx.load(str(folder / "model.safetensors"))


# ---- the recipe -------------------------------------------------------------------------------------------


def test_the_two_variants_of_the_fixed_recipe():
    assert ConvertRecipe(quantize=False, dtype="bfloat16") == RECIPE_FULL
    assert ConvertRecipe(quantize=True, dtype="bfloat16", group_size=64, bits=4, mode="affine") == RECIPE_4BIT
    assert RECIPE_4BIT.router_bits is None


def test_the_4bit_settings_are_the_public_quantization_block_of_mlx_community():
    """Fetched with curl from huggingface.co/mlx-community/Qwen3.5-35B-A3B-4bit/raw/main/config.json: the
    `quantization` block has these three keys and no per-layer entry."""
    assert PUBLIC_QUANTIZATION == {"group_size": 64, "bits": 4, "mode": "affine"}
    assert (RECIPE_4BIT.group_size, RECIPE_4BIT.bits, RECIPE_4BIT.mode) == (64, 4, "affine")


@pytest.mark.parametrize(
    "kwargs",
    [{"dtype": "float64"}, {"group_size": 0}, {"bits": 3}, {"mode": "mxfp4"}, {"router_bits": 5}],
)
def test_a_recipe_outside_the_supported_settings_is_refused(kwargs):
    with pytest.raises(ValueError):
        ConvertRecipe(quantize=True, **kwargs)


# ---- the config that MLX-LM reads --------------------------------------------------------------------------


def test_a_flat_transformers_text_config_becomes_the_model_type_mlx_lm_knows():
    cfg = {"model_type": "qwen3_5_moe_text", "layer_types": ["linear_attention", "full_attention"], "x": 1}
    out = mlx_lm_config(cfg)
    assert out["model_type"] == "qwen3_5_moe"
    assert out["full_attention_interval"] == 2  # MLX-LM places the full-attention layers by this interval
    assert out["x"] == 1
    assert cfg["model_type"] == "qwen3_5_moe_text" and "full_attention_interval" not in cfg  # input untouched


def test_the_vendor_layout_config_passes_through_unchanged():
    types = (["linear_attention"] * 3 + ["full_attention"]) * 10
    cfg = {
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": {"model_type": "qwen3_5_moe_text", "layer_types": types, "full_attention_interval": 4},
    }
    assert mlx_lm_config(cfg) == cfg


@pytest.mark.parametrize(
    "cfg, message",
    [
        ({"model_type": "llama"}, "model_type"),
        ({"model_type": "qwen3_5_moe_text"}, "layer_types"),
        (
            {"model_type": "qwen3_5_moe_text", "layer_types": ["linear_attention"] * 4},
            "full_attention",
        ),
        (
            {"model_type": "qwen3_5_moe_text", "layer_types": ["linear_attention", "full_attention", "full_attention"]},
            "period",
        ),
        (
            {
                "model_type": "qwen3_5_moe_text",
                "layer_types": ["linear_attention", "full_attention"],
                "full_attention_interval": 4,
            },
            "interval",
        ),
    ],
)
def test_a_config_that_mlx_lm_would_read_wrongly_is_refused(cfg, message):
    with pytest.raises(ConversionError, match=message):
        mlx_lm_config(cfg)


# ---- unquantized variant ----------------------------------------------------------------------------------


def test_unquantized_conversion_writes_a_folder_that_stock_mlx_lm_loads(narrow_fp32):
    names = {p.name for p in narrow_fp32.iterdir()}
    assert {"model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"} <= names
    config = json.loads((narrow_fp32 / "config.json").read_text())
    assert config["model_type"] == "qwen3_5_moe" and config["full_attention_interval"] == 2
    assert "quantization" not in config
    model, tokenizer = mlx_lm.load(str(narrow_fp32))
    assert type(model).__module__ == "mlx_lm.models.qwen3_5_moe"
    assert tokenizer.eos_token_id == 1


def test_experts_are_stored_stacked_with_gate_and_up_split(narrow_fp32, tiny_model):
    """Report: transformers keeps `gate_up_proj` (E, 2I, H) and `down_proj` (E, H, I); MLX-LM splits the first into
    `switch_mlp.gate_proj` and `switch_mlp.up_proj` (E, I, H) and keeps `switch_mlp.down_proj` (E, H, I)."""
    w = weights_of(narrow_fp32)
    for layer in range(2):
        block = tiny_model.model.layers[layer].mlp.experts
        gate_up, down = block.gate_up_proj.detach().numpy(), block.down_proj.detach().numpy()
        p = PREFIX.format(layer) + "switch_mlp."
        assert w[p + "gate_proj.weight"].shape == (8, 8, 16)
        assert w[p + "up_proj.weight"].shape == (8, 8, 16)
        assert w[p + "down_proj.weight"].shape == (8, 16, 8)
        np.testing.assert_array_equal(np.array(w[p + "gate_proj.weight"]), gate_up[:, :8])
        np.testing.assert_array_equal(np.array(w[p + "up_proj.weight"]), gate_up[:, 8:])
        np.testing.assert_array_equal(np.array(w[p + "down_proj.weight"]), down)
        np.testing.assert_array_equal(
            np.array(w[PREFIX.format(layer) + "gate.weight"]), block_router(tiny_model, layer)
        )


def block_router(model, layer: int) -> np.ndarray:
    return model.model.layers[layer].mlp.gate.weight.detach().numpy()


def test_both_transformers_layouts_give_the_same_mlx_folder(tmp_path, tiny_model):
    """`save_pretrained` writes one tensor per expert by default; `save_original_format=False` writes the stacked
    tensors of the vendor checkpoint. The converter accepts both and the result is the same, byte for byte."""
    per_expert = save_checkpoint(tiny_model, tmp_path / "per_expert", original_format=True)
    stacked = save_checkpoint(tiny_model, tmp_path / "stacked", original_format=False)
    assert any(".experts.0.gate_proj" in k for k in safetensors_keys(per_expert))
    assert any(k.endswith(".experts.gate_up_proj") for k in safetensors_keys(stacked))
    convert_checkpoint(per_expert, tmp_path / "a", FP32)
    convert_checkpoint(stacked, tmp_path / "b", FP32)
    assert tree_hashes(tmp_path / "a") == tree_hashes(tmp_path / "b")


def safetensors_keys(folder: Path) -> list[str]:
    from safetensors import safe_open

    with safe_open(folder / "model.safetensors", "pt") as f:
        return list(f.keys())


def test_an_incomplete_per_expert_layout_is_refused(tmp_path, tiny_model):
    from safetensors.torch import load_file, save_file

    src = save_checkpoint(tiny_model, tmp_path / "src", original_format=True)
    tensors = load_file(src / "model.safetensors")
    del tensors["model.language_model.layers.0.mlp.experts.3.up_proj.weight"]
    save_file(tensors, src / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ConversionError, match="expert 3"):
        convert_checkpoint(src, tmp_path / "out", FP32)


def test_an_existing_destination_is_never_overwritten(tmp_path, narrow_src):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        convert_checkpoint(narrow_src, tmp_path / "out", FP32)
    assert (tmp_path / "out" / "keep.txt").read_text() == "keep"


def test_the_converter_leaves_no_work_folder_beside_the_result(tmp_path, narrow_src):
    out = tmp_path / "results" / "m"
    out.parent.mkdir()
    convert_checkpoint(narrow_src, out, FP32)
    assert [p.name for p in out.parent.iterdir()] == ["m"]


# ---- 4-bit variant: what MLX-LM stores and how it groups -----------------------------------------------------


def test_the_4bit_config_block_is_the_public_one_with_no_per_layer_entry(wide_q4):
    config = json.loads((wide_q4 / "config.json").read_text())
    assert config["quantization"] == PUBLIC_QUANTIZATION
    assert config["quantization_config"] == PUBLIC_QUANTIZATION


def test_the_4bit_layout_of_the_stacked_experts_and_of_the_router(wide_q4):
    w = weights_of(wide_q4)
    for layer in range(2):
        p = PREFIX.format(layer)
        for name in ("gate_proj", "up_proj", "down_proj"):
            weight, scales, biases = (w[f"{p}switch_mlp.{name}.{k}"] for k in ("weight", "scales", "biases"))
            assert weight.dtype == mx.uint32 and weight.shape == (8, 64, 64 * 4 // 32)  # 4 bits packed in uint32
            assert scales.shape == biases.shape == (8, 64, 1)  # one scale and one bias per row and 64 columns
            assert scales.dtype == biases.dtype == mx.bfloat16
        gate = w[p + "gate.weight"]  # the router, quantized like any linear layer (the public config has no override)
        assert gate.dtype == mx.uint32 and gate.shape == (8, 64 * 4 // 32)
        assert w[p + "gate.scales"].shape == (8, 1)
        assert w[p + "shared_expert_gate.weight"].shape == (1, 64 * 4 // 32)


def test_mx_quantize_groups_each_expert_each_row_and_each_64_columns_alone():
    """The fact behind invariant I7: quantization has no state across experts, rows or groups."""
    rng = np.random.default_rng(0)
    stack = mx.array(rng.standard_normal((4, 6, 256)).astype(np.float32)).astype(mx.bfloat16)
    q, s, b = mx.quantize(stack, group_size=64, bits=4)
    assert q.shape == (4, 6, 32) and s.shape == b.shape == (4, 6, 4)
    for e in range(4):  # an expert alone gives the packed form of its slice of the stack
        qe, se, be = mx.quantize(stack[e], group_size=64, bits=4)
        assert mx.array_equal(q[e], qe) and mx.array_equal(s[e], se) and mx.array_equal(b[e], be)
    for e, r in ((1, 2), (3, 5)):  # so does a row alone
        qr, sr, br = mx.quantize(stack[e, r : r + 1], group_size=64, bits=4)
        assert mx.array_equal(q[e, r : r + 1], qr) and mx.array_equal(s[e, r : r + 1], sr)
        assert mx.array_equal(b[e, r : r + 1], br)
    qg, sg, bg = mx.quantize(stack[2, :, 64:128], group_size=64, bits=4)  # and a group of 64 columns alone
    assert mx.array_equal(q[2, :, 8:16], qg) and mx.array_equal(s[2, :, 1:2], sg) and mx.array_equal(b[2, :, 1:2], bg)
    changed = stack.at[2].add(1.0)  # changing one expert leaves every other expert's packed form untouched
    q2, s2, b2 = mx.quantize(changed, group_size=64, bits=4)
    for e in (0, 1, 3):
        assert mx.array_equal(q[e], q2[e]) and mx.array_equal(s[e], s2[e]) and mx.array_equal(b[e], b2[e])
    assert not mx.array_equal(q[2], q2[2])


def test_4bit_values_are_the_quantization_of_the_bf16_weights(wide_q4, wide_model):
    w = weights_of(wide_q4)
    gate_up = wide_model.model.layers[1].mlp.experts.gate_up_proj.detach().numpy()
    expected = mx.quantize(mx.array(gate_up[:, :64]).astype(mx.bfloat16), group_size=64, bits=4)
    p = PREFIX.format(1) + "switch_mlp.gate_proj."
    assert mx.array_equal(w[p + "weight"], expected[0])
    assert mx.array_equal(w[p + "scales"], expected[1]) and mx.array_equal(w[p + "biases"], expected[2])


def test_the_router_bits_option_reproduces_the_model_class_default_of_mlx_lm(tmp_path, wide_src):
    """mlx-lm 0.32.2 quantizes `mlp.gate` and `shared_expert_gate` of this model class at 8 bits when it converts
    with its own default predicate. The public config has no such entry, so the fixed recipe leaves it off."""
    out = tmp_path / "q4r8"
    convert_checkpoint(wide_src, out, ConvertRecipe(quantize=True, router_bits=8))
    config = json.loads((out / "config.json").read_text())
    entry = config["quantization"]["language_model.model.layers.0.mlp.gate"]
    assert entry["bits"] == 8 and entry["group_size"] == 64
    assert config["quantization"]["bits"] == 4
    w = weights_of(out)
    assert w[PREFIX.format(0) + "gate.weight"].shape == (8, 64 * 8 // 32)
    assert w[PREFIX.format(0) + "switch_mlp.gate_proj.weight"].shape == (8, 64, 64 * 4 // 32)


def test_a_model_whose_moe_dimensions_cannot_be_quantized_is_refused_not_left_half_quantized(tmp_path, narrow_src):
    """MLX-LM skips a layer whose input size is not a multiple of the group size and says nothing."""
    with pytest.raises(ConversionError, match="multiple of 64"):
        convert_checkpoint(narrow_src, tmp_path / "out", RECIPE_4BIT)
    assert not (tmp_path / "out").exists()


# ---- bf16 storage and determinism --------------------------------------------------------------------------


def test_the_fixed_recipe_stores_the_unquantized_weights_in_bf16(tmp_path, narrow_src):
    out = tmp_path / "bf16"
    convert_checkpoint(narrow_src, out, RECIPE_FULL)
    w = weights_of(out)
    assert w[PREFIX.format(0) + "switch_mlp.down_proj.weight"].dtype == mx.bfloat16
    assert w["language_model.model.layers.0.linear_attn.A_log"].dtype == mx.float32  # kept in float32 by MLX-LM


@pytest.mark.parametrize("variant", ["fp32", "bf16", "4bit"])
def test_converting_the_same_checkpoint_twice_gives_identical_file_hashes(tmp_path, wide_src, variant):
    recipe = {"fp32": FP32, "bf16": RECIPE_FULL, "4bit": RECIPE_4BIT}[variant]
    convert_checkpoint(wide_src, tmp_path / "a", recipe)
    convert_checkpoint(wide_src, tmp_path / "b", recipe)
    first, second = tree_hashes(tmp_path / "a"), tree_hashes(tmp_path / "b")
    assert first.keys() == second.keys()
    assert first == second
    assert "model.safetensors" in first and "config.json" in first


# ---- the vendor layout: what Qwen/Qwen3.5-35B-A3B itself looks like -----------------------------------------------


def write_vendor_layout(model, path: Path) -> Path:
    """A folder in the layout of the vendor checkpoint: `qwen3_5_moe` config with a `text_config`, stacked experts under
    `model.language_model.`, plus the vision tower and the multi-token-prediction head that MLX-LM drops."""
    import torch
    from safetensors.torch import load_file, save_file

    save_checkpoint(model, path, original_format=False)
    tensors = {
        (f"model.language_model.{k[len('model.') :]}" if k.startswith("model.") else k): v
        for k, v in load_file(path / "model.safetensors").items()
    }
    tensors["model.visual.merger.linear_fc1.weight"] = torch.zeros(4, 4)
    tensors["mtp.fc.weight"] = torch.zeros(4, 4)
    tensors["mtp.layers.0.mlp.experts.0.gate_proj.weight"] = torch.zeros(4, 4)
    save_file(tensors, path / "model.safetensors", metadata={"format": "pt"})
    flat = json.loads((path / "config.json").read_text())
    text = {**flat, "model_type": "qwen3_5_moe_text", "full_attention_interval": 2}
    wrapper = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": text,
        "tie_word_embeddings": False,
    }
    (path / "config.json").write_text(json.dumps(wrapper, indent=2))
    return path


def test_a_vendor_layout_folder_goes_straight_to_mlx_lm_and_gives_the_same_model(tmp_path, tiny_model, monkeypatch):
    from expert_soup import mlx_side

    vendor = write_vendor_layout(tiny_model, tmp_path / "vendor")

    def not_called(*args, **kwargs):
        raise AssertionError("a vendor-layout folder needs no preparation")

    monkeypatch.setattr(mlx_side, "_prepare_source", not_called)
    convert_checkpoint(vendor, tmp_path / "from_vendor", FP32)
    monkeypatch.undo()
    convert_checkpoint(save_checkpoint(tiny_model, tmp_path / "hf"), tmp_path / "from_hf", FP32)
    a, b = weights_of(tmp_path / "from_vendor"), weights_of(tmp_path / "from_hf")
    assert a.keys() == b.keys()
    assert all(mx.array_equal(a[k], b[k]) for k in a)
    assert not any("mtp" in k or "visual" in k for k in a)
    ids = mx.array([[3, 9, 27, 1, 5, 7]])
    assert mx.array_equal(
        mlx_lm.load(str(tmp_path / "from_vendor"))[0](ids), mlx_lm.load(str(tmp_path / "from_hf"))[0](ids)
    )


def test_the_dimensions_of_the_real_model_can_be_quantized_with_the_fixed_recipe():
    """Qwen3.5-35B-A3B: hidden 2048, expert width 512, shared expert width 512 (config.json of the vendor repo)."""
    real = {"hidden_size": 2048, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512}
    check_quantizable({"model_type": "qwen3_5_moe", "text_config": real}, RECIPE_4BIT)
    for key in real:
        with pytest.raises(ConversionError, match=key):
            check_quantizable({**real, key: real[key] + 1}, RECIPE_4BIT)


def test_a_vendor_config_with_per_expert_tensors_is_stacked_too(tmp_path, tiny_model):
    """`save_pretrained` of the full multimodal class writes the vendor config together with one tensor per expert."""
    from safetensors.torch import load_file, save_file

    src = save_checkpoint(tiny_model, tmp_path / "src", original_format=True)
    flat = json.loads((src / "config.json").read_text())
    text = {**flat, "model_type": "qwen3_5_moe_text", "full_attention_interval": 2}
    wrapper = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": text,
    }
    (src / "config.json").write_text(json.dumps(wrapper))
    tensors = load_file(src / "model.safetensors")
    tensors["mtp.layers.0.mlp.experts.0.gate_proj.weight"] = tensors["lm_head.weight"][:4, :4].clone()
    save_file(tensors, src / "model.safetensors", metadata={"format": "pt"})
    convert_checkpoint(src, tmp_path / "out", FP32)
    plain = convert_checkpoint(save_checkpoint(tiny_model, tmp_path / "hf"), tmp_path / "plain", FP32)
    a, b = weights_of(tmp_path / "out"), weights_of(plain)
    assert a.keys() == b.keys() and all(mx.array_equal(a[k], b[k]) for k in a)


def test_the_converter_ignores_the_mtp_head_when_it_decides_whether_to_stack():
    from expert_soup import mlx_side

    names = ["model.language_model.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.0.gate_proj.weight"]
    assert mlx_side._has_per_expert_tensors(names) is False
    assert mlx_side._has_per_expert_tensors([*names, "model.language_model.layers.0.mlp.experts.0.up_proj.weight"])
