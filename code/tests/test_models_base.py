"""The reader of a local MLX folder (A0.28): config, tensor index, lazy tensors and the dequantization of 4-bit and
8-bit tensors to float32, on tiny synthetic folders that carry the layout of the real snapshots."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import torch
from models_support import EXPERTS, build_tiny

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup.models.base import ModelError, QuantizedFolder  # noqa: E402


def numpy_dequantize(weight: np.ndarray, scales: np.ndarray, biases: np.ndarray, bits: int, group: int) -> np.ndarray:
    """Affine dequantization written from the layout of `mx.quantize`: little-endian fields in each uint32 word, one
    scale and one bias per `group` columns. Independent of `mx.dequantize`."""
    per_word = 32 // bits
    shifts = (np.arange(per_word, dtype=np.uint32) * bits).astype(np.uint32)
    fields = (weight[..., None] >> shifts) & np.uint32((1 << bits) - 1)
    q = fields.reshape(*weight.shape[:-1], -1).astype(np.float32)
    return q * np.repeat(scales.astype(np.float32), group, axis=-1) + np.repeat(
        biases.astype(np.float32), group, axis=-1
    )


@pytest.fixture(scope="module")
def gemma_folder(tmp_path_factory):
    return build_tiny("gemma4", tmp_path_factory.mktemp("gemma") / "snapshots" / ("a" * 40))


@pytest.fixture(scope="module")
def nemotron_folder(tmp_path_factory):
    return build_tiny("nemotron", tmp_path_factory.mktemp("nemotron"))


def raw_arrays(folder, prefix):
    tensors = mx.load(str(folder / "model.safetensors"))
    return (
        np.array(tensors[f"{prefix}.weight"]),
        np.array(tensors[f"{prefix}.scales"].astype(mx.float32)),
        np.array(tensors[f"{prefix}.biases"].astype(mx.float32)),
    )


def test_a_4_bit_stack_of_experts_equals_the_independent_decoding(gemma_folder):
    prefix = "language_model.model.layers.1.experts.switch_glu.down_proj"
    got = QuantizedFolder(gemma_folder).linear(prefix)
    want = numpy_dequantize(*raw_arrays(gemma_folder, prefix), bits=4, group=64)
    assert got.dtype == torch.float32 and tuple(got.shape) == want.shape == (EXPERTS, 64, 64)
    np.testing.assert_allclose(got.numpy(), want, rtol=0, atol=1e-6)


def test_the_8_bit_router_of_gemma_is_read_with_its_own_width(gemma_folder):
    prefix = "language_model.model.layers.0.router.proj"
    folder = QuantizedFolder(gemma_folder)
    assert folder.quantization(prefix) == (8, 64)
    assert folder.quantization("language_model.model.layers.0.experts.switch_glu.gate_proj") == (4, 64)
    want = numpy_dequantize(*raw_arrays(gemma_folder, prefix), bits=8, group=64)
    np.testing.assert_allclose(folder.linear(prefix).numpy(), want, rtol=0, atol=1e-6)


def test_the_dequantized_weight_is_close_to_the_weight_that_was_quantized(gemma_folder, tmp_path):
    exact = build_tiny("gemma4", tmp_path / "exact", quantize=False, dtype="float32")
    prefix = "language_model.model.layers.2.experts.switch_glu.gate_proj"
    quantized = QuantizedFolder(gemma_folder).linear(prefix)
    original = QuantizedFolder(exact).linear(prefix)
    assert quantized.shape == original.shape
    assert float((quantized - original).norm() / original.norm()) < 0.1  # 4 bits: about 0.07


def test_a_tensor_with_no_scales_is_returned_as_stored_in_float32(nemotron_folder):
    name = "backbone.layers.1.mixer.gate"
    got = QuantizedFolder(nemotron_folder).linear(name)
    stored = np.array(mx.load(str(nemotron_folder / "model.safetensors"))[f"{name}.weight"].astype(mx.float32))
    assert got.dtype == torch.float32
    np.testing.assert_array_equal(got.numpy(), stored)


def test_a_plain_tensor_by_its_full_name(nemotron_folder):
    got = QuantizedFolder(nemotron_folder).tensor("backbone.layers.1.mixer.gate.e_score_correction_bias")
    assert got.dtype == torch.float32 and tuple(got.shape) == (EXPERTS,)


def test_the_chunking_of_the_dequantization_does_not_change_the_values(gemma_folder):
    prefix = "language_model.model.layers.1.experts.switch_glu.up_proj"
    folder = QuantizedFolder(gemma_folder)
    assert torch.equal(folder.linear(prefix, chunk=1), folder.linear(prefix, chunk=16))


def test_a_chunk_below_one_is_refused(gemma_folder):
    with pytest.raises(ModelError, match="chunk must be at least 1"):
        QuantizedFolder(gemma_folder).linear("language_model.model.layers.1.router.proj", chunk=0)


def test_the_revision_is_the_commit_of_a_snapshot_path_and_none_otherwise(gemma_folder, nemotron_folder):
    assert QuantizedFolder(gemma_folder).revision == "a" * 40
    assert QuantizedFolder(nemotron_folder).revision is None


def test_has_and_names(gemma_folder):
    folder = QuantizedFolder(gemma_folder)
    assert folder.has("language_model.model.layers.0.router.scale")
    assert not folder.has("language_model.model.layers.9.router.scale")


def test_a_missing_tensor_is_refused_with_its_name_and_the_folder(gemma_folder):
    with pytest.raises(ModelError, match=r"layers\.9\.router\.proj\.weight.*not in"):
        QuantizedFolder(gemma_folder).linear("language_model.model.layers.9.router.proj")
    with pytest.raises(ModelError, match=r"layers\.9\.router\.scale"):
        QuantizedFolder(gemma_folder).tensor("language_model.model.layers.9.router.scale")


def test_a_folder_without_a_config_is_refused(tmp_path):
    with pytest.raises(ModelError, match=r"config\.json not found"):
        QuantizedFolder(tmp_path)


def test_a_folder_without_an_index_or_weights_is_refused(tmp_path, gemma_folder):
    shutil.copy(gemma_folder / "config.json", tmp_path / "config.json")
    with pytest.raises(ModelError, match=r"no model\.safetensors\.index\.json and no model\.safetensors"):
        QuantizedFolder(tmp_path)


def test_an_index_that_names_a_missing_file_is_refused(tmp_path, gemma_folder):
    shutil.copy(gemma_folder / "config.json", tmp_path / "config.json")
    index = json.loads((gemma_folder / "model.safetensors.index.json").read_text())
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(ModelError, match=r"model\.safetensors.*is missing"):
        QuantizedFolder(tmp_path)


def test_a_width_in_the_config_that_the_shapes_contradict_is_refused(gemma_folder, tmp_path):
    shutil.copytree(gemma_folder, tmp_path / "bad")
    config = json.loads((tmp_path / "bad" / "config.json").read_text())
    config["quantization"]["language_model.model.layers.0.router.proj"]["bits"] = 4
    (tmp_path / "bad" / "config.json").write_text(json.dumps(config))
    with pytest.raises(ModelError, match=r"router\.proj.*which is 8 bits; the config says 4 bits"):
        QuantizedFolder(tmp_path / "bad").linear("language_model.model.layers.0.router.proj")


def test_a_quantization_mode_other_than_affine_is_refused(gemma_folder, tmp_path):
    shutil.copytree(gemma_folder, tmp_path / "bad")
    config = json.loads((tmp_path / "bad" / "config.json").read_text())
    config["quantization"]["mode"] = "mxfp4"
    (tmp_path / "bad" / "config.json").write_text(json.dumps(config))
    with pytest.raises(ModelError, match="mode 'mxfp4'"):
        QuantizedFolder(tmp_path / "bad").quantization("language_model.model.layers.0.router.proj")


def test_a_folder_with_scales_and_no_quantization_block_is_refused(gemma_folder, tmp_path):
    shutil.copytree(gemma_folder, tmp_path / "bad")
    config = json.loads((tmp_path / "bad" / "config.json").read_text())
    del config["quantization"]
    (tmp_path / "bad" / "config.json").write_text(json.dumps(config))
    with pytest.raises(ModelError, match="has scales but the config has no `quantization` block"):
        QuantizedFolder(tmp_path / "bad").linear("language_model.model.layers.0.router.proj")


def test_the_identity_is_hashes_and_sizes_and_no_path(gemma_folder):
    identity = QuantizedFolder(gemma_folder).identity()
    assert set(identity) == {"config_sha256", "index_sha256", "files", "revision"}
    assert identity["files"] == {"model.safetensors": (gemma_folder / "model.safetensors").stat().st_size}
    assert str(gemma_folder) not in json.dumps(identity)
