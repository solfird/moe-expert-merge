"""Helpers of the assembler tests: a tiny vendor-layout folder, and an independent reader of safetensors files.

`raw_tensors` parses the safetensors header with `json` and slices the bytes by hand. It imports nothing from
`expert_soup`, so it is a check of the assembled files that does not go through the code under test.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3_5MoeForCausalLM

from expert_soup.tiny import save_tiny_tokenizer

RawTensor = tuple[str, tuple[int, ...], bytes]


def raw_tensors(folder: Path) -> dict[str, RawTensor]:
    """Every tensor of every `model*.safetensors` of `folder`: name -> (dtype tag, shape, raw bytes)."""
    found: dict[str, RawTensor] = {}
    for path in sorted(Path(folder).glob("model*.safetensors")):
        data = path.read_bytes()
        (size,) = struct.unpack("<Q", data[:8])
        header = json.loads(data[8 : 8 + size])
        body = data[8 + size :]
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            assert name not in found, f"{name} is stored twice"
            start, end = entry["data_offsets"]
            found[name] = (entry["dtype"], tuple(entry["shape"]), body[start:end])
    return found


def raw_files(folder: Path) -> dict[str, bytes]:
    """Every file of `folder` by relative path."""
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def rounded_to_bf16(model: Qwen3_5MoeForCausalLM) -> Qwen3_5MoeForCausalLM:
    """A copy of the model whose float32 weights hold only bf16 values: what a bf16 vendor checkpoint loads as."""
    import copy

    clone = copy.deepcopy(model)
    with torch.no_grad():
        for p in clone.parameters():
            p.copy_(p.bfloat16().float())
    return clone.eval()


def write_vendor_folder(
    model: Qwen3_5MoeForCausalLM,
    path: Path,
    *,
    dtype: str = "float32",
    shards: int = 3,
    layout: str = "vendor",
) -> Path:
    """A folder in the layout of `Qwen/Qwen3.5-35B-A3B`, from a tiny model.

    layout "vendor": the `qwen3_5_moe` config with a `text_config`, stacked expert tensors under
    `model.language_model.`, a vision tensor and a multi-token-prediction head that MLX-LM drops, `shards` files
    named `model.safetensors-0000i-of-0000n.safetensors` with an index.
    layout "flat": what `save_pretrained` of the text-only class writes (`model.layers.`), one file.
    """
    path.mkdir(parents=True)
    model.save_pretrained(path, save_original_format=False)
    save_tiny_tokenizer(path, vocab_size=model.config.vocab_size)
    tensors = load_file(path / "model.safetensors")
    (path / "model.safetensors").unlink()
    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]

    def stored(name: str, tensor: torch.Tensor) -> torch.Tensor:
        """bf16 for the weights; `A_log` stays float32 as in the vendor checkpoint (`mamba_ssm_dtype`)."""
        return tensor.float() if name.endswith("A_log") else tensor.to(torch_dtype)

    if layout == "flat":
        save_file({k: stored(k, v) for k, v in tensors.items()}, path / "model.safetensors", {"format": "pt"})
        return path
    tensors = {
        (f"model.language_model.{k[len('model.') :]}" if k.startswith("model.") else k): stored(k, v)
        for k, v in tensors.items()
    }
    tensors["model.visual.merger.linear_fc1.weight"] = torch.zeros(4, 4, dtype=torch_dtype)
    tensors["mtp.fc.weight"] = torch.zeros(4, 4, dtype=torch_dtype)
    tensors["mtp.layers.0.mlp.experts.0.gate_proj.weight"] = torch.zeros(4, 4, dtype=torch_dtype)
    names = sorted(tensors)
    weight_map = {}
    for i in range(shards):
        file_name = f"model.safetensors-{i + 1:05d}-of-{shards:05d}.safetensors"
        chunk = {n: tensors[n] for n in names[i::shards]}
        save_file(chunk, path / file_name, {"format": "pt"})
        weight_map.update(dict.fromkeys(chunk, file_name))
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2)
    )
    flat = json.loads((path / "config.json").read_text())
    text = {**flat, "model_type": "qwen3_5_moe_text", "full_attention_interval": 2, "dtype": dtype}
    wrapper = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": text,
        "tie_word_embeddings": False,
    }
    (path / "config.json").write_text(json.dumps(wrapper, indent=2))
    return path
