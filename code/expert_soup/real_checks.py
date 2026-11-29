"""Checks on the real model: `python -m expert_soup.real_checks <check> ...`.

Written and tested on the tiny fixture (tests/test_real_checks.py). The lead runs them on Qwen3.5-35B-A3B. Each check
prints notes, then one line `PASS <check>: ...` or `FAIL <check>: ...`, and writes a JSON result (`--result`, a new
file). Exit codes: 0 PASS, 1 FAIL, 2 a refusal (usage, an existing output, a guard that the machine does not meet).

    tokenizer       the tokenizer loads under the pinned versions and the chat template renders a fixed message
    convert-full    the vendor folder is converted with the fixed recipe: this is the Full model of the study
    compare-public  our Full conversion against the public 4-bit folder, tensor by tensor
    parity          invariant I6 on the weights of chosen layers: MLX block against the slow reference
    i7              invariant I7 between the Full conversion and an assembled folder
    ties            exact ties at the k-th place of the top-k on given tokens (A0.14)

Memory discipline. No check loads a whole model in full precision. The vendor tensors are read through
`assemble.VendorFolder`, one layer at a time and never more than 7 tensors; the MLX folders are read lazily and one
tensor (or one layer) at a time; `i7` calls `compare_kept_experts` once per layer so that nothing evaluated stays in
memory (the function keeps every tensor it evaluates for as long as its dictionaries live). Before it starts, a check
refuses a machine with less physical memory than its estimate (`REQUIRED_MEMORY`), and the MLX allocator limit is set to
`MEMORY_FRACTION` of the physical memory for the duration of the check and put back after. The estimates are reasoned
from the shapes (hidden 2048, expert width 512, 256 experts, 40 layers, bf16) and not measured; `ESTIMATES` holds the
arithmetic and is the text of each check's `--help`.

Choices the protocol does not fix: the fixed message and its expected rendering (computed offline with the
`tokenizers` library from the files of the vendor repository, thinking off as in `soup_eval.prompts`); the default
prompt of `parity`;
the default tolerance of `parity` (1e-5 of the largest magnitude, the one of tests/test_mlx_parity.py, measured 4e-7
there); the conversion size ratio (0.30, public conversion 0.284); `MEMORY_FRACTION` (0.85).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch

from expert_soup.assemble import AssembleError, FullFolder, VendorFolder, read_header
from expert_soup.mlx_side import RECIPE_4BIT, block_parts, compare_kept_experts, convert_checkpoint
from expert_soup.plan import PlanError, plans_from_json
from expert_soup.reference import moe_block_reference

PINNED_VERSIONS = {"transformers": "5.2.0", "mlx": "0.32.4", "mlx-lm": "0.32.2"}  # A0.14, pyproject.toml
FIXED_MESSAGE = "What is 2 + 2?"
EXPECTED_TEXT = "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
EXPECTED_IDS = (
    248045, 846, 198, 3710, 369, 220, 17, 478, 220, 17, 30, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271
)  # fmt: skip
EXPECTED_EOS = frozenset(
    {248046, 248044}
)  # `<|im_end|>` and `<|endoftext|>`, the eos_token_id list of generation_config
CONVERSION_RATIO = 0.30  # output size over vendor size; the public conversion is 20.39 GB of 71.90 GB = 0.284
MEMORY_FRACTION = 0.85
DEFAULT_PARITY_PROMPT = "Explain in two sentences why the sky is blue."
DEFAULT_TOLERANCE = 1e-5
GIB = 1 << 30

REQUIRED_MEMORY = {
    "tokenizer": 1 * GIB,
    "convert-full": 24 * GIB,
    "compare-public": 4 * GIB,
    "parity": 24 * GIB,
    "i7": 4 * GIB,
    "ties": 24 * GIB,
}
_USES_MLX = ("convert-full", "compare-public", "parity", "i7", "ties")

ESTIMATES = {
    "tokenizer": (
        "Estimate, reasoned and not measured. Memory: about 1 GiB = tokenizer.json 12.8 MB parsed (0.1 GiB) + the "
        "Python libraries (0.5 GiB) + slack. Disk: 0 GiB, the folder is only read; the result file is a few KB."
    ),
    "convert-full": (
        "Estimate, reasoned and not measured. Memory: 5 to 23 GiB. mlx-lm reads the vendor shards lazily and writes "
        "output shards of at most 5 GiB, so the resident set is one output shard (5 GiB) plus the bf16 tensors that "
        "feed it, at most 5 GiB x 16 / 4.5 = 17.8 GiB if all of them are resident together; 5 + 17.8 = 22.8 GiB. "
        "Refused under 24 GiB of physical memory. Disk: 0.30 x 71.9 GB = 21.6 GB free needed in the output volume "
        "(the public conversion is 20.39 GB = 0.284 x 71.9 GB); the vendor folder is only read."
    ),
    "compare-public": (
        "Estimate, reasoned and not measured. Memory: under 1 GiB = one tensor of each folder at a time (the largest "
        "are embed_tokens and lm_head, 248,320 x 256 x 4 B = 0.24 GiB each) + one copy for the byte comparison "
        "(0.24 GiB) = 0.72 GiB. Refused under 4 GiB. Disk: 0 GiB."
    ),
    "parity": (
        "Estimate, reasoned and not measured. Memory: peak about 20 GiB. First the 4-bit Full model runs the prompt "
        "(20.39 GB = 19.0 GiB resident) and is freed; then one layer at a time: vendor tensors 256 x 3 x 2048 x 512 x "
        "2 B = 1.5 GiB (bf16) + their float32 copy for the MLX block 3.0 GiB + one tensor converted at a time "
        "(2.0 GiB) = 6.5 GiB. Refused under 24 GiB. Disk: 0 GiB (files are read; the result is a few KB)."
    ),
    "i7": (
        "Estimate, reasoned and not measured. Memory: under 1 GiB = one layer at a time: 12 tensors of the Full "
        "conversion 256 x 1,769,472 B = 0.42 GiB + the same experts of the assembled folder (at most 0.42 GiB) = "
        "0.84 GiB. Refused under 4 GiB. Disk: 0 GiB."
    ),
    "ties": (
        "Estimate, reasoned and not measured. Memory: peak about 20 GiB = the 4-bit model 19.0 GiB + activations of "
        "one forward pass over at most --max-tokens tokens (2,048 x 2048 x 2 B = 8 MiB per tensor, some 50 live "
        "tensors = 0.4 GiB) + 0.5 GiB of buffers. Refused under 24 GiB. Disk: 0 GiB."
    ),
}


class CheckRefused(Exception):
    """The check cannot start: a usage error, an output that exists, or a guard that the machine does not meet."""


@dataclass
class CheckResult:
    name: str
    passed: bool
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def physical_memory_bytes() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def _versions(packages: Sequence[str]) -> dict[str, str]:
    return {name: metadata.version(name) for name in packages}


# ---- tokenizer ------------------------------------------------------------------------------------------------


def check_tokenizer(
    folder: str | Path,
    *,
    message: str = FIXED_MESSAGE,
    expected_text: str | None = EXPECTED_TEXT,
    expected_ids: Sequence[int] | None = EXPECTED_IDS,
    expected_eos: Collection[int] | None = EXPECTED_EOS,
    pins: Mapping[str, str] | None = None,
) -> CheckResult:
    """Load the tokenizer of `folder` as the harness does and render `message` with the chat call of the evaluation."""
    from mlx_lm.utils import load_config, load_tokenizer

    from expert_soup.mlx_taps import eos_ids_of
    from soup_eval.prompts import CHAT_OPTIONS, chat_prompt_ids

    folder = Path(folder)
    pins = PINNED_VERSIONS if pins is None else pins
    if not (folder / "config.json").is_file():
        raise CheckRefused(f"{folder / 'config.json'} not found")
    versions = _versions(list(pins))
    config = load_config(folder)
    tokenizer = load_tokenizer(folder, eos_token_ids=config.get("eos_token_id"))
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": message}], **CHAT_OPTIONS, tokenize=False)
    ids = [int(i) for i in chat_prompt_ids(tokenizer, message)]
    eos = sorted(int(i) for i in eos_ids_of(tokenizer, config))
    failed = []
    if versions != dict(pins):
        failed.append("versions")
    if expected_text is not None and rendered != expected_text:
        failed.append("rendered")
    if expected_ids is not None and ids != list(expected_ids):
        failed.append("ids")
    if expected_eos is not None and set(eos) != set(expected_eos):
        failed.append("eos_ids")
    details = {
        "message": message,
        "rendered": rendered,
        "ids": ids,
        "eos_ids": eos,
        "versions": versions,
        "pinned": dict(pins),
        "expected": {
            "rendered": expected_text,
            "ids": None if expected_ids is None else list(expected_ids),
            "eos_ids": None if expected_eos is None else sorted(expected_eos),
        },
    }
    summary = (
        f"the tokenizer renders and encodes the fixed message as expected ({len(ids)} ids, eos {eos})"
        if not failed
        else f"the tokenizer differs from the expected in: {', '.join(failed)}"
    )
    return CheckResult("tokenizer", not failed, summary, details, [f"rendered: {rendered!r}", f"ids: {ids}"])


# ---- convert-full -------------------------------------------------------------------------------------------


def _vendor_total_size(vendor: Path) -> int:
    index = vendor / "model.safetensors.index.json"
    if index.is_file():
        return int(json.loads(index.read_text())["metadata"]["total_size"])
    return sum(p.stat().st_size for p in vendor.glob("model*.safetensors"))


def estimate_conversion_bytes(vendor: str | Path) -> int:
    """Expected size of the 4-bit folder: `CONVERSION_RATIO` of the vendor tensors (total_size of its index)."""
    return int(_vendor_total_size(Path(vendor)) * CONVERSION_RATIO)


def _existing_ancestor(path: Path) -> Path:
    path = path.resolve()
    while not path.exists():
        path = path.parent
    return path


def check_convert_full(
    vendor: str | Path,
    out: str | Path,
    *,
    free_bytes: int | None = None,
    convert: Callable[..., Any] = convert_checkpoint,
) -> CheckResult:
    """Convert the vendor folder with the fixed recipe (`RECIPE_4BIT`) into `out` and check what came out."""
    vendor, out = Path(vendor), Path(out)
    if out.exists():
        raise FileExistsError(out)
    needed = estimate_conversion_bytes(vendor)
    free = shutil.disk_usage(_existing_ancestor(out.parent)).free if free_bytes is None else free_bytes
    if free < needed:
        raise CheckRefused(f"the conversion needs about {needed} bytes free in {out.parent}, {free} are free")
    started = time.monotonic()
    convert(vendor, out, RECIPE_4BIT)
    seconds = round(time.monotonic() - started, 1)
    try:
        converted = FullFolder(out)
    except AssembleError as error:
        return CheckResult(
            "convert-full", False, f"the converted folder does not hold the fixed recipe (quantization): {error}",
            {"seconds": seconds},
        )  # fmt: skip
    vendor_config = json.loads((vendor / "config.json").read_text())
    vendor_experts = int(vendor_config.get("text_config", vendor_config)["num_experts"])
    details = {
        "experts": converted.num_experts,
        "layers": len(converted.layer_keys),
        "total_size": int(converted.index["metadata"]["total_size"]),
        "shards": len(list(out.glob("model*.safetensors"))),
        "estimated_size": needed,
        "seconds": seconds,
        "quantization": converted.config["quantization"],
    }
    if converted.num_experts != vendor_experts:
        summary = (
            f"{converted.num_experts} experts per layer in the converted folder, {vendor_experts} in the vendor config"
        )
        return CheckResult("convert-full", False, summary, details)
    summary = (
        f"converted {vendor.name} to {out.name}: {details['layers']} MoE layers of {details['experts']} experts, "
        f"{details['total_size'] / 1e9:.2f} GB in {details['shards']} files, recipe {converted.config['quantization']}"
    )
    return CheckResult("convert-full", True, summary, details)


# ---- compare-public ---------------------------------------------------------------------------------------


@dataclass
class _Scan:
    config: dict[str, Any]
    files: dict[str, Path]
    meta: dict[str, tuple[str, tuple[int, ...]]]


_SAFETENSORS_TAGS = {
    "BF16": "bfloat16",
    "F16": "float16",
    "F32": "float32",
    "U32": "uint32",
    "U8": "uint8",
    "I32": "int32",
}


def _scan(folder: Path) -> _Scan:
    config_path = folder / "config.json"
    if not config_path.is_file():
        raise CheckRefused(f"{config_path} not found")
    files: dict[str, Path] = {}
    meta: dict[str, tuple[str, tuple[int, ...]]] = {}
    for path in sorted(folder.glob("model*.safetensors")):
        for name, entry in read_header(path).items():
            files[name] = path
            meta[name] = (_SAFETENSORS_TAGS.get(entry["dtype"], entry["dtype"]), tuple(entry["shape"]))
    if not meta:
        raise CheckRefused(f"{folder}: no model*.safetensors")
    return _Scan(json.loads(config_path.read_text()), files, meta)


def _router_bits(scan: _Scan) -> dict[str, dict[str, int]]:
    """For `mlp.gate` and `mlp.shared_expert_gate`, how many layers have each bit width (`unquantized`: no packing)."""
    group = scan.config.get("quantization", {}).get("group_size", 64)
    out: dict[str, dict[str, int]] = {"mlp.gate": {}, "mlp.shared_expert_gate": {}}
    for name, (dtype, shape) in scan.meta.items():
        for module in out:
            if name.endswith(f".{module}.weight") and ".layers." in name:
                scales = scan.meta.get(name[: -len("weight")] + "scales")
                if scales is None or dtype != "uint32":
                    label = "unquantized"
                else:
                    label = str(shape[-1] * 32 // (scales[1][-1] * group))
                out[module][label] = out[module].get(label, 0) + 1
    return out


def _per_layer_quantization(scan: _Scan) -> dict[str, Any]:
    return {k: v for k, v in scan.config.get("quantization", {}).items() if isinstance(v, dict)}


def _bytes_differ(path_a: Path, path_b: Path, name: str) -> int:
    import mlx.core as mx

    a, b = mx.load(str(path_a))[name].view(mx.uint8), mx.load(str(path_b))[name].view(mx.uint8)
    return int(mx.sum(a != b).item())


def check_compare_public(ours: str | Path, public: str | Path) -> CheckResult:
    """Our Full conversion against a public 4-bit folder: names, shapes, dtypes and bytes, every difference listed."""
    a, b = _scan(Path(ours)), _scan(Path(public))
    differences: list[dict[str, Any]] = []
    compared = 0
    for name in sorted(set(a.meta) | set(b.meta)):
        if name not in b.meta:
            differences.append({"name": name, "kind": "missing in public"})
        elif name not in a.meta:
            differences.append({"name": name, "kind": "missing in ours"})
        elif a.meta[name][0] != b.meta[name][0]:
            differences.append({"name": name, "kind": "dtype", "ours": a.meta[name][0], "public": b.meta[name][0]})
        elif a.meta[name][1] != b.meta[name][1]:
            differences.append(
                {"name": name, "kind": "shape", "ours": list(a.meta[name][1]), "public": list(b.meta[name][1])}
            )
        else:
            compared += 1
            count = _bytes_differ(a.files[name], b.files[name], name)
            if count:
                differences.append({"name": name, "kind": "bytes", "differing_bytes": count})
    bits = {"ours": _router_bits(a), "public": _router_bits(b)}
    details = {
        "tensors": {"ours": len(a.meta), "public": len(b.meta), "compared": compared},
        "differences": differences,
        "router_bits": bits,
        "per_layer_quantization": {"ours": _per_layer_quantization(a), "public": _per_layer_quantization(b)},
        "quantization": {"ours": a.config.get("quantization"), "public": b.config.get("quantization")},
    }
    notes = [f"router and shared-expert gate bits ({side}): {value}" for side, value in bits.items()]
    notes += [f"{d['kind']}: {d['name']}" for d in differences[:20]]
    if len(differences) > 20:
        notes.append(f"... and {len(differences) - 20} more in the result file")
    if differences:
        kinds = sorted({d["kind"] for d in differences})
        summary = f"{len(differences)} differences ({', '.join(kinds)}) in {len(a.meta)} and {len(b.meta)} tensors"
    else:
        summary = f"the two folders hold the same {compared} tensors, bit for bit"
    return CheckResult("compare-public", not differences, summary, details, notes)


# ---- parity ---------------------------------------------------------------------------------------------


def _mlx_block(config: Mapping[str, Any], w: Any) -> Any:
    """The stock MLX MoE block of mlx-lm with the float32 values of the vendor tensors of one layer."""
    import mlx.core as mx
    from mlx_lm.models.qwen3_5 import TextModelArgs
    from mlx_lm.models.qwen3_next import Qwen3NextSparseMoeBlock

    def f32(t: torch.Tensor) -> Any:
        return mx.array(t.float().numpy())

    args = TextModelArgs.from_dict(dict(config.get("text_config", config)))
    block = Qwen3NextSparseMoeBlock(args)
    width = w.down_proj.shape[2]
    block.gate.weight = f32(w.router)
    block.switch_mlp.gate_proj.weight = f32(w.gate_up_proj[:, :width])
    block.switch_mlp.up_proj.weight = f32(w.gate_up_proj[:, width:])
    block.switch_mlp.down_proj.weight = f32(w.down_proj)
    block.shared_expert.gate_proj.weight = f32(w.shared_gate_proj)
    block.shared_expert.up_proj.weight = f32(w.shared_up_proj)
    block.shared_expert.down_proj.weight = f32(w.shared_down_proj)
    block.shared_expert_gate.weight = f32(w.shared_expert_gate)
    return block


def _to_torch(a: Any) -> torch.Tensor:
    import mlx.core as mx

    return torch.from_numpy(np.array(a.astype(mx.float32)))


def _by_expert(index: torch.Tensor, gates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    order = torch.sort(index, dim=-1).indices
    return torch.gather(index, -1, order), torch.gather(gates, -1, order)


def _parity_row(layer: int, name: str, block: Any, w: Any, hidden: torch.Tensor, tolerance: float) -> dict[str, Any]:
    import mlx.core as mx

    parts = block_parts(block, mx.array(hidden.numpy()))
    ref = moe_block_reference(hidden, w)
    index, gates = _by_expert(_to_torch(parts.index).long(), _to_torch(parts.gates))
    ref_index, ref_gates = _by_expert(ref.top_k_index, ref.top_k_weights)
    same = (index == ref_index).all(dim=-1)
    diffs = {
        "gates": float((gates[same] - ref_gates[same]).abs().max()) if bool(same.any()) else 0.0,
        "routed": float((_to_torch(parts.routed) - ref.routed).abs().max()),
        "shared": float((_to_torch(parts.shared) - ref.shared).abs().max()),
        "output": float((_to_torch(parts.output) - ref.output).abs().max()),
    }
    scale = {
        "gates": ref_gates,
        "routed": ref.routed,
        "shared": ref.shared,
        "output": ref.output,
    }
    limit = {k: tolerance * max(float(v.abs().max()), 1e-9) for k, v in scale.items()}
    mlx_sum = _to_torch(parts.gates.sum(axis=-1))
    return {
        "layer": layer,
        "inputs": name,
        "tokens": int(hidden.shape[0]),
        "selection_mismatches": int((~same).sum()),
        "max_abs_diff": diffs,
        "limit": limit,
        "gate_sum_deviation": max(float((mlx_sum - 1).abs().max()), float((ref.top_k_weights.sum(-1) - 1).abs().max())),
        "within": all(diffs[k] <= limit[k] for k in diffs),
    }


def check_parity(
    vendor_dir: str | Path,
    full_dir: str | Path,
    *,
    layers: Sequence[int],
    tokens: int,
    seed: int,
    tolerance: float,
    prompt_ids: Sequence[int] | None = None,
    prompt: str | None = None,
) -> CheckResult:
    """I6 on real weights, for each layer in `layers`, on `tokens` random hidden states (seed `seed`) and on the hidden
    states that enter the block while the 4-bit Full model runs a short prompt.

    The MLX side is the stock `Qwen3NextSparseMoeBlock` of mlx-lm with the vendor values of that layer in float32; the
    reference is `reference.moe_block_reference`. Selected experts must be identical on every token; the gates, the
    routed output, the shared-expert output and the sum must agree to `tolerance` times the largest magnitude of the
    reference tensor."""
    import mlx.core as mx

    from expert_soup.mlx_side import load_folder
    from expert_soup.mlx_taps import tapped

    try:
        vendor = VendorFolder(vendor_dir)
    except AssembleError as error:
        raise CheckRefused(str(error)) from error
    if not layers:
        raise CheckRefused("parity needs at least one layer: --layers")
    for layer in layers:
        if layer not in vendor.layers:
            raise CheckRefused(f"layer {layer} is not a MoE layer of {vendor.folder}; they are {vendor.layers}")
    if tokens < 1:
        raise CheckRefused("--tokens must be at least 1")
    loaded = load_folder(full_dir)
    ids = list(prompt_ids) if prompt_ids is not None else None
    if ids is None and prompt is not None:
        from soup_eval.prompts import chat_prompt_ids

        ids = chat_prompt_ids(loaded.tokenizer, prompt)
    if not ids:
        raise CheckRefused("parity needs a prompt with at least one token (--prompt or --prompt-ids)")
    wanted = set(layers)
    captured: dict[int, torch.Tensor] = {}

    def sink(layer: int, x: Any, parts: Any) -> None:
        if layer in wanted:
            captured[layer] = torch.from_numpy(np.array(x.astype(mx.float32).reshape(-1, x.shape[-1])))

    with tapped(loaded.model, sink):
        mx.eval(loaded.model(mx.array([ids])))
    del loaded
    mx.clear_cache()
    rows = []
    for layer in layers:
        w = vendor.layer(layer)
        block = _mlx_block(vendor.config, w)
        hidden_size = w.router.shape[1]
        random = torch.randn(tokens, hidden_size, generator=torch.Generator().manual_seed(seed + layer))
        for name, hidden in (("random", random), ("prompt", captured[layer])):
            rows.append(_parity_row(layer, name, block, w, hidden, tolerance))
        del block, w
        mx.clear_cache()
    selection = sum(r["selection_mismatches"] for r in rows)
    outside = [r for r in rows if not r["within"]]
    worst = {k: max(r["max_abs_diff"][k] for r in rows) for k in ("gates", "routed", "shared", "output")}
    if selection:
        summary = f"the selected experts differ on {selection} (layer, token) pairs of {len(rows)} comparisons"
    elif outside:
        summary = f"a difference exceeds the tolerance {tolerance:g} in {len(outside)} of {len(rows)} comparisons"
    else:
        summary = (
            f"{len(rows)} comparisons on layers {list(layers)}: same experts selected, largest differences "
            f"{worst} within {tolerance:g} of the largest magnitude"
        )
    details = {
        "layers": list(layers),
        "tokens": tokens,
        "seed": seed,
        "tolerance": tolerance,
        "prompt_tokens": len(ids),
        "rows": rows,
    }
    notes = [
        f"layer {r['layer']} {r['inputs']:<6} tokens {r['tokens']:>4} selection mismatches {r['selection_mismatches']} "
        f"max diff {r['max_abs_diff']} gate sum deviation {r['gate_sum_deviation']:.2e}"
        for r in rows
    ]
    return CheckResult("parity", not selection and not outside, summary, details, notes)


# ---- i7 -----------------------------------------------------------------------------------------------


def check_i7(full: str | Path, assembled: str | Path, plans: Sequence[Any]) -> CheckResult:
    """`compare_kept_experts` between the Full conversion and an assembled folder, one layer at a time."""
    if any(p.family != "A" for p in plans):
        raise CheckRefused("I7 in packed form is checked on stock-format builds: the plan has a family B arm")
    compared, mismatches = 0, []
    expected = 0
    for plan in plans:
        seen = compare_kept_experts(full, assembled, [plan])
        compared += seen.compared
        mismatches += [asdict(m) for m in seen.mismatches]
        expected += (
            (len(plan.kept) - len(plan.anchors)) * 4 * 3
        )  # (3 expert tensors + the router) x (weight, scales, biases)
    problems = []
    if mismatches:
        problems.append(f"{len(mismatches)} kept tensors differ")
    if compared != expected:
        problems.append(f"compared {compared} tensors, expected {expected}")
    details = {
        "compared": compared,
        "expected": expected,
        "mismatches": mismatches,
        "layers": len(plans),
        "arm": plans[0].arm if plans else None,
    }
    notes = [f"layer {m['layer']} expert {m['expert']} slot {m['slot']} {m['tensor']}" for m in mismatches[:20]]
    summary = (
        f"{compared} packed tensors of the kept experts are identical in {len(plans)} layers"
        if not problems
        else "; ".join(problems)
    )
    return CheckResult("i7", not problems, summary, details, notes)


# ---- ties ---------------------------------------------------------------------------------------------


def check_ties(model_dir: str | Path, token_lists: Sequence[Sequence[int]], *, max_tokens: int) -> CheckResult:
    """Exact ties at the k-th place of the top-k (A0.14) over one forward pass of each sequence of token ids."""
    import mlx.core as mx

    from expert_soup.calibrate import TieCounter
    from expert_soup.mlx_side import load_folder
    from expert_soup.mlx_taps import tapped

    sequences = [list(s) for s in token_lists]
    if not sequences or not all(sequences):
        raise CheckRefused("no tokens given: every sequence needs at least one token id")
    longest = max(len(s) for s in sequences)
    if longest > max_tokens:
        raise CheckRefused(f"a sequence has {longest} tokens, over the limit of {max_tokens} per forward pass")
    loaded = load_folder(model_dir)
    counter = TieCounter(loaded.model)
    with tapped(loaded.model, counter.sink):
        for sequence in sequences:
            mx.eval(loaded.model(mx.array([sequence])))
    tokens = sum(len(s) for s in sequences)
    examined, ties = sum(counter.examined.values()), sum(counter.ties.values())
    details = {
        "k": counter.k,
        "sequences": len(sequences),
        "tokens": tokens,
        "examined": examined,
        "ties": ties,
        "per_layer": {str(i): [counter.examined[i], counter.ties[i]] for i in sorted(counter.examined)},
    }
    passed = examined == tokens * len(counter.examined) and counter.k is not None
    share = 100 * ties / examined if examined else 0.0
    summary = (
        f"{ties} exact ties at place {counter.k} of the top-{counter.k} in {examined} (layer, token) pairs "
        f"({share:.3f}%)"
        if passed
        else f"examined {examined} pairs, expected {tokens * len(counter.examined)}"
    )
    return CheckResult("ties", passed, summary, details)


# ---- command line --------------------------------------------------------------------------------------------


def _add_result(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--result", required=True, help="JSON result file to create; must not exist")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m expert_soup.real_checks", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="check", required=True)

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text, description=f"{help_text}. {ESTIMATES[name]}")
        _add_result(p)
        return p

    p = add("tokenizer", "load the tokenizer and render a fixed message with the chat template")
    p.add_argument("--folder", required=True, help="a folder with the tokenizer files, config.json included")
    p = add("convert-full", "convert the vendor folder with the fixed recipe: the Full model of the study")
    p.add_argument("--vendor", required=True)
    p.add_argument("--out", required=True, help="folder to create; must not exist")
    p = add("compare-public", "compare our Full conversion with a public 4-bit folder, tensor by tensor")
    p.add_argument("--ours", required=True)
    p.add_argument("--public", required=True)
    p = add("parity", "invariant I6 on the weights of chosen layers: MLX block against the slow reference")
    p.add_argument("--vendor", required=True)
    p.add_argument("--full", required=True, help="our Full conversion, run on the prompt to capture hidden states")
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--tokens", type=int, default=64, help="random hidden states per layer")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE, help="share of the largest magnitude")
    p.add_argument("--prompt", default=DEFAULT_PARITY_PROMPT)
    p.add_argument("--prompt-ids", type=int, nargs="+", default=None, help="token ids instead of --prompt")
    p = add("i7", "invariant I7: kept experts of an assembled folder against the Full conversion")
    p.add_argument("--full", required=True)
    p.add_argument("--assembled", required=True)
    p.add_argument("--plan", required=True, help="plan file of the assembled folder (plans_to_json)")
    p = add("ties", "count exact ties at the k-th place of the top-k on given tokens")
    p.add_argument("--model", required=True, help="the Full model's 4-bit folder")
    p.add_argument("--tokens-json", required=True, help="a JSON list of lists of token ids")
    p.add_argument("--max-tokens", type=int, default=2048, help="longest sequence of one forward pass")
    return parser


def _run(args: argparse.Namespace) -> CheckResult:
    if args.check == "tokenizer":
        return check_tokenizer(args.folder)
    if args.check == "convert-full":
        return check_convert_full(args.vendor, args.out)
    if args.check == "compare-public":
        return check_compare_public(args.ours, args.public)
    if args.check == "parity":
        return check_parity(
            args.vendor, args.full, layers=args.layers, tokens=args.tokens, seed=args.seed, tolerance=args.tolerance,
            prompt_ids=args.prompt_ids, prompt=None if args.prompt_ids else args.prompt,
        )  # fmt: skip
    if args.check == "i7":
        plans = plans_from_json(Path(args.plan).read_text())
        return check_i7(args.full, args.assembled, plans)
    sequences = json.loads(Path(args.tokens_json).read_text())
    return check_ties(args.model, sequences, max_tokens=args.max_tokens)


def _write_result(path: Path, result: CheckResult, args: argparse.Namespace) -> None:
    arguments = {k: v for k, v in vars(args).items() if k != "result"}
    obj = {
        "check": result.name,
        "passed": result.passed,
        "summary": result.summary,
        "details": result.details,
        "arguments": arguments,
        "environment": {**_versions(["mlx", "mlx-lm", "transformers", "torch"]), "python": sys.version.split()[0]},
    }
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as stop:
        return int(stop.code) if isinstance(stop.code, int) else 2
    result_path = Path(args.result)
    try:
        if result_path.exists():
            raise FileExistsError(result_path)
        needed, physical = REQUIRED_MEMORY[args.check], physical_memory_bytes()
        if physical < needed:
            raise CheckRefused(
                f"check {args.check} needs about {needed / GIB:g} GiB of memory, "
                f"this machine has {physical / GIB:.1f} GiB"
            )
        previous = None
        if args.check in _USES_MLX:
            import mlx.core as mx

            previous = mx.set_memory_limit(int(MEMORY_FRACTION * physical))
        try:
            result = _run(args)
        finally:
            if previous is not None:
                mx.set_memory_limit(previous)
    except (CheckRefused, FileExistsError, AssembleError, PlanError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for note in result.notes:
        print(note)
    print(f"{'PASS' if result.passed else 'FAIL'} {result.name}: {result.summary}")
    _write_result(result_path, result, args)
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
