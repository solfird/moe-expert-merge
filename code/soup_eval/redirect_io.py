"""The file behind `--redirect`: the replacements of every layer of a family B arm.

The core library has `RedirectSpec` (tensors in memory) and no on-disk format, so this one is defined here. It is a
contract with whatever writes the spec (the build step of family B) and is NOT in PROTOCOL.md.

    spec.json            {"version": 1, "tensors": "<file>.safetensors", "tensors_sha256": "...",
                          "layers": {"<layer>": {"replacements": {"<expert>": {"kind": "zero"}
                                                                  | {"kind": "const"|"original"|"extra", "index": n}}}}}
    <file>.safetensors   per layer L, when present: `layer<L>.constants` (R, H), `layer<L>.extra_gate_up` (K, 2I, H),
                         `layer<L>.extra_down` (K, H, I)

The tensor file is checked against its hash on load.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

FORMAT_VERSION = 1
_KINDS = ("zero", "const", "original", "extra")
_TENSORS = ("constants", "extra_gate_up", "extra_down")


class RedirectSpecError(ValueError):
    """A redirect spec file that cannot be written or read."""


def _need(kind: str) -> tuple[str, ...]:
    return {"const": ("constants",), "extra": ("extra_gate_up", "extra_down")}.get(kind, ())


def write_redirect_specs(path: Path, specs: Mapping[int, Any]) -> None:
    """Write `{layer: RedirectSpec}` as `path` and `<path stem>.safetensors` beside it."""
    from safetensors.torch import save_file

    tensors: dict[str, Any] = {}
    layers: dict[str, Any] = {}
    for layer, spec in sorted(specs.items()):
        replacements = {}
        for expert, rep in sorted(spec.replacements.items()):
            replacements[str(expert)] = (
                {"kind": rep.kind} if rep.index is None else {"kind": rep.kind, "index": rep.index}
            )
            for name in _need(rep.kind):
                if getattr(spec, name) is None:
                    raise RedirectSpecError(f"layer {layer}: a {rep.kind} replacement needs `{name}`")
        layers[str(layer)] = {"replacements": replacements}
        for name in _TENSORS:
            value = getattr(spec, name)
            if value is not None:
                tensors[f"layer{layer}.{name}"] = value.detach().contiguous()
    tensor_path = path.with_suffix(".safetensors")
    save_file(tensors, str(tensor_path), metadata={"format": "pt"})
    digest = hashlib.sha256(tensor_path.read_bytes()).hexdigest()
    obj = {"version": FORMAT_VERSION, "tensors": tensor_path.name, "tensors_sha256": digest, "layers": layers}
    path.write_text(json.dumps(obj, indent=2) + "\n")


def _replacement(layer: str, expert: str, raw: Any) -> tuple[int, Any]:
    from expert_soup.reference import Replacement

    where = f"layer {layer}, expert {expert}"
    if not expert.isdigit():
        raise RedirectSpecError(f"{where}: the expert id must be an integer")
    if not isinstance(raw, dict) or raw.get("kind") not in _KINDS:
        raise RedirectSpecError(f"{where}: kind must be one of {_KINDS}")
    index = raw.get("index")
    if (raw["kind"] == "zero") != (index is None) or set(raw) - {"kind", "index"}:
        raise RedirectSpecError(f"{where}: `index` is absent for zero and an integer for the other kinds")
    if index is not None and (not isinstance(index, int) or isinstance(index, bool)):
        raise RedirectSpecError(f"{where}: index must be an integer")
    return int(expert), Replacement(raw["kind"], index)


def load_redirect_specs(path: Path) -> dict[int, Any]:
    """`{layer: RedirectSpec}` from a spec file. Raises `RedirectSpecError` on anything unexpected."""
    from safetensors.torch import load_file

    from expert_soup.reference import RedirectSpec

    path = Path(path)
    if not path.is_file():
        raise RedirectSpecError(f"{path} not found")
    try:
        obj = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise RedirectSpecError(f"{path.name} is not valid JSON: {error}") from error
    if not isinstance(obj, dict) or obj.get("version") != FORMAT_VERSION:
        raise RedirectSpecError(f"{path.name}: version must be {FORMAT_VERSION}")
    layers = obj.get("layers")
    if not isinstance(layers, dict):
        raise RedirectSpecError(f"{path.name}: `layers` must be an object")
    tensor_path = path.parent / str(obj.get("tensors", ""))
    if not tensor_path.is_file():
        raise RedirectSpecError(f"{path.name}: tensor file {tensor_path.name} not found")
    if hashlib.sha256(tensor_path.read_bytes()).hexdigest() != obj.get("tensors_sha256"):
        raise RedirectSpecError(f"{path.name}: the tensor file does not match its hash")
    tensors = load_file(str(tensor_path))
    specs = {}
    for layer, body in layers.items():
        if not layer.isdigit() or not isinstance(body, dict) or not isinstance(body.get("replacements"), dict):
            raise RedirectSpecError(f"{path.name}: layer {layer!r} is malformed")
        replacements = dict(_replacement(layer, e, raw) for e, raw in body["replacements"].items())
        given = {name: tensors.get(f"layer{layer}.{name}") for name in _TENSORS}
        for rep in replacements.values():
            for name in _need(rep.kind):
                if given[name] is None:
                    raise RedirectSpecError(f"layer {layer}: a {rep.kind} replacement needs `{name}`")
        specs[int(layer)] = RedirectSpec(replacements=replacements, **given)
    return specs
