"""Write the redirect spec of a family B arm: the JSON and safetensors files that `soup_eval/redirect_io.py` reads.

The format is the contract of `soup_eval/redirect_io.py` (`version`, `tensors`, `tensors_sha256`, `layers`; tensors
`layer<L>.constants`, `layer<L>.extra_gate_up`, `layer<L>.extra_down`). This module does not define or change it: it
builds each layer with `build.build_redirect_layer` and writes through `redirect_io.write_redirect_specs`, so the bytes
are those of the harness's own writer (tested). What it adds is the way the layers are fed in and the guards around the
write:
- the vendor tensors are read one layer at a time (`assemble.VendorFolder`), the layer is built, and only the spec
  (replacements, constants, extra experts) is kept; the layer's tensors are released before the next layer is read;
- the plan must be one family B arm for every MoE layer of the vendor folder;
- the output is a folder built in a sibling folder and renamed at the end; it holds `redirect.json`,
  `redirect.safetensors` and `manifest.json`. The harness takes `<out>/redirect.json` as `--redirect`.

Extras (soups, copied representatives) are stored in the dtype of the vendor tensors, bf16 for the real model: the
build casts its float32 result to the storage dtype (A0.3), and `mlx_redirect` casts to the dtype of the block and
quantizes at install time. Constants are float32, as `LayerStats.constants` gives them.

Size, from the shapes (hidden 2048, expert width 512, 40 layers, bf16 extras: 6.29 MB per extra expert), printed and
checked BEFORE any layer is read: B-zero 0 bytes; B-const 40 x R x 2,048 x 4 bytes (R = 64 or 128 removed experts:
21 MB or 42 MB); B-rep4 and B-soup4 160 extras, 1.0 GB; B-soup1 40 extras, 0.25 GB; B-cluster N groups per layer, so
40 x N extras: 32.2 GB for N = 128 and 48.3 GB for N = 192. `load_redirect_specs` reads the whole tensor file into
memory (a SHA-256 of `read_bytes()`, then `load_file`), and the 4-bit Full model holds 20.4 GB. B-cluster therefore
cannot be loaded through this contract on a 48 GB machine. `max_tensor_bytes` has no default for that reason: the caller
states the limit, and a plan above it is refused with the number needed. Writing holds the extras of all layers and a
second copy while `save_file` serializes them: about 2 x the size above.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from expert_soup.assemble import AssembleError, VendorFolder
from expert_soup.build import LayerInputs, build_redirect_layer
from expert_soup.plan import LayerPlan, PlanError, plans_to_json
from expert_soup.reference import RedirectSpec

SPEC_NAME = "redirect.json"
MANIFEST_NAME = "manifest.json"
_CONSTANT_BYTES = 4  # float32

CHOICES = (
    "extras are stored in the dtype of the vendor tensors (bf16 for the real model); constants are float32",
    "the folder holds redirect.json, redirect.safetensors and manifest.json; the harness takes redirect.json",
    "max_tensor_bytes has no default: load_redirect_specs reads the whole tensor file into memory",
)


class RedirectWriterError(ValueError):
    """A plan or an input that the redirect writer cannot use as it is."""


def extra_expert_bytes(hidden: int, width: int, itemsize: int) -> int:
    """One extra expert: `gate_up` (2 x width, hidden) and `down` (hidden, width)."""
    return (2 * width * hidden + hidden * width) * itemsize


def layer_tensor_bytes(arm: str, n_groups: int, n_removed: int, hidden: int, width: int, itemsize: int) -> int:
    """Bytes of the tensors one layer of a family B arm puts in the safetensors file."""
    if arm == "B-zero":
        return 0
    if arm == "B-const":
        return n_removed * hidden * _CONSTANT_BYTES
    return n_groups * extra_expert_bytes(hidden, width, itemsize)


_DTYPE_BYTES = {"F32": 4, "BF16": 2, "F16": 2}


def estimate_tensor_bytes(vendor: VendorFolder, plans: Sequence[LayerPlan]) -> int:
    """Bytes of the safetensors file for these plans, from the shapes and dtype of the vendor tensors (headers only)."""
    layer = vendor.layers[0]
    dtype, shape = vendor.tensor_info(vendor.names(layer)["gate_up_proj"])
    if dtype not in _DTYPE_BYTES:
        raise RedirectWriterError(f"{vendor.folder}: gate_up_proj has dtype {dtype}, only {sorted(_DTYPE_BYTES)} known")
    _, rows, hidden = shape
    return sum(
        layer_tensor_bytes(p.arm, len(p.groups), len(p.removed), hidden, rows // 2, _DTYPE_BYTES[dtype]) for p in plans
    )


@dataclass(frozen=True)
class RedirectReport:
    out: Path
    spec_path: Path
    tensor_path: Path
    arm: str
    layers: tuple[int, ...]
    tensor_bytes: int  # bytes of tensor data in the safetensors file
    replacements: int  # (layer, expert) pairs that have a replacement


def _check_plans(plans: Sequence[LayerPlan], vendor: VendorFolder) -> None:
    if not plans:
        raise RedirectWriterError("the plan holds no layer")
    try:
        plans_to_json(plans)
    except PlanError as error:
        raise RedirectWriterError(f"plan: {error}") from error
    for plan in plans:
        if plan.family != "B":
            raise RedirectWriterError(
                f"layer {plan.layer}: arm {plan.arm} is family A (stock format); the redirect spec is for family B"
            )
    layers = tuple(sorted(p.layer for p in plans))
    if layers != vendor.layers:
        raise RedirectWriterError(f"the plan covers layers {layers}, the vendor folder has MoE layers {vendor.layers}")


def write_redirect(
    vendor_dir: str | Path,
    plans: Sequence[LayerPlan],
    layer_inputs: Callable[[int], LayerInputs],
    out: str | Path,
    *,
    max_tensor_bytes: int,
) -> RedirectReport:
    """Build the redirect spec of the family B arm of `plans` and write it to the folder `out` (must not exist)."""
    from soup_eval.redirect_io import write_redirect_specs

    if max_tensor_bytes < 1:
        raise RedirectWriterError(f"max_tensor_bytes must be positive, got {max_tensor_bytes}")
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    try:
        vendor = VendorFolder(vendor_dir)
    except AssembleError as error:
        raise RedirectWriterError(str(error)) from error
    _check_plans(plans, vendor)
    needed = estimate_tensor_bytes(vendor, plans)
    if needed > max_tensor_bytes:
        raise RedirectWriterError(
            f"the tensor file of arm {plans[0].arm} needs {needed} bytes, the limit is {max_tensor_bytes}: "
            "load_redirect_specs reads the whole file into memory"
        )
    by_layer = {p.layer: p for p in plans}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.redirect-", dir=out.parent))
    try:
        specs: dict[int, RedirectSpec] = {}
        for layer in sorted(by_layer):
            w = vendor.layer(layer)
            specs[layer] = build_redirect_layer(by_layer[layer], w, layer_inputs(layer)).spec
            del w
        write_redirect_specs(tmp / SPEC_NAME, specs)
        tensor_bytes = sum(
            t.numel() * t.element_size()
            for spec in specs.values()
            for t in (spec.constants, spec.extra_gate_up, spec.extra_down)
            if t is not None
        )
        report = RedirectReport(
            out=out,
            spec_path=out / SPEC_NAME,
            tensor_path=out / "redirect.safetensors",
            arm=plans[0].arm,
            layers=tuple(sorted(specs)),
            tensor_bytes=tensor_bytes,
            replacements=sum(len(s.replacements) for s in specs.values()),
        )
        manifest = {
            "tool": "expert_soup.redirect_writer",
            "arm": report.arm,
            "layers": list(report.layers),
            "plan_sha256": hashlib.sha256(plans_to_json(plans).encode()).hexdigest(),
            "tensor_bytes": tensor_bytes,
            "estimated_tensor_bytes": needed,
            "replacements": report.replacements,
            "vendor_config_sha256": hashlib.sha256((vendor.folder / "config.json").read_bytes()).hexdigest(),
            "choices": list(CHOICES),
        }
        (tmp / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        if out.exists():
            raise FileExistsError(out)
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m expert_soup.redirect_writer", description=__doc__.split("\n\n")[0])
    parser.add_argument("--vendor", required=True, help="vendor folder of full-precision safetensors (read lazily)")
    parser.add_argument("--plan", required=True, help="plan file of the whole model (plans_to_json), a family B arm")
    parser.add_argument("--calibration", required=True, help="calibration folder written by expert_soup.calibrate")
    parser.add_argument("--out", required=True, help="folder to create; must not exist")
    parser.add_argument(
        "--max-tensor-gib",
        required=True,
        type=float,
        help="limit of the tensor file in GiB (the harness reads the whole file into memory)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from expert_soup.calibrate import CalibrationError, CalibrationFolder
    from expert_soup.plan import plans_from_json

    args = build_parser().parse_args(argv)
    try:
        plans = plans_from_json(Path(args.plan).read_text())
        inputs = CalibrationFolder(Path(args.calibration)).layer_inputs
        report = write_redirect(args.vendor, plans, inputs, args.out, max_tensor_bytes=int(args.max_tensor_gib * 2**30))
    except (RedirectWriterError, CalibrationError, PlanError, FileExistsError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    summary: dict[str, Any] = {"spec": str(report.spec_path), "arm": report.arm, "tensor_bytes": report.tensor_bytes}
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
