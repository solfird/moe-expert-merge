"""Invariant I6 for the arms of A0.32 on Gemma 4: `python -m expert_soup.feas_models_tier3 parity`.

For every arm, on the first, the middle and the last MoE layer (0, 15 and 29), the layer built from the spec file is
compared with the slow reference of the arm (`gemma_arms.arm_reference`: for a stock arm the layer of the assembled
model of the same experts run by the adapter's reference, written from the vendor code; for a redirect arm an explicit
loop by the rule of A0.13). The side under test is the layer of the study's run, the modules of `mlx_gemma_arms` built
with the weights of the spec and of the model in float32 (the quantization of the soups is the one step this does not
cover, as A0.19 says of the 4-bit weights: it affects the arm as installed, the same way for every arm).

The rule is the one of A0.31 (`feas_models.compare_selection`): on every probe token the selected sets are equal, or
they differ only by experts whose ranking values are exactly equal to the value at place k; the gates and the layer
output (routed sum, block output) are compared on the tokens where the sets are equal, within 1e-5 of the largest
magnitude (A0.19); the dense branch does not depend on the selection and is compared on every token. The slow
reference runs on the first 64 probe tokens, the vectorized routing of the arm (`gemma_arms.arm_route`) on all of
them. Counts per layer: tokens with an exact tie at place k, tokens where the sets differ at such a tie, tokens where
they differ otherwise.

The result goes to `<spec stem>.parity.json` beside the spec and is never overwritten. `require_arm_parity` is what the
harness's generator calls before it installs the arm: it refuses a spec without a passed file made for this very spec
and this model folder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from expert_soup import gemma_arms as ga
from expert_soup.calibrate import CalibrationError, CalibrationFolder
from expert_soup.feas_models import (
    PARITY_TOKENS,
    PARITY_TOLERANCE,
    TIE_RULE,
    _masked_max,
    _to_torch,
    adapter_for,
    common_gate_difference,
    compare_selection,
    parity_layers,
    versions,
)
from expert_soup.feas_reader import sha256_file
from expert_soup.feas_state import canonical_json, write_result
from expert_soup.models.base import QuantizedFolder

CHOICES = (
    "the side under test is the modules of the run built with float32 weights (the spec and the model), not the "
    "quantized ones: the parity check says the computation of the arm is the arm's rule, as A0.19 says of the model",
    "a stock arm is compared with the assembled layer of the same experts (the adapter's slow reference on the kept "
    "experts and the soups), a redirect arm with an explicit loop by the rule of A0.13",
    "the tie rule is A0.31, with the ranking values of the float32 reference routing of the arm",
    "the first 64 probe tokens go through the slow reference, all 2,048 through the vectorized routing",
)


class ArmParityError(ValueError):
    """A parity check that cannot run or whose file does not fit. The message names the file and the item."""


def parity_path(spec_path: Path) -> Path:
    return Path(spec_path).with_name(Path(spec_path).stem + ".parity.json")


def arm_parity_row(
    adapter: Any, lw: Any, la: ga.LayerArm, mode: str, probe: torch.Tensor, *, slow_tokens: int, tolerance: float
) -> dict[str, Any]:
    """I6 on one layer of one arm (see the module text)."""
    import mlx.core as mx

    from expert_soup.mlx_gemma_arms import wrap_arm

    run = adapter.mlx_module(lw, wrap=wrap_arm(la, mode, quantize=False))
    slow = probe[:slow_tokens]
    slots = la.experts + (la.extras if mode == ga.STOCK else 0)
    ref = ga.arm_reference(adapter, lw, la, mode, slow)
    own = run(mx.array(slow.numpy()))
    own_index, own_gates = _to_torch(own["index"]).long(), _to_torch(own["gates"])
    slow_sel = compare_selection(ref.scores, ref.index, own_index, adapter.top_k)
    same = slow_sel["same"]
    diffs = {
        "gates": common_gate_difference(ref.index, ref.gates, own_index, own_gates, slots, same),
        "routed": _masked_max(_to_torch(own["routed"]), ref.routed, same),
        "shared": _masked_max(_to_torch(own["shared"]), ref.shared, torch.ones_like(same)),
        "output": _masked_max(_to_torch(own["output"]), ref.output, same),
    }
    scale = {"gates": ref.gates, "routed": ref.routed, "shared": ref.shared, "output": ref.output}
    limit = {k: tolerance * max(float(v.abs().max()), 1e-9) for k, v in scale.items()}
    full = run(mx.array(probe.numpy()))
    full_index, full_gates = _to_torch(full["index"]).long(), _to_torch(full["gates"])
    routing = ga.arm_route(adapter, lw, la, mode, probe)
    fast_sel = compare_selection(routing.scores, routing.index, full_index, adapter.top_k)
    fast_gates = common_gate_difference(routing.index, routing.gates, full_index, full_gates, slots, fast_sel["same"])
    mx.clear_cache()
    row = {
        "layer": lw.layer,
        "slow_tokens": int(slow.shape[0]),
        "fast_tokens": int(probe.shape[0]),
        "selection_mismatches_slow": int((~slow_sel["same"]).sum()),
        "selection_mismatches_fast": int((~fast_sel["same"]).sum()),
        "tie_mismatches_slow": int(slow_sel["tie_only"].sum()),
        "tie_mismatches_fast": int(fast_sel["tie_only"].sum()),
        "mismatches_not_at_tie_slow": int(slow_sel["fail"].sum()),
        "mismatches_not_at_tie_fast": int(fast_sel["fail"].sum()),
        "exact_tie_tokens_slow": int(slow_sel["exact_tie"].sum()),
        "exact_tie_tokens_fast": int(fast_sel["exact_tie"].sum()),
        "max_abs_diff": {**diffs, "fast_gates": fast_gates},
        "limit": {**limit, "fast_gates": tolerance * max(float(full_gates.abs().max()), 1e-9)},
    }
    row["within"] = all(row["max_abs_diff"][k] <= row["limit"][k] for k in row["limit"])
    return row


def run_arm_parity(
    spec_path: Path,
    model_folder: Path,
    calibration_dir: Path,
    *,
    slow_tokens: int = PARITY_TOKENS,
    tolerance: float = PARITY_TOLERANCE,
) -> dict[str, Any]:
    """I6 for the arm of `spec_path` on the layers of the parity check; writes `<spec stem>.parity.json`."""
    import mlx.core as mx

    from expert_soup.feas_models import CACHE_LIMIT_GIB

    spec_path = Path(spec_path)
    target = parity_path(spec_path)
    if target.exists():
        raise FileExistsError(f"{target} exists: a parity file is never overwritten")
    adapter = adapter_for("gemma4", model_folder)
    try:
        spec = ga.load_arm_spec(spec_path, layers=None)
    except ga.ArmError as error:
        raise ArmParityError(str(error)) from error
    try:
        calibration = CalibrationFolder(Path(calibration_dir), draw=spec.draw)
    except CalibrationError as error:
        raise ArmParityError(f"calibration {calibration_dir}: {error}") from error
    if tuple(calibration.layers) != tuple(adapter.layers):
        raise ArmParityError(
            f"{calibration_dir}: the calibration run covers layers {calibration.layers}, the model has {adapter.layers}"
        )
    layers = parity_layers(adapter)
    if sorted(spec.layers) != sorted(adapter.layers):
        raise ArmParityError(
            f"{spec_path}: the spec covers layers {sorted(spec.layers)}, the model has {adapter.layers}"
        )
    previous = mx.set_cache_limit(int(CACHE_LIMIT_GIB * 2**30))
    rows = []
    try:
        for layer in layers:
            lw = adapter.layer(layer)
            rows.append(
                arm_parity_row(
                    adapter, lw, spec.layers[layer], spec.mode, calibration.probe(layer).float(),
                    slow_tokens=slow_tokens, tolerance=tolerance,
                )
            )  # fmt: skip
            print(f"parity {spec.arm} r{spec.rate} layer {layer}: within {rows[-1]['within']}", flush=True)
            del lw
            mx.clear_cache()
    finally:
        mx.set_cache_limit(previous)
    failing = sum(r["mismatches_not_at_tie_slow"] + r["mismatches_not_at_tie_fast"] for r in rows)
    outside = [r["layer"] for r in rows if not r["within"]]
    ties = sum(r["tie_mismatches_slow"] + r["tie_mismatches_fast"] for r in rows)
    exact = sum(r["exact_tie_tokens_slow"] + r["exact_tie_tokens_fast"] for r in rows)
    passed = not failing and not outside
    doc = {
        "check": "I6 for an arm (A0.32), tie rule of A0.31",
        "model": "gemma4",
        "arm": spec.arm,
        "rate": spec.rate,
        "passed": passed,
        "tie_rule": TIE_RULE,
        "summary": (
            f"{len(rows)} layers {layers}: same experts selected on every token except {ties} tokens where the sets "
            f"differ only at an exact tie ({exact} tokens have an exact tie at place k), largest differences within "
            f"{tolerance:g} of the largest magnitude"
            if passed
            else f"selections that differ other than at an exact tie: {failing}; layers outside the tolerance {outside}"
        ),
        "tolerance": tolerance,
        "slow_tokens": slow_tokens,
        "rows": rows,
        "inputs": {
            "spec_sha256": sha256_file(spec_path),
            "tensors_sha256": spec.tensors_sha256,
            "calibration_meta_sha256": sha256_file(calibration.meta_path),
            "model": adapter.folder.identity(),
        },
        "environment": versions(),
        "choices": list(CHOICES),
    }
    write_result(target, canonical_json(doc))
    return doc


def require_arm_parity(spec_path: Path, model_folder: Path) -> dict[str, Any]:
    """The parity file of this spec and this model folder, passed; `ArmParityError` otherwise."""
    import json

    path = parity_path(spec_path)
    if not path.is_file():
        raise ArmParityError(f"{path} not found: run `parity` first, no arm is run unless its parity passed")
    doc = json.loads(path.read_text())
    if not doc.get("passed"):
        raise ArmParityError(f"{path}: parity did not pass ({doc.get('summary')}): the arm is not run")
    if doc["inputs"]["spec_sha256"] != sha256_file(Path(spec_path)):
        raise ArmParityError(f"{path}: made for another spec than {spec_path}")
    if doc["inputs"]["model"] != QuantizedFolder(model_folder).identity():
        raise ArmParityError(f"{path}: made for another model or another snapshot than {model_folder}")
    return doc
