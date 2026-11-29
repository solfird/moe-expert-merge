"""Second check of the builds of Tier 3 of A0.36, written without importing the study's code.

Reads the plan and spec files of `feasibility/models/nemotron/tier3/`, the statistics of the calibration run and the
model's own safetensors, and recomputes with numpy and the MLX dequantizer alone:

- the REAP score of each expert (`gate_norm_sums` over the selection count, the count being the diagonal of
  `coselect_counts`, 0 for an expert never selected) and from it the kept set (the N best scores, the lower expert id
  first on a tie), against the `kept` and `removed` of the plan of every layer;
- the groups: none for P-REAP and B-zero, the removed set for B-soup1, four disjoint sorted groups that cover the
  removed set for B-soup4-align, ordered by their smallest member;
- the spec file against its plan (removed experts, groups, mode), the SHA-256 of the plan and of the tensor file;
- the soup tensors: shape (K, 1856, 2688) and (K, 2688, 1856), bf16, finite; for B-soup1 on the first, the middle and
  the last MoE layer the uniform mean of the dequantized removed experts, rounded to bf16, against the stored soup.

    python feasibility/models/nemotron/tier3/check_build.py <tier3 dir> <calibration dir> <model folder>

It prints every disagreement as `MISMATCH`, then the number of values checked. Exit code 1 on a mismatch.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HIDDEN, WIDTH, GROUPS = 2688, 1856, {"P-REAP": 0, "B-zero": 0, "B-soup1": 1, "B-soup4-align": 4}


class Report:
    def __init__(self) -> None:
        self.checked, self.bad = 0, 0

    def same(self, what: str, got: Any, want: Any) -> None:
        self.checked += 1
        if got != want:
            self.bad += 1
            print(f"MISMATCH {what}: got {got!r}, want {want!r}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def moe_layers(config: dict[str, Any]) -> list[int]:
    pattern = config.get("layers_block_type") or config["hybrid_override_pattern"]
    return [i for i, kind in enumerate(pattern) if kind in ("moe", "E")]


def kept_set(stats: Any, layer: int, n_keep: int) -> list[int]:
    counts = np.diag(stats.get_tensor(f"layer{layer}.coselect_counts")).astype(np.float64)
    total = stats.get_tensor(f"layer{layer}.gate_norm_sums").astype(np.float64)
    reap = np.where(counts > 0, total / np.where(counts > 0, counts, 1.0), 0.0)
    order = sorted(range(len(reap)), key=lambda e: (-reap[e], e))
    return sorted(order[:n_keep])


def dequantized(folder: Path, index: dict[str, str], name: str, experts: list[int]) -> np.ndarray:
    import mlx.core as mx

    shard = mx.load(str(folder / index[f"{name}.weight"]))
    weight, scales, biases = shard[f"{name}.weight"], shard[f"{name}.scales"], shard[f"{name}.biases"]
    out = [
        np.array(
            mx.dequantize(weight[e], scales[e].astype(mx.float32), biases[e].astype(mx.float32), group_size=64, bits=4)
        )
        for e in experts
    ]
    return np.stack(out).astype(np.float32)


def bf16_round(x: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 (nearest even) and back, with integer arithmetic on the bits."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded.astype(np.uint32).view(np.float32)


def check_arm(report: Report, tier3: Path, stats: Any, folder: Path, layers: list[int], arm: str, rate: int) -> None:
    from safetensors import safe_open

    name = f"{arm}.r{rate}"
    plan_path, spec_path = tier3 / "plans" / f"{name}.D1.plan.json", tier3 / "specs" / f"{name}.json"
    plan, spec = json.loads(plan_path.read_text()), json.loads(spec_path.read_text())
    n_keep = 128 - 128 * rate // 100
    report.same(f"{name} layers of the plan", [p["layer"] for p in plan["layers"]], layers)
    report.same(f"{name} layers of the spec", sorted(int(k) for k in spec["layers"]), layers)
    report.same(f"{name} plan hash in the spec", spec["plan_sha256"], sha256(plan_path))
    report.same(f"{name} mode", spec["mode"], "stock" if arm == "P-REAP" else "redirect")
    report.same(
        f"{name} model of the spec",
        (spec["model"], spec["arm"], spec["rate"], spec["draw"]),
        ("nemotron", arm, rate, 1),
    )
    tensors = tier3 / "specs" / f"{name}.safetensors"
    if GROUPS[arm]:
        report.same(f"{name} tensor hash", spec["tensors_sha256"], sha256(tensors))
    else:
        report.same(f"{name} has no tensor file", (spec["tensors"], tensors.exists()), (None, False))
    handle = safe_open(str(tensors), framework="pt") if GROUPS[arm] else None
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    for p in plan["layers"]:
        layer = p["layer"]
        where = f"{name} layer {layer}"
        kept = kept_set(stats, layer, n_keep)
        removed = sorted(set(range(128)) - set(kept))
        report.same(f"{where} kept", p["kept"], kept)
        report.same(f"{where} removed", p["removed"], removed)
        groups = p["groups"]
        k = GROUPS[arm]
        report.same(f"{where} number of groups", len(groups), k)
        if k:
            report.same(f"{where} groups cover the removed set", sorted(m for g in groups for m in g), removed)
            report.same(f"{where} groups sorted", [sorted(g) for g in groups], groups)
            report.same(f"{where} groups ordered", [g[0] for g in groups], sorted(g[0] for g in groups))
        body = spec["layers"][str(layer)]
        report.same(f"{where} spec removed and groups", (body["removed"], body["groups"]), (removed, groups))
        if handle is None:
            continue
        raw1, raw2 = handle.get_tensor(f"layer{layer}.extra_fc1"), handle.get_tensor(f"layer{layer}.extra_fc2")
        report.same(f"{where} dtypes", (str(raw1.dtype), str(raw2.dtype)), ("torch.bfloat16", "torch.bfloat16"))
        fc1, fc2 = raw1.float().numpy(), raw2.float().numpy()
        report.same(f"{where} shapes", (tuple(fc1.shape), tuple(fc2.shape)), ((k, WIDTH, HIDDEN), (k, HIDDEN, WIDTH)))
        report.same(f"{where} finite", bool(np.isfinite(fc1).all() and np.isfinite(fc2).all()), True)
        if arm == "B-soup1" and layer in (layers[0], layers[len(layers) // 2], layers[-1]):
            for matrix, stored in (("fc1", fc1), ("fc2", fc2)):
                members = dequantized(folder, index, f"backbone.layers.{layer}.mixer.switch_mlp.{matrix}", removed)
                want = bf16_round(members.mean(axis=0))
                got = stored[0]
                step = np.abs(want) * 2.0**-7 + 1e-12  # one bfloat16 step: float32 sums may round the other way
                report.same(
                    f"{where} {matrix} soup is the mean of the removed experts",
                    bool((np.abs(got - want) <= step).all()),
                    True,
                )


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    tier3, calibration, folder = (Path(a) for a in argv)
    from safetensors import safe_open

    config = json.loads((folder / "config.json").read_text())
    layers = moe_layers(config)
    report = Report()
    stats = safe_open(str(calibration / "layer_stats.D1.safetensors"), framework="np")
    specs = sorted(p for p in (tier3 / "specs").glob("*.json") if not p.name.endswith(".parity.json"))
    for spec in specs:
        arm, _, rate = spec.stem.rpartition(".r")
        check_arm(report, tier3, stats, folder, layers, arm, int(rate))
    print(f"{len(specs)} arms, {report.checked} values checked, {report.bad} mismatches")
    return 1 if report.bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
