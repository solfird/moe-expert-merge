"""Second check of the A0.28 results, written without importing the study's code.

    python feasibility/models/check_models.py <kind> <model folder> <calibration folder> <result json> [layer ...]

`kind` is `gemma4` or `nemotron` (then `<result json>` is the folder that holds `tier1.json` and `tier2.json`) or
`qwen4bit` (then it is `qwen-4bit-control.json`). The script reads the local MLX folder itself (safetensors header and
bytes with numpy, the affine dequantization written from the packing of `mx.quantize`: little-endian fields in each
uint32 word, one scale and one bias per group of columns), `probe.D1.safetensors` and `layer_stats.D1.safetensors` of
the calibration folder, and recomputes for each layer asked (default: the first, the middle and the last MoE layer):

- Tier 1: the difference ratio of every expert, the sign agreement and the cosine of every pair of experts (all pairs,
  by the indicator matrices of the three signs and a Gram matrix, in float64 over chunks of entries), the mean-expert
  ratio, for each column and for both, and their 5th, 25th, 50th, 75th and 95th percentiles and mean;
- Tier 2 (a): the output of every expert on the 2,048 probe tokens (float32 numpy), the unit vectors, the cosine of
  every pair averaged over the tokens, and over the tokens that select both experts (top-k of the gate rule in
  float64; a token whose k-th and (k+1)-th ranking values differ by less than 1e-5 is counted and gives a slack to
  the values it can move), the maximum, the 99th and 99.9th percentile and the counts at or above 0.1, 0.2 and 0.5,
  the eligible pairs (at least 20 tokens), the ten highest pairs with their frequency ranks and REAP flags at 50%;
- Tier 2 (b): the REAP kept sets at 25%, 50% and 75% (the lower expert first on a tie) and the shares of gate mass and
  of selections that go to the removed experts, on all calibration tokens and on the probe;
- A0.29: the experts never selected on the calibration run, the groups whose members were never selected (no row, a
  new-row share of 0, the share of the members still reported), and how many never-selected experts each rate removes;
- Tier 2 (c): the groups of S4-avg (SciPy average linkage on the cosines, cut at four groups), the new rows by the A0.3
  rule, their bias, and the share of probe tokens whose top-k holds a new row and whose top-k in the full model holds
  a member.

It compares each value with the result file (tolerance 1e-5 on a float, exact on a count unless a near-tie gives a
slack) and prints every disagreement as `MISMATCH`, then the number of values checked. Exit code 1 on a mismatch.

Shared-component mode (A0.30):

    python feasibility/models/check_models.py shared <kind> <model folder> <calibration folder> <shared.json> \
        [layer ...]

`kind` is `gemma4`, `nemotron`, `qwen4bit` or `qwenfull` (the vendor folder of full-precision safetensors). For each
layer asked it recomputes, from the raw weights, the pair counts on the outputs minus the mean output over all the
experts of the layer (the same checks as the raw pairs, with the same near-tie slack), the cosine of each expert's
output with the mean output (its distribution over the experts) and the share of the summed squared norm that the mean
output carries, and compares them with `shared.json`.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

USAGE = (
    "usage: python feasibility/models/check_models.py <gemma4|nemotron|qwen4bit> <model folder> <calibration folder> "
    "<result folder or control json> [layer ...]\n"
    "       python feasibility/models/check_models.py shared <gemma4|nemotron|qwen4bit|qwenfull> <model folder> "
    "<calibration folder> <shared.json> [layer ...]"
)
TOL = 1e-5
LOOSE = 1e-2  # tolerance of a value that a near-tie token can move
GAP = 1e-5  # ranking values closer than this at the k-th place: the top-k is not decided by the weights alone
CHUNK_TOKENS = 128
CHUNK_ENTRIES = 1 << 20
MIN_TOKENS = 20
TOP = 10
RATES = (25, 50, 75)
THRESHOLDS = (0.1, 0.2, 0.5)
_DTYPES = {"U32": np.uint32, "F32": np.float32, "BF16": np.uint16, "F16": np.float16}


# ---- reading the folder -------------------------------------------------------------------------------------------


class Folder:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.config = json.loads((path / "config.json").read_text())
        index = path / "model.safetensors.index.json"
        if index.is_file():
            self.where = json.loads(index.read_text())["weight_map"]
        else:
            self.where = dict.fromkeys(self._header(path / "model.safetensors"), "model.safetensors")
        self._headers: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _header(file: Path) -> dict[str, Any]:
        with open(file, "rb") as handle:
            (size,) = struct.unpack("<Q", handle.read(8))
            return {k: v for k, v in json.loads(handle.read(size)).items() if k != "__metadata__"}

    def has(self, name: str) -> bool:
        return name in self.where

    def raw(self, name: str) -> np.ndarray:
        """The tensor as stored (uint32, float32, uint16 for bf16, float16), a read-only memory map."""
        file = self.path / self.where[name]
        if file.name not in self._headers:
            self._headers[file.name] = self._header(file)
        entry = self._headers[file.name][name]
        with open(file, "rb") as handle:
            (size,) = struct.unpack("<Q", handle.read(8))
        start, stop = entry["data_offsets"]
        dtype = _DTYPES[entry["dtype"]]
        flat = np.memmap(file, dtype=np.uint8, mode="r", offset=8 + size + start, shape=(stop - start,))
        return (
            np.frombuffer(flat, dtype=dtype).reshape(entry["shape"]) if flat.size else np.zeros(entry["shape"], dtype)
        )

    def dtype_of(self, name: str) -> str:
        file = self.path / self.where[name]
        if file.name not in self._headers:
            self._headers[file.name] = self._header(file)
        return self._headers[file.name][name]["dtype"]

    def plain(self, name: str) -> np.ndarray:
        return to_float32(self.raw(name), self.dtype_of(name))

    def bits_group(self, prefix: str) -> tuple[int, int]:
        quant = self.config["quantization"]
        own = quant.get(prefix)
        own = own if isinstance(own, dict) else quant
        return int(own["bits"]), int(own["group_size"])

    def linear(self, prefix: str, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Float32 values of the module `prefix`, rows `start:stop` of its first axis."""
        weight = self.raw(prefix + ".weight")
        if not self.has(prefix + ".scales"):
            return to_float32(weight[start:stop], self.dtype_of(prefix + ".weight"))
        bits, group = self.bits_group(prefix)
        scales = to_float32(self.raw(prefix + ".scales")[start:stop], self.dtype_of(prefix + ".scales"))
        biases = to_float32(self.raw(prefix + ".biases")[start:stop], self.dtype_of(prefix + ".biases"))
        words = np.asarray(weight[start:stop])
        shifts = (np.arange(32 // bits, dtype=np.uint32) * bits).astype(np.uint32)
        fields = (words[..., None] >> shifts) & np.uint32((1 << bits) - 1)
        q = fields.reshape(*words.shape[:-1], -1).astype(np.float32)
        return q * np.repeat(scales, group, axis=-1) + np.repeat(biases, group, axis=-1)

    def stack(self, prefix: str, step: int = 16) -> np.ndarray:
        parts = []
        count = self.raw(prefix + ".weight").shape[0]
        for start in range(0, count, step):
            parts.append(self.linear(prefix, start, min(start + step, count)))
        return np.concatenate(parts)


def to_float32(a: np.ndarray, tag: str) -> np.ndarray:
    if tag == "BF16":
        return (np.asarray(a).astype(np.uint32) << 16).view(np.float32)
    return np.asarray(a).astype(np.float32)


# ---- the three models ---------------------------------------------------------------------------------------------


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


class Model:
    """One layer of one model: weights, the experts' output, the gate rule, the columns of Tier 1."""

    def __init__(self, kind: str, folder: Folder, layer: int) -> None:
        self.kind, self.folder, self.layer = kind, folder, layer
        c = folder.config
        t = c.get("text_config", c)
        if kind == "gemma4":
            p = f"language_model.model.layers.{layer}."
            self.k, self.eps = int(t["top_k_experts"]), float(t.get("rms_norm_eps", 1e-6))
            self.router = folder.linear(p + "router.proj")
            self.scale = folder.plain(p + "router.scale")
            self.pes = folder.plain(p + "router.per_expert_scale")
            self.pre2 = folder.plain(p + "pre_feedforward_layernorm_2.weight")
            self.tensors = {
                n: folder.stack(f"{p}experts.switch_glu.{n}") for n in ("gate_proj", "up_proj", "down_proj")
            }
            self.columns = {"gate_up": ("gate_proj", "up_proj"), "down": ("down_proj",)}
        elif kind == "nemotron":
            p = f"backbone.layers.{layer}.mixer."
            self.k = int(c["num_experts_per_tok"])
            self.norm, self.scaling = bool(c["norm_topk_prob"]), float(c["routed_scaling_factor"])
            self.router = folder.linear(p + "gate")
            self.bias = folder.plain(p + "gate.e_score_correction_bias")
            self.tensors = {n: folder.stack(p + f"switch_mlp.{n}") for n in ("fc1", "fc2")}
            self.columns = {"fc1": ("fc1",), "fc2": ("fc2",)}
        elif kind == "qwen4bit":
            p = f"language_model.model.layers.{layer}.mlp."
            self.k = int(t["num_experts_per_tok"])
            self.router = folder.linear(p + "gate")
            self.tensors = {n: folder.stack(p + f"switch_mlp.{n}") for n in ("gate_proj", "up_proj", "down_proj")}
            self.columns = {"gate_up": ("gate_proj", "up_proj"), "down": ("down_proj",)}
        elif kind == "qwenfull":
            p = f"model.language_model.layers.{layer}.mlp."
            self.k = int(t["num_experts_per_tok"])
            self.router = folder.linear(p + "gate")
            fused, down = folder.plain(p + "experts.gate_up_proj"), folder.plain(p + "experts.down_proj")
            width = down.shape[2]  # the first `width` rows of each expert are the gate, the last ones the up projection
            self.tensors = {"gate_proj": fused[:, :width], "up_proj": fused[:, width:], "down_proj": down}
            self.columns = {"gate_up": ("gate_proj", "up_proj"), "down": ("down_proj",)}
        else:
            raise SystemExit(USAGE)
        self.experts = self.router.shape[0]
        self.hidden = self.router.shape[1]

    def expert_input(self, h: np.ndarray) -> np.ndarray:
        if self.kind != "gemma4":
            return h
        h = h.astype(np.float32)
        return h / np.sqrt((h * h).mean(axis=-1, keepdims=True) + np.float32(self.eps)) * self.pre2

    def ranking(self, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(ranking values, plain scores) in float64, (T, E)."""
        h = h.astype(np.float64)
        if self.kind == "gemma4":
            unit = h / np.sqrt((h * h).mean(axis=-1, keepdims=True) + self.eps)
            scores = (unit * (self.scale.astype(np.float64) * self.hidden**-0.5)) @ self.router.astype(np.float64).T
            return scores, scores
        scores = h @ self.router.astype(np.float64).T
        if self.kind == "nemotron":
            plain = 1.0 / (1.0 + np.exp(-scores))
            return plain + self.bias.astype(np.float64), plain
        return scores, scores

    def select(self, h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(index (T, k), applied gates (T, k), the gap between the k-th and (k+1)-th ranking value) in float64."""
        ranking, plain = self.ranking(h)
        order = np.argsort(-ranking, axis=1, kind="stable")
        index = order[:, : self.k]
        rows = np.arange(ranking.shape[0])
        gap = ranking[rows, order[:, self.k - 1]] - ranking[rows, order[:, self.k]]
        picked = np.take_along_axis(plain, index, axis=1)
        if self.kind == "gemma4":
            e = np.exp(picked - picked.max(axis=1, keepdims=True))
            gates = e / e.sum(axis=1, keepdims=True) * self.pes.astype(np.float64)[index]
        elif self.kind == "nemotron":
            gates = picked / (picked.sum(axis=1, keepdims=True) + 1e-20) if self.k > 1 and self.norm else picked
            gates = gates * self.scaling
        else:
            e = np.exp(picked - picked.max(axis=1, keepdims=True))
            gates = e / e.sum(axis=1, keepdims=True)
        return index, gates, gap

    def outputs(self, x: np.ndarray) -> np.ndarray:
        """Every expert on the expert inputs `x` (C, H): (E, C, H) float32."""
        t = self.tensors
        out = np.empty((self.experts, x.shape[0], self.hidden), dtype=np.float32)
        for e in range(self.experts):
            if self.kind == "nemotron":
                a = x @ t["fc1"][e].T
                out[e] = (np.maximum(a, 0) ** 2) @ t["fc2"][e].T
            else:
                g, u = x @ t["gate_proj"][e].T, x @ t["up_proj"][e].T
                act = gelu_tanh(g) if self.kind == "gemma4" else silu(g)
                out[e] = (act * u) @ t["down_proj"][e].T
        return out


# ---- the sums -----------------------------------------------------------------------------------------------------


def percentiles(values: np.ndarray) -> dict[str, float]:
    q = np.percentile(values, [5, 25, 50, 75, 95], method="linear")
    return {
        **dict(zip(("q05", "q25", "q50", "q75", "q95"), (float(v) for v in q), strict=True)),
        "mean": float(values.mean()),
    }


def tier1_values(model: Model) -> dict[str, Any]:
    """The statistics of Level 0 for each column and for both, all pairs, float64 over chunks of entries."""
    out: dict[str, Any] = {}
    for column, names in {**model.columns, "both": tuple(n for ns in model.columns.values() for n in ns)}.items():
        flat = np.concatenate([model.tensors[n].reshape(model.experts, -1) for n in names], axis=1)
        e, n = flat.shape
        mean = flat.astype(np.float64).mean(axis=0)
        norm2, diff2, gram, equal = np.zeros(e), np.zeros(e), np.zeros((e, e)), np.zeros((e, e))
        mean2 = 0.0
        for s in range(0, n, CHUNK_ENTRIES):
            w = flat[:, s : s + CHUNK_ENTRIES].astype(np.float64)
            d = w - mean[s : s + CHUNK_ENTRIES]
            norm2 += (w * w).sum(axis=1)
            diff2 += (d * d).sum(axis=1)
            mean2 += float((mean[s : s + CHUNK_ENTRIES] ** 2).sum())
            gram += w @ w.T
            for indicator in (d > 0, d < 0, d == 0):  # entries where both differences have the same sign
                f = indicator.astype(np.float64)
                equal += f @ f.T
        norms = np.sqrt(norm2)
        upper = np.triu_indices(e, 1)
        out[column] = {
            "ratio": np.sqrt(diff2) / norms,
            "agreement": (equal / n)[upper],
            "cosine": (gram / np.outer(norms, norms))[upper],
            "mean_ratio": float(np.sqrt(mean2) / norms.mean()),
        }
    return out


def read_stats(calibration: Path, layer: int) -> dict[str, np.ndarray]:
    with safe_open(str(calibration / "layer_stats.D1.safetensors"), framework="numpy") as handle:
        together = handle.get_tensor(f"layer{layer}.coselect_counts").astype(np.int64)
        gate_norm = handle.get_tensor(f"layer{layer}.gate_norm_sums").astype(np.float64)
        gate_sums = handle.get_tensor(f"layer{layer}.gate_sums").astype(np.float64)
        total = int(handle.get_tensor(f"layer{layer}.total_tokens")[0])
    counts = np.diagonal(together).copy()
    return {
        "together": together,
        "counts": counts,
        "gate_sums": gate_sums,
        "reap": np.divide(gate_norm, counts, out=np.zeros_like(gate_norm), where=counts > 0),
        "total": total,
    }


def read_probe(calibration: Path, layer: int) -> np.ndarray:
    with safe_open(str(calibration / "probe.D1.safetensors"), framework="numpy") as handle:
        return handle.get_tensor(f"layer{layer}.probe").astype(np.float32)


def kept_by_reap(reap: np.ndarray, n_keep: int) -> set[int]:
    return set(sorted(range(len(reap)), key=lambda e: (-reap[e], e))[:n_keep])


def pair_values(model: Model, probe: np.ndarray, selected: np.ndarray, center: bool = False) -> dict[str, Any]:
    e = model.experts
    x = model.expert_input(probe)
    sums, co_sums = np.zeros((e, e)), np.zeros((e, e))
    co_tokens = np.zeros((e, e), dtype=np.int64)
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        out = model.outputs(x[start : start + CHUNK_TOKENS]).astype(np.float64)
        if center:  # the outputs minus the mean output over all the experts of the layer (A0.30)
            out = out - out.mean(axis=0, keepdims=True)
        norm = np.linalg.norm(out, axis=2, keepdims=True)
        unit = np.where(norm > 0, out / np.where(norm > 0, norm, 1.0), 0.0)
        flat = unit.reshape(e, -1)
        sums += flat @ flat.T
        for t in range(unit.shape[1]):
            who = np.flatnonzero(selected[start + t])
            gram = unit[who, t, :] @ unit[who, t, :].T
            co_sums[np.ix_(who, who)] += gram
            co_tokens[np.ix_(who, who)] += 1
    first, second = np.triu_indices(e, 1)
    tokens = co_tokens[first, second]
    with np.errstate(invalid="ignore", divide="ignore"):
        co = np.where(tokens > 0, co_sums[first, second] / np.maximum(tokens, 1), np.nan)
    return {"first": first, "second": second, "cosine": sums[first, second] / x.shape[0], "co": co, "tokens": tokens,
            "similarity": sums / x.shape[0]}  # fmt: skip


def summary(values: np.ndarray) -> dict[str, float]:
    p99, p999 = np.percentile(values, [99, 99.9], method="linear")
    return {"n": int(values.size), "max": float(values.max()), "p99": float(p99), "p99_9": float(p999),
            **{f"ge_{t}": int((values >= t).sum()) for t in THRESHOLDS}}  # fmt: skip


# ---- the comparison -----------------------------------------------------------------------------------------------


class Report:
    def __init__(self) -> None:
        self.problems: list[str] = []
        self.checked = 0

    def same(self, label: str, got: Any, want: Any, slack: float = 0) -> None:
        self.checked += 1
        if got is None or want is None:
            ok = got is want
        elif isinstance(want, float) or isinstance(got, float):
            ok = abs(float(got) - float(want)) <= (LOOSE if slack else TOL) + (
                slack if isinstance(slack, float) else 0.0
            )
        elif isinstance(want, int) and isinstance(got, int) and not isinstance(want, bool):
            ok = abs(got - want) <= slack
        else:
            ok = got == want
        if not ok:
            self.problems.append(f"{label}: json {got!r}, recomputed {want!r}")

    def distribution(self, label: str, got: dict[str, Any], values: np.ndarray) -> None:
        for key, value in percentiles(values).items():
            self.same(f"{label} {key}", got[key], value)
        self.same(f"{label} n", got["n"], int(values.size))


def check_tier1(report: Report, record: dict[str, Any], model: Model, where: str) -> None:
    got = record["raw"]
    for column, values in tier1_values(model).items():
        report.distribution(f"{where} ratio {column}", got["ratio"][column], values["ratio"])
        report.distribution(f"{where} agreement {column}", got["agreement"][column], values["agreement"])
        report.distribution(f"{where} cosine {column}", got["cosine"][column], values["cosine"])
        report.same(f"{where} mean-expert ratio {column}", got["mean_expert"][column]["ratio"], values["mean_ratio"])
    report.same(f"{where} experts", record["experts"], model.experts)
    report.same(f"{where} pairs", record["pairs"], model.experts * (model.experts - 1) // 2)


def check_pairs(
    report: Report,
    record: dict[str, Any],
    model: Model,
    probe: np.ndarray,
    stats: dict[str, Any],
    where: str,
    center: bool = False,
) -> dict[str, Any]:
    index, _, gap = model.select(probe)
    selected = np.zeros((probe.shape[0], model.experts), dtype=bool)
    np.put_along_axis(selected, index, True, axis=1)
    ambiguous = np.flatnonzero(gap < GAP)
    if ambiguous.size:
        print(
            f"NOTE {where}: {ambiguous.size} probe tokens have ranking values within {GAP:g} at place {model.k}",
            file=sys.stderr,
        )
    v = pair_values(model, probe, selected, center)
    slack = int(ambiguous.size)
    report.same(f"{where} pairs", record["pairs"] if "pairs" in record else record["all"]["n"], int(v["cosine"].size))
    for key, value in summary(v["cosine"]).items():
        report.same(f"{where} all {key}", record["all"][key], value)
    report.distribution(f"{where} distribution", record["distribution"], v["cosine"])
    eligible = np.flatnonzero(v["tokens"] >= MIN_TOKENS)
    report.same(f"{where} eligible pairs", record["coselected"]["eligible_pairs"], int(eligible.size), slack)
    if eligible.size:
        for key, value in summary(v["co"][eligible]).items():
            report.same(f"{where} co-selected {key}", record["coselected"][key], value, slack)
    # the ten highest pairs
    order = np.lexsort((v["second"], v["first"], -v["cosine"]))[:TOP]
    got = record["top_pairs"]
    report.same(f"{where} top pairs", len(got), len(order))
    counts, ranks = stats["counts"], {}
    for rank, e in enumerate(sorted(range(model.experts), key=lambda e: (-counts[e], e)), 1):
        ranks[e] = rank
    kept50 = kept_by_reap(stats["reap"], model.experts - model.experts * 50 // 100)
    listed = [(row["first"], row["second"]) for row in got]
    report.same(f"{where} top pairs distinct", len(set(listed)), len(listed))
    where_pair = {(int(a), int(b)): int(k) for k, (a, b) in enumerate(zip(v["first"], v["second"], strict=True))}
    for n, (row, k) in enumerate(zip(got, order, strict=False), 1):
        # Pairs whose cosines differ by less than the tolerance can change places with float noise, and one of them can
        # fall across the tenth place: the pair the file lists stands in for the one at place n when its recomputed
        # cosine is within the tolerance of that one's. Nothing is skipped: the listed pair is then checked in full.
        stands_in = where_pair.get(listed[n - 1])
        if stands_in is not None and abs(v["cosine"][stands_in] - v["cosine"][k]) <= TOL:
            k = stands_in
        i, j = int(v["first"][k]), int(v["second"][k])
        report.same(f"{where} top pair {n} experts", [row["first"], row["second"]], [i, j])
        report.same(f"{where} top pair {n} cosine", row["cosine"], float(v["cosine"][k]))
        report.same(f"{where} top pair {n} probe tokens", row["probe_coselected_tokens"], int(v["tokens"][k]), slack)
        for member, expert in zip(row["members"], (i, j), strict=True):
            report.same(f"{where} top pair {n} expert {expert} rank", member["frequency_rank"], ranks[expert])
            report.same(
                f"{where} top pair {n} expert {expert} selections",
                member["calibration_selections"],
                int(counts[expert]),
            )
            report.same(
                f"{where} top pair {n} expert {expert} reap",
                member["reap_at_50"],
                "kept" if expert in kept50 else "removed",
            )
    return {
        "similarity": v["similarity"],
        "index": index,
        "gates": _gates(model, probe),
        "ambiguous": int(ambiguous.size),
    }


def _gates(model: Model, probe: np.ndarray) -> np.ndarray:
    return model.select(probe)[1]


def check_removal(
    report: Report, record: dict[str, Any], model: Model, stats: dict[str, Any], run: dict[str, Any], where: str
) -> None:
    e, tokens = model.experts, run["index"].shape[0]
    slack = run["ambiguous"] / tokens
    for rate in RATES:
        n_keep = e - e * rate // 100
        kept = kept_by_reap(stats["reap"], n_keep)
        removed = np.array([x not in kept for x in range(e)])
        shares = record["removal"][str(rate)]["shares"]
        counts = stats["counts"].astype(np.float64)
        report.same(f"{where} {rate}% kept", record["removal"][str(rate)]["experts_kept"], n_keep)
        report.same(
            f"{where} {rate}% never_selected_removed",
            record["removal"][str(rate)]["never_selected_removed"],
            int((removed & (stats["counts"] == 0)).sum()),
        )
        report.same(
            f"{where} {rate}% gate_calibration",
            shares["gate_calibration"],
            float(stats["gate_sums"][removed].sum() / stats["gate_sums"].sum()),
        )
        report.same(
            f"{where} {rate}% selection_calibration",
            shares["selection_calibration"],
            float(counts[removed].sum() / counts.sum()),
        )
        hit = removed[run["index"]]
        report.same(f"{where} {rate}% selection_probe", shares["selection_probe"], float(hit.mean()), float(slack))
        report.same(
            f"{where} {rate}% gate_probe",
            shares["gate_probe"],
            float((run["gates"] * hit).sum() / run["gates"].sum()),
            float(2 * slack),
        )


def soup_groups(experts: int, reap: np.ndarray, similarity: np.ndarray, arm: str) -> tuple[list[int], list[list[int]]]:
    """(kept, groups) of S1-avg or S4-avg at 50% removed: the best experts by REAP stay (the lower index first on a
    tie); the others form one group or four groups (SciPy average linkage on the cosines, cut at four groups, the
    groups ordered by their smallest member)."""
    n_target = experts - experts * 50 // 100
    new = 1 if arm == "S1-avg" else 4
    order = sorted(range(experts), key=lambda x: (-reap[x], x))
    kept, removed = sorted(order[: n_target - new]), sorted(order[n_target - new :])
    if new == 1:
        return kept, [removed]
    sub = similarity[np.ix_(removed, removed)]
    distance = 1.0 - (sub + sub.T) / 2
    np.fill_diagonal(distance, 0.0)
    labels = fcluster(linkage(squareform(distance, checks=False), "average"), 4, "maxclust")
    clusters = (sorted(int(removed[i]) for i in np.flatnonzero(labels == lab)) for lab in sorted(set(labels)))
    return kept, sorted(clusters, key=lambda g: g[0])


def check_never_selected(report: Report, record: dict[str, Any], stats: dict[str, Any], where: str) -> None:
    """A0.29: the experts that no calibration token selected in the layer."""
    experts = [int(e) for e in np.flatnonzero(stats["counts"] == 0)]
    report.same(f"{where} never_selected count", record["never_selected"]["count"], len(experts))
    report.same(f"{where} never_selected experts", record["never_selected"]["experts"], experts)


def check_rows(
    report: Report,
    record: dict[str, Any],
    model: Model,
    probe: np.ndarray,
    stats: dict[str, Any],
    run: dict[str, Any],
    where: str,
) -> None:
    """(c). A group whose members were never selected has no row (A0.29): the tool must say so, count it as a share of
    0 and still report the share of its members."""
    k = model.k
    slack = run["ambiguous"] / probe.shape[0]
    for arm in ("S1-avg", "S4-avg"):
        kept, groups = soup_groups(model.experts, stats["reap"], run["similarity"], arm)
        got = record["rows"][arm]
        report.same(f"{where} {arm} rows", len(got), len(groups))
        with_row = [j for j, g in enumerate(groups) if stats["counts"][g].sum() > 0]
        rows, biases = [], []
        for j in with_row:
            w = stats["counts"][groups[j]].astype(np.float64)
            r = model.router[groups[j]].astype(np.float64)
            mean = (w[:, None] * r).sum(axis=0) / w.sum()
            rows.append(mean / np.linalg.norm(mean) * ((w * np.linalg.norm(r, axis=1)).sum() / w.sum()))
            if model.kind == "nemotron":
                biases.append(float((w * model.bias[groups[j]].astype(np.float64)).sum() / w.sum()))
        all_rows = np.concatenate([model.router[kept].astype(np.float64), np.array(rows).reshape(-1, model.hidden)])
        all_bias = None
        if model.kind == "nemotron":
            all_bias = np.concatenate([model.bias[kept].astype(np.float64), np.array(biases)])
        top = np.argsort(-_row_scores(model, probe, all_rows, all_bias), axis=1, kind="stable")[:, :k]
        for j, group in enumerate(groups[: len(got)]):
            label = f"{where} {arm} group {j}"
            report.same(f"{label} members", got[j]["members"], len(group))
            report.same(f"{label} member_ids", got[j]["member_ids"], group)
            report.same(f"{label} no_row", got[j]["no_row"], j not in with_row)
            if j in with_row:
                chosen = float((top == len(kept) + with_row.index(j)).any(axis=1).mean())
                report.same(f"{label} share_new", got[j]["share_new"], chosen, float(slack))
            else:
                report.same(f"{label} share_new", got[j]["share_new"], 0.0)
            members = np.isin(run["index"], group).any(axis=1).mean()
            report.same(f"{label} share_members", got[j]["share_members"], float(members), float(slack))


def _row_scores(model: Model, probe: np.ndarray, rows: np.ndarray, bias: np.ndarray | None) -> np.ndarray:
    h = probe.astype(np.float64)
    if model.kind == "gemma4":
        unit = h / np.sqrt((h * h).mean(axis=-1, keepdims=True) + model.eps)
        return (unit * (model.scale.astype(np.float64) * model.hidden**-0.5)) @ rows.T
    scores = h @ rows.T
    if model.kind == "nemotron":
        return 1.0 / (1.0 + np.exp(-scores)) + bias
    return scores


# ---- the shared component (A0.30) -----------------------------------------------------------------------------------


def mean_values(model: Model, probe: np.ndarray) -> tuple[np.ndarray, float]:
    """The mean over the probe tokens of the cosine between each expert's output and the mean output (0 where either
    is the zero vector), and the share of the summed squared norm that the mean output carries."""
    x = model.expert_input(probe)
    e = model.experts
    cosine, mean_energy, total_energy = np.zeros(e), 0.0, 0.0
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        out = model.outputs(x[start : start + CHUNK_TOKENS]).astype(np.float64)  # (E, C, H)
        mean = out.mean(axis=0)  # (C, H)
        norm_f, norm_m = np.linalg.norm(out, axis=2), np.linalg.norm(mean, axis=1)
        dot = (out * mean[None]).sum(axis=2)
        scale = norm_f * norm_m[None]
        cosine += np.where(scale > 0, dot / np.where(scale > 0, scale, 1.0), 0.0).sum(axis=1)
        mean_energy += e * float((mean**2).sum())
        total_energy += float((out**2).sum())
    return cosine / x.shape[0], (mean_energy / total_energy if total_energy > 0 else 0.0)


def check_shared(
    report: Report,
    layer_record: dict[str, Any],
    pairs_record: dict[str, Any],
    model: Model,
    probe: np.ndarray,
    stats: dict[str, Any],
    where: str,
) -> None:
    check_pairs(report, pairs_record, model, probe, stats, f"{where} centered", center=True)
    cosine, share = mean_values(model, probe)
    report.distribution(f"{where} expert_cosine", layer_record["expert_cosine"], cosine)
    report.same(f"{where} norm_share", layer_record["norm_share"], share)
    report.same(f"{where} experts", layer_record["experts"], model.experts)


def main_shared(argv: list[str]) -> int:
    if len(argv) < 4 or argv[0] not in ("gemma4", "nemotron", "qwen4bit", "qwenfull"):
        print(USAGE, file=sys.stderr)
        return 2
    kind, folder, calibration, result = argv[0], Path(argv[1]), Path(argv[2]), Path(argv[3])
    doc = json.loads(result.read_text())
    folder_model = Folder(folder)
    all_layers = [int(k) for k in doc["layers"]]
    layers = [int(a) for a in argv[4:]] or sorted({all_layers[0], all_layers[len(all_layers) // 2], all_layers[-1]})
    report = Report()
    pair_records = {r["layer"]: r for r in doc["pairs"]["layers"]}
    for layer in layers:
        model = Model(kind, folder_model, layer)
        probe, stats = read_probe(calibration, layer), read_stats(calibration, layer)
        check_shared(report, doc["layers"][str(layer)], pair_records[layer], model, probe, stats, f"layer {layer}")
        print(f"layer {layer} checked", file=sys.stderr, flush=True)
    for line in report.problems:
        print("MISMATCH", line)
    print(f"{len(report.problems)} mismatch(es) in {report.checked} values checked from the raw weights")
    return 1 if report.problems else 0


# ---- main ---------------------------------------------------------------------------------------------------------


def main(argv: list[str]) -> int:
    if argv and argv[0] == "shared":
        return main_shared(argv[1:])
    if len(argv) < 4:
        print(USAGE, file=sys.stderr)
        return 2
    kind, folder, calibration, result = argv[0], Path(argv[1]), Path(argv[2]), Path(argv[3])
    if kind not in ("gemma4", "nemotron", "qwen4bit"):
        print(USAGE, file=sys.stderr)
        return 2
    if kind == "qwen4bit":
        control = json.loads(result.read_text())
        tier1, pairs_doc, tier2 = control["tier1"], control["pairs"], None
    else:
        tier1 = json.loads((result / "tier1.json").read_text())
        tier2 = json.loads((result / "tier2.json").read_text())
        pairs_doc = tier2["pairs"]
    folder_model = Folder(folder)
    all_layers = [int(k) for k in tier1["layers"]]
    layers = [int(a) for a in argv[4:]] or sorted({all_layers[0], all_layers[len(all_layers) // 2], all_layers[-1]})
    report = Report()
    pair_records = {r["layer"]: r for r in pairs_doc["layers"]}
    for layer in layers:
        model = Model(kind, folder_model, layer)
        where = f"layer {layer}"
        check_tier1(report, tier1["layers"][str(layer)], model, f"{where} tier 1")
        probe, stats = read_probe(calibration, layer), read_stats(calibration, layer)
        run = check_pairs(report, pair_records[layer], model, probe, stats, f"{where} pairs")
        if tier2 is not None:
            check_never_selected(report, tier2["layers"][str(layer)], stats, where)
            check_removal(report, tier2["layers"][str(layer)], model, stats, run, f"{where} removal")
            check_rows(report, tier2["layers"][str(layer)], model, probe, stats, run, f"{where} rows")
        print(f"layer {layer} checked", file=sys.stderr, flush=True)
    for line in report.problems:
        print("MISMATCH", line)
    print(f"{len(report.problems)} mismatch(es) in {report.checked} values checked from the raw weights")
    return 1 if report.problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
