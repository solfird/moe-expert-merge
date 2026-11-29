"""Second check of `feasibility/level2/pairs.json`, written without importing the study's code (A0.26 step 1).

    python feasibility/level2/check_pairs.py <vendor folder> <calibration folder> <pairs.json> <level1.json> [layer ...]

Reads the vendor safetensors (the router, `gate_up_proj` and `down_proj` of each MoE layer, bf16 read through torch and
used as float32 numpy arrays), `probe.D1.safetensors` and `layer_stats.D1.safetensors` of the calibration folder, with
safetensors and numpy. For every layer asked (default: all) it recomputes, with numpy:

- the output of each of the 256 experts on the 2,048 probe tokens (float32 matrix products), the unit vectors of the
  outputs (float64; an output of norm 0 stays the zero vector), and the A0.3 similarity of every pair: the mean over
  the tokens of the dot product of the two unit vectors;
- the top-8 experts of each probe token from the router, in float64. A token whose 8th and 9th router logits differ by
  less than 1e-5 has a top-8 that depends on the precision of the router (A0.14): the float32 router of the tool can
  take the 9th expert where float64 takes the 8th. For such tokens the check computes the pair counts for both
  choices. A pair whose count of co-selected tokens differs between the two choices is "unsure": it is left out of the
  comparison of its own values, and the counts and percentiles that it can move are compared with a slack of one per
  unsure pair (counts) and 0.01 (cosines), and the number of such tokens is printed;
- the co-selected cosine of every pair: the mean over the tokens whose top-8 holds both experts, for the pairs with at
  least 20 such tokens;
- the frequency rank of each expert (selections over all calibration tokens, the lower index first on a tie) and the
  P-REAP kept set at 50% (128 best REAP scores, REAP = gate_norm_sums / selections, 0 when never selected, the lower
  index first on a tie);
- the maximum, the 99th and 99.9th percentile (linear interpolation), the counts at or above 0.1, 0.2 and 0.5 of all
  pairs and of the eligible co-selected pairs, and the ten highest pairs with their members' frequency rank and REAP
  decision; with every layer, also the pooled values and the pooled ten highest pairs.

and compares each with `pairs.json` (tolerance 1e-5 on a cosine, exact on a count). It also compares the 5th, 25th,
50th, 75th and 95th percentile and the mean of each layer with `pairs.all` of the Level 1 file. Prints every
disagreement as `MISMATCH` and the number of values checked. Exit code 1 when there is a mismatch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

MIN_TOKENS, TOP = 20, 10  # A0.26: at least 20 co-selected tokens; the ten highest pairs
RATE = 50  # A0.26: REAP keeps or removes each member at 50% removed
THRESHOLDS = (0.1, 0.2, 0.5)
USAGE = (
    "usage: python feasibility/level2/check_pairs.py <vendor folder> <calibration folder> <pairs.json> "
    "<level1.json> [layer ...]"
)
TOL = 1e-5
GAP = 1e-5  # router logits closer than this at the 8th place: the top-8 is not decided by the weights alone
LOOSE = 1e-2  # tolerance of a value that an unsure pair can move
CHUNK = 128  # probe tokens per block of the float64 products


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def vendor_tensors(vendor: Path, layer: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    index = json.loads((vendor / "model.safetensors.index.json").read_text())["weight_map"]
    base = f"model.language_model.layers.{layer}.mlp."
    out = []
    for name in (base + "gate.weight", base + "experts.gate_up_proj", base + "experts.down_proj"):
        with safe_open(str(vendor / index[name]), framework="pt") as handle:
            out.append(handle.get_tensor(name).float().numpy())
    return out[0], out[1], out[2]


def layer_values(vendor: Path, calibration: Path, layer: int) -> dict:
    router, gate_up, down = vendor_tensors(vendor, layer)
    with safe_open(str(calibration / "probe.D1.safetensors"), framework="numpy") as handle:
        probe = handle.get_tensor(f"layer{layer}.probe").astype(np.float32)
    with safe_open(str(calibration / "layer_stats.D1.safetensors"), framework="numpy") as handle:
        together = handle.get_tensor(f"layer{layer}.coselect_counts").astype(np.int64)
        gate_norm = handle.get_tensor(f"layer{layer}.gate_norm_sums").astype(np.float64)
    experts, tokens, width = router.shape[0], probe.shape[0], down.shape[2]
    text = json.loads((vendor / "config.json").read_text())
    top_k = int((text.get("text_config") or text)["num_experts_per_tok"])
    keep = experts - experts * RATE // 100
    # the top-8 of every probe token (float64 router logits; softmax does not change the order)
    logits = probe.astype(np.float64) @ router.astype(np.float64).T
    ranked = np.argsort(-logits, axis=1, kind="stable")
    top, ninth = ranked[:, :top_k], ranked[:, top_k]
    selected = np.zeros((tokens, experts), dtype=bool)
    np.put_along_axis(selected, top, True, axis=1)
    rows = np.arange(tokens)
    ambiguous = np.flatnonzero(logits[rows, top[:, -1]] - logits[rows, ninth] < GAP)
    sums = np.zeros((experts, experts))  # sum over all tokens of the cosine of each pair
    co_sums = np.zeros((experts, experts))  # the same over the tokens that select both
    co_tokens = np.zeros((experts, experts), dtype=np.int64)
    for start in range(0, tokens, CHUNK):
        x = probe[start : start + CHUNK]
        unit = np.empty((experts, x.shape[0], down.shape[1]), dtype=np.float64)
        for e in range(experts):
            gate_and_up = x @ gate_up[e].T
            out = (silu(gate_and_up[:, :width]) * gate_and_up[:, width:]) @ down[e].T
            norm = np.linalg.norm(out.astype(np.float64), axis=1, keepdims=True)
            unit[e] = np.where(norm > 0, out / np.where(norm > 0, norm, 1.0), 0.0)
        flat = unit.reshape(experts, -1)
        sums += flat @ flat.T
        for t in range(x.shape[0]):
            who = np.flatnonzero(selected[start + t])
            gram = unit[who, t, :] @ unit[who, t, :].T
            co_sums[np.ix_(who, who)] += gram
            co_tokens[np.ix_(who, who)] += 1
    first, second = np.triu_indices(experts, 1)
    counts = np.diagonal(together)
    reap = np.divide(gate_norm, counts, out=np.zeros_like(gate_norm), where=counts > 0)
    kept = set(sorted(range(experts), key=lambda e: (-reap[e], e))[:keep])
    order = sorted(range(experts), key=lambda e: (-counts[e], e))
    rank = {e: r + 1 for r, e in enumerate(order)}
    low, high = co_tokens.copy(), co_tokens.copy()  # the counts if each near-tied token chose the other expert
    for t in ambiguous:
        other = selected[t].copy()
        other[top[t, -1]], other[ninth[t]] = False, True
        was, now = np.outer(selected[t], selected[t]), np.outer(other, other)
        low -= (was & ~now).astype(np.int64)
        high += (now & ~was).astype(np.int64)
    pair_tokens = co_tokens[first, second]
    with np.errstate(invalid="ignore", divide="ignore"):
        co_cos = np.where(pair_tokens > 0, co_sums[first, second] / np.maximum(pair_tokens, 1), np.nan)
    return {
        "layer": layer,
        "first": first,
        "second": second,
        "cosine": sums[first, second] / tokens,
        "co_cosine": co_cos,
        "eligible": pair_tokens >= MIN_TOKENS,
        "unsure": (low[first, second] != high[first, second]) & (high[first, second] >= MIN_TOKENS),
        "token_range": (low[first, second], high[first, second]),
        "eligible_range": (
            int((low[first, second] >= MIN_TOKENS).sum()),
            int((high[first, second] >= MIN_TOKENS).sum()),
        ),
        "ambiguous_tokens": int(ambiguous.size),
        "probe_tokens": pair_tokens,
        "calibration_together": together,
        "counts": counts,
        "rank": rank,
        "kept": kept,
    }


def summary(values: np.ndarray) -> dict:
    p99, p999 = np.percentile(values, [99, 99.9], method="linear")
    return {
        "n": int(values.size),
        "max": float(values.max()),
        "p99": float(p99),
        "p99_9": float(p999),
        **{f"ge_{t}": int((values >= t).sum()) for t in THRESHOLDS},
    }


def top_rows(v: dict, cosine: np.ndarray, indices: np.ndarray) -> list[int]:
    order = np.lexsort((v["second"][indices], v["first"][indices], -cosine[indices]))[:TOP]
    return [int(indices[k]) for k in order]


def main(argv: list[str]) -> int:
    if len(argv) < 4:
        print(USAGE, file=sys.stderr)
        return 2
    vendor, calibration = Path(argv[0]), Path(argv[1])
    doc = json.loads(Path(argv[2]).read_text())
    level1 = json.loads(Path(argv[3]).read_text())["layers"]
    layers = [int(a) for a in argv[4:]] or [r["layer"] for r in doc["layers"]]
    problems: list[str] = []
    checked = [0]

    def same(label: str, got: object, want: object, slack: int = 0) -> None:
        """Exact for what is not a number, `TOL` for a cosine, and `slack` for a count that unsure pairs can move."""
        checked[0] += 1
        if isinstance(want, float) or isinstance(got, float):
            ok = got is not None and want is not None and abs(float(got) - float(want)) <= (LOOSE if slack else TOL)
        elif isinstance(want, int) and isinstance(got, int) and not isinstance(want, bool):
            ok = abs(got - want) <= slack
        else:
            ok = got == want
        if not ok:
            problems.append(f"{label}: json {got!r}, recomputed {want!r}")

    def within(label: str, got: int, low: int, high: int) -> None:
        checked[0] += 1
        if not low <= got <= high:
            problems.append(f"{label}: json {got!r}, recomputed between {low} and {high}")

    def compare_summary(where: str, got: dict, want: dict, slack: int = 0) -> None:
        for key, value in want.items():
            same(f"{where} {key}", got[key], value, slack)

    keys = ("n", "max", "p99", "p99_9", "ge_0.1", "ge_0.2", "ge_0.5")
    results = {}
    for layer in layers:
        v = layer_values(vendor, calibration, layer)
        results[layer] = v
        record = doc["layers"][layer]
        assert record["layer"] == layer
        where = f"layer {layer}"
        slack = int(v["unsure"].sum())
        if v["ambiguous_tokens"]:
            print(
                f"NOTE {where}: {v['ambiguous_tokens']} probe tokens have router logits within {GAP:g} at the 8th "
                f"place; {slack} pairs unsure",
                file=sys.stderr,
            )
        same(f"{where} pairs", record["pairs"], int(v["cosine"].size))
        compare_summary(f"{where} all", record["all"], summary(v["cosine"]))
        eligible = np.flatnonzero(v["eligible"])
        within(f"{where} eligible pairs", record["coselected"]["eligible_pairs"], *v["eligible_range"])
        if eligible.size:
            compare_summary(
                f"{where} co-selected",
                {k: record["coselected"][k] for k in keys},
                summary(v["co_cosine"][eligible]),
                slack,
            )
        stored = level1[str(layer)]["pairs"]["all"]
        mine = np.percentile(v["cosine"], [5, 25, 50, 75, 95], method="linear")
        for name, value in zip(("q05", "q25", "q50", "q75", "q95"), mine, strict=True):
            same(f"{where} level 1 {name}", float(value), float(stored[name]))
        same(f"{where} level 1 mean", float(v["cosine"].mean()), float(stored["mean"]))
        for label, key, cosine, pool in (
            ("top pair", "top_pairs", v["cosine"], np.arange(v["cosine"].size)),
            ("co-selected top pair", "coselected_top_pairs", v["co_cosine"], eligible),
        ):
            want = top_rows(v, cosine, pool)
            got = record[key]
            same(f"{where} {label} count", len(got), len(want), slack)
            where_is = {(int(v["first"][k]), int(v["second"][k])): k for k in pool}
            for n, (row, k) in enumerate(zip(got, want, strict=False), 1):
                i, j = int(v["first"][k]), int(v["second"][k])
                claimed = where_is.get((row["first"], row["second"]))
                if v["unsure"][k] or (claimed is not None and v["unsure"][claimed]):
                    continue  # a pair that the router near-tie can move
                other = (row["first"], row["second"]) != (i, j) and claimed is not None
                if other and abs(float(cosine[claimed]) - float(cosine[k])) <= TOL:
                    continue  # two pairs closer than the tolerance may swap places
                same(f"{where} {label} {n} experts", [row["first"], row["second"]], [i, j])
                same(f"{where} {label} {n} cosine", row["cosine"], float(cosine[k]))
                same(f"{where} {label} {n} probe tokens", row["probe_coselected_tokens"], int(v["probe_tokens"][k]))
                same(
                    f"{where} {label} {n} calibration tokens",
                    row["calibration_coselected_tokens"],
                    int(v["calibration_together"][i, j]),
                )
                for member, expert in zip(row["members"], (i, j), strict=True):
                    same(f"{where} {label} {n} expert {expert} rank", member["frequency_rank"], v["rank"][expert])
                    same(
                        f"{where} {label} {n} expert {expert} selections",
                        member["calibration_selections"],
                        int(v["counts"][expert]),
                    )
                    same(
                        f"{where} {label} {n} expert {expert} reap",
                        member["reap_at_50"],
                        "kept" if expert in v["kept"] else "removed",
                    )
        print(f"layer {layer} checked", file=sys.stderr, flush=True)
    if len(layers) == len(doc["layers"]):
        pooled = doc["pooled"]
        slack = sum(int(results[layer]["unsure"].sum()) for layer in layers)
        cosine = np.concatenate([results[layer]["cosine"] for layer in layers])
        same("pooled pairs", pooled["pairs"], int(cosine.size))
        compare_summary("pooled all", pooled["all"], summary(cosine))
        co = np.concatenate([results[layer]["co_cosine"][results[layer]["eligible"]] for layer in layers])
        within(
            "pooled eligible pairs",
            pooled["coselected"]["eligible_pairs"],
            sum(results[layer]["eligible_range"][0] for layer in layers),
            sum(results[layer]["eligible_range"][1] for layer in layers),
        )
        compare_summary("pooled co-selected", {k: pooled["coselected"][k] for k in keys}, summary(co), slack)
        same("pooled similar pairs", pooled["similar_pairs"]["all"], int((cosine >= 0.5).sum()))
        same("pooled similar co-selected pairs", pooled["similar_pairs"]["coselected"], int((co >= 0.5).sum()), slack)
        same(
            "layers with a similar pair",
            pooled["layers_with_a_similar_pair"]["all"],
            sum(bool((results[layer]["cosine"] >= 0.5).any()) for layer in layers),
        )
        owner = np.concatenate([np.full(results[layer]["cosine"].size, layer) for layer in layers])
        first = np.concatenate([results[layer]["first"] for layer in layers])
        second = np.concatenate([results[layer]["second"] for layer in layers])
        order = np.lexsort((second, first, owner, -cosine))[:TOP]
        where_is_pooled = {(int(owner[k]), int(first[k]), int(second[k])): k for k in range(cosine.size)}
        for n, (row, k) in enumerate(zip(pooled["top_pairs"], order, strict=True), 1):
            claimed = where_is_pooled.get((row["layer"], row["first"], row["second"]))
            if claimed is not None and claimed != k and abs(float(cosine[claimed]) - float(cosine[k])) <= TOL:
                continue  # two pairs closer than the tolerance may swap places
            same(
                f"pooled top pair {n}",
                [row["layer"], row["first"], row["second"]],
                [int(owner[k]), int(first[k]), int(second[k])],
            )
            same(f"pooled top pair {n} cosine", row["cosine"], float(cosine[k]))
    for line in problems:
        print("MISMATCH", line)
    print(f"{len(problems)} mismatch(es) in {checked[0]} values checked from the raw weights")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
