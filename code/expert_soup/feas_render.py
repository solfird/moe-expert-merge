"""Markdown summaries of the feasibility look, rendered from the JSON results (A0.17).

Each summary opens with its status, its inputs and the one-sentence definition of every statistic (`feas_defs`), so
that a reader knows what each column means without the code. Rendering is a pure function of the result: the same
JSON gives the same text.

Layer rows: the first 8 MoE layers, the middle ones, the last 8 and all of them (a model with fewer than 16 MoE layers
has the row "all" only). A cell of a table is the mean over the layers of the row of a per-layer value.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from expert_soup import feas_defs

Getter = Callable[[Mapping[str, Any]], float]


def f3(x: float) -> str:
    return f"{x:.3f}"


def layer_groups(layers: Sequence[int]) -> list[tuple[str, list[int]]]:
    """(label, layers) of the rows of a table, in order."""
    g, n = feas_defs.LAYER_GROUP_SIZE, len(layers)
    everything = (f"all {n} layers", list(layers))
    if n < 2 * g:
        return [everything]
    first, middle, last = list(layers[:g]), list(layers[g:-g]), list(layers[-g:])
    rows = [(f"first {g} (layers {first[0]} to {first[-1]})", first)]
    if middle:
        rows.append((f"middle (layers {middle[0]} to {middle[-1]})", middle))
    rows.append((f"last {g} (layers {last[0]} to {last[-1]})", last))
    rows.append(everything)
    return rows


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _walk(record: Mapping[str, Any], path: Sequence[str]) -> float:
    value: Any = record
    for key in path:
        value = value[key]
    return float(value)


def _getter(*path: str) -> Getter:
    return lambda record: _walk(record, path)


def _provenance(meta: Mapping[str, Any]) -> str:
    commit = meta.get("commit")
    if commit is None:
        return "unknown"
    return f"{commit} ({'with uncommitted changes' if meta.get('dirty') else 'clean'})"


def _group_rows(layers: Mapping[int, Mapping[str, Any]], getters: Sequence[Getter]) -> list[list[str]]:
    rows = []
    for label, group in layer_groups(sorted(layers)):
        rows.append([label, *(f3(float(np.mean([g(layers[layer]) for layer in group]))) for g in getters)])
    ordered = sorted(layers)
    for label, pick in (("smallest over layers", min), ("largest over layers", max)):
        rows.append([label, *(f3(pick(g(layers[layer]) for layer in ordered)) for g in getters)])
    return rows


# ---- Level 0 ------------------------------------------------------------------------------------------------------

_LEVEL0_COLUMNS: list[tuple[str, tuple[str, ...]]] = [
    ("difference ratio gate_up", ("ratio", "gate_up", "q50")),
    ("difference ratio down", ("ratio", "down", "q50")),
    ("difference ratio both", ("ratio", "both", "q50")),
    ("sign agreement gate_up", ("agreement", "gate_up", "q50")),
    ("sign agreement down", ("agreement", "down", "q50")),
    ("sign agreement both", ("agreement", "both", "q50")),
    ("weight cosine both", ("cosine", "both", "q50")),
    ("mean-expert ratio both", ("mean_expert", "both", "ratio")),
]


def render_level0(data: Mapping[str, Any]) -> str:
    meta = data["meta"]
    layers = {int(k): v for k, v in data["layers"].items()}
    out = [
        "# Feasibility look, Level 0: weights only (H3 diagnostic of A0.9)",
        "",
        "Exploratory (A0.17). It supports no claim of section 1 of the protocol and uses no validation or test item.",
        "",
        f"- Layers: {len(layers)} MoE layers of {meta['experts_per_layer']} experts, "
        f"{meta['pairs_per_layer']:,} expert pairs per layer.",
        f"- Reference expert of the alignment: {meta['settings']['reference_expert']}.",
        f"- Commit: {_provenance(meta)}.",
        "- Deviations from the protocol text, to be recorded by the author:",
        *[f"  - {d}" for d in meta["deviations"]],
        "",
        "## Definitions",
        "",
        *[f"- {sentence}" for sentence in feas_defs.LEVEL0_DEFINITIONS.values()],
        "",
        "Each cell of the two tables is the mean, over the layers of the row, of the per-layer median (q50) of the "
        "statistic, to three decimals; the last two rows give the smallest and the largest per-layer median.",
        "",
    ]
    header = ["layers", *(name for name, _ in _LEVEL0_COLUMNS)]
    raw_getters = [_getter("raw", *path) for _, path in _LEVEL0_COLUMNS]
    out += ["## Raw weights", "", *table(header, _group_rows(layers, raw_getters)), ""]
    aligned_getters = [_getter("aligned", *path) for _, path in _LEVEL0_COLUMNS]
    aligned_getters += [
        _getter("aligned", "matched_correlation", "before", "q50"),
        _getter("aligned", "matched_correlation", "after", "q50"),
    ]
    aligned_header = [*header, "matched correlation before", "matched correlation after"]
    out += [
        "## After weight-matched alignment",
        "",
        *table(aligned_header, _group_rows(layers, aligned_getters)),
        "",
        "## Spread within a layer",
        "",
        "Mean over all layers of the 5th, 50th and 95th percentile over the experts (difference ratio) or over the "
        "pairs of experts (sign agreement, weight cosine), both tensors together.",
        "",
    ]
    spread = []
    for name, stat in (
        ("difference ratio, both tensors", "ratio"),
        ("sign agreement, both tensors", "agreement"),
        ("weight cosine, both tensors", "cosine"),
    ):
        cells = [
            f3(float(np.mean([_walk(layers[layer], (block, stat, "both", q)) for layer in sorted(layers)])))
            for block in ("raw", "aligned")
            for q in ("q05", "q50", "q95")
        ]
        spread.append([name, *cells])
    out += table(["statistic", "raw q05", "raw q50", "raw q95", "aligned q05", "aligned q50", "aligned q95"], spread)
    return "\n".join(out) + "\n"


# ---- Level 1 ------------------------------------------------------------------------------------------------------


def _present(values: Sequence[float | None]) -> list[float]:
    return [v for v in values if v is not None]


def _mean_or_na(values: Sequence[float | None], fmt: str = "{:.3f}") -> str:
    kept = _present(values)
    return fmt.format(float(np.mean(kept))) if kept else "n/a"


def _lower_count(layers: Mapping[int, Mapping[str, Any]], pct: str, arm: str, other: str) -> int:
    return sum(
        layer["rates"][pct]["arms"][arm]["error"] < layer["rates"][pct]["arms"][other]["error"]
        for layer in layers.values()
    )


def _error_table(layers: Mapping[int, Mapping[str, Any]], pct: str) -> list[str]:
    rows = []
    for label, group in layer_groups(sorted(layers)):
        cells = []
        for arm in feas_defs.ARMS_LEVEL1:
            error = np.mean([layers[layer]["rates"][pct]["arms"][arm]["error"] for layer in group])
            cosine = np.mean([layers[layer]["rates"][pct]["arms"][arm]["cosine"] for layer in group])
            cells.append(f"{f3(float(error))} / {f3(float(cosine))}")
        rows.append([label, *cells])
    return table(["layers", *feas_defs.ARMS_LEVEL1], rows)


def _beats_lines(layers: Mapping[int, Mapping[str, Any]], pct: str, controls: Mapping[str, Sequence[str]]) -> list[str]:
    n = len(layers)
    lines = []
    for soup in feas_defs.SOUP_ARMS:
        parts = [f"lower than P-REAP in {_lower_count(layers, pct, soup, 'P-REAP')} of {n} layers"]
        parts += [f"lower than {c} in {_lower_count(layers, pct, soup, c)} of {n} layers" for c in controls[soup]]
        lines.append(f"- {soup}: " + "; ".join(parts) + ".")
    return lines


def _pair_rows(layers: Mapping[int, Mapping[str, Any]], pcts: Sequence[str]) -> list[list[str]]:
    quantiles = ("q05", "q25", "q50", "q75", "q95", "mean")
    sources: list[tuple[str, Callable[[Mapping[str, Any]], Mapping[str, float] | None]]] = [
        ("all pairs of the layer", lambda layer: layer["pairs"]["all"])
    ]
    for pct in pcts:
        sources += [
            (f"{pct}%: removed experts", lambda layer, p=pct: layer["rates"][p]["pairs"]["removed"]),
            (f"{pct}%: within S4-avg groups", lambda layer, p=pct: layer["rates"][p]["pairs"]["s4_within"]),
            (f"{pct}%: across S4-avg groups", lambda layer, p=pct: layer["rates"][p]["pairs"]["s4_across"]),
            (f"{pct}%: within B-soup4 groups", lambda layer, p=pct: layer["rates"][p]["pairs"]["b4_within"]),
            (f"{pct}%: across B-soup4 groups", lambda layer, p=pct: layer["rates"][p]["pairs"]["b4_across"]),
        ]
    rows = []
    for name, pick in sources:
        dists = [pick(layers[layer]) for layer in sorted(layers)]
        rows.append([name, *(_mean_or_na([d[q] for d in dists if d is not None]) for q in quantiles)])
    return rows


def render_level1(data: Mapping[str, Any]) -> str:
    meta = data["meta"]
    layers = {int(k): v for k, v in data["layers"].items()}
    pcts = [str(p) for p in meta["settings"]["rates"]]
    settings, cal = meta["settings"], meta["calibration"]
    out = [
        "# Feasibility look, Level 1: one small calibration pass",
        "",
        "Exploratory (A0.17). It supports no claim of section 1 of the protocol and uses no validation or test item.",
        "",
        f"Reading rule. {feas_defs.READING_RULE}",
        "",
        f"Caveat. {feas_defs.CAVEAT}",
        "",
        f"- Prompts: {cal['prompts']} calibration prompts of draw D{settings['draw']} "
        f"({settings['per_source']} per source), "
        f"greedy completions of at most {settings['max_new_tokens']} new tokens, "
        f"{cal['prompt_tokens']:,} prompt tokens and {cal['generated_tokens']:,} generated tokens, "
        f"{cal['stopped_by_limit']} completions cut by the limit.",
        f"- Probe: {settings['probe_size']:,} hidden states per layer, the same token positions in every layer "
        "(A0.14).",
        f"- Layers: {len(layers)} MoE layers of {layers[min(layers)]['experts']} experts, "
        f"top-{layers[min(layers)]['top_k']}. Rates: {' and '.join(f'{p}%' for p in pcts)} removed, REAP kept set.",
        f"- Commit: {_provenance(meta)}.",
        "- Deviations and choices to be recorded by the author:",
        *[f"  - {d}" for d in [*meta["deviations"], *meta["choices"]]],
        "- No label (encouraging or discouraging) is applied below: A0.17 does not say how counts of layers become "
        "a label, so the author reads the tables and the counts.",
        "",
        "## Definitions",
        "",
        *[f"- {sentence}" for sentence in feas_defs.LEVEL1_DEFINITIONS.values()],
        "",
        "Arms (N is the number of experts left, "
        + ", ".join(f"{layers[min(layers)]['rates'][p]['experts_kept']} at {p}% removed" for p in pcts)
        + "):",
        "",
        *[f"- **{arm}**: {sentence}" for arm, sentence in feas_defs.ARM_DEFINITIONS.items()],
        "",
        "Control arms used for the beats count (a choice of this tool, A0.2 names only S1-rep and S4-rep): "
        + "; ".join(f"{soup} against {', '.join(meta['controls'][soup])}" for soup in feas_defs.SOUP_ARMS)
        + ".",
        "",
    ]
    for pct in pcts:
        kept = layers[min(layers)]["rates"][pct]["experts_kept"]
        out += [
            f"## Layer error and cosine, {pct}% removed ({kept} experts kept)",
            "",
            "Each cell is the layer error, then the layer cosine, each the mean over the layers of the row.",
            "",
            *_error_table(layers, pct),
            "",
            f"Soup arms with a lower layer error than P-REAP, and than their control, in how many of the "
            f"{len(layers)} layers (the beats count):",
            "",
            *_beats_lines(layers, pct, meta["controls"]),
            "",
        ]
    routing_header = ["layers"] + [f"{p}%: {k}" for p in pcts for k in ("gate mass", "selections")]
    getters = [_getter("rates", p, "shares", key) for p in pcts for key in ("gate_probe", "selection_probe")]
    out += [
        "## Routing to the removed experts",
        "",
        "Removed gate share and removed selection share on the probe, mean over the layers of the row.",
        "",
        *table(routing_header, [r for r in _group_rows(layers, getters) if not r[0].endswith("over layers")]),
        "",
    ]
    calibration = "; ".join(
        f"{p}%: gate mass "
        f"{f3(float(np.mean([layer['rates'][p]['shares']['gate_calibration'] for layer in layers.values()])))}, "
        f"selections "
        f"{f3(float(np.mean([layer['rates'][p]['shares']['selection_calibration'] for layer in layers.values()])))}"
        for p in pcts
    )
    out += [
        f"Over all calibration tokens (from the statistics of the run), mean over all layers: {calibration}.",
        "",
        "## Expert-output cosines on the probe",
        "",
        "Each cell is the mean over the layers of the per-layer percentile or mean of the distribution over pairs; "
        "layers without such a pair are left out.",
        "",
        *table(["pairs", "q05", "q25", "q50", "q75", "q95", "mean"], _pair_rows(layers, pcts)),
        "",
    ]
    out += _r1_section(data, layers)
    return "\n".join(out) + "\n"


def _r1_section(data: Mapping[str, Any], layers: Mapping[int, Mapping[str, Any]]) -> list[str]:
    pooled = data["pooled"]
    undefined = sum(layer["r1"]["spearman"] is None for layer in layers.values())
    rows = []
    for label, group in layer_groups(sorted(layers)):
        rows.append(
            [
                label,
                _mean_or_na([layers[layer]["r1"]["spearman"] for layer in group]),
                f"{float(np.mean([layers[layer]['r1']['n_selected'] for layer in group])):.1f}",
                f3(float(np.mean([layers[layer]["routing"]["entropy_ratio"] for layer in group]))),
            ]
        )
    ratios = [layer["routing"]["entropy_ratio"] for layer in layers.values()]
    above = sum(r > feas_defs.ENTROPY_GUIDELINE for r in ratios)
    pooled_text = "undefined" if pooled["spearman"] is None else f3(pooled["spearman"])
    lines = [
        "## R1 (a) and routing entropy",
        "",
        f"Pooled over {pooled['n_points']:,} experts of {len(layers)} layers: Spearman {pooled_text} "
        f"(Amazon, pooled, Qwen3.5-122B: {feas_defs.SPEARMAN_AMAZON}; the protocol gives it as the target of R1 a).",
        "",
        *table(["layers", "Spearman (per layer)", "experts selected at least once", "entropy ratio"], rows),
        "",
    ]
    if undefined:
        lines += [f"Spearman undefined (a constant vector) in {undefined} layers, left out of the means.", ""]
    lines += [
        f"{above} of {len(layers)} layers have an entropy ratio above {feas_defs.ENTROPY_GUIDELINE}, "
        "the soft guideline of arXiv 2609.04453 for over-dispersed routing (not a pass rule here).",
    ]
    return lines
