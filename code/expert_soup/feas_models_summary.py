"""The summary of A0.28: one table with a row per model and the key measures, generated from the result files.

    python -m expert_soup.feas_models_summary --level0 feasibility/level0.json --pairs feasibility/level2/pairs.json \
        --level1 feasibility/level1.json --share feasibility/level2/selection_share.json \
        --control feasibility/models/qwen-4bit-control.json --model gemma4=feasibility/models/gemma4 \
        --model nemotron=feasibility/models/nemotron --out feasibility/models

Rows: Qwen full precision (the files of Levels 0 and 1 and of the closing round), Qwen 4-bit (the control), and each new
model (its `tier1.json` and `tier2.json`). A cell that the amendment does not ask for a row is "n/a" and says why in the
notes under the table (the control repeats Level 0 and the pair counts only; Level 1 has no 75% rate).

The pair counts are shown as counts and as shares of all the pairs of the model, pooled over the MoE layers. One line
per row applies the reading convention of A0.28, fixed before any run: a model "agrees with Qwen" when under 0.01% of
its pairs are at or above 0.5 and under 0.5% are at or above 0.2, on all probe tokens. Nothing else is read from the
table.

The tool only reads the files. It refuses a file that is missing or that does not have the layers, the pair counts or
the settings it needs, and an output that exists with other content.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from expert_soup import feas_render, feas_state
from expert_soup.feas_defs import FeasibilityError
from expert_soup.feas_models_tiers import RATES, SOUP_ARMS, level0_means, pair_shares
from expert_soup.feas_reader import sha256_file
from expert_soup.feas_state import canonical_json, write_result

AGREE_AT_05 = 0.0001  # A0.28: under 0.01% of the pairs at or above 0.5
AGREE_AT_02 = 0.005  # A0.28: under 0.5% of the pairs at or above 0.2
KEY_MEASURES = ("difference ratio both", "sign agreement both", "weight cosine both", "mean-expert ratio both")


class SummaryError(FeasibilityError):
    """A result file that the summary cannot use as it is. The message names the file and the item."""


def read_json(path: Path) -> dict[str, Any]:
    if not Path(path).is_file():
        raise SummaryError(f"{path} not found")
    try:
        return json.loads(Path(path).read_text())
    except json.JSONDecodeError as error:
        raise SummaryError(f"{path}: not a JSON file ({error})") from error


def _need(doc: Mapping[str, Any], path: str, *keys: str) -> Any:
    value: Any = doc
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            raise SummaryError(f"{path}: `{'.'.join(keys)}` is missing (at `{key}`)")
        value = value[key]
    return value


def agrees(shares: Mapping[str, float | None]) -> bool:
    """The reading convention of A0.28 on the shares of pairs at or above 0.5 and 0.2 (strictly under the limits)."""
    s05, s02 = shares["ge_0.5"], shares["ge_0.2"]
    if s05 is None or s02 is None:
        raise SummaryError("the model has no pair: the reading convention has nothing to read")
    return s05 < AGREE_AT_05 and s02 < AGREE_AT_02


def _pairs_block(pooled: Mapping[str, Any]) -> dict[str, Any]:
    shares = pair_shares(pooled["all"], pooled["pairs"])
    return {
        "pairs": pooled["pairs"],
        "counts": {t: pooled["all"][t] for t in ("ge_0.1", "ge_0.2", "ge_0.5")},
        "shares": shares,
        "max": pooled["all"]["max"],
        "p99": pooled["all"]["p99"],
        "p99_9": pooled["all"]["p99_9"],
        "coselected": {
            "eligible_pairs": pooled["coselected"]["eligible_pairs"],
            "counts": {t: pooled["coselected"][t] for t in ("ge_0.1", "ge_0.2", "ge_0.5")},
        },
        "agrees": agrees(shares),
    }


def _mean_removal(layers: Mapping[Any, Mapping[str, Any]], rates: Sequence[int]) -> dict[str, Any]:
    out = {}
    for rate in rates:
        shares = [
            layer["removal"][str(rate)]["shares"] if "removal" in layer else layer["rates"][str(rate)]["shares"]
            for layer in layers.values()
        ]
        out[str(rate)] = {
            key: float(np.mean([s[key] for s in shares]))
            for key in ("gate_calibration", "selection_calibration", "gate_probe", "selection_probe")
        }
    return out


def _mean_rows(per_arm: Mapping[str, Mapping[int, Sequence[Mapping[str, Any]]]]) -> dict[str, Any]:
    """Means over the new rows of each arm. `per_arm[arm]` maps a layer to its groups. A group with no row (A0.29)
    counts as a new-row share of 0 and keeps its members' share; the groups without a row are counted."""
    out = {}
    for arm, by_layer in per_arm.items():
        groups = [g for layer in by_layer.values() for g in layer]
        if not groups:
            raise SummaryError(f"{arm}: no group in any layer")
        without = {k: [g for g in layer if g.get("no_row")] for k, layer in by_layer.items()}
        out[arm] = {
            "rows": len(groups),
            "groups_without_row": sum(len(v) for v in without.values()),
            "layers_with_no_row": sorted(int(k) for k, v in without.items() if v),
            "experts_without_row": sum(len(g["member_ids"]) for v in without.values() for g in v),
            "share_new": float(np.mean([0.0 if g.get("no_row") else g["share_new"] for g in groups])),
            "share_members": float(np.mean([g["share_members"] for g in groups])),
        }
    return out


def _never_selected(per_layer: Mapping[Any, int]) -> dict[str, Any]:
    return {
        "total": sum(per_layer.values()),
        "layers_with_any": sum(1 for v in per_layer.values() if v),
        "layers": {str(k): v for k, v in per_layer.items()},
    }


def qwen_full_row(
    level0: Mapping[str, Any],
    pairs: Mapping[str, Any],
    level1: Mapping[str, Any],
    share: Mapping[str, Any],
    paths: Mapping[str, Path],
) -> dict[str, Any]:
    layers0 = {int(k): v for k, v in _need(level0, str(paths["level0"]), "layers").items()}
    layers1 = _need(level1, str(paths["level1"]), "layers")
    pooled = _need(pairs, str(paths["pairs"]), "pooled")
    settings = _need(pairs, str(paths["pairs"]), "settings")
    if sorted(int(k) for k in layers1) != sorted(layers0):
        raise SummaryError(f"{paths['level1']}: its layers are not those of {paths['level0']}")
    stock = _need(share, str(paths["share"]), "stock")
    names = {"S1-avg": "S1-avg.r50", "S4-avg": "S4-avg.r50"}
    for name in names.values():
        if name not in stock:
            raise SummaryError(f"{paths['share']}: `stock.{name}` is missing")
    rows = _mean_rows(
        {arm: {layer["layer"]: layer["groups"] for layer in stock[name]["layers"]} for arm, name in names.items()}
    )
    never = _never_selected(
        {
            int(k): v["r1"]["n_experts"] - v["r1"]["n_selected"]
            for k, v in sorted(layers1.items(), key=lambda kv: int(kv[0]))
        }
    )
    return {
        "never_selected": never,
        "label": "Qwen3.5-35B-A3B, full precision (vendor bf16)",
        "short": "Qwen full",
        "layers": len(layers0),
        "experts": settings["experts"],
        "top_k": settings["top_k"],
        "level0": level0_means(layers0),
        "pairs": _pairs_block(pooled),
        "removal": _mean_removal(layers1, (25, 50)),
        "new_rows": rows,
        "notes": [
            "removed shares: Level 1 has the rates 25% and 50% only",
            "new rows: the selection share of A0.24-A0.25 on the 2,048 probe tokens, 50% removed; the committed tool "
            "stops on a group whose members were never selected and its files cover all layers, so no group is "
            "without a row (A0.29)",
            "experts never selected: the experts of a layer minus the experts selected at least once, from Level 1",
        ],
    }


def qwen_control_row(control: Mapping[str, Any], path: Path, never_selected: Mapping[str, Any]) -> dict[str, Any]:
    layers = {int(k): v for k, v in _need(control, str(path), "tier1", "layers").items()}
    settings = _need(control, str(path), "meta", "settings")
    return {
        "label": "Qwen3.5-35B-A3B, dequantized 4-bit weights (control)",
        "short": "Qwen 4-bit",
        "layers": len(layers),
        "experts": settings["experts"],
        "top_k": settings["top_k"],
        "level0": _need(control, str(path), "tier1", "level0"),
        "pairs": _pairs_block(_need(control, str(path), "pairs", "pooled")),
        "removal": None,
        "new_rows": None,
        "never_selected": dict(never_selected),
        "notes": [
            "removed shares and new rows: A0.28 repeats the Level 0 measures and the pair counts only on this row",
            "experts never selected: those of the calibration run, which is the same as for the full-precision row",
        ],
    }


def model_row(name: str, folder: Path) -> dict[str, Any]:
    tier1, tier2 = read_json(folder / "tier1.json"), read_json(folder / "tier2.json")
    p1, p2 = str(folder / "tier1.json"), str(folder / "tier2.json")
    layers1 = {int(k): v for k, v in _need(tier1, p1, "layers").items()}
    layers2 = _need(tier2, p2, "layers")
    if sorted(int(k) for k in layers2) != sorted(layers1):
        raise SummaryError(f"{p2}: its layers are not those of {p1}")
    if tier1["model"] != name or tier2["model"] != name:
        raise SummaryError(
            f"{folder}: the files are of the models {tier1['model']!r} and {tier2['model']!r}, not {name!r}"
        )
    settings = _need(tier2, p2, "meta", "settings")
    rows = _mean_rows({arm: {int(k): layer["rows"][arm] for k, layer in layers2.items()} for arm in SOUP_ARMS})
    never_per_layer = {int(k): v["never_selected"]["count"] for k, v in layers2.items()}
    never = tier2.get("never_selected")
    if not isinstance(never, Mapping):
        raise SummaryError(f"{p2}: `never_selected` is missing")
    notes = [
        f"{arm} has {r['groups_without_row']} groups without a row (members never selected) in layers "
        f"{', '.join(str(k) for k in r['layers_with_no_row'])}, {r['experts_without_row']} experts in them (A0.29)"
        for arm, r in rows.items()
        if r["groups_without_row"]
    ]
    return {
        "label": f"{_need(tier2, p2, 'meta', 'hf_repo')} (dequantized 4-bit weights)",
        "short": name,
        "layers": len(layers1),
        "experts": settings["experts"],
        "top_k": settings["top_k"],
        "level0": level0_means(layers1),
        "pairs": _pairs_block(_need(tier2, p2, "pairs", "pooled")),
        "removal": _mean_removal(layers2, RATES),
        "new_rows": rows,
        "never_selected": _never_selected(never_per_layer),
        "notes": notes,
    }


def shared_block(path: Path | None, raw_pairs: int) -> dict[str, Any] | None:
    """The shared-component measures of A0.30 of a row from its `shared.json`: the centered pair counts as counts and
    shares with the reading convention, the cosine of each expert's output with the mean output, the norm share."""
    if path is None:
        return None
    doc = read_json(path)
    pooled = _need(doc, str(path), "pairs", "pooled")
    if pooled["pairs"] != raw_pairs:
        raise SummaryError(
            f"{path}: the centered pairs have {pooled['pairs']:,} pairs, the raw pair counts {raw_pairs:,}"
        )
    block = _pairs_block(pooled)
    cosine = _need(doc, str(path), "expert_cosine")
    share = _need(doc, str(path), "norm_share")
    return {
        "pairs": block,
        "expert_cosine": {k: cosine[k] for k in ("n", "q05", "q50", "q95", "mean")},
        "norm_share": {k: share[k] for k in ("mean", "min", "max")},
        "layers": len(_need(doc, str(path), "layers")),
    }


def reading_line(row: Mapping[str, Any], *, centered: bool = False) -> str:
    """The line of the reading convention of A0.28 for one row (for its centered pairs, A0.30, with `centered`)."""
    block = row["shared"]["pairs"] if centered else row["pairs"]
    shares = block["shares"]
    label = "centered pairs: agrees with Qwen" if centered else "agrees with Qwen"
    return (
        f"{row['short']}: {label}: {'yes' if block['agrees'] else 'no'} "
        f"(share at or above 0.5 = {100 * shares['ge_0.5']:.4f}%, "
        f"share at or above 0.2 = {100 * shares['ge_0.2']:.4f}%)"
    )


def build_summary(rows: Sequence[Mapping[str, Any]], inputs: Mapping[str, str]) -> dict[str, Any]:
    return {
        "format": feas_state.FORMAT,
        "tool": "expert_soup.feas_models_summary",
        "amendment": "A0.28 summary: one row per model, key measures, reading convention",
        "convention": {
            "text": "A model agrees with Qwen when under 0.01% of its pairs are at or above 0.5 and under 0.5% are at "
            "or above 0.2, on all probe tokens (A0.28)",
            "share_at_or_above_0.5_under": AGREE_AT_05,
            "share_at_or_above_0.2_under": AGREE_AT_02,
        },
        "rows": [dict(r) for r in rows],
        "reading": [reading_line(r) for r in rows],
        "centered_reading": [reading_line(r, centered=True) for r in rows if r.get("shared") is not None],
        "inputs": dict(inputs),
        **feas_state.git_state(),
    }


# ---- the text -----------------------------------------------------------------------------------------------------


def _pct(x: float | None, digits: int = 4) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def _cell_pairs_of(block: Mapping[str, Any], key: str) -> str:
    return f"{block['counts'][key]:,} ({_pct(block['shares'][key])})"


def _cell_pairs(row: Mapping[str, Any], key: str) -> str:
    return _cell_pairs_of(row["pairs"], key)


def _cell_removed(row: Mapping[str, Any], kind: str) -> str:
    if row["removal"] is None:
        return "n/a"
    parts = []
    for rate in RATES:
        entry = row["removal"].get(str(rate))
        parts.append("n/a" if entry is None else f"{entry[kind]:.3f}")
    return " / ".join(parts)


def _cell_rows(row: Mapping[str, Any], key: str) -> str:
    if row["new_rows"] is None:
        return "n/a"
    return " / ".join(_pct(row["new_rows"][arm][key], 2) for arm in SOUP_ARMS)


def _cell_no_row(row: Mapping[str, Any]) -> str:
    if row["new_rows"] is None:
        return "n/a"
    return " / ".join(str(row["new_rows"][arm]["groups_without_row"]) for arm in SOUP_ARMS)


def render_summary(doc: Mapping[str, Any]) -> str:
    rows = doc["rows"]
    header = [
        "model (weights)", "MoE layers x experts, top-k", *[m.replace(" both", "") for m in KEY_MEASURES],
        "pairs", "at or above 0.5", "at or above 0.2", "at or above 0.1", "max", "p99.9",
        "co-selected: eligible, at or above 0.5, 0.2",
        "removed selections, 25 / 50 / 75%", "removed gate mass, 25 / 50 / 75%",
        "new row share, S1-avg / S4-avg", "members share, S1-avg / S4-avg",
        "groups with no row (A0.29), S1-avg / S4-avg", "experts never selected (layers with any)",
    ]  # fmt: skip
    body = []
    for r in rows:
        co = r["pairs"]["coselected"]
        body.append(
            [
                r["short"], f"{r['layers']} x {r['experts']}, top-{r['top_k']}",
                *[feas_render.f3(r["level0"][m]) for m in KEY_MEASURES],
                f"{r['pairs']['pairs']:,}",
                _cell_pairs(r, "ge_0.5"), _cell_pairs(r, "ge_0.2"), _cell_pairs(r, "ge_0.1"),
                f"{r['pairs']['max']:.4f}", f"{r['pairs']['p99_9']:.4f}",
                f"{co['eligible_pairs']:,}, {co['counts']['ge_0.5']}, {co['counts']['ge_0.2']}",
                _cell_removed(r, "selection_calibration"), _cell_removed(r, "gate_calibration"),
                _cell_rows(r, "share_new"), _cell_rows(r, "share_members"), _cell_no_row(r),
                f"{r['never_selected']['total']} ({r['never_selected']['layers_with_any']} of {r['layers']})",
            ]
        )  # fmt: skip
    shared_header = [
        "model (weights)", "centered: at or above 0.5", "at or above 0.2", "at or above 0.1", "max", "p99.9",
        "co-selected: at or above 0.5, 0.2", "cosine with the mean output, mean (q05 to q95)",
        "norm share of the mean output, mean (smallest to largest layer)",
    ]  # fmt: skip
    shared_body = []
    for r in rows:
        sh = r.get("shared")
        if sh is None:
            shared_body.append([r["short"], *["n/a"] * (len(shared_header) - 1)])
            continue
        cp, cos, ns = sh["pairs"], sh["expert_cosine"], sh["norm_share"]
        shared_body.append(
            [
                r["short"], _cell_pairs_of(cp, "ge_0.5"), _cell_pairs_of(cp, "ge_0.2"), _cell_pairs_of(cp, "ge_0.1"),
                f"{cp['max']:.4f}", f"{cp['p99_9']:.4f}",
                f"{cp['coselected']['counts']['ge_0.5']}, {cp['coselected']['counts']['ge_0.2']}",
                f"{cos['mean']:.3f} ({cos['q05']:.3f} to {cos['q95']:.3f})",
                f"{ns['mean']:.3f} ({ns['min']:.3f} to {ns['max']:.3f})",
            ]
        )  # fmt: skip
    out = [
        "# A0.28 summary: one row per model",
        "",
        "Exploratory (A0.28). It supports no claim of section 1 of the protocol. Generated by "
        "`expert_soup.feas_models_summary` from the result files named at the end.",
        "",
        "Weight measures: mean over the MoE layers of the per-layer median, both tensors together (Level 0 raw "
        "definitions). Pair counts: all the pairs of all the MoE layers, on all probe tokens, as counts and as shares "
        "of "
        "all pairs. Removed selections and gate mass: the REAP kept set, mean over the layers of the share on all "
        "calibration tokens. New row share: mean over the new rows of the share of probe tokens whose top-k holds the "
        "row, 50% removed; members share: the share whose top-k in the full model holds a member.",
        "",
        *feas_render.table(header, body),
        "",
        "## Shared component (A0.30)",
        "",
        "On the 2,048 probe tokens, on the expert inputs: the pair counts on the outputs minus the mean output over "
        "all "
        "the experts of the layer (centered pairs; counts and shares of all pairs), the mean over all experts of the "
        "cosine between an expert's output and the mean output (q05 to q95 over all experts in brackets), and the "
        "share of the summed squared norm that the mean output carries (mean over layers, smallest to largest layer). "
        "No reading is fixed for the last two.",
        "",
        *feas_render.table(shared_header, shared_body),
        "",
        "## Reading convention of A0.28",
        "",
        doc["convention"]["text"] + ".",
        "",
        *[f"- {line}" for line in doc["reading"]],
        "",
        "## Centered pairs, reading convention of A0.30",
        "",
        "The same convention applied to the centered pairs, in its own line (A0.30).",
        "",
        *([f"- {line}" for line in doc["centered_reading"]] or ["- not computed for any row"]),
        "",
        "## Notes",
        "",
    ]
    for r in rows:
        for note in r["notes"]:
            out.append(f"- {r['short']}: {note}")
    out += ["", "## Inputs", "", *[f"- `{name}`: SHA-256 `{digest}`" for name, digest in doc["inputs"].items()]]
    return "\n".join(out) + "\n"


# ---- command line -------------------------------------------------------------------------------------------------


def run_summary(
    level0: Path,
    pairs: Path,
    level1: Path,
    share: Path,
    control: Path,
    models: Mapping[str, Path],
    out: Path,
    *,
    shared_qwen_full: Path | None = None,
    shared_qwen_4bit: Path | None = None,
) -> dict[str, Any]:
    paths = {"level0": level0, "pairs": pairs, "level1": level1, "share": share}
    full = qwen_full_row(read_json(level0), read_json(pairs), read_json(level1), read_json(share), paths)
    rows = [full, qwen_control_row(read_json(control), control, full["never_selected"])]
    inputs = {str(p): sha256_file(p) for p in (level0, pairs, level1, share, control)}
    shared_paths: list[Path | None] = [shared_qwen_full, shared_qwen_4bit]
    for name, folder in models.items():
        rows.append(model_row(name, folder))
        for file in ("tier1.json", "tier2.json"):
            inputs[str(folder / file)] = sha256_file(folder / file)
        shared_paths.append(folder / "shared.json" if (folder / "shared.json").is_file() else None)
    for row, path in zip(rows, shared_paths, strict=True):
        row["shared"] = shared_block(path, row["pairs"]["pairs"])
        if path is not None:
            inputs[str(path)] = sha256_file(path)
    doc = build_summary(rows, inputs)
    write_result(out / "summary.json", canonical_json(doc))
    write_result(out / "summary.md", render_summary(doc))
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m expert_soup.feas_models_summary", description=__doc__.split("\n\n")[0]
    )
    for name in ("level0", "pairs", "level1", "share", "control"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--shared-qwen-full", default=None, help="shared.json of Qwen full precision (A0.30)")
    parser.add_argument("--shared-qwen-4bit", default=None, help="shared.json of Qwen 4-bit (A0.30)")
    parser.add_argument(
        "--model", action="append", default=[], metavar="NAME=FOLDER", help="a new model and its result folder"
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        models = {}
        for item in args.model:
            name, _, folder = item.partition("=")
            if not folder:
                raise SummaryError(f"--model {item!r}: expected NAME=FOLDER")
            models[name] = Path(folder)
        run_summary(
            Path(args.level0),
            Path(args.pairs),
            Path(args.level1),
            Path(args.share),
            Path(args.control),
            models,
            Path(args.out),
            shared_qwen_full=Path(args.shared_qwen_full) if args.shared_qwen_full else None,
            shared_qwen_4bit=Path(args.shared_qwen_4bit) if args.shared_qwen_4bit else None,
        )
    except (FeasibilityError, FileExistsError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{args.out}: summary written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
