"""A small synthetic results tree for the tests of `analysis/`: same file names and keys as the real one, tiny values.

Design items: math 4, code 2, short_qa 2, classification 2 (10 in all). `CORRECT` gives the number of correct items of
each cell; the first k items of a cell are scored 1, so that the paired counts of two cells are computed by hand
(only_first = max(0, ka - kb) item by item).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

FAMILIES = ("math", "code", "short_qa", "classification")
ITEMS = {"math": 4, "code": 2, "short_qa": 2, "classification": 2}

# (base folder, arm, rate, draw) -> correct items per family (math, code, short_qa, classification)
CORRECT: dict[tuple[str, str, int, int], tuple[int, int, int, int]] = {
    ("design", "Full", 0, 0): (4, 2, 1, 2),
    ("design", "P-REAP", 50, 1): (3, 1, 1, 2),
    ("design", "B-zero", 50, 1): (3, 2, 1, 1),
    ("design", "B-soup4-align", 50, 1): (4, 2, 1, 1),
    ("design", "B-soup4-TIES", 50, 1): (0, 0, 0, 0),
    ("design", "S1-avg", 50, 1): (4, 2, 1, 2),
    ("design", "B-soup1", 50, 1): (3, 2, 1, 1),
    ("design", "B-soup4", 50, 1): (3, 2, 1, 1),
    ("design", "B-soup4", 75, 1): (2, 1, 1, 0),
    ("design", "B-soup4-TIES", 75, 1): (0, 0, 0, 0),
    ("design", "B-zero", 75, 1): (2, 1, 1, 0),
    ("design", "P-REAP", 75, 1): (3, 1, 0, 1),
    ("design", "B-soup4-align", 75, 1): (2, 2, 1, 0),
    ("gemma4/design", "Full", 0, 0): (4, 2, 1, 2),
    ("gemma4/design", "P-REAP", 50, 1): (3, 1, 1, 2),
    ("gemma4/design", "P-REAP", 50, 2): (4, 1, 1, 2),
    ("gemma4/design", "B-zero", 50, 1): (3, 1, 0, 1),
    ("gemma4/design", "B-zero", 50, 2): (4, 1, 0, 2),
    ("gemma4/design", "B-soup4-align", 50, 1): (4, 2, 1, 2),
    ("gemma4/design", "B-soup4-align", 50, 2): (4, 1, 1, 2),
    ("gemma4/design", "S1-avg", 50, 1): (3, 1, 0, 2),
    ("gemma4/design", "S1-zero", 50, 1): (3, 1, 1, 2),
    ("gemma4/design", "S1-rep", 50, 1): (0, 0, 0, 0),
    ("gemma4/design", "B-soup1", 50, 1): (3, 1, 0, 1),
    ("gemma4/design", "B-soup1", 75, 1): (0, 0, 0, 0),
    ("gemma4/design", "B-zero", 75, 1): (0, 0, 0, 0),
    ("gemma4/design", "B-zero", 75, 2): (0, 0, 0, 1),
    ("gemma4/design", "B-soup4-align", 75, 1): (1, 0, 0, 2),
    ("gemma4/design", "B-soup4-align", 75, 2): (1, 0, 0, 0),
    ("gemma4/design", "P-REAP", 75, 1): (1, 0, 0, 1),
    ("gemma4/design", "P-REAP", 75, 2): (1, 0, 0, 1),
    ("nemotron/design", "Full", 0, 0): (4, 2, 2, 2),
    ("nemotron/design", "P-REAP", 50, 1): (3, 1, 1, 2),
    ("nemotron/design", "B-zero", 50, 1): (3, 2, 1, 1),
    ("nemotron/design", "B-soup1", 50, 1): (0, 2, 1, 1),
    ("nemotron/design", "B-soup4-align", 50, 1): (4, 2, 2, 1),
    ("nemotron/design", "P-REAP", 75, 1): (2, 1, 1, 1),
    ("nemotron/design", "B-zero", 75, 1): (2, 1, 0, 1),
    ("nemotron/design", "B-soup1", 75, 1): (0, 1, 0, 1),
    ("nemotron/design", "B-soup4-align", 75, 1): (3, 1, 0, 1),
}


def write_json(root: Path, rel: str, obj: Any) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    return path


def write_text(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def run_rel(base: str, arm: str, rate: int, draw: int) -> str:
    return f"runs/{base}/{arm}/r{rate}/D{draw}"


def write_run(root: Path, base: str, arm: str, rate: int, draw: int, correct: tuple[int, ...]) -> None:
    folder = run_rel(base, arm, rate, draw)
    write_json(root, f"{folder}/meta.json", {"arm": arm, "rate": rate, "draw": draw, "role": "design", "schema": 1})
    for family, k in zip(FAMILIES, correct, strict=True):
        rows = [
            {
                "arm": arm,
                "rate": rate,
                "draw": draw,
                "role": "design",
                "family": family,
                "item_id": 100 + i,
                "output": "x",
                "score": 1 if i < k else 0,
                "aux": {},
                "format": {"empty": False, "cut": False, "repeat": False, "unparseable": False},
            }
            for i in range(ITEMS[family])
        ]
        write_text(root, f"{folder}/records.{family}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))


BASELINE_CORRECT = (0, 0, 0, 1)  # the one label scores on one of the two classification items
BASELINE_DIR = "feasibility/baseline/No-model-design"


def write_baseline(root: Path) -> None:
    """The records of the no-model baseline: an empty answer for three families, one label for classification."""
    write_json(root, f"{BASELINE_DIR}/meta.json", {"arm": "No-model", "rate": 0, "draw": 0, "role": "design"})
    for family, k in zip(FAMILIES, BASELINE_CORRECT, strict=True):
        rows = [
            {
                "arm": "No-model",
                "rate": 0,
                "draw": 0,
                "role": "design",
                "family": family,
                "item_id": i,
                "output": "World" if family == "classification" else "",
                "score": 1 if i < k else 0,
                "aux": {},
                "format": {"empty": family != "classification", "cut": False, "repeat": False, "unparseable": False},
            }
            for i in range(ITEMS[family])
        ]
        write_text(root, f"{BASELINE_DIR}/records.{family}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))


# the pairs that `feasibility/models/nemotron/tier3.json` lists in `pooled`: (first, second)
NEMOTRON_POOLED = (("B-zero", "P-REAP"), ("B-soup1", "B-zero"), ("B-soup4-align", "B-zero"))
NEMOTRON_ARMS = ("P-REAP", "B-zero", "B-soup1", "B-soup4-align")
NEMOTRON_AUDIT = "feasibility/models/nemotron/tier3/logs/rescore.audit.out"


def _nemotron_k(arm: str, rate: int) -> tuple[int, ...]:
    return CORRECT[("nemotron/design", arm, 0 if arm == "Full" else rate, 0 if arm == "Full" else 1)]


def write_nemotron(root: Path, items: dict[str, int]) -> None:
    """`tier3.json`, the rescore file, the audit log and the parity files of the Nemotron runs (A0.36, A0.37)."""
    fam_points = {f: 100.0 / ITEMS[f] for f in FAMILIES}
    rates: dict[str, Any] = {}
    stop_lines: list[dict[str, Any]] = []
    for rate in (50, 75):
        scores = {a: cell(_nemotron_k(a, rate)) for a in ("Full", *NEMOTRON_ARMS)}
        pooled = []
        for first, second in NEMOTRON_POOLED:
            ka, kb = _nemotron_k(first, rate), _nemotron_k(second, rate)
            pooled.append(
                {
                    "first": first,
                    "second": second,
                    "items": sum(ITEMS.values()),
                    "only_first": sum(max(0, a - b) for a, b in zip(ka, kb, strict=True)),
                    "only_second": sum(max(0, b - a) for a, b in zip(ka, kb, strict=True)),
                }
            )
        rates[str(rate)] = {"arms": ["Full", *NEMOTRON_ARMS], "rate_percent": rate, "scores": scores, "pooled": pooled}
        for arm in ("B-soup1", "B-soup4-align"):
            for family, ka, kb in zip(FAMILIES, _nemotron_k(arm, rate), _nemotron_k("B-zero", rate), strict=True):
                stop_lines.append(
                    {
                        "arm": arm,
                        "family": family,
                        "rate_percent": rate,
                        "reference": "B-zero",
                        "difference_points": (ka - kb) * fam_points[family],
                        "ahead": (ka - kb) * fam_points[family] >= 8.0,
                    }
                )
    write_json(
        root,
        "feasibility/models/nemotron/tier3.json",
        {
            "amendment": "A0.36",
            "calibration_draw": 1,
            "calibration_prompts": 96,
            "design_items": items,
            "rates": rates,
            "second_draw": None,
            "stop_rule": {"lines": stop_lines, "reference": "B-zero", "threshold_points": 8.0},
            "thresholds": {"resolution_points": 8.0, "stop_rule_points": 8.0, "wide_margin_points": 16.0},
        },
    )
    runs = [
        {
            "run": f"nemotron/design/{arm}/r{rate}/D{draw}",
            "code_records": ITEMS["code"],
            "stored_correct": k[1],
            "recomputed_correct": k[1],
            "mismatches": [],
        }
        for (base, arm, rate, draw), k in sorted(CORRECT.items())
        if base == "nemotron/design"
    ]
    write_json(
        root,
        "feasibility/models/nemotron/tier3.rescore.json",
        {"runs": runs, "totals": {"code_records": len(runs) * ITEMS["code"], "mismatches": 0, "runs": len(runs)}},
    )
    write_text(
        root,
        NEMOTRON_AUDIT,
        f"{len(runs) * sum(ITEMS.values())} records checked, 0 summary scores filled from the verdicts, "
        "0 mismatches found, 0 fixed\ncut or repeated answers, B-zero r50 D1 code: 1, of which scored as correct: 0\n",
    )
    for arm in NEMOTRON_ARMS:
        for rate in (50, 75):
            rows = [{"layer": la, "within": True} for la in (1, 11, 22)]
            write_json(
                root,
                f"feasibility/models/nemotron/tier3/specs/{arm}.r{rate}.parity.json",
                {"arm": arm, "rate": rate, "passed": True, "tolerance": 1e-05, "rows": rows},
            )


def cell(arm_correct: tuple[int, ...]) -> dict[str, dict[str, int]]:
    return {f: {"correct": k, "n": ITEMS[f]} for f, k in zip(FAMILIES, arm_correct, strict=True)}


def scores_for(base: str, rate: int, draw: int = 1, arms: tuple[str, ...] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for (b, arm, r, d), k in CORRECT.items():
        if (
            b == base
            and (r == rate or (arm == "Full" and r == 0))
            and (d in (draw, 0))
            and (arms is None or arm in arms)
        ):
            out[arm] = cell(k)
    return out


def dist(q05: float, q25: float, q50: float, q75: float, q95: float, mean: float, n: int) -> dict[str, float]:
    return {"q05": q05, "q25": q25, "q50": q50, "q75": q75, "q95": q95, "mean": mean, "n": n}


def row(short: str, layers: int, experts: int, top_k: int, scale: float) -> dict[str, Any]:
    pooled_pairs = layers * experts * (experts - 1) // 2
    counts = {"ge_0.1": int(10 * scale), "ge_0.2": int(4 * scale), "ge_0.5": int(scale)}
    cen = {"ge_0.1": int(5 * scale), "ge_0.2": int(2 * scale), "ge_0.5": 0}
    return {
        "short": short,
        "layers": layers,
        "experts": experts,
        "top_k": top_k,
        "level0": {
            "weight cosine both": 0.0021 * scale,
            "sign agreement both": 0.5007,
            "mean-expert ratio both": 0.0761,
            "difference ratio both": 0.9971,
        },
        "pairs": {
            "pairs": pooled_pairs,
            "counts": counts,
            "shares": {k: v / pooled_pairs for k, v in counts.items()},
            "max": 0.1649 * scale,
            "p99_9": 0.0625,
        },
        "shared": {
            "pairs": {
                "pairs": pooled_pairs,
                "counts": cen,
                "shares": {k: v / pooled_pairs for k, v in cen.items()},
                "max": 0.3,
                "p99_9": 0.05,
            },
            "norm_share": {"mean": 0.0079 * scale, "min": 0.004, "max": 0.04},
            "expert_cosine": {"mean": 0.0861},
        },
        "new_rows": {
            "S1-avg": {"share_new": 0.0003 * scale, "share_members": 0.8830},
            "S4-avg": {"share_new": 0.0104, "share_members": 0.3308},
        },
        "removal": {
            "50": {"gate_calibration": 0.2931 * scale, "selection_calibration": 0.3421},
        },
    }


def layer_series(n_layers: int, scale: float, first_layer: int = 0) -> list[dict[str, Any]]:
    """Per-layer pair distributions as the study's tools write them (`distribution` and `all`)."""
    out = []
    for i in range(n_layers):
        out.append(
            {
                "layer": first_layer + 2 * i,
                "pairs": 100,
                "distribution": dist(-0.01, 0.0, 0.003 + 0.0001 * i, 0.007, 0.015 + 0.01 * scale, 0.004, 100),
                "all": {
                    "ge_0.1": i,
                    "ge_0.2": i // 2,
                    "ge_0.5": 0,
                    "max": 0.2 + 0.2 * scale + 0.01 * i,
                    "n": 100,
                    "p99": 0.03,
                    "p99_9": 0.06 + 0.01 * scale,
                },
            }
        )
    return out


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_tree(root: Path) -> None:
    """Write every file that `paper_numbers.collect` reads, from `CORRECT` and a few typed values."""
    items = {**ITEMS, "total": sum(ITEMS.values())}
    write_baseline(root)
    for (base, arm, rate, draw), k in CORRECT.items():
        write_run(root, base, arm, rate, draw, k)

    q50 = scores_for("design", 50)
    q75 = scores_for("design", 75)
    write_json(
        root,
        "feasibility/level2.json",
        {
            "design_items": items,
            "calibration_prompts": 96,
            "calibration_draw": 1,
            "thresholds": {"resolution_points": 8.0, "wide_margin_points": 16.0, "collapse_kept_below_percent": 50.0},
            "token_limits": {"classification": 8, "code": 2048, "math": 2048, "short_qa": 32, "summary": 120},
            "scores": {a: v for a, v in q50.items() if a in ("Full", "P-REAP", "B-zero", "S1-avg")},
            "rate75": {"scores": {a: v for a, v in q75.items() if a in ("Full", "P-REAP", "B-zero")}},
            "closing": {
                "rates": {
                    "50": {
                        "scores": {a: v for a, v in q50.items() if a in ("B-soup4-align", "B-soup4-TIES", "B-zero")}
                    },
                    "75": {"scores": {a: v for a, v in q75.items() if a in ("B-soup4-align",)}},
                }
            },
        },
    )
    g50 = scores_for("gemma4/design", 50)
    g75 = scores_for("gemma4/design", 75)
    write_json(
        root,
        "feasibility/models/gemma4/tier3.json",
        {
            "design_items": items,
            "calibration_prompts": 96,
            "thresholds": {"resolution_points": 8.0, "stop_rule_points": 8.0, "wide_margin_points": 16.0},
            "rates": {"50": {"scores": g50}, "75": {"scores": g75}},
        },
    )
    write_json(
        root,
        "feasibility/level2/pairs.json",
        {
            "settings": {"probe_tokens": 2048, "thresholds": [0.1, 0.2, 0.5], "similar_pair_at": 0.5, "experts": 256},
            "layers": layer_series(40, 1.0),
        },
    )

    # rescore files: the code counts of every run
    def rescore(prefix: str, bases: tuple[str, ...]) -> dict[str, Any]:
        runs = []
        for (base, arm, rate, draw), k in sorted(CORRECT.items()):
            if base in bases:
                runs.append(
                    {
                        "run": f"{prefix}{arm}/r{rate}/D{draw}",
                        "code_records": ITEMS["code"],
                        "stored_correct": k[1],
                        "recomputed_correct": k[1],
                        "mismatches": [],
                    }
                )
        return {"runs": runs, "totals": {"code_records": len(runs) * 2, "mismatches": 0, "runs": len(runs)}}

    write_json(root, "feasibility/models/qwen-rescore.json", rescore("design/", ("design",)))
    gr = rescore("gemma4/design/", ("gemma4/design",))
    write_json(root, "feasibility/models/gemma4/tier3.rescore.json", gr)

    # summary.json and the input files whose hashes it records
    inputs: dict[str, str] = {}
    for rel, body in (
        ("feasibility/level0.json", {"a": 1}),
        ("feasibility/models/gemma4/tier2.json", {"pairs": {"layers": layer_series(30, 2.0)}}),
        ("feasibility/models/nemotron/tier2.json", {"pairs": {"layers": layer_series(23, 0.5, first_layer=1)}}),
    ):
        p = write_json(root, rel, body)
        inputs[rel] = sha256_of(p)
    write_json(
        root,
        "feasibility/models/summary.json",
        {
            "inputs": inputs,
            "rows": [
                row("Qwen full", 40, 256, 8, 1.0),
                {
                    **row("Qwen 4-bit", 40, 256, 8, 0.9),
                    "new_rows": None,
                    "removal": None,
                },  # the 4-bit control has neither
                row("gemma4", 30, 128, 8, 2.0),
                row("nemotron", 23, 128, 6, 3.0),
            ],
        },
    )
    sel_mean = {
        "groups": [
            {"members": 129.0, "share_members": 0.88304443359375, "share_new": 0.0, "share_new_max": 0.0},
        ]
    }
    write_json(
        root,
        "feasibility/level2/selection_share.json",
        {
            "stock": {"S1-avg.r50": {"mean": sel_mean, "layers": []}},
            "redirect": {"B-soup1.r50": {"mean": {"all_removed": {"members": 128.0, "share": 0.8806396484375}}}},
        },
    )
    layers = {
        str(i): {
            "rates": {
                "25": {"arms": {"P-REAP": {"error": 0.2}, "B-zero": {"error": 0.1}}},
                "50": {"arms": {"P-REAP": {"error": 0.4 + 0.001 * i}, "B-zero": {"error": 0.28 + 0.001 * i}}},
            }
        }
        for i in range(4)
    }
    write_json(root, "feasibility/level1.json", {"layers": layers})
    for rel, nl, similar in (
        ("feasibility/models/qwen-full/shared.json", 40, 0),
        ("feasibility/models/gemma4/shared.json", 30, 2),
        ("feasibility/models/nemotron/shared.json", 23, 0),
        ("feasibility/models/qwen-4bit/shared.json", 40, 0),
    ):
        write_json(
            root,
            rel,
            {
                "pairs": {
                    "pooled": {"layers": nl, "layers_with_a_similar_pair": {"all": similar, "coselected": 4}},
                    "layers": layer_series(nl, 0.2),
                }
            },
        )
    write_text(
        root,
        "feasibility/models/nemotron/facts.md",
        "# Facts sheet\n\n## Number of MoE layers\n\n"
        "- 23 of 52 layers (layers [1, 3]); the other layers are 23 mamba, 6 attention blocks.\n",
    )
    write_json(
        root,
        "checks/parity.json",
        {"arguments": {"tolerance": 1e-05}, "passed": True, "details": {"layers": [0, 13, 26, 39]}},
    )
    for base, draw_dir in (("tier3", 1), ("tier3.D2", 2)):
        for (b, arm, rate, draw), _k in CORRECT.items():
            if b == "gemma4/design" and draw == draw_dir and rate in (50, 75):
                rows = [{"layer": la, "within": True} for la in (0, 15, 29)]
                write_json(
                    root,
                    f"feasibility/models/gemma4/{base}/specs/{arm}.r{rate}.parity.json",
                    {"arm": arm, "rate": rate, "passed": True, "tolerance": 1e-05, "rows": rows},
                )
    write_nemotron(root, items)
    write_text(
        root,
        "feasibility/level2/logs/audit.closing.rescore_before_fix.out",
        "3750 records checked, 0 summary scores filled from the verdicts, 2 mismatches found, 0 fixed\n"
        "mismatch: design/B-soup4-align/r75/D1/records.code.jsonl item 79: stored score 0 {}, recomputed 1 {}\n"
        "mismatch: design/B-soup4-align/r75/D1/records.code.jsonl item 85: stored score 0 {}, recomputed 1 {}\n",
    )
