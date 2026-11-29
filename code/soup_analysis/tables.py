"""Every table and count of a report, computed from a loaded role (PROTOCOL section 9: no number is typed by hand).

`build_tables` returns one JSON-ready dict; `render_markdown` turns that dict into Markdown and reads nothing else, so
every number in the Markdown has a field in the JSON. Order is fixed (plan order, rates ascending), floats are plain
floats, and nothing in either output depends on the clock or on a random draw other than the seeded bootstrap.

Pairwise comparisons: the pairs named in the task and the "Differs from" column of A0.2, first arm minus second arm,
for every rate where both arms exist. A pair with an arm missing at a rate is listed under `skipped_comparisons`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from . import gate as gate_module
from . import inference, measures
from .data import RoleData
from .inference import N_BOOT, N_PERM, SEED
from .schema import BASELINE_ARMS, FAMILIES, FAMILY_A_ARMS, FAMILY_B_ARMS, PRIMARY_FAMILIES, RANDOM_ARM
from .selection import Selection

# (first, second): the difference is first minus second.
PAIRWISE_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("S1-avg", "S1-rep"),  # S*-avg against S*-rep: weights of the merge, routing held fixed
    ("S4-avg", "S4-rep"),
    ("S4-avg", "S4-rand"),  # groups by clustering against random groups
    ("M-fold", "P-REAP"),  # H2: fate of the removed experts
    ("B-const", "B-zero"),  # redirect format: constant against nothing
    ("B-soup1", "B-const"),  # B-soup against B-const
    ("B-soup4", "B-const"),
    ("B-soup4", "S4-avg"),  # the cost of the stock format
    ("P-HOPE", "P-REAP"),  # HOPE against REAP
    ("S1-avg", "P-REAP"),  # A0.2: the equal-budget trade
    ("S4-sal", "S4-avg"),  # A0.2: weights of the average
    ("S4-align", "S4-avg"),  # A0.2: alignment
    ("S4-TIES", "S4-avg"),  # A0.2: operator
    ("P-freq", "P-REAP"),  # A0.2: pruning rules against each other
)

_LABEL = {
    "summary": "Summary",
    "math": "Math",
    "code": "Code",
    "short_qa": "Short QA",
    "classification": "Classification",
}


def pair_name(first: str, second: str) -> str:
    return f"{first} against {second}"


def _plan_order(data: RoleData) -> list[str]:
    known = [*BASELINE_ARMS, *FAMILY_A_ARMS, *FAMILY_B_ARMS]
    present = {arm for arm, _ in data.scores}
    return [a for a in known if a in present] + sorted(present - set(known))


def _family_rows(
    data: RoleData, arm: str, rate: int, families: Sequence[str], interval: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    for row in measures.arm_rows(data, arm, rate, families):
        shown = interval["families"][row["family"]]
        rows.append(
            {
                **row,
                "in_primary": row["family"] in PRIMARY_FAMILIES,
                "score_ci95": list(shown["score_ci95"]),
                "kept_ci95": list(shown["kept_ci95"]),
            }
        )
    return rows


def _arm_entry(data: RoleData, arm: str, rate: int, families: Sequence[str], n_boot: int, seed: int) -> dict[str, Any]:
    interval = inference.arm_intervals(data, arm, rate, n_boot=n_boot, seed=seed)
    parts = measures.parts_per_build(data, arm, rate)
    return {
        "arm": arm,
        "rate": rate,
        "n_builds": data.n_builds(arm, rate),
        "primary": {
            "value": interval["primary"]["value"],
            "by_build": interval["primary"]["by_build"],
            "ci95": list(interval["primary"]["ci95"]),
        },
        "parts": {"sampled": float(parts["sampled"].mean()), "not_sampled": float(parts["not_sampled"].mean())},
        "families": _family_rows(data, arm, rate, families, interval),
        "n_boot": n_boot,
        "n_boot_used": interval["n_boot_used"],
        "n_full_zero": interval["n_full_zero"],
    }


def build_tables(
    data: RoleData,
    *,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
    seed: int = SEED,
    selection: Selection | None = None,
    families: Sequence[str] | None = None,
) -> dict[str, Any]:
    """All tables of one role. On the test role the gate is run from `selection` and its result is included."""
    if data.role == "test" and selection is None:
        raise ValueError("the test role needs the selection (analysis/selection.json) to run the gate")
    shown = [f for f in FAMILIES if f in data.scores[("Full", 0)]] if families is None else list(families)
    protocol = n_boot == N_BOOT and n_perm == N_PERM and seed == SEED
    arms = _plan_order(data)

    baselines: dict[str, Any] = {}
    for name in BASELINE_ARMS:
        if data.has(name, 0):
            entry = _arm_entry(data, name, 0, shown, n_boot, seed)
            if name == "Identity" and data.identity_differences:
                entry["differing_outputs_vs_full"] = dict(data.identity_differences)
            baselines[name] = entry
    random_rates = sorted(rate for (arm, rate) in data.scores if arm == RANDOM_ARM)
    if random_rates:
        baselines[RANDOM_ARM] = {}
        for rate in random_rates:
            entry = _arm_entry(data, RANDOM_ARM, rate, shown, n_boot, seed)
            per_seed = measures.primary_per_build(data, RANDOM_ARM, rate)
            entry["seeds"] = [
                {
                    "seed": seed_number,
                    "primary": float(per_seed[k]),
                    "families": {f: float(measures.family_scores(data.arm(RANDOM_ARM, rate)[f])[k]) for f in shown},
                }
                for k, seed_number in enumerate(range(1, len(per_seed) + 1))
            ]
            baselines[RANDOM_ARM][str(rate)] = entry

    arm_entries = [
        _arm_entry(data, arm, rate, shown, n_boot, seed)
        for arm in arms
        if arm not in BASELINE_ARMS
        for rate in sorted(r for (a, r) in data.scores if a == arm)
    ]

    comparisons: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    builds_ahead: list[dict[str, Any]] = []
    all_rates = sorted({rate for (_, rate) in data.scores if rate})
    for first, second in PAIRWISE_COMPARISONS:
        for rate in all_rates:
            missing = [a for a in (first, second) if not data.has(a, rate)]
            if missing:
                skipped.append(
                    {
                        "name": pair_name(first, second),
                        "rate": rate,
                        "reason": f"no run of {', '.join(missing)} at rate {rate}",
                    }
                )
                continue
            comparison = inference.compare(data, rate, first, second, n_boot=n_boot, seed=seed).to_dict()
            comparison["name"] = pair_name(first, second)
            comparisons.append(comparison)
            builds_ahead.append(
                {
                    "name": pair_name(first, second),
                    "rate": rate,
                    "n_ahead": comparison["draws"]["n_ahead"],
                    "n_tied": comparison["draws"]["n_tied"],
                    "n_behind": comparison["draws"]["n_behind"],
                    "of": data.n_builds(first, rate),
                }
            )

    tables: dict[str, Any] = {
        "role": data.role,
        "settings": {"n_boot": n_boot, "seed": seed, "protocol_settings": protocol},
        "n_items": {f: data.n_items(f) for f in shown},
        "source_files": len(data.sources),
        "baselines": baselines,
        "arms": arm_entries,
        "comparisons": comparisons,
        "skipped_comparisons": skipped,
        "builds_ahead": builds_ahead,
        "format_failures": measures.format_failure_rows(data),
    }
    if selection is not None:
        tables["selection"] = selection.to_dict()
        if data.role == "test":
            tables["gate"] = gate_module.run_gate(data, selection, n_boot=n_boot, n_perm=n_perm, seed=seed).to_dict()
            tables["settings"]["n_perm"] = n_perm
    return tables


# ---- Markdown ------------------------------------------------------------------------------------


def _f(x: float) -> str:
    return f"{x:.2f}"


def _ci(pair: Sequence[float]) -> str:
    return f"[{_f(pair[0])}, {_f(pair[1])}]"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _family_header(entry_families: Sequence[dict[str, Any]]) -> list[str]:
    return [_LABEL[f["family"]] + ("" if f["in_primary"] else " (outside primary)") for f in entry_families]


def _score_cells(entry: dict[str, Any], key: str) -> list[str]:
    return [f"{_f(f[key])} {_ci(f[key + '_ci95'])}" for f in entry["families"]]


def render_markdown(tables: dict[str, Any]) -> str:
    out: list[str] = []
    settings = tables["settings"]
    out.append(f"# Tables, role {tables['role']}")
    items = ", ".join(f"{_LABEL[f]} {n}" for f, n in tables["n_items"].items())
    out.append(f"Items: {items}. Source files read: {tables['source_files']}.")
    out.append(f"Bootstrap resamples: {settings['n_boot']}, seed {settings['seed']}.")
    if not settings["protocol_settings"]:
        out.append(
            "**NOT PROTOCOL SETTINGS: these tables use fewer resamples or another seed than A0.7. Do not report them.**"
        )

    baseline_entries = [e for k, e in tables["baselines"].items() if k != RANDOM_ARM]
    random_entries = list(tables["baselines"].get(RANDOM_ARM, {}).values())
    shown_entries = baseline_entries + random_entries
    if shown_entries:
        header = ["Arm", "Rate", *_family_header(shown_entries[0]["families"]), "Primary"]
        rows = [
            [
                e["arm"],
                str(e["rate"]),
                *_score_cells(e, "score"),
                f"{_f(e['primary']['value'])} {_ci(e['primary']['ci95'])}",
            ]
            for e in shown_entries
        ]
        out.append(
            "## Baselines\n\nScores are shares of items from 0 to 100, with 95% bootstrap intervals; "
            "P-random is the mean of its five seeds.\n\n" + _table(header, rows)
        )
        identity = tables["baselines"].get("Identity", {}).get("differing_outputs_vs_full")
        if identity is not None:
            cells = ", ".join(f"{_LABEL[f]} {n}" for f, n in identity.items())
            out.append(f"Identity outputs that differ from Full (invariant I1, must be 0): {cells}.")
        for entry in random_entries:
            seed_rows = [
                [str(s["seed"]), _f(s["primary"]), *[_f(v) for v in s["families"].values()]] for s in entry["seeds"]
            ]
            head = ["Seed", "Primary", *[_LABEL[f] for f in entry["seeds"][0]["families"]]]
            out.append(f"P-random seeds at rate {entry['rate']}\n\n" + _table(head, seed_rows))

    arms = tables["arms"]
    if arms:
        header = ["Arm", "Rate", *_family_header(arms[0]["families"])]
        out.append(
            "## Scores by family\n\nShare of items from 0 to 100, mean over the five builds, 95% interval.\n\n"
            + _table(header, [[e["arm"], str(e["rate"]), *_score_cells(e, "score")] for e in arms])
        )
        out.append(
            "## Kept scores by family\n\n100 x arm score / Full score on the same items, "
            "mean over builds, 95% interval.\n\n"
            + _table(header, [[e["arm"], str(e["rate"]), *_score_cells(e, "kept")] for e in arms])
        )
        n_builds = max(e["n_builds"] for e in arms)
        head = [
            "Arm",
            "Rate",
            *[f"D{d}" for d in range(1, n_builds + 1)],
            "Mean [95% CI]",
            "Sampled (Math, Code)",
            "Not sampled (Summary)",
        ]
        rows = [
            [
                e["arm"],
                str(e["rate"]),
                *[_f(v) for v in e["primary"]["by_build"]],
                f"{_f(e['primary']['value'])} {_ci(e['primary']['ci95'])}",
                _f(e["parts"]["sampled"]),
                _f(e["parts"]["not_sampled"]),
            ]
            for e in arms
        ]
        out.append(
            "## Primary measure\n\nMean of the kept scores of Summary, Math and Code, "
            "one value per build (calibration draw).\n\n" + _table(head, rows)
        )

    comparisons = tables["comparisons"]
    if comparisons:
        head = [
            "Comparison",
            "Rate",
            "Difference [95% CI]",
            "Lower bound (one-sided 95%)",
            "Builds ahead",
            "Range over builds",
            "Sampled [95% CI]",
            "Not sampled [95% CI]",
            "Full-zero resamples",
        ]
        rows = [
            [
                c["name"],
                str(c["rate"]),
                f"{_f(c['delta'])} {_ci(c['ci95'])}",
                _f(c["lower_bound_95"]),
                f"{c['draws']['n_ahead']} of {len(c['draws']['values'])}",
                f"{_f(c['draws']['min'])} to {_f(c['draws']['max'])}",
                f"{_f(c['parts']['sampled']['delta'])} {_ci(c['parts']['sampled']['ci95'])}",
                f"{_f(c['parts']['not_sampled']['delta'])} {_ci(c['parts']['not_sampled']['ci95'])}",
                str(c["n_full_zero"]),
            ]
            for c in comparisons
        ]
        out.append(
            "## Pairwise comparisons\n\nFirst arm minus second arm, in points of the primary measure, "
            "averaged over the five builds. "
            "Draws are described, not tested.\n\n" + _table(head, rows)
        )
        fam_head = ["Comparison", "Rate", *[_LABEL[f] for f in comparisons[0]["families"]]]
        fam_rows = [
            [
                c["name"],
                str(c["rate"]),
                *[f"{_f(v['kept_delta'])} {_ci(v['kept_ci95'])}" for v in c["families"].values()],
            ]
            for c in comparisons
        ]
        out.append("### Per-family kept-score differences\n\n" + _table(fam_head, fam_rows))
    if tables["skipped_comparisons"]:
        rows = [[s["name"], str(s["rate"]), s["reason"]] for s in tables["skipped_comparisons"]]
        out.append("### Comparisons not computed\n\n" + _table(["Comparison", "Rate", "Reason"], rows))

    failures = tables["format_failures"]
    out.append("## Format failures\n\nCounts of items per flag, summed over builds.")
    if failures:
        head = [
            "Arm",
            "Rate",
            "Family",
            "Builds",
            "Items",
            "Empty",
            "Cut",
            "Repeat",
            "Unparseable",
            "Any",
            "Cut or repeat, scored correct",
            "Empty or unparseable, scored correct (must be 0)",
        ]
        rows = [
            [
                r["arm"],
                str(r["rate"]),
                _LABEL[r["family"]],
                str(r["n_builds"]),
                str(r["n_items"]),
                str(r["empty"]),
                str(r["cut"]),
                str(r["repeat"]),
                str(r["unparseable"]),
                str(r["any"]),
                str(r["cut_or_repeat_scored_correct"]),
                str(r["empty_or_unparseable_scored_correct"]),
            ]
            for r in failures
        ]
        out.append(_table(head, rows))
    else:
        out.append("No format counts in this role.")

    if "selection" in tables and tables["role"] == "validation":
        rows = [
            [rate, r["soup_arm"], r["pruning_arm"]]
            for rate, r in sorted(tables["selection"]["rates"].items(), reverse=True)
        ]
        out.append("## Selection (validation)\n\n" + _table(["Rate", "Soup arm", "Pruning arm"], rows))
    if "gate" in tables:
        out.append(_render_gate(tables["gate"]))
    return "\n\n".join(out) + "\n"


def _yes(value: bool | None) -> str:
    return "not tested" if value is None else ("yes" if value else "no")


def _render_gate(gate: dict[str, Any]) -> str:
    rows = []
    for r in gate["rates"]:
        if not r["tested"]:
            rows.append([str(r["rate"]), r["soup_arm"], r["pruning_arm"], "not tested", "", "", "", "", "", r["state"]])
            continue
        c = r["comparison"]
        rows.append(
            [
                str(r["rate"]),
                r["soup_arm"],
                r["pruning_arm"],
                f"{_f(c['delta'])} {_ci(c['ci95'])}",
                f"{c['permutation']['p_value']:.4f}",
                _yes(r["permutation_passed"]),
                f"{r['n_builds_ahead']} of {r['n_builds']}",
                _yes(r["ahead_on_all_builds"]),
                _f(c["lower_bound_95"]),
                f"{r['state']} (gate passed: {_yes(r['passed'])})",
            ]
        )
    head = [
        "Rate",
        "Soup arm",
        "Pruning arm",
        "Difference [95% CI]",
        "p (one-sided permutation)",
        "Permutation test passed (p <= alpha)",
        "Builds ahead",
        "Ahead on all five builds",
        "Lower bound (one-sided 95%)",
        "State",
    ]
    out = [f"## Gate (test), alpha {gate['alpha']}\n\n" + _table(head, rows) + "\n\n" + gate["note"]]
    attributions = [r for r in gate["rates"] if r["attribution"] is not None]
    if attributions:
        head = [
            "Rate",
            "Soup arm",
            "Control",
            "Difference [95% CI]",
            "Lower bound (one-sided 95%)",
            "Interval excludes zero",
            "Interval above zero",
        ]
        rows = []
        for r in attributions:
            a = r["attribution"]
            c = a["comparison"]
            rows.append(
                [
                    str(r["rate"]),
                    r["soup_arm"],
                    a["control"],
                    f"{_f(c['delta'])} {_ci(c['ci95'])}",
                    _f(c["lower_bound_95"]),
                    _yes(a["interval_excludes_zero"]),
                    _yes(a["interval_above_zero"]),
                ]
            )
        out.append(
            "### Attribution (test, no test statistic)\n\nThe selected soup arm against its control. If the interval "
            "includes zero, the gain cannot be attributed to the merged weights.\n\n" + _table(head, rows)
        )
    return "\n\n".join(out)
