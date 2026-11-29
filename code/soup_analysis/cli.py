"""Command-line entry points. `tools/make_tables.py` and `tools/gate_simulation.py` call these and do nothing else."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import simulation, tables
from .gate import GateError
from .inference import N_BOOT, N_PERM
from .loading import LoadError, load_role
from .schema import ROLES, StudyPlan
from .selection import SelectionError, load_committed_selection, select_arms, write_selection

ROOT = Path(__file__).resolve().parents[2] / "measurements"  # the study root; no absolute path is written anywhere


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def make_tables_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print every table and count of a report from the record files.")
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--items", type=Path, default=ROOT / "items")
    parser.add_argument("--plan", type=Path, help="plan JSON (arms and rates); default: every arm of A0.2")
    parser.add_argument("--selection", type=Path, default=ROOT / "analysis" / "selection.json")
    parser.add_argument("--write-selection", action="store_true", help="validation only: write the selection file")
    parser.add_argument("--json", type=Path, help="where to write the JSON; default analysis/tables.<role>.json")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--n-perm", type=int, default=N_PERM)
    args = parser.parse_args(argv)
    try:
        if args.write_selection and args.role != "validation":
            raise SelectionError(
                "--write-selection is for the validation role only: the selection is made on validation"
            )
        plan = StudyPlan.from_json(args.plan) if args.plan else StudyPlan.default()
        data = load_role(args.runs, args.items, args.role, plan)
        chosen = None
        if args.role == "validation":
            chosen = select_arms(data, eligible=plan.eligible_soup_arms)
            if args.write_selection:
                write_selection(chosen, args.selection)
        elif args.role == "test":
            chosen = load_committed_selection(args.selection)
        result = tables.build_tables(data, n_boot=args.n_boot, n_perm=args.n_perm, selection=chosen)
    except (LoadError, SelectionError, GateError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    _write_json(args.json or ROOT / "analysis" / f"tables.{args.role}.json", result)
    sys.stdout.write(tables.render_markdown(result))
    return 0


def gate_simulation_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Simulate the complete gate procedure (A0.7, Power).")
    parser.add_argument("--config", type=Path, help="JSON of SimConfig fields; item counts default to the manifest")
    parser.add_argument("--manifest", type=Path, default=ROOT / "items" / "MANIFEST.json")
    parser.add_argument("--n-sims", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--grid", action="store_true", help="the standard grid of cases instead of the three scenarios")
    parser.add_argument("--json", type=Path, default=ROOT / "analysis" / "gate_simulation.json")
    args = parser.parse_args(argv)
    raw: dict[str, Any] = json.loads(args.config.read_text()) if args.config else {}
    raw.setdefault("sizes", simulation.sizes_from_manifest(args.manifest))
    for key, value in (("n_sims", args.n_sims), ("seed", args.seed)):
        if value is not None:
            raw[key] = value
    try:
        config = simulation.SimConfig.from_dict(raw)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    report = simulation.run_grid(config) if args.grid else simulation.run_report(config)
    _write_json(args.json, report)
    sys.stdout.write(simulation.render_markdown(report))
    return 0
