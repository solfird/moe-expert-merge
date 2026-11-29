"""Rescoring the code records of finished runs in the sandbox (A0.32): `python -m expert_soup.feas_models_rescore`.

A failed sandbox was once stored as a wrong answer (A0.27: the harness scored a container that did not run as a failed
test, without an error). A0.32 asks that every code record of the eleven Gemma 4 runs, and of every Qwen design run of
A0.21 to A0.27, be run again in the sandbox, and that the mismatches be reported, not corrected.

For each folder that holds a `records.code.jsonl` under a runs root (the cells `design/<arm>/r<rate>/D<draw>` and their
`repeat<N>` folders, whatever the tree: `runs/design`, `runs/limit512`, `runs/gemma4`) and for each code record:
- the format flags are recomputed from the output, the item and the token limit of the run (its `meta.json`) by the
  harness's own rule (`soup_eval.audit`), and a flag that differs is a mismatch of kind `flags`;
- an empty or unparseable answer scores 0 and is not sent to the sandbox; every other answer, a cut or repeated one
  included, is run against the item's own assertions by the harness's own function (`soup_eval.tasks.score_answer`);
- the score that comes back is compared with the stored one; a difference is a mismatch of kind `score`, with the
  status of the sandbox (`passed`, `failed`, `exec_error`, `timeout`, `no_result`, `killed`, `output_limit`).
The statuses of every run are counted, so that a run whose code answers ended without a result stands out.

Nothing is written to a record file, no mismatch is corrected: the report goes to `<out>.json` and `<out>.md` (the
files are never overwritten with other content), and the author decides. The command refuses to start unless Docker
and the pinned sandbox image are available. The output holds no time and no path of the machine: two runs on the same
records give the same bytes, when the sandbox answers the same.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from expert_soup.feas_defs import FeasibilityError
from expert_soup.feas_state import REPO_ROOT, canonical_json, write_result
from soup_eval import audit, records, sandbox, tasks
from soup_eval.items import Item
from soup_eval.sandbox import CodeVerdict

CODE = "code"
RECORDS_NAME = f"records.{CODE}.jsonl"


class RescoreError(FeasibilityError):
    """A runs folder, a record or an item that the rescoring cannot use as it is. The message names the item."""


class _Limits:
    """The token limit of a run, read from its meta file (what the audit calls `Limits`)."""

    def __init__(self, tokens: Mapping[str, int]) -> None:
        self._tokens = tokens

    def for_family(self, family: str) -> int:
        return int(self._tokens[family])


def discover_runs(root: Path) -> list[Path]:
    """Every folder under `root` that holds the code records of a run, sorted by path."""
    return sorted(p.parent for p in Path(root).rglob(RECORDS_NAME))


def _run_limits(folder: Path) -> _Limits:
    meta = folder / "meta.json"
    if not meta.is_file():
        raise RescoreError(f"{meta} not found: the token limit of the run is read from it")
    try:
        tokens = json.loads(meta.read_text())["limits"]["max_new_tokens"]
        return _Limits({CODE: int(tokens[CODE])})
    except (KeyError, TypeError, ValueError) as error:
        raise RescoreError(f"{meta}: no `limits.max_new_tokens.code` ({error!r})") from error


def rescore_run(folder: Path, items_by_id: Mapping[int, Item], code_eval: Callable[..., CodeVerdict]) -> dict[str, Any]:
    """The report of one run folder (see the module text)."""
    limits = _run_limits(folder)
    statuses: Counter[str] = Counter()
    last: dict[str, str | None] = {"status": None}  # the status of the call made for the record in hand

    def seen(code: str, setup: str, tests: Sequence[str]) -> CodeVerdict:
        verdict = code_eval(code, setup, tests)
        statuses[verdict.status] += 1
        last["status"] = verdict.status
        return verdict

    mismatches: list[dict[str, Any]] = []
    stored = recomputed = 0
    path = folder / RECORDS_NAME
    recs = sorted(records.read_records(path), key=lambda r: int(r["item_id"]))
    for rec in recs:
        item = items_by_id.get(int(rec["item_id"]))
        if item is None:
            raise RescoreError(
                f"{path} item {rec['item_id']}: the item is not in the design item file of the code family"
            )
        flags = audit._expected_flags(item, rec, limits)  # type: ignore[arg-type]
        if flags != rec["format"]:
            mismatches.append(
                {
                    "item_id": rec["item_id"],
                    "kind": "flags",
                    "stored": rec["format"],
                    "recomputed": flags,
                    "status": None,
                }
            )
        last["status"] = None
        score, _ = tasks.score_answer(item, rec["output"], flags, seen)
        status = last["status"]
        stored += int(rec["score"] == 1)
        recomputed += int(score == 1)
        if rec["score"] != score:
            mismatches.append(
                {
                    "item_id": rec["item_id"],
                    "kind": "score",
                    "stored": rec["score"],
                    "recomputed": score,
                    "status": status,
                }
            )
    calls = sum(statuses.values())
    return {
        "code_records": len(recs),
        "sandbox_calls": calls,
        "not_sent": len(recs) - calls,
        "statuses": dict(sorted(statuses.items())),
        "stored_correct": stored,
        "recomputed_correct": recomputed,
        "mismatches": mismatches,
    }


def rescore_roots(
    roots: Sequence[Path], items_by_id: Mapping[int, Item], code_eval: Callable[..., CodeVerdict]
) -> dict[str, Any]:
    """The report of every run under every root."""
    runs = []
    for root in roots:
        root = Path(root)
        found = discover_runs(root)
        if not found:
            raise RescoreError(f"{root}: no run with code records (a folder that holds {RECORDS_NAME})")
        for folder in found:
            name = (Path(root.name) / folder.relative_to(root)).as_posix()
            report = rescore_run(folder, items_by_id, code_eval)
            runs.append({"run": name, **report})
            print(f"rescored {name}: {len(report['mismatches'])} mismatch(es)", flush=True)
    runs.sort(key=lambda r: r["run"])
    totals = {
        "runs": len(runs),
        "code_records": sum(r["code_records"] for r in runs),
        "sandbox_calls": sum(r["sandbox_calls"] for r in runs),
        "mismatches": sum(len(r["mismatches"]) for r in runs),
    }
    return {"tool": "expert_soup.feas_models_rescore", "runs": runs, "totals": totals}


def render_json(doc: Mapping[str, Any]) -> str:
    return canonical_json(doc)


def render_markdown(doc: Mapping[str, Any]) -> str:
    t = doc["totals"]
    out = [
        "# Rescoring of the code records in the sandbox (A0.32)",
        "",
        f"{t['runs']} runs, {t['code_records']} code records, {t['sandbox_calls']} sent to the sandbox, "
        f"{t['mismatches']} mismatches. Nothing was corrected: a mismatch is a record whose stored score or format "
        "flags differ from what the harness's own rule gives on the same output (`soup_eval.audit` flags, "
        "`soup_eval.tasks.score_answer` score, the code run in the sandbox). The author decides what follows.",
        "",
    ]
    for r in doc["runs"]:
        statuses = ", ".join(f"{k} {v}" for k, v in r["statuses"].items()) or "none"
        out.append(
            f"- {r['run']}: {r['code_records']} code records, {r['sandbox_calls']} sent to the sandbox ({statuses}), "
            f"{r['not_sent']} not sent (empty or unparseable), correct stored {r['stored_correct']}, recomputed "
            f"{r['recomputed_correct']}, mismatches: {len(r['mismatches'])}"
        )
        for m in r["mismatches"]:
            out.append(
                f"  - item {m['item_id']}, {m['kind']}: stored {m['stored']}, recomputed {m['recomputed']}"
                + (f", sandbox status {m['status']}" if m["status"] else "")
            )
    return "\n".join(out) + "\n"


def write_reports(doc: Mapping[str, Any], stem: Path) -> None:
    """`<stem>.json` and `<stem>.md` (the stem may hold dots: the suffixes are appended, not substituted)."""
    write_result(stem.parent / f"{stem.name}.json", render_json(doc))
    write_result(stem.parent / f"{stem.name}.md", render_markdown(doc))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m expert_soup.feas_models_rescore", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("--runs-root", action="append", required=True, help="a runs folder (repeat for several)")
    parser.add_argument("--items", default=None, help="item files folder (default: items/ of the repository)")
    parser.add_argument("--out", required=True, help="stem of the two files to write: <out>.json and <out>.md")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from soup_eval import items as item_module

    args = build_parser().parse_args(argv)
    if not (sandbox.docker_available() and sandbox.image_present()):
        print(
            f"error: Docker and the pinned sandbox image {sandbox.SANDBOX_IMAGE} are needed to rescore the code "
            "records",
            file=sys.stderr,
        )
        return 4
    items_dir = Path(args.items) if args.items else REPO_ROOT / "items"
    try:
        revisions = item_module.pinned_revisions(items_dir, (CODE,), roles=("design",))
        source = item_module.pinned_source(revisions)
        by_id = {i.item_id: i for i in item_module.load_items(items_dir, CODE, "design", source)}
        doc = rescore_roots([Path(r) for r in args.runs_root], by_id, sandbox.evaluate)
        stem = Path(args.out)
        write_reports(doc, stem)
    except (FeasibilityError, item_module.ItemError, records.RecordFileError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{stem}: {doc['totals']['runs']} runs, {doc['totals']['mismatches']} mismatches")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
