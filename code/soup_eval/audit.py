"""`soup_eval score`: check every record of a role against its own output, and fill the pending summary scores.

For each record the audit recomputes what can be recomputed from the output text and the item:
- `empty` and `unparseable` from the text; `cut` from `n_gen` and the token limit of the family; `repeat` needs
  the token ids, which the record does not keep, so the stored value is trusted;
- the score and `aux` from the output and the stored flags, by the A0.15 rule: an empty or unparseable answer scores 0,
  a cut or repeated one keeps the score its metric gives (a code score is run again in the sandbox only when asked);
- for a summary, the score from `verdicts.jsonl`, when the record has none yet; an empty summary must be 0, a cut or
  repeated one waits for the jury like the others.
A record that disagrees with its own output is a mismatch. `fix` rewrites it; otherwise the audit only reports.
The report also counts, per arm, rate, draw and family, the cut or repeated answers and how many of them score 1.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from soup_eval import jury, records, schema, scoring, tasks
from soup_eval.config import Limits
from soup_eval.items import Item


@dataclass
class AuditReport:
    checked: int = 0
    filled: int = 0  # pending summary scores filled from the verdicts
    fixed: int = 0  # records rewritten because they disagreed with their output
    mismatches: list[str] = field(default_factory=list)  # every disagreement found
    unresolved: list[str] = field(default_factory=list)  # the ones still there afterwards
    # (arm, rate, draw, family) -> (cut or repeated answers that have a score, how many of them are scored as correct)
    flagged: dict[tuple[str, int, int, str], tuple[int, int]] = field(default_factory=dict)


def _expected_flags(item: Item, rec: Mapping[str, Any], limits: Limits) -> dict[str, bool]:
    return {
        "empty": not rec["output"].strip(),
        "cut": rec["n_gen"] >= limits.for_family(rec["family"]),
        "repeat": rec["format"]["repeat"],
        "unparseable": tasks.is_unparseable(item, rec["output"]),
    }


def _expected_score(
    rec: Mapping[str, Any],
    item: Item,
    flags: Mapping[str, bool],
    code_eval: tasks.CodeEvaluator,
    verdicts: Mapping[str, bool],
    rescore_code: bool,
) -> tuple[int | None, dict[str, Any]]:
    family = rec["family"]
    if family == "summary":
        if any(flags[flag] for flag in scoring.ZEROING_FLAGS):
            return 0, {}
        key = schema.jury_key(rec["arm"], rec["rate"], rec["draw"], rec["item_id"])
        if key in verdicts:
            return int(verdicts[key]), {}
        return rec["score"], {}  # still waiting for the jury
    if family == "code" and not rescore_code:
        return rec["score"], rec["aux"]
    return tasks.score_answer(item, rec["output"], flags, code_eval)


def _check_record(
    rec: dict[str, Any],
    item: Item,
    where: str,
    limits: Limits,
    code_eval: tasks.CodeEvaluator,
    verdicts: Mapping[str, bool],
    fix: bool,
    rescore_code: bool,
    report: AuditReport,
) -> bool:
    """Check one record and, if `fix`, correct it in memory. Returns True when the record changed."""
    changed = False
    flags = _expected_flags(item, rec, limits)
    if flags != rec["format"]:
        message = f"{where}: stored flags {rec['format']} differ from {flags}"
        report.mismatches.append(message)
        if not fix:
            report.unresolved.append(message)
            return False
        rec["format"], changed = flags, True
        report.fixed += 1
    expected = _expected_score(rec, item, flags, code_eval, verdicts, rescore_code)
    if rec["family"] == "summary" and rec["score"] is None and expected[0] is not None:
        report.filled += 1
        rec["score"], rec["aux"] = expected
        return True
    if (rec["score"], rec["aux"]) != expected:
        message = f"{where}: stored score {rec['score']} {rec['aux']}, recomputed {expected[0]} {expected[1]}"
        report.mismatches.append(message)
        if not fix:
            report.unresolved.append(message)
            return changed
        rec["score"], rec["aux"] = expected
        report.fixed += 1
        changed = True
    return changed


def audit_role(
    root: Path,
    role: str,
    items_by_family: Mapping[str, Mapping[int, Item]],
    limits: Limits,
    code_eval: tasks.CodeEvaluator,
    *,
    fix: bool = False,
    rescore_code: bool = False,
) -> AuditReport:
    report = AuditReport()
    verdicts = jury.read_verdicts(root, role)
    for path in sorted((root / role).glob("*/r*/D*/records.*.jsonl")):
        recs = records.read_records(path)
        changed = False
        for rec in recs:
            family = rec["family"]
            where = f"{path.parent.relative_to(root)}/{path.name} item {rec['item_id']}"
            item = items_by_family.get(family, {}).get(rec["item_id"])
            if item is None:
                message = f"{where}: the item is not in the item file of {role}"
                report.mismatches.append(message)
                report.unresolved.append(message)
                continue
            report.checked += 1
            changed |= _check_record(rec, item, where, limits, code_eval, verdicts, fix, rescore_code, report)
            if (rec["format"]["cut"] or rec["format"]["repeat"]) and rec["score"] is not None:
                cell = (rec["arm"], rec["rate"], rec["draw"], family)
                flagged, correct = report.flagged.get(cell, (0, 0))
                report.flagged[cell] = (flagged + 1, correct + int(rec["score"] == 1))
        if changed:
            records.rewrite_records(path, recs)
    return report
