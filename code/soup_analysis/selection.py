"""Selection on validation, and the committed file that carries it to the test (PROTOCOL section 7, A0.7).

**Measure.** The primary measure of an arm at a rate is the mean over its five builds of the primary measure of a build
(`measures.primary_measure`). The protocol says "best primary measure"; the five-build mean is the reading used here.

**Soup candidates (A0.15).** The eligible arms present in the data at that rate: S1-avg, S4-avg, S4-rand, S4-sal,
S4-align, S4-TIES, or a subset of them listed in the plan. The controls S1-rep and S4-rep are never selected, and the
list can shrink but never grow. The eligible list is written in `selection.json`, with the control of each arm.
**Pruning candidates.** P-freq, P-REAP, P-HOPE (P-random is a baseline).

**Tie rule (A0.15).** Arms whose measure is within 1e-9 of the best are tied. Among soup arms the winner is the one
with the fewer soups (S1 before S4), then the first in alphabetical order of the name, ignoring case (S4-align before
S4-avg before S4-TIES). Among pruning arms the winner is the first in alphabetical order, ignoring case.

**One direction only.** `select_arms` accepts validation data and nothing else, and writes nothing. The gate
(`gate.run_gate`) never selects: it takes a `Selection`, which comes from `load_selection` of the committed file
`analysis/selection.json`. `write_selection` refuses to replace a file whose content differs, and `verify_committed`
checks that the file is tracked by git and unmodified.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import measures
from .data import RoleData
from .schema import ELIGIBLE_SOUP_ARMS, PRUNING_ARMS, control_of, soup_count

SCHEMA = "soup-selection-v2"
SELECTION_RATES = (50, 25)  # the fixed order of the gate
_TIE = 1e-9
MEASURE_TEXT = "primary measure (A0.6): mean over five builds of the mean over summary, math and code of the kept score"
TIE_RULE_TEXT = (
    "ties (within 1e-9): soup arms go to the fewer soups, then alphabetical ignoring case; "
    "pruning arms go alphabetical ignoring case"
)


class SelectionError(Exception):
    """A selection that cannot be made, written, read or trusted."""


@dataclass(frozen=True)
class RateSelection:
    rate: int
    soup_arm: str
    pruning_arm: str
    soup_values: dict[str, float]  # every soup candidate: primary measure on validation
    pruning_values: dict[str, float]

    @property
    def control(self) -> str:
        """The control of the selected soup arm: S1-rep for S1-*, S4-rep for S4-* (A0.15)."""
        return control_of(self.soup_arm)


@dataclass(frozen=True)
class Selection:
    role: str  # always "validation"
    rates: dict[int, RateSelection]
    source_digest: str  # sha256 over the (path, sha256) of every validation file read
    n_source_files: int
    eligible_soup_arms: tuple[str, ...]  # the list the choice was made from, a subset of ELIGIBLE_SOUP_ARMS

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "role": self.role,
            "measure": MEASURE_TEXT,
            "tie_rule": TIE_RULE_TEXT,
            "eligible_soup_arms": list(self.eligible_soup_arms),
            "controls": {arm: control_of(arm) for arm in self.eligible_soup_arms},
            "source_digest": self.source_digest,
            "n_source_files": self.n_source_files,
            "rates": {
                str(rate): {
                    "soup_arm": r.soup_arm,
                    "pruning_arm": r.pruning_arm,
                    "soup_values": r.soup_values,
                    "pruning_values": r.pruning_values,
                }
                for rate, r in sorted(self.rates.items(), reverse=True)
            },
        }


def _digest(sources: dict[str, str]) -> str:
    text = "\n".join(f"{path} {sha}" for path, sha in sorted(sources.items()))
    return hashlib.sha256(text.encode()).hexdigest()


def _best(values: dict[str, float], key: Any) -> str:
    top = max(values.values())
    tied = [arm for arm, value in values.items() if value >= top - _TIE]
    return min(tied, key=key)


def select_arms(
    data: RoleData, rates: tuple[int, ...] = SELECTION_RATES, eligible: tuple[str, ...] = ELIGIBLE_SOUP_ARMS
) -> Selection:
    """Choose, for each rate, the soup arm and the pruning arm. Validation data only."""
    for arm in eligible:
        if arm not in ELIGIBLE_SOUP_ARMS:
            raise SelectionError(f"{arm!r} cannot be eligible for selection: only {ELIGIBLE_SOUP_ARMS} can (A0.15)")
    if data.role != "validation":
        raise SelectionError(
            f"the selection is made on the validation role only, got {data.role!r}: "
            "the test set never takes part in the choice"
        )
    chosen: dict[int, RateSelection] = {}
    for rate in rates:
        soup = {a: measures.primary_measure(data, a, rate) for a in eligible if data.has(a, rate)}
        pruning = {a: measures.primary_measure(data, a, rate) for a in PRUNING_ARMS if data.has(a, rate)}
        if not soup:
            raise SelectionError(f"no eligible soup arm {tuple(eligible)} at rate {rate} in the validation data")
        if not pruning:
            raise SelectionError(f"no pruning arm among {PRUNING_ARMS} at rate {rate} in the validation data")
        chosen[rate] = RateSelection(
            rate=rate,
            soup_arm=_best(soup, key=lambda a: (soup_count(a), a.casefold(), a)),
            pruning_arm=_best(pruning, key=lambda a: (a.casefold(), a)),
            soup_values=soup,
            pruning_values=pruning,
        )
    return Selection(
        role="validation",
        rates=chosen,
        source_digest=_digest(data.sources),
        n_source_files=len(data.sources),
        eligible_soup_arms=tuple(eligible),
    )


def _canonical(selection: Selection) -> str:
    return json.dumps(selection.to_dict(), indent=2, sort_keys=True) + "\n"


def write_selection(selection: Selection, path: Path | str) -> None:
    """Write `analysis/selection.json`. An existing file with other content is never replaced."""
    path = Path(path)
    text = _canonical(selection)
    if path.exists():
        if path.read_text() == text:
            return
        raise SelectionError(
            f"{path} already exists with a different selection; a selection is made once, on validation. "
            "Remove the file by hand if the validation runs were redone before any test."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def load_selection(path: Path | str) -> Selection:
    """Read the committed selection file. Raises SelectionError on anything unexpected."""
    path = Path(path)
    if not path.is_file():
        raise SelectionError(f"selection file not found: {path}. It is written by the validation step.")
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise SelectionError(f"{path} is not valid JSON ({error.msg})") from error
    if raw.get("schema") != SCHEMA:
        raise SelectionError(f"{path}: schema is {raw.get('schema')!r}, expected {SCHEMA!r}")
    if raw.get("role") != "validation":
        raise SelectionError(f"{path}: role is {raw.get('role')!r}; a selection comes from the validation role only")
    if "eligible_soup_arms" not in raw:
        raise SelectionError(f"{path}: the selection must list 'eligible_soup_arms' (A0.15)")
    eligible = tuple(raw["eligible_soup_arms"])
    for arm in eligible:
        if arm not in ELIGIBLE_SOUP_ARMS:
            raise SelectionError(f"{path}: {arm!r} cannot be eligible: only {ELIGIBLE_SOUP_ARMS} can (A0.15)")
    rates_raw = raw.get("rates", {})
    if set(rates_raw) != {str(r) for r in SELECTION_RATES}:
        raise SelectionError(
            f"{path}: rates must be exactly {[str(r) for r in SELECTION_RATES]}, got {sorted(rates_raw)}"
        )
    rates: dict[int, RateSelection] = {}
    for rate_text, entry in rates_raw.items():
        soup_arm, pruning_arm = entry.get("soup_arm"), entry.get("pruning_arm")
        if soup_arm not in eligible:
            raise SelectionError(
                f"{path}: rate {rate_text}: soup arm {soup_arm!r} is not in the eligible list {eligible}"
            )
        if pruning_arm not in PRUNING_ARMS:
            raise SelectionError(f"{path}: rate {rate_text}: pruning arm {pruning_arm!r} is not one of {PRUNING_ARMS}")
        rates[int(rate_text)] = RateSelection(
            rate=int(rate_text),
            soup_arm=soup_arm,
            pruning_arm=pruning_arm,
            soup_values={k: float(v) for k, v in entry.get("soup_values", {}).items()},
            pruning_values={k: float(v) for k, v in entry.get("pruning_values", {}).items()},
        )
    return Selection(
        role="validation",
        rates=rates,
        source_digest=str(raw.get("source_digest", "")),
        n_source_files=int(raw.get("n_source_files", 0)),
        eligible_soup_arms=eligible,
    )


def _git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)


def verify_committed(path: Path | str) -> None:
    """Raise unless `path` is tracked by git with no staged or unstaged change."""
    path = Path(path).resolve()
    if not path.is_file():
        raise SelectionError(f"selection file not found: {path}. It is written by the validation step.")
    top = _git(["rev-parse", "--show-toplevel"], cwd=path.parent)
    if top.returncode != 0:
        raise SelectionError(f"{path} is not inside a git repository: the selection must be a committed file")
    repo = Path(top.stdout.strip()).resolve()
    relative = path.relative_to(repo).as_posix()
    tracked = _git(["ls-files", "--error-unmatch", "--", relative], cwd=repo)
    status = _git(["status", "--porcelain", "--", relative], cwd=repo)
    if tracked.returncode != 0 or status.stdout.startswith(("A", "?")):
        raise SelectionError(f"{relative} is not committed: commit the selection before the gate is run")
    if status.stdout.strip():
        raise SelectionError(f"{relative} is modified since its commit: the gate reads the committed selection only")


def load_committed_selection(path: Path | str) -> Selection:
    """The only way the test step gets a selection: a file that git tracks and has not changed since its commit."""
    path = Path(path)
    load_selection(path)  # a missing or malformed file is named before git is asked
    verify_committed(path)
    return load_selection(path)
