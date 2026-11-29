"""The record schema and the folder layout: a contract with `soup_analysis`. Do not change a key or a name here.

Run folder: `runs/<role>/<arm>/r<rate>/D<draw>/` with `records.<family>.jsonl` and `meta.json`. The Full, Identity and
No-model baselines use rate 0 and draw 0. Every other arm uses a rate of 25 or 50 and a draw of 1 to 5 (P-random uses
the draw number as its seed). The design role also accepts a rate of 75 (amendment A0.24, the Level 2 feasibility look);
validation and test refuse it. The arms B-soup4-TIES and B-soup4-align (amendment A0.26, the closing round of the
feasibility look) are accepted for the design role only. A repeat of a run goes to `D<draw>/repeat<N>/`, one level
below the cells a loader reads. Jury files: `runs/<role>/jury/<judge>.jsonl` and `runs/<role>/jury/verdicts.jsonl`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from expert_soup.plan import ARMS, DESIGN_ONLY_ARMS, GEMMA_DESIGN_ONLY_ARMS

FAMILIES = ("summary", "math", "code", "short_qa", "classification")
ROLES = ("design", "validation", "test")
RECORD_KEYS = (
    "arm", "rate", "draw", "role", "family", "item_id", "output", "score", "aux", "format", "n_prompt", "n_gen",
)  # fmt: skip
FORMAT_KEYS = ("empty", "cut", "repeat", "unparseable")
BASELINE_ARMS = ("Full", "Identity", "No-model")
KNOWN_ARMS = (*BASELINE_ARMS, *ARMS, *DESIGN_ONLY_ARMS)  # DESIGN_ONLY_ARMS: A0.26, design role only
RATES = (25, 50)
DESIGN_ONLY_RATES = (75,)  # A0.24: the feasibility look removes 75% on design items; validation and test refuse it
DRAWS = (1, 2, 3, 4, 5)
JURY_FILE_RESERVED = ("verdicts",)
_JUDGE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class SchemaError(ValueError):
    """A record, a folder name or a key that breaks the contract."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_cell(role: str, arm: str, rate: int, draw: int) -> None:
    """The role, the arm and the (rate, draw) cell must be ones the protocol has."""
    if role not in ROLES:
        raise SchemaError(f"role {role!r} is not one of {ROLES}")
    if arm not in KNOWN_ARMS and arm not in GEMMA_DESIGN_ONLY_ARMS:
        raise SchemaError(f"arm {arm!r} is not a known arm")
    if arm in DESIGN_ONLY_ARMS and role != "design":
        raise SchemaError(f"arm {arm} is for the design role only (A0.26), not {role}")
    if arm in GEMMA_DESIGN_ONLY_ARMS and role != "design":
        raise SchemaError(f"arm {arm} is for the design role only (A0.33), not {role}")
    if not _is_int(rate) or not _is_int(draw):
        raise SchemaError("rate and draw must be integers")
    if arm in BASELINE_ARMS:
        if (rate, draw) != (0, 0):
            raise SchemaError(f"baseline arm {arm} uses rate 0 and draw 0, got rate {rate} and draw {draw}")
    else:
        allowed = (*RATES, *DESIGN_ONLY_RATES) if role == "design" else RATES
        if rate not in allowed:
            raise SchemaError(f"rate {rate} is not one of {allowed} for the {role} role")
        if draw not in DRAWS:
            raise SchemaError(f"draw {draw} is not one of {DRAWS}")


def run_dir(root: Path, role: str, arm: str, rate: int, draw: int, repeat: int = 0) -> Path:
    """The run folder of a cell. A repeat of the same run (invariant I2, the noise pilot) is a subfolder `repeat<N>` of
    it, one level deeper than the cells a loader reads, so no loader takes it for a run of its own."""
    check_cell(role, arm, rate, draw)
    if not _is_int(repeat) or repeat < 0:
        raise SchemaError(f"repeat must be an integer of 0 or more, got {repeat!r}")
    folder = root / role / arm / f"r{rate}" / f"D{draw}"
    return folder / f"repeat{repeat}" if repeat else folder


def records_path(folder: Path, family: str) -> Path:
    if family not in FAMILIES:
        raise SchemaError(f"family {family!r} is not one of {FAMILIES}")
    return folder / f"records.{family}.jsonl"


def meta_path(folder: Path) -> Path:
    return folder / "meta.json"


def jury_dir(root: Path, role: str) -> Path:
    if role not in ROLES:
        raise SchemaError(f"role {role!r} is not one of {ROLES}")
    return root / role / "jury"


def judge_path(root: Path, role: str, judge: str) -> Path:
    if not _JUDGE_NAME.match(judge) or judge in JURY_FILE_RESERVED:
        raise SchemaError(f"judge name {judge!r} is not usable as a file name")
    return jury_dir(root, role) / f"{judge}.jsonl"


def verdicts_path(root: Path, role: str) -> Path:
    return jury_dir(root, role) / "verdicts.jsonl"


def jury_key(arm: str, rate: int, draw: int, item_id: int) -> str:
    return f"{arm}|{rate}|{draw}|{item_id}"


def parse_jury_key(key: str) -> tuple[str, int, int, int]:
    parts = key.split("|")
    if len(parts) != 4:
        raise SchemaError(f"jury key {key!r} must be '<arm>|<rate>|<draw>|<item_id>'")
    try:
        return parts[0], int(parts[1]), int(parts[2]), int(parts[3])
    except ValueError as error:
        raise SchemaError(f"jury key {key!r} has a part that is not an integer") from error


def _check_score_and_aux(rec: Mapping[str, Any]) -> None:
    family, score, aux = rec["family"], rec["score"], rec["aux"]
    if not isinstance(aux, dict):
        raise SchemaError("aux must be an object")
    if score is None:
        if family != "summary":
            raise SchemaError(f"score is null only for a summary awaiting its jury verdict, not for {family}")
    elif not _is_int(score) or score not in (0, 1):
        raise SchemaError(f"score must be 0 or 1 (or null for a pending summary), got {score!r}")
    if family == "short_qa":
        if set(aux) != {"em", "f1"}:
            raise SchemaError(f"aux of short_qa must be {{'em', 'f1'}}, got {sorted(aux)}")
        em, f1 = aux["em"], aux["f1"]
        if not _is_int(em) or em not in (0, 1):
            raise SchemaError(f"aux em must be 0 or 1, got {em!r}")
        if isinstance(f1, bool) or not isinstance(f1, int | float) or not 0.0 <= f1 <= 1.0:
            raise SchemaError(f"aux f1 must be a number in [0, 1], got {f1!r}")
        if score != em:
            raise SchemaError(f"the score of short_qa is its em: score {score!r}, em {em!r}")
    elif aux:
        raise SchemaError(f"aux of {family} must be empty, got {sorted(aux)}")


def validate_record(rec: Mapping[str, Any]) -> None:
    """Raise `SchemaError` unless `rec` is exactly one record of the contract. The record is not modified."""
    missing = [k for k in RECORD_KEYS if k not in rec]
    if missing:
        raise SchemaError(f"missing key(s) {missing}")
    extra = sorted(set(rec) - set(RECORD_KEYS))
    if extra:
        raise SchemaError(f"extra key(s) {extra}")
    if not isinstance(rec["arm"], str):
        raise SchemaError("arm must be a string")
    if rec["family"] not in FAMILIES:
        raise SchemaError(f"family {rec['family']!r} is not one of {FAMILIES}")
    check_cell(rec["role"], rec["arm"], rec["rate"], rec["draw"])
    for key in ("item_id", "n_prompt", "n_gen"):
        if not _is_int(rec[key]):
            raise SchemaError(f"{key} must be an integer")
    for key in ("n_prompt", "n_gen"):
        if rec[key] < 0:
            raise SchemaError(f"{key} must not be negative")
    if not isinstance(rec["output"], str):
        raise SchemaError("output must be a string")
    flags = rec["format"]
    if not isinstance(flags, dict) or set(flags) != set(FORMAT_KEYS):
        raise SchemaError(f"format must be an object with exactly the keys {FORMAT_KEYS}")
    if not all(isinstance(flags[k], bool) for k in FORMAT_KEYS):
        raise SchemaError("every format flag must be a boolean")
    _check_score_and_aux(rec)
