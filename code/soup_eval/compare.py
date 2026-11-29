"""`soup_eval same`: two record sets compared item by item on `output`.

Invariant I1 (Identity against Full) and I2 (Full twice) say that two runs give no differing answer. The comparison
looks at the text of the answer and nothing else (not the score, not the token counts). An item that only one side
has is a difference too. A family is compared when either folder has a record file for it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from soup_eval import records, schema


class CompareError(ValueError):
    """The two folders cannot be compared."""


@dataclass
class SameReport:
    compared: dict[str, int] = field(default_factory=dict)  # items present on both sides, by family
    differing: dict[str, list[int]] = field(default_factory=dict)  # same item, different output
    only_a: dict[str, list[int]] = field(default_factory=dict)
    only_b: dict[str, list[int]] = field(default_factory=dict)

    @property
    def identical(self) -> bool:
        return not (self.differing or self.only_a or self.only_b)


def compare_runs(a: Path, b: Path, families: Sequence[str] | None = None) -> SameReport:
    for folder in (a, b):
        if not Path(folder).is_dir():
            raise CompareError(f"{folder} is not a folder")
    wanted = tuple(families) if families else schema.FAMILIES
    report = SameReport()
    found = False
    for family in wanted:
        path_a, path_b = schema.records_path(Path(a), family), schema.records_path(Path(b), family)
        if not path_a.exists() and not path_b.exists():
            continue
        found = True
        out_a = {r["item_id"]: r["output"] for r in records.read_records(path_a)}
        out_b = {r["item_id"]: r["output"] for r in records.read_records(path_b)}
        both = sorted(out_a.keys() & out_b.keys())
        report.compared[family] = len(both)
        if diff := [i for i in both if out_a[i] != out_b[i]]:
            report.differing[family] = diff
        if only_a := sorted(out_a.keys() - out_b.keys()):
            report.only_a[family] = only_a
        if only_b := sorted(out_b.keys() - out_a.keys()):
            report.only_b[family] = only_b
    if not found:
        raise CompareError(f"nothing to compare: neither folder has a record file for {', '.join(wanted)}")
    return report
