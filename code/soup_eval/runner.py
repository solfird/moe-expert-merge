"""The generation loop: items in, one record per item out, resumable.

Order of the checks, all before anything is written: the cell (role, arm, rate, draw) is one the protocol has; the
freeze guard of A0.10 lets the role be scored; every item belongs to the role and the family it is listed under.
Then, per family, the loop skips the items that already have a record, generates the others one at a time, scores
each answer and appends its record only when everything about it is known. An exception (a generator that fails, a
sandbox that is down) stops the run with no record for the item; the next run starts from there.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from soup_eval import freeze, meta, records, schema, tasks
from soup_eval.config import Limits
from soup_eval.generation import Generator
from soup_eval.items import Item


@dataclass(frozen=True)
class RunPlan:
    runs_root: Path
    role: str
    arm: str
    rate: int
    draw: int
    families: tuple[str, ...]
    limits: Limits
    limit: int | None = None  # the first N items of each family; None for all
    repeat: int = 0  # 0: the run itself; N: its repeat N, written in a subfolder of the run folder


@dataclass(frozen=True)
class RunSummary:
    folder: Path
    written: dict[str, int]
    skipped: dict[str, int]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _check_items(plan: RunPlan, items_by_family: Mapping[str, Sequence[Item]]) -> None:
    if set(items_by_family) != set(plan.families):
        raise ValueError(f"the items cover families {sorted(items_by_family)}, the plan runs {sorted(plan.families)}")
    for family in plan.families:
        if family not in schema.FAMILIES:
            raise ValueError(f"family {family!r} is not one of {schema.FAMILIES}")
        for item in items_by_family[family]:
            if item.family != family:
                raise ValueError(f"item {item.item_id} is of family {item.family}, listed under {family}")
            if item.role != plan.role:
                raise ValueError(f"item {item.item_id} is of role {item.role}, this run is {plan.role}")


def _check_meta(plan: RunPlan, static_meta: Mapping[str, Any]) -> None:
    for key, value in (
        ("role", plan.role), ("arm", plan.arm), ("rate", plan.rate), ("draw", plan.draw), ("repeat", plan.repeat),
    ):  # fmt: skip
        if static_meta.get(key) != value:
            raise ValueError(f"the meta describes {key} {static_meta.get(key)!r}, the plan {value!r}")
    if list(static_meta.get("families", [])) != list(plan.families):
        raise ValueError("the meta and the plan name different families")


def run_arm(
    plan: RunPlan,
    items_by_family: Mapping[str, Sequence[Item]],
    generator: Generator,
    code_eval: tasks.CodeEvaluator,
    *,
    static_meta: Mapping[str, Any],
    repo_root: Path | None = None,
    now: Callable[[], str] = _now,
    progress: Callable[[str, int, int, int], None] | None = None,
) -> RunSummary:
    schema.check_cell(plan.role, plan.arm, plan.rate, plan.draw)
    freeze.require_scoring_allowed(plan.role, repo_root)
    _check_items(plan, items_by_family)
    _check_meta(plan, static_meta)
    folder = schema.run_dir(plan.runs_root, plan.role, plan.arm, plan.rate, plan.draw, plan.repeat)
    written = dict.fromkeys(plan.families, 0)
    skipped = dict.fromkeys(plan.families, 0)
    with records.run_lock(folder):
        meta.begin_session(folder, static_meta, now=now(), limit=plan.limit)
        for family in plan.families:
            path = schema.records_path(folder, family)
            records.repair_tail(path)
            done = records.done_ids(path)
            limit = plan.limits.for_family(family)
            todo = list(items_by_family[family] if plan.limit is None else items_by_family[family][: plan.limit])
            for number, item in enumerate(todo, 1):
                if item.item_id in done:
                    skipped[family] += 1
                    continue
                generation = generator.generate(item, tasks.build_prompt(item), limit)
                flags = tasks.flags_for(item, generation.text, generation.token_ids, limit)
                score, aux = tasks.score_answer(item, generation.text, flags, code_eval)
                records.append_record(
                    path,
                    {
                        "arm": plan.arm, "rate": plan.rate, "draw": plan.draw, "role": plan.role, "family": family,
                        "item_id": item.item_id, "output": generation.text, "score": score, "aux": aux,
                        "format": flags, "n_prompt": generation.n_prompt, "n_gen": len(generation.token_ids),
                    },
                )  # fmt: skip
                written[family] += 1
                if progress is not None:
                    progress(family, number, len(todo), item.item_id)
        meta.end_session(folder, now=now(), written=written)
    return RunSummary(folder, written, skipped)
