"""Builders of synthetic role data and of synthetic run folders for the tests of soup_analysis. No model involved."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from soup_analysis.data import RoleData
from soup_analysis.schema import FAMILIES, PRIMARY_FAMILIES

Arrays = Mapping[str, np.ndarray]


def role_data(
    arms: Mapping[tuple[str, int], Arrays],
    *,
    role: str = "validation",
    ids: Mapping[str, tuple[int, ...]] | None = None,
) -> RoleData:
    """Role data from {(arm, rate): {family: array (builds, n) or (n,)}}. The key ("Full", 0) must be there."""
    scores: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for key, per_family in arms.items():
        scores[key] = {f: np.atleast_2d(np.asarray(a, dtype=np.uint8)) for f, a in per_family.items()}
    full = scores[("Full", 0)]
    item_ids = {f: tuple(range(full[f].shape[1])) for f in full} if ids is None else dict(ids)
    return RoleData(role=role, item_ids=item_ids, scores=scores)


def tiny_arms(n: int = 4, builds: int = 5, families: tuple[str, ...] = PRIMARY_FAMILIES) -> dict[str, np.ndarray]:
    """n items per family, every score 1."""
    return {f: np.ones((builds, n), dtype=np.uint8) for f in families}


# ---- run folders ------------------------------------------------------------------------------------------


def write_items(items_dir: Path, role: str, ids: Mapping[str, list[int]]) -> None:
    items_dir.mkdir(parents=True, exist_ok=True)
    for family, id_list in ids.items():
        payload = {"family": family, "role": role, "count": len(id_list), "ids": id_list, "items": []}
        (items_dir / f"{family}.{role}.json").write_text(json.dumps(payload))


def record(
    arm: str, rate: int, draw: int, role: str, family: str, item_id: int, score: int | None, **overrides: object
) -> dict[str, object]:
    row: dict[str, object] = {
        "arm": arm,
        "rate": rate,
        "draw": draw,
        "role": role,
        "family": family,
        "item_id": item_id,
        "output": f"answer {item_id}",
        "score": score,
        "aux": {"em": int(score or 0), "f1": float(score or 0)} if family == "short_qa" else {},
        "format": {"empty": False, "cut": False, "repeat": False, "unparseable": False},
        "n_prompt": 10,
        "n_gen": 5,
    }
    row.update(overrides)
    return row


def run_dir(runs_dir: Path, role: str, arm: str, rate: int, draw: int) -> Path:
    return runs_dir / role / arm / f"r{rate}" / f"D{draw}"


def write_run(
    runs_dir: Path,
    role: str,
    arm: str,
    rate: int,
    draw: int,
    rows: Mapping[str, list[dict[str, object]]],
    *,
    meta: bool = True,
) -> Path:
    folder = run_dir(runs_dir, role, arm, rate, draw)
    folder.mkdir(parents=True, exist_ok=True)
    for family, family_rows in rows.items():
        (folder / f"records.{family}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in family_rows))
    if meta:
        (folder / "meta.json").write_text(json.dumps({"arm": arm, "rate": rate, "draw": draw}))
    return folder


def write_verdicts(runs_dir: Path, role: str, verdicts: Mapping[str, bool | None]) -> Path:
    folder = runs_dir / role / "jury"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "verdicts.jsonl"
    path.write_text(
        "".join(
            json.dumps({"key": key, "accepted": acc, "votes": [True, False, True]}) + "\n"
            for key, acc in verdicts.items()
        )
    )
    return path


def write_study(
    runs_dir: Path,
    items_dir: Path,
    role: str,
    scores: Mapping[tuple[str, int, int], Mapping[str, list[int]]],
    ids: Mapping[str, list[int]],
    *,
    families: tuple[str, ...] = FAMILIES,
) -> None:
    """Write items and every run. scores: {(arm, rate, draw): {family: [score per item, in id order]}}.

    Summary scores go to the verdict file, and the summary record carries score null, as the runner will write it.
    """
    write_items(items_dir, role, {f: ids[f] for f in families})
    verdicts: dict[str, bool | None] = {}
    for (arm, rate, draw), per_family in scores.items():
        rows: dict[str, list[dict[str, object]]] = {}
        for family in families:
            vector = per_family[family]
            family_rows = []
            for item_id, score in zip(ids[family], vector, strict=True):
                if family == "summary":
                    verdicts[f"{arm}|{rate}|{draw}|{item_id}"] = bool(score)
                    family_rows.append(record(arm, rate, draw, role, family, item_id, None))
                else:
                    family_rows.append(record(arm, rate, draw, role, family, item_id, score))
            rows[family] = family_rows
        write_run(runs_dir, role, arm, rate, draw, rows)
    write_verdicts(runs_dir, role, verdicts)


# ---- synthetic scores with a shared item difficulty ------------------------------------------------------------

SIZES = {"summary": 100, "math": 200, "code": 150}


def latent_scores(
    rng: np.random.Generator,
    difficulty: np.ndarray,
    prob: float,
    builds: int,
    rho: float,
) -> np.ndarray:
    """0/1 scores (builds, items). Item i succeeds when sqrt(rho) s_i + sqrt(1 - rho) e < z(prob), so the marginal
    success rate is `prob` and two arms share the item difficulty s_i (latent correlation rho)."""
    from scipy.stats import norm

    noise = rng.standard_normal((builds, difficulty.size))
    latent = np.sqrt(rho) * difficulty + np.sqrt(1.0 - rho) * noise
    return (latent < norm.ppf(prob)).astype(np.uint8)


def pair_data(
    seed: int,
    *,
    prob_full: float = 0.7,
    prob_first: float = 0.7,
    prob_second: float = 0.7,
    rho: float = 0.8,
    builds: int = 5,
    sizes: Mapping[str, int] = SIZES,
    first: str = "S4-avg",
    second: str = "P-REAP",
    rate: int = 50,
    role: str = "validation",
) -> RoleData:
    """Full, a first arm and a second arm on the same simulated items (shared difficulty)."""
    rng = np.random.default_rng(seed)
    arms: dict[tuple[str, int], dict[str, np.ndarray]] = {("Full", 0): {}, (first, rate): {}, (second, rate): {}}
    for family, n in sizes.items():
        difficulty = rng.standard_normal(n)
        arms[("Full", 0)][family] = latent_scores(rng, difficulty, prob_full, 1, rho)
        arms[(first, rate)][family] = latent_scores(rng, difficulty, prob_first, builds, rho)
        arms[(second, rate)][family] = latent_scores(rng, difficulty, prob_second, builds, rho)
    return role_data(arms, role=role)


def level_arm(levels, n: int = 20, families: tuple[str, ...] = PRIMARY_FAMILIES) -> dict[str, np.ndarray]:
    """An arm whose build d scores levels[d] on every family: the first round(level * n) items are 1.
    Against a Full of all ones its kept score is 100 x level, so its primary measure is 100 x level."""
    array = np.zeros((len(levels), n), dtype=np.uint8)
    for d, level in enumerate(levels):
        array[d, : round(level * n)] = 1
    return {f: array.copy() for f in families}


def level_data(levels: Mapping[tuple[str, int], object], *, role: str = "validation", n: int = 20) -> RoleData:
    """Role data with Full all ones and arms given as {(arm, rate): level or [five levels]}."""
    arms: dict[tuple[str, int], dict[str, np.ndarray]] = {
        ("Full", 0): {f: np.ones(n, np.uint8) for f in PRIMARY_FAMILIES}
    }
    for key, level in levels.items():
        seq = list(level) if isinstance(level, list | tuple) else [level] * 5
        arms[key] = level_arm(seq, n)
    return role_data(arms, role=role)


def study_data(
    seed: int = 0,
    *,
    sizes: Mapping[str, int] | None = None,
    arms: tuple[str, ...] = (
        "P-random",
        "P-freq",
        "P-REAP",
        "P-HOPE",
        "M-fold",
        "S1-avg",
        "S1-rep",
        "S4-avg",
        "S4-rep",
        "S4-rand",
        "B-zero",
        "B-const",
        "B-soup1",
        "B-soup4",
    ),
    role: str = "validation",
    boost: Mapping[str, float] | None = None,
) -> RoleData:
    """A small study in memory: baselines at rate 0, every arm at both rates, five builds, all five families."""
    sizes = sizes or {"summary": 20, "math": 30, "code": 25, "short_qa": 15, "classification": 15}
    boost = boost or {}
    rng = np.random.default_rng(seed)
    scores: dict[tuple[str, int], dict[str, np.ndarray]] = {("Full", 0): {}, ("Identity", 0): {}, ("No-model", 0): {}}
    for arm in arms:
        for rate in (25, 50):
            scores[(arm, rate)] = {}
    for family, n in sizes.items():
        difficulty = rng.standard_normal(n)
        full = latent_scores(rng, difficulty, 0.7, 1, 0.8)
        scores[("Full", 0)][family] = full
        scores[("Identity", 0)][family] = full.copy()
        scores[("No-model", 0)][family] = np.zeros((1, n), dtype=np.uint8)
        for arm in arms:
            for rate in (25, 50):
                prob = 0.62 if rate == 50 else 0.67
                scores[(arm, rate)][family] = latent_scores(
                    rng, difficulty, min(0.95, prob + boost.get(arm, 0.0)), 5, 0.8
                )
    return role_data(scores, role=role)
