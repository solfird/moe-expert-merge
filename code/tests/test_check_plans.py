"""The second check of the Level 2 plans (`feasibility/level2/check_plans.py`, A0.26 step 2).

Synthetic statistics and plans of the real shape (40 layers, 256 experts) written to a temporary folder. The check must
find nothing in plans that follow the rules, and it must find each fault: a kept set that is not the best REAP scores, a
removed set that is not its complement, groups that differ from those of B-soup4, a recipe or settings of another arm,
a provenance of another rate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from expert_soup.plan import plans_to_json
from expert_soup.select import plan_layer, random_groups

SCRIPT = Path(__file__).resolve().parents[2] / "measurements" / "feasibility" / "level2" / "check_plans.py"
LAYERS, EXPERTS = 40, 256
TIES = {"trim": 0.2, "scale": 1.0, "sign_rule": "mass"}


def load_script():
    spec = importlib.util.spec_from_file_location("check_plans", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_plans = load_script()


def arm_of(name: str) -> str:
    return name.rsplit(".", 1)[0]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("check_plans")
    calibration, plans = root / "cal", root / "plans"
    calibration.mkdir()
    plans.mkdir()
    rng = np.random.default_rng(0)
    tensors, stats = {}, {}
    for layer in range(LAYERS):
        counts = rng.integers(1, 1000, EXPERTS)
        together = np.zeros((EXPERTS, EXPERTS), dtype=np.int64)
        np.fill_diagonal(together, counts)
        gate_norm = rng.random(EXPERTS) * counts
        tensors[f"layer{layer}.coselect_counts"] = together
        tensors[f"layer{layer}.gate_norm_sums"] = gate_norm
        stats[layer] = (torch.from_numpy(counts), torch.from_numpy(gate_norm / counts))
    save_file(tensors, str(calibration / "layer_stats.D1.safetensors"))
    blocks: dict[tuple[int, int], torch.Tensor] = {}
    for name, (n_kept, n_groups) in check_plans.PLANS.items():
        rate, arm = int(name.rsplit(".r", 1)[1]), arm_of(name)
        layers = []
        for layer in range(LAYERS):
            counts, reap = stats[layer]
            target = n_kept + (n_groups if arm.startswith("S") else 0)
            matrix = None
            if n_groups > 1:  # a similarity whose average-linkage groups are four random groups of the removed set
                if (n_kept, layer) not in blocks:
                    kept = plan_layer("P-REAP", layer, EXPERTS, n_kept, counts=counts, reap=reap).kept
                    removed = [e for e in range(EXPERTS) if e not in kept]
                    matrix = torch.eye(EXPERTS)
                    for members in random_groups(removed, 4, seed=layer):
                        for i in members:
                            for j in members:
                                matrix[i, j] = 1.0 if i == j else 0.9
                    blocks[(n_kept, layer)] = matrix
                matrix = blocks[(n_kept, layer)]
            layers.append(
                plan_layer(arm, layer, EXPERTS, target, counts=counts, reap=reap, similarity=matrix, ties=TIES)
            )
        doc = json.loads(plans_to_json(layers))
        doc["provenance"] = {"rate_percent": rate, "draw": 1, "layers": list(range(LAYERS))}
        (plans / f"{name}.D1.plan.json").write_text(json.dumps(doc))
    return calibration, plans


def edit_plan(plans: Path, name: str, edit) -> None:
    path = plans / f"{name}.D1.plan.json"
    doc = json.loads(path.read_text())
    edit(doc)
    path.write_text(json.dumps(doc))


@pytest.fixture
def fresh(world, tmp_path):
    """A private copy of the plans, so that a test can break one."""
    calibration, plans = world
    copy = tmp_path / "plans"
    copy.mkdir()
    for path in plans.glob("*.json"):
        (copy / path.name).write_text(path.read_text())
    return calibration, copy


def run(fresh, capsys):
    code = check_plans.main(*fresh)
    return code, capsys.readouterr().out


def test_the_check_finds_nothing_in_plans_that_follow_the_rules(fresh, capsys):
    code, out = run(fresh, capsys)
    assert code == 0 and out.strip().endswith(f"0 problem(s); {len(check_plans.PLANS)} plans; 40 layers each")
    assert "B-soup4-TIES.r75" in check_plans.PLANS and "B-soup4-align.r50" in check_plans.PLANS


def test_the_two_new_arms_are_checked_at_both_rates_against_b_soup4():
    assert {name for name in check_plans.PLANS if "TIES" in name or "align" in name} == {
        "B-soup4-TIES.r50",
        "B-soup4-align.r50",
        "B-soup4-TIES.r75",
        "B-soup4-align.r75",
    }
    assert dict(check_plans.SAME_GROUPS) == {
        "B-soup4.r50": ("B-soup4-TIES.r50", "B-soup4-align.r50"),
        "B-soup4.r75": ("B-soup4-TIES.r75", "B-soup4-align.r75"),
    }
    assert check_plans.RECIPES["B-soup4-TIES"] == ("ties", TIES) and check_plans.RECIPES["B-soup4-align"][1] == {}


def test_a_kept_set_that_is_not_the_best_reap_scores_is_found(fresh, capsys):
    def swap(doc):
        layer = doc["layers"][7]
        layer["kept"][0], layer["removed"][0] = layer["removed"][0], layer["kept"][0]
        layer["kept"].sort()
        layer["removed"].sort()

    edit_plan(fresh[1], "B-soup4-TIES.r50", swap)
    code, out = run(fresh, capsys)
    assert code == 1 and "B-soup4-TIES.r50 layer 7: kept differs" in out and "kept set differs from P-REAP.r50" in out


def test_groups_that_differ_from_those_of_b_soup4_are_found_at_each_rate(fresh, capsys):
    def move(doc):
        groups = doc["layers"][3]["groups"]
        groups[0], groups[1] = groups[1], groups[0]  # the same partition in another order: not the groups of B-soup4

    edit_plan(fresh[1], "B-soup4-align.r75", move)
    code, out = run(fresh, capsys)
    assert code == 1 and "B-soup4-align.r75: the groups differ from B-soup4.r75" in out


def test_a_recipe_or_settings_of_another_arm_are_found(fresh, capsys):
    edit_plan(fresh[1], "B-soup4-TIES.r50", lambda d: d["layers"][0].__setitem__("settings", {**TIES, "trim": 0.5}))
    edit_plan(fresh[1], "B-soup4-align.r50", lambda d: d["layers"][1].__setitem__("recipe", "avg"))
    code, out = run(fresh, capsys)
    assert code == 1
    assert "B-soup4-TIES.r50 layer 0: arm, recipe or settings differ from B-soup4-TIES" in out
    assert "B-soup4-align.r50 layer 1: arm, recipe or settings differ from B-soup4-align" in out


def test_a_provenance_of_another_rate_draw_or_layer_count_is_found(fresh, capsys):
    edit_plan(fresh[1], "B-soup4-TIES.r75", lambda d: d["provenance"].__setitem__("rate_percent", 50))
    edit_plan(fresh[1], "B-soup4-align.r75", lambda d: d["provenance"].__setitem__("draw", 2))
    edit_plan(fresh[1], "B-soup4-align.r50", lambda d: d["provenance"].__setitem__("layers", [0, 1]))
    code, out = run(fresh, capsys)
    assert code == 1 and out.count("provenance rate") == 3


def test_a_plan_that_is_not_the_right_arm_is_found(fresh, capsys):
    edit_plan(fresh[1], "B-soup4-TIES.r50", lambda d: [layer.__setitem__("arm", "B-soup4") for layer in d["layers"]])
    code, out = run(fresh, capsys)
    assert code == 1 and "arm, recipe or settings differ from B-soup4-TIES" in out
