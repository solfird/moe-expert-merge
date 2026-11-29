"""The second check of `pairs.json` (`feasibility/level2/check_pairs.py`, A0.26 step 1).

It recomputes the values from the raw weights without the study's code. On the tiny model it must find nothing in the
file `expert_soup.feas_pairs` writes, and it must find each kind of fault that is put into that file."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from test_feas_pairs import cli_world as pairs_world  # noqa: E402, F401
from test_feas_pairs import level1_file  # noqa: E402

from expert_soup import feas_pairs as fp  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[2] / "measurements" / "feasibility" / "level2" / "check_pairs.py"


def load_script():
    spec = importlib.util.spec_from_file_location("check_pairs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_pairs = load_script()


@pytest.fixture
def produced(pairs_world, tmp_path, monkeypatch):  # noqa: F811
    """The tool's output on the tiny model, with 2 co-selected tokens as the minimum (the probe has 16 tokens)."""
    _, vendor, cal = pairs_world
    monkeypatch.setattr(fp, "MIN_COSELECTED", 2)
    monkeypatch.setattr(check_pairs, "MIN_TOKENS", 2)
    level1 = level1_file(vendor, cal, tmp_path / "level1.json")
    args = ["--vendor", str(vendor), "--calibration", str(cal), "--level1", str(level1)]
    assert fp.main([*args, "--out-json", str(tmp_path / "pairs.json"), "--out-txt", str(tmp_path / "pairs.txt")]) == 0
    return vendor, cal, tmp_path / "pairs.json", level1


def run(produced, capsys, edit=None, level1_edit=None):
    vendor, cal, pairs, level1 = produced
    if edit is not None:
        doc = json.loads(pairs.read_text())
        edit(doc)
        pairs.write_text(json.dumps(doc))
    if level1_edit is not None:
        data = json.loads(level1.read_text())
        level1_edit(data)
        level1.write_text(json.dumps(data))
    code = check_pairs.main([str(vendor), str(cal), str(pairs), str(level1)])
    return code, capsys.readouterr().out


def test_the_check_finds_nothing_in_the_file_of_the_tool(produced, capsys):
    code, out = run(produced, capsys)
    assert code == 0 and "0 mismatch(es)" in out
    assert "values checked from the raw weights" in out


def test_the_data_has_eligible_pairs_so_that_the_co_selected_checks_run(produced):
    doc = json.loads(produced[2].read_text())
    assert doc["pooled"]["coselected"]["eligible_pairs"] > 0 and doc["layers"][0]["coselected_top_pairs"]


@pytest.mark.parametrize(
    ("label", "edit"),
    [
        ("layer 0 all max", lambda d: d["layers"][0]["all"].__setitem__("max", d["layers"][0]["all"]["max"] + 0.01)),
        (
            "layer 1 all ge_0.1",
            lambda d: d["layers"][1]["all"].__setitem__("ge_0.1", d["layers"][1]["all"]["ge_0.1"] + 1),
        ),
        ("layer 0 all p99_9", lambda d: d["layers"][0]["all"].__setitem__("p99_9", 0.5)),
        ("layer 0 eligible pairs", lambda d: d["layers"][0]["coselected"].__setitem__("eligible_pairs", 1)),
        ("layer 1 co-selected max", lambda d: d["layers"][1]["coselected"].__setitem__("max", 0.9)),
        ("layer 0 top pair 1 cosine", lambda d: d["layers"][0]["top_pairs"][0].__setitem__("cosine", 0.9)),
        ("layer 0 top pair 1 experts", lambda d: d["layers"][0]["top_pairs"][0].__setitem__("first", 7)),
        (
            "layer 0 top pair 1 probe tokens",
            lambda d: d["layers"][0]["top_pairs"][0].__setitem__("probe_coselected_tokens", 99),
        ),
        (
            "layer 0 top pair 1 calibration tokens",
            lambda d: d["layers"][0]["top_pairs"][0].__setitem__("calibration_coselected_tokens", 1),
        ),
        ("rank", lambda d: d["layers"][0]["top_pairs"][0]["members"][0].__setitem__("frequency_rank", 99)),
        ("selections", lambda d: d["layers"][0]["top_pairs"][0]["members"][1].__setitem__("calibration_selections", 1)),
        ("reap", lambda d: d["layers"][0]["top_pairs"][0]["members"][0].__setitem__("reap_at_50", "maybe")),
        (
            "layer 0 co-selected top pair 1 cosine",
            lambda d: d["layers"][0]["coselected_top_pairs"][0].__setitem__("cosine", 0.9),
        ),
        ("pooled all max", lambda d: d["pooled"]["all"].__setitem__("max", 0.9)),
        ("pooled co-selected p99", lambda d: d["pooled"]["coselected"].__setitem__("p99", 0.9)),
        ("pooled similar pairs", lambda d: d["pooled"]["similar_pairs"].__setitem__("all", 5)),
        ("layers with a similar pair", lambda d: d["pooled"]["layers_with_a_similar_pair"].__setitem__("all", 2)),
        (
            "pooled top pair 1",
            lambda d: d["pooled"]["top_pairs"][0].__setitem__("layer", 1 - d["pooled"]["top_pairs"][0]["layer"]),
        ),
    ],
)
def test_the_check_finds_each_fault_put_into_the_file(produced, capsys, label, edit):
    code, out = run(produced, capsys, edit)
    assert code == 1 and "MISMATCH" in out and label in out


def test_the_check_compares_each_layer_with_level_1(produced, capsys):
    def shift(data):
        data["layers"]["0"]["pairs"]["all"]["q50"] += 0.01
        data["layers"]["1"]["pairs"]["all"]["mean"] += 0.01

    code, out = run(produced, capsys, level1_edit=shift)
    assert code == 1 and "layer 0 level 1 q50" in out and "layer 1 level 1 mean" in out


def swap_first_two(doc):
    rows = doc["layers"][0]["top_pairs"]
    for key in ("first", "second", "probe_coselected_tokens", "calibration_coselected_tokens", "members"):
        rows[0][key], rows[1][key] = rows[1][key], rows[0][key]


def test_a_reordering_of_two_pairs_that_differ_is_a_mismatch(produced, capsys):
    code, out = run(produced, capsys, swap_first_two)
    assert code == 1 and "MISMATCH layer 0 top pair 1 experts" in out


def test_two_pairs_closer_than_the_tolerance_may_swap_places(produced, capsys, monkeypatch):
    monkeypatch.setattr(check_pairs, "TOL", 10.0)  # every pair is "close": the swap is allowed, nothing else changes
    code, out = run(produced, capsys, swap_first_two)
    assert code == 0 and "0 mismatch(es)" in out


def test_the_check_with_too_few_arguments_prints_its_usage(capsys):
    assert check_pairs.main(["only", "three", "arguments"]) == 2
    assert "check_pairs.py" in capsys.readouterr().err


def test_a_router_near_tie_that_moves_a_pair_is_not_a_mismatch_and_is_reported(produced, capsys, monkeypatch):
    """With every probe token counted as a near-tie, the check computes the pair counts for both choices of the 8th
    expert and accepts what lies between them; it names the tokens it could not decide."""
    monkeypatch.setattr(check_pairs, "GAP", 1e9)
    vendor, cal, pairs, level1 = produced
    doc = json.loads(pairs.read_text())
    doc["layers"][0]["coselected"]["eligible_pairs"] += 1  # one more eligible pair: a near-tie can explain it
    pairs.write_text(json.dumps(doc))
    code = check_pairs.main([str(vendor), str(cal), str(pairs), str(level1)])
    captured = capsys.readouterr()
    assert code == 0 and "NOTE layer 0: 16 probe tokens have router logits within" in captured.err
    assert "pairs unsure" in captured.err


def test_what_a_near_tie_cannot_explain_is_still_a_mismatch(produced, capsys, monkeypatch):
    monkeypatch.setattr(check_pairs, "GAP", 1e9)
    code, out = run(
        produced,
        capsys,
        lambda d: (
            d["layers"][0]["coselected"].__setitem__("eligible_pairs", 10**6),
            d["layers"][1]["all"].__setitem__("max", d["layers"][1]["all"]["max"] + 0.01),
        ),
    )
    assert code == 1 and "layer 0 eligible pairs: json 1000000, recomputed between" in out
    assert "layer 1 all max" in out


def test_without_a_near_tie_the_pair_counts_are_compared_exactly(produced, capsys):
    code, out = run(produced, capsys, lambda d: d["layers"][0]["coselected"].__setitem__("n", 1))
    assert code == 1 and "layer 0 co-selected n" in out


def slow_eligible_range(vendor: Path, cal: Path, layer: int, minimum: int) -> tuple[int, int]:
    """The least and the most pairs with `minimum` co-selected probe tokens when every token takes either the 8th or
    the 9th expert, counted pair by pair and token by token from the raw files."""
    from safetensors import safe_open

    index = json.loads((vendor / "model.safetensors.index.json").read_text())["weight_map"]
    name = f"model.language_model.layers.{layer}.mlp.gate.weight"
    with safe_open(str(vendor / index[name]), framework="pt") as handle:
        router = handle.get_tensor(name).double().numpy()
    with safe_open(str(cal / "probe.D1.safetensors"), framework="numpy") as handle:
        probe = handle.get_tensor(f"layer{layer}.probe").astype(np.float64)
    top_k = 2  # the tiny model
    ranked = np.argsort(-(probe @ router.T), axis=1, kind="stable")
    experts = router.shape[0]
    least = most = 0
    for i in range(experts):
        for j in range(i + 1, experts):
            sure = ambiguous_either = 0
            for t in range(probe.shape[0]):
                base = set(ranked[t, :top_k].tolist())
                other = (base - {int(ranked[t, top_k - 1])}) | {int(ranked[t, top_k])}
                in_base, in_other = {i, j} <= base, {i, j} <= other
                sure += in_base and in_other
                ambiguous_either += in_base or in_other
            least += sure >= minimum
            most += ambiguous_either >= minimum
    return least, most


def test_the_range_of_eligible_pairs_between_the_two_choices_of_the_8th_expert_is_tight(produced, capsys, monkeypatch):
    monkeypatch.setattr(check_pairs, "GAP", 1e9)
    vendor, cal, _, _ = produced
    low, high = slow_eligible_range(vendor, cal, 0, check_pairs.MIN_TOKENS)
    assert low < high  # the two choices give different counts, or the range would test nothing
    assert check_pairs.layer_values(vendor, cal, 0)["eligible_range"] == (low, high)
    for value, accepted in ((low - 1, False), (low, True), (high, True), (high + 1, False)):
        code, out = run(
            produced, capsys, lambda d, n=value: d["layers"][0]["coselected"].__setitem__("eligible_pairs", n)
        )
        assert (code == 0) is accepted, (value, low, high, out)
