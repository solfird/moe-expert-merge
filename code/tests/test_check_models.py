"""The second check of the A0.28 results (`feasibility/models/check_models.py`), written without the study's code.

On the tiny models it must find nothing in the files the tools write, and it must find each kind of fault that is put
into them. Its own dequantization is compared with the study's."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from models_fixtures import *  # noqa: F403
from models_fixtures import KINDS  # noqa: F401
from test_feas_pairs import cli_world as qwen_world  # noqa: F401

pytestmark = pytest.mark.mlx
pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup import feas_models_control as control  # noqa: E402
from expert_soup import feas_models_tiers as tiers  # noqa: E402
from expert_soup import feas_pairs as fp  # noqa: E402
from expert_soup import feasibility  # noqa: E402
from expert_soup.models.base import QuantizedFolder  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[2] / "measurements" / "feasibility" / "models" / "check_models.py"


def load_script():
    spec = importlib.util.spec_from_file_location("check_models", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = load_script()


@pytest.fixture(scope="module")
def produced(world, folder, kind):
    """The tools' own tier 1 and tier 2 files on the tiny model, with 2 co-selected tokens as the minimum."""
    tiers.run_tier1(kind, folder, world, "tiny/repo")
    tiers.run_tier2(kind, folder, world, "tiny/repo", min_coselected=2)
    return kind, folder, world


@pytest.fixture
def small_minimum(monkeypatch):
    monkeypatch.setattr(check, "MIN_TOKENS", 2)


def run(produced, capsys, edit1=None, edit2=None, layers=()):
    kind, folder, world = produced
    for name, edit in (("tier1.json", edit1), ("tier2.json", edit2)):
        if edit is not None:
            doc = json.loads((world / name).read_text())
            edit(doc)
            (world / name).write_text(json.dumps(doc))
    code = check.main([kind, str(folder), str(world / "calibration"), str(world), *map(str, layers)])
    return code, capsys.readouterr().out


@pytest.fixture
def restore(produced):
    """Put the tools' files back after a test that edits them."""
    _, _, world = produced
    saved = {n: (world / n).read_bytes() for n in ("tier1.json", "tier2.json")}
    yield
    for name, data in saved.items():
        (world / name).write_bytes(data)


# ---- the reader ---------------------------------------------------------------------------------------------------


def test_the_checks_own_dequantization_equals_the_studys_on_every_module_of_a_quantized_model(qfolder, kind):
    mine, study = check.Folder(qfolder), QuantizedFolder(qfolder)
    names = [n[: -len(".scales")] for n in mine.where if n.endswith(".scales")]
    assert len(names) > 10
    for prefix in names:
        np.testing.assert_allclose(mine.linear(prefix), study.linear(prefix).numpy(), rtol=0, atol=1e-6, err_msg=prefix)
        assert mine.bits_group(prefix) == study.quantization(prefix)


def test_a_plain_tensor_is_read_as_the_study_reads_it(qfolder, kind):
    name = next(n for n in check.Folder(qfolder).where if n.endswith(("router.scale", "e_score_correction_bias")))
    np.testing.assert_array_equal(check.Folder(qfolder).plain(name), QuantizedFolder(qfolder).tensor(name).numpy())


def test_a_slice_of_the_first_axis_is_the_same_as_the_whole(qfolder, kind):
    folder = check.Folder(qfolder)
    prefix = next(n[: -len(".scales")] for n in folder.where if "switch" in n and n.endswith(".scales"))
    np.testing.assert_array_equal(folder.linear(prefix, 2, 5), folder.stack(prefix, step=3)[2:5])


# ---- nothing in the tools' files ----------------------------------------------------------------------------------


def test_the_check_finds_nothing_in_the_files_of_the_tools(produced, capsys, small_minimum):
    code, out = run(produced, capsys)  # the first, the middle and the last MoE layer
    assert code == 0 and "0 mismatch(es)" in out and "values checked from the raw weights" in out


def test_the_data_has_eligible_pairs_so_that_the_co_selected_checks_run(produced):
    doc = json.loads((produced[2] / "tier2.json").read_text())
    assert (
        doc["pairs"]["pooled"]["coselected"]["eligible_pairs"] > 0 and doc["pairs"]["layers"][0]["coselected_top_pairs"]
    )


def test_the_check_can_be_asked_for_one_layer(produced, capsys, small_minimum):
    layer = int(next(iter(json.loads((produced[2] / "tier1.json").read_text())["layers"])))
    code, _ = run(produced, capsys, layers=(layer,))
    assert code == 0


# ---- each kind of fault ---------------------------------------------------------------------------------------------

LAYER = "0"


def first_layer(doc, key="layers"):
    return doc[key][next(iter(doc[key]))]


TIER1_FAULTS = [
    ("ratio q50 of both", lambda d: first_layer(d)["raw"]["ratio"]["both"].__setitem__("q50", 0.5)),
    ("agreement mean", lambda d: first_layer(d)["raw"]["agreement"]["both"].__setitem__("mean", 0.7)),
    ("cosine q95", lambda d: first_layer(d)["raw"]["cosine"]["both"].__setitem__("q95", 0.9)),
    ("mean-expert ratio", lambda d: first_layer(d)["raw"]["mean_expert"]["both"].__setitem__("ratio", 0.9)),
    ("pairs", lambda d: first_layer(d).__setitem__("pairs", 7)),
]


@pytest.mark.parametrize(("label", "edit"), TIER1_FAULTS)
def test_the_check_finds_each_fault_put_into_tier_1(produced, capsys, small_minimum, restore, label, edit):
    code, out = run(
        produced,
        capsys,
        edit1=edit,
        layers=(int(next(iter(json.loads((produced[2] / "tier1.json").read_text())["layers"]))),),
    )
    assert code == 1 and "MISMATCH" in out and label.split()[0] in out


def pairs_layer(doc):
    return doc["pairs"]["layers"][0]


TIER2_FAULTS = [
    ("all max", lambda d: pairs_layer(d)["all"].__setitem__("max", pairs_layer(d)["all"]["max"] + 0.01)),
    ("all ge_0.1", lambda d: pairs_layer(d)["all"].__setitem__("ge_0.1", pairs_layer(d)["all"]["ge_0.1"] + 1)),
    ("all p99_9", lambda d: pairs_layer(d)["all"].__setitem__("p99_9", 0.77)),
    ("eligible pairs", lambda d: pairs_layer(d)["coselected"].__setitem__("eligible_pairs", 1)),
    ("co-selected max", lambda d: pairs_layer(d)["coselected"].__setitem__("max", 0.99)),
    ("top pair 1 cosine", lambda d: pairs_layer(d)["top_pairs"][0].__setitem__("cosine", 0.99)),
    ("top pair 1 experts", lambda d: pairs_layer(d)["top_pairs"][0].__setitem__("first", 15)),
    ("rank", lambda d: pairs_layer(d)["top_pairs"][0]["members"][0].__setitem__("frequency_rank", 99)),
    ("selections", lambda d: pairs_layer(d)["top_pairs"][0]["members"][1].__setitem__("calibration_selections", 1)),
    ("reap", lambda d: pairs_layer(d)["top_pairs"][0]["members"][0].__setitem__("reap_at_50", "maybe")),
    ("distribution q50", lambda d: pairs_layer(d)["distribution"].__setitem__("q50", 0.8)),
    ("25% gate_calibration", lambda d: first_layer(d)["removal"]["25"]["shares"].__setitem__("gate_calibration", 0.99)),
    (
        "50% selection_calibration",
        lambda d: first_layer(d)["removal"]["50"]["shares"].__setitem__("selection_calibration", 0.01),
    ),
    ("75% selection_probe", lambda d: first_layer(d)["removal"]["75"]["shares"].__setitem__("selection_probe", 0.01)),
    ("50% gate_probe", lambda d: first_layer(d)["removal"]["50"]["shares"].__setitem__("gate_probe", 0.99)),
    ("50% kept", lambda d: first_layer(d)["removal"]["50"].__setitem__("experts_kept", 9)),
    ("S1-avg group 0 share_new", lambda d: first_layer(d)["rows"]["S1-avg"][0].__setitem__("share_new", 0.123)),
    ("S4-avg group 2 share_members", lambda d: first_layer(d)["rows"]["S4-avg"][2].__setitem__("share_members", 0.0)),
    ("S4-avg group 1 members", lambda d: first_layer(d)["rows"]["S4-avg"][1].__setitem__("members", 99)),
    ("S4-avg rows", lambda d: first_layer(d)["rows"]["S4-avg"].pop()),
    ("never_selected count", lambda d: first_layer(d)["never_selected"].__setitem__("count", 99)),
    ("50% never_selected_removed", lambda d: first_layer(d)["removal"]["50"].__setitem__("never_selected_removed", 99)),
    ("S4-avg group 0 no_row", lambda d: first_layer(d)["rows"]["S4-avg"][0].__setitem__("no_row", True)),
    ("S1-avg group 0 member_ids", lambda d: first_layer(d)["rows"]["S1-avg"][0].__setitem__("member_ids", [0])),
]


@pytest.mark.parametrize(("label", "edit"), TIER2_FAULTS)
def test_the_check_finds_each_fault_put_into_tier_2(produced, capsys, small_minimum, restore, label, edit):
    layer = int(next(iter(json.loads((produced[2] / "tier2.json").read_text())["layers"])))
    code, out = run(produced, capsys, edit2=edit, layers=(layer,))
    assert code == 1 and "MISMATCH" in out and label in out


# ---- the ten highest pairs when two cosines are closer than the tolerance (A0.31 run, Nemotron layer 1) -------------

EXPERTS_STUB = 6  # 15 pairs: the ten highest are a part of them


class StubModel:
    """Only what `check_pairs` asks of a model: the number of experts, k and the selection of a probe."""

    experts = EXPERTS_STUB
    k = 2

    def select(self, probe):
        tokens = probe.shape[0]
        return np.tile(np.array([0, 1]), (tokens, 1)), None, np.ones(tokens)


def stub_pairs(cosine):
    first, second = np.triu_indices(EXPERTS_STUB, 1)
    return {
        "first": first, "second": second, "cosine": np.array(cosine, dtype=float),
        "co": np.full(first.size, np.nan), "tokens": np.zeros(first.size, dtype=np.int64),
        "similarity": np.zeros((EXPERTS_STUB, EXPERTS_STUB)),
    }  # fmt: skip


def stub_top_pairs(values, listed):
    """The json rows of the pairs `listed` (indices into the 15 pairs), with the members' data as the check finds it."""
    counts = [9, 8, 7, 6, 5, 4]
    reap = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    ranks = {e: r for r, e in enumerate(sorted(range(EXPERTS_STUB), key=lambda e: (-counts[e], e)), 1)}
    kept = check.kept_by_reap(np.array(reap), EXPERTS_STUB - EXPERTS_STUB * 50 // 100)
    rows = []
    for k in listed:
        i, j = int(values["first"][k]), int(values["second"][k])
        rows.append(
            {
                "first": i, "second": j, "cosine": float(values["cosine"][k]), "probe_coselected_tokens": 0,
                "members": [
                    {"frequency_rank": ranks[e], "calibration_selections": counts[e],
                     "reap_at_50": "kept" if e in kept else "removed"}
                    for e in (i, j)
                ],
            }
        )  # fmt: skip
    return rows, {"counts": np.array(counts), "reap": np.array(reap)}


def run_stub_pairs(monkeypatch, cosine, listed):
    values = stub_pairs(cosine)
    monkeypatch.setattr(check, "pair_values", lambda *args, **kwargs: values)
    rows, stats = stub_top_pairs(values, listed)
    record = {
        "all": check.summary(values["cosine"]),
        "distribution": {**check.percentiles(values["cosine"]), "n": 15},
        "coselected": {"eligible_pairs": 0},
        "top_pairs": rows,
    }
    report = check.Report()
    check.check_pairs(report, record, StubModel(), np.zeros((4, 3), dtype=np.float32), stats, "stub")
    return report.problems


# the pairs in the order of triu_indices: 0 is (0, 1), 1 is (0, 2), ... : cosines falling from 0.9, a tie at places 8
# and 9 (pairs 7 and 8), and a tie between the tenth and the eleventh place (pairs 9 and 10)
STUB_COSINES = [0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.5, 0.5 - 1e-7, 0.4, 0.4 - 1e-7, 0.3, 0.2, 0.1, 0.05]
STUB_TOP_TEN = list(range(10))


def test_the_ten_highest_pairs_as_recomputed_are_accepted(monkeypatch):
    assert run_stub_pairs(monkeypatch, STUB_COSINES, STUB_TOP_TEN) == []


@pytest.mark.parametrize(
    ("first", "second"),
    [(7, 8), (8, 7)],
    ids=["as ordered", "swapped"],
)
def test_two_pairs_closer_than_the_tolerance_may_stand_at_either_place(monkeypatch, first, second):
    listed = [*range(7), first, second, 9]  # places 8 and 9 hold the two tied pairs, in either order
    assert run_stub_pairs(monkeypatch, STUB_COSINES, listed) == []


def test_two_pairs_swapped_at_the_top_when_their_cosines_are_closer_than_the_tolerance(monkeypatch):
    cosines = [0.9, 0.9 - 1e-7, *STUB_COSINES[2:]]
    listed = [1, 0, *range(2, 10)]
    assert run_stub_pairs(monkeypatch, cosines, listed) == []


def test_the_pair_at_the_eleventh_place_may_stand_at_the_tenth_when_the_two_are_closer_than_the_tolerance(monkeypatch):
    assert run_stub_pairs(monkeypatch, STUB_COSINES, [*range(9), 10]) == []


def test_a_pair_that_is_not_within_the_tolerance_of_the_pair_at_its_place_is_a_fault(monkeypatch):
    listed = [1, 0, *range(2, 10)]  # cosines 0.85 and 0.9 are far apart
    problems = run_stub_pairs(monkeypatch, STUB_COSINES, listed)
    assert any("top pair 1 experts" in line for line in problems)


def test_a_pair_listed_twice_in_a_tie_is_a_fault(monkeypatch):
    listed = [*range(7), 7, 7, 9]  # pair 8 is missing, pair 7 is listed twice
    problems = run_stub_pairs(monkeypatch, STUB_COSINES, listed)
    assert any("distinct" in line for line in problems)


def test_a_model_folder_that_differs_is_noticed(produced, capsys, small_minimum, tmp_path):
    kind, folder, world = produced
    other = tmp_path / "other"
    shutil.copytree(folder, other)
    # the router of layer 0 is a different matrix: the selections, the shares and the rows change
    from safetensors.numpy import load_file, save_file

    weights = load_file(str(other / "model.safetensors"))
    for name in weights:
        if name.endswith(("router.proj.weight", "mixer.gate.weight")):
            weights[name] = np.roll(weights[name], 1, axis=0)
    save_file(weights, str(other / "model.safetensors"))
    code = check.main([kind, str(other), str(world / "calibration"), str(world)])
    assert code == 1 and "MISMATCH" in capsys.readouterr().out


def test_usage_is_printed_for_too_few_arguments_and_for_an_unknown_kind(capsys):
    assert check.main(["gemma4"]) == 2 and "usage:" in capsys.readouterr().err
    assert check.main(["llama", "a", "b", "c"]) == 2


# ---- the control ---------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qwen_control(qwen_world, tmp_path_factory):  # noqa: F811
    root, vendor, cal = qwen_world
    out = tmp_path_factory.mktemp("qwen_control")
    assert feasibility.run_level0(feasibility.Level0Config(vendor, out)).complete
    assert (
        fp.main(
            [
                "--vendor",
                str(vendor),
                "--calibration",
                str(cal),
                "--out-json",
                str(out / "pairs.json"),
                "--out-txt",
                str(out / "pairs.txt"),
            ]
        )
        == 0
    )
    control.run_control(root / "full", cal, out / "level0.json", out / "pairs.json", out)
    return root / "full", cal, out / "qwen-4bit-control.json"


def test_the_check_finds_nothing_in_the_control_file(qwen_control, capsys, monkeypatch):
    monkeypatch.setattr(check, "MIN_TOKENS", 20)
    folder, cal, path = qwen_control
    assert check.main(["qwen4bit", str(folder), str(cal), str(path)]) == 0
    assert "0 mismatch(es)" in capsys.readouterr().out


def test_the_check_finds_faults_in_the_control_file(qwen_control, capsys, tmp_path):
    folder, cal, path = qwen_control
    doc = json.loads(path.read_text())
    doc["tier1"]["layers"]["0"]["raw"]["cosine"]["both"]["q50"] += 0.01
    doc["pairs"]["layers"][1]["all"]["ge_0.1"] += 1
    bad = tmp_path / "control.json"
    bad.write_text(json.dumps(doc))
    assert check.main(["qwen4bit", str(folder), str(cal), str(bad), "0", "1"]) == 1
    out = capsys.readouterr().out
    assert "layer 0 tier 1 cosine both q50" in out and "layer 1 pairs all ge_0.1" in out


# ---- a group without a row (A0.29) ----------------------------------------------------------------------------------


@pytest.fixture
def never_selected(produced, small_minimum):
    """A layer where every member of the third group of S4-avg was never selected: the tool's record for it, the
    statistics the check reads for it (the counts of the group set to zero, the REAP scores as they were) and the
    unchanged statistics."""
    from test_feas_models_tiers import ZeroedCounts, s4_groups

    from expert_soup.calibrate import CalibrationFolder
    from expert_soup.models import get_adapter

    kind, folder, world = produced
    adapter = get_adapter(kind, folder)
    layer = adapter.layers[0]
    calibration = world / "calibration"
    run_folder = CalibrationFolder(calibration, draw=1)
    lw, probe_t, stats_t = adapter.layer(layer), run_folder.probe(layer).float(), run_folder.layer_stats(layer)
    groups = s4_groups(adapter, lw, probe_t, stats_t)
    _, record = tiers.tier2_layer(adapter, lw, probe_t, ZeroedCounts(stats_t, groups[2]))
    model = check.Model(kind, check.Folder(folder), layer)
    probe, stats = check.read_probe(calibration, layer), check.read_stats(calibration, layer)
    tier2 = json.loads((world / "tier2.json").read_text())
    pairs_record = next(r for r in tier2["pairs"]["layers"] if r["layer"] == layer)
    run = check.check_pairs(check.Report(), pairs_record, model, probe, stats, "setup")
    zeroed = dict(stats, counts=stats["counts"].copy())
    zeroed["counts"][list(groups[2])] = 0
    return model, probe, stats, zeroed, run, groups, record, tier2["layers"][str(layer)]


def problems(report, needle="rows"):
    return [p for p in report.problems if needle in p]


def test_the_check_accepts_the_tools_record_of_a_group_without_a_row(never_selected):
    model, probe, _, zeroed, run, _, record, _ = never_selected
    assert record["rows"]["S4-avg"][2]["no_row"] is True
    report = check.Report()
    check.check_rows(report, record, model, probe, zeroed, run, "layer")
    assert report.problems == [] and report.checked > 10


def test_the_check_refuses_a_group_without_a_row_whose_members_were_selected(never_selected):
    model, probe, stats, _, run, _, record, _ = never_selected
    report = check.Report()
    check.check_rows(
        report, record, model, probe, stats, run, "layer"
    )  # the unchanged counts: the members were selected
    assert any("S4-avg group 2 no_row" in p for p in report.problems)


def test_the_check_refuses_a_row_the_tool_made_for_a_group_without_a_selected_member(never_selected):
    model, probe, _, zeroed, run, _, _, normal = never_selected
    report = check.Report()
    check.check_rows(report, normal, model, probe, zeroed, run, "layer")
    assert any("S4-avg group 2 no_row" in p for p in report.problems)


def test_the_check_refuses_a_group_without_a_row_that_does_not_count_as_zero(never_selected):
    model, probe, _, zeroed, run, _, record, _ = never_selected
    edited = json.loads(json.dumps(record))
    edited["rows"]["S4-avg"][2]["share_new"] = 0.25
    report = check.Report()
    check.check_rows(report, edited, model, probe, zeroed, run, "layer")
    assert any("S4-avg group 2 share_new" in p for p in report.problems)


def test_the_check_refuses_other_member_ids_and_other_member_shares(never_selected):
    model, probe, _, zeroed, run, groups, record, _ = never_selected
    edited = json.loads(json.dumps(record))
    edited["rows"]["S4-avg"][2]["member_ids"] = [*groups[2], 99]
    edited["rows"]["S4-avg"][2]["share_members"] = 0.999
    report = check.Report()
    check.check_rows(report, edited, model, probe, zeroed, run, "layer")
    assert any("group 2 member_ids" in p for p in report.problems) and any(
        "group 2 share_members" in p for p in report.problems
    )


def test_the_check_reads_the_never_selected_experts_of_a_layer(never_selected):
    _, _, stats, zeroed, _, _, record, normal = never_selected
    report = check.Report()
    check.check_never_selected(report, normal, stats, "layer")
    assert report.problems == []
    report = check.Report()
    check.check_never_selected(report, record, zeroed, "layer")
    assert report.problems == [] and record["never_selected"]["experts"]
    check.check_never_selected(
        report, record, stats, "layer"
    )  # the unchanged counts: the record names experts that were selected
    assert any("never_selected experts" in p for p in report.problems)


def test_the_kept_set_by_reap_gives_a_tie_to_the_lower_expert_index():
    scores = np.array([1.0, 1.0, 1.0, 0.5, 0.0, 0.0])
    assert check.kept_by_reap(scores, 2) == {0, 1}
    assert check.kept_by_reap(scores, 5) == {0, 1, 2, 3, 4}  # the two experts at 0.0 tie: the lower index stays


@pytest.fixture(scope="module")
def qwen_files(qwen_world, tmp_path_factory):  # noqa: F811
    root, vendor, cal = qwen_world
    out = tmp_path_factory.mktemp("qwen_check_shared")
    args = ["--vendor", str(vendor), "--calibration", str(cal)]
    assert fp.main([*args, "--out-json", str(out / "pairs.json"), "--out-txt", str(out / "pairs.txt")]) == 0
    return root, vendor, cal, out


# ---- the shared-component check (A0.30) -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def shared_world(produced):
    from expert_soup import feas_models_shared as sh

    kind, folder, world = produced
    sh.run_shared_model(kind, folder, world, min_coselected=2)
    return kind, folder, world


def run_shared(shared_world, capsys, edit=None, layers=()):
    kind, folder, world = shared_world
    if edit is not None:
        doc = json.loads((world / "shared.json").read_text())
        edit(doc)
        (world / "shared.json").write_text(json.dumps(doc))
    code = check.main(
        ["shared", kind, str(folder), str(world / "calibration"), str(world / "shared.json"), *map(str, layers)]
    )
    return code, capsys.readouterr().out


@pytest.fixture
def restore_shared(shared_world):
    _, _, world = shared_world
    saved = (world / "shared.json").read_bytes()
    yield
    (world / "shared.json").write_bytes(saved)


def test_the_check_finds_nothing_in_the_shared_file_of_the_tool(shared_world, capsys, small_minimum):
    code, out = run_shared(shared_world, capsys)
    assert code == 0 and "0 mismatch(es)" in out and "values checked from the raw weights" in out


def shared_pairs(doc):
    return doc["pairs"]["layers"][0]


SHARED_FAULTS = [
    ("centered all max", lambda d: shared_pairs(d)["all"].__setitem__("max", shared_pairs(d)["all"]["max"] + 0.01)),
    (
        "centered all ge_0.1",
        lambda d: shared_pairs(d)["all"].__setitem__("ge_0.1", shared_pairs(d)["all"]["ge_0.1"] + 1),
    ),
    ("centered all p99_9", lambda d: shared_pairs(d)["all"].__setitem__("p99_9", 0.9)),
    ("centered eligible pairs", lambda d: shared_pairs(d)["coselected"].__setitem__("eligible_pairs", 1)),
    ("centered distribution q50", lambda d: shared_pairs(d)["distribution"].__setitem__("q50", 0.8)),
    ("centered top pair 1 cosine", lambda d: shared_pairs(d)["top_pairs"][0].__setitem__("cosine", 0.99)),
    ("centered top pair 1 experts", lambda d: shared_pairs(d)["top_pairs"][0].__setitem__("first", 15)),
    ("expert_cosine q50", lambda d: next(iter(d["layers"].values()))["expert_cosine"].__setitem__("q50", 0.99)),
    ("expert_cosine mean", lambda d: next(iter(d["layers"].values()))["expert_cosine"].__setitem__("mean", -0.5)),
    ("norm_share", lambda d: next(iter(d["layers"].values())).__setitem__("norm_share", 0.99)),
]


@pytest.mark.parametrize(("label", "edit"), SHARED_FAULTS)
def test_the_check_finds_each_fault_put_into_the_shared_file(
    shared_world, capsys, small_minimum, restore_shared, label, edit
):
    layer = int(next(iter(json.loads((shared_world[2] / "shared.json").read_text())["layers"])))
    code, out = run_shared(shared_world, capsys, edit=edit, layers=(layer,))
    assert code == 1 and "MISMATCH" in out and label in out


def test_the_shared_mode_needs_its_arguments_and_a_known_kind(capsys):
    assert check.main(["shared", "gemma4"]) == 2 and "usage:" in capsys.readouterr().err
    assert check.main(["shared", "llama", "a", "b", "c"]) == 2


def test_the_check_reads_the_vendor_folder_and_the_dequantized_4_bit_folder_of_qwen(qwen_files, tmp_path, capsys):
    from expert_soup import feas_models_shared as sh

    root, vendor, cal, out = qwen_files
    sh.run_shared_qwen("vendor", vendor, cal, tmp_path / "full", name="Qwen full", raw_pairs=out / "pairs.json")
    assert check.main(["shared", "qwenfull", str(vendor), str(cal), str(tmp_path / "full" / "shared.json")]) == 0
    sh.run_shared_qwen("mlx-4bit", root / "full", cal, tmp_path / "q4", name="Qwen 4-bit")
    assert check.main(["shared", "qwen4bit", str(root / "full"), str(cal), str(tmp_path / "q4" / "shared.json")]) == 0
    assert "0 mismatch(es)" in capsys.readouterr().out
    bad = json.loads((tmp_path / "full" / "shared.json").read_text())
    bad["layers"]["0"]["norm_share"] += 0.1
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    assert check.main(["shared", "qwenfull", str(vendor), str(cal), str(tmp_path / "bad.json")]) == 1
    assert "layer 0 norm_share" in capsys.readouterr().out
