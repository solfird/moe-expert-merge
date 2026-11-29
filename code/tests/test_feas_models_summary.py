"""The A0.28 summary: one row per model from the result files, and the line of the reading convention.

The Qwen files are synthetic (the structure of the real files, numbers chosen to be checked by hand); the new-model
files are the real output of the tools on the tiny models."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from models_fixtures import *  # noqa: F403
from models_fixtures import KINDS  # noqa: F401

pytestmark = pytest.mark.mlx
pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup import feas_models_summary as fs  # noqa: E402
from expert_soup import feas_models_tiers as tiers  # noqa: E402

PAIRS = 1_000_000


def level0_layer(offset: float) -> dict:
    def dist(value):
        return {"q05": value, "q25": value, "q50": value, "q75": value, "q95": value, "mean": value, "n": 3}

    return {
        "raw": {
            "ratio": {c: dist(0.9 + offset) for c in ("gate_up", "down", "both")},
            "agreement": {c: dist(0.5 + offset) for c in ("gate_up", "down", "both")},
            "cosine": {c: dist(0.001 + offset) for c in ("gate_up", "down", "both")},
            "mean_expert": {c: {"ratio": 0.07 + offset} for c in ("gate_up", "down", "both")},
        }
    }


def pooled(ge05: int, ge02: int, ge01: int = 5000, eligible: int = 100) -> dict:
    return {
        "pairs": PAIRS,
        "layers": 2,
        "all": {"n": PAIRS, "max": 0.52, "p99": 0.05, "p99_9": 0.17, "ge_0.1": ge01, "ge_0.2": ge02, "ge_0.5": ge05},
        "coselected": {
            "eligible_pairs": eligible,
            "max": 0.5,
            "p99": 0.2,
            "p99_9": 0.3,
            "ge_0.1": 9,
            "ge_0.2": 5,
            "ge_0.5": 1,
        },
        "similar_pairs": {"all": ge05, "coselected": 1},
    }


def synthetic_qwen(root: Path, *, ge05: int = 1, ge02: int = 599) -> dict[str, Path]:
    layers0 = {"0": level0_layer(0.0), "1": level0_layer(0.1)}
    (root / "level0.json").write_text(json.dumps({"layers": layers0}))
    layer_pairs = [{"layer": 0}, {"layer": 1}]
    (root / "pairs.json").write_text(
        json.dumps({"pooled": pooled(ge05, ge02), "settings": {"experts": 256, "top_k": 8}, "layers": layer_pairs})
    )
    shares = lambda s: {"gate_calibration": s, "selection_calibration": s + 0.1, "gate_probe": s, "selection_probe": s}  # noqa: E731
    (root / "level1.json").write_text(
        json.dumps(
            {
                "layers": {
                    "0": {
                        "rates": {"25": {"shares": shares(0.1)}, "50": {"shares": shares(0.3)}},
                        "r1": {"n_selected": 254, "n_experts": 256},
                    },
                    "1": {
                        "rates": {"25": {"shares": shares(0.2)}, "50": {"shares": shares(0.5)}},
                        "r1": {"n_selected": 256, "n_experts": 256},
                    },
                }
            }
        )
    )
    group = lambda new, members: {"share_new": new, "share_members": members, "slots_members": 3.0}  # noqa: E731
    (root / "share.json").write_text(
        json.dumps(
            {
                "stock": {
                    "S1-avg.r50": {
                        "layers": [{"layer": 0, "groups": [group(0.0, 0.9)]}, {"layer": 1, "groups": [group(0.0, 0.8)]}]
                    },
                    "S4-avg.r50": {
                        "layers": [
                            {
                                "layer": 0,
                                "groups": [group(0.0, 0.5), group(0.01, 0.6), group(0.02, 0.7), group(0.03, 0.8)],
                            },
                            {
                                "layer": 1,
                                "groups": [group(0.1, 0.5), group(0.1, 0.6), group(0.1, 0.7), group(0.1, 0.8)],
                            },
                        ]
                    },
                }
            }
        )
    )
    control_layers = {"0": level0_layer(0.0)}
    (root / "control.json").write_text(
        json.dumps(
            {
                "tier1": {"layers": control_layers, "level0": tiers.level0_means({0: control_layers["0"]})},
                "meta": {"settings": {"experts": 256, "top_k": 8}},
                "pairs": {"pooled": pooled(ge05, ge02)},
            }
        )
    )
    return {n: root / f"{n}.json" for n in ("level0", "pairs", "level1", "share", "control")}


@pytest.fixture(scope="module")
def results(world, folder, kind):
    tiers.run_tier1(kind, folder, world, "tiny/repo")
    tiers.run_tier2(kind, folder, world, "tiny/repo")
    return kind, world


def run(files, models, out):
    return fs.run_summary(
        files["level0"], files["pairs"], files["level1"], files["share"], files["control"], models, out
    )


# ---- the reading convention ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ge05", "ge02", "expected"),
    [
        (0, 0, True),
        (99, 4999, True),  # 0.0099% and 0.4999%
        (100, 0, False),  # 0.01% is not under 0.01%
        (0, 5000, False),  # 0.5% is not under 0.5%
        (1, 599, True),  # Qwen: 1 and 599 of 1,305,600 would be 0.00008% and 0.046%
        (500, 100, False),
    ],
)
def test_the_convention_is_strictly_under_both_limits(ge05, ge02, expected):
    assert fs.agrees({"ge_0.5": ge05 / PAIRS, "ge_0.2": ge02 / PAIRS}) is expected


def test_a_model_with_no_pair_has_nothing_to_read():
    with pytest.raises(fs.SummaryError, match="no pair"):
        fs.agrees({"ge_0.5": None, "ge_0.2": None})


def test_the_qwen_numbers_of_the_amendment_agree_with_the_convention():
    shares = {"ge_0.5": 1 / 1_305_600, "ge_0.2": 599 / 1_305_600}
    assert fs.agrees(shares)


def test_the_reading_line_has_the_form_of_the_amendment(tmp_path):
    (tmp_path / "yes").mkdir()
    (tmp_path / "no").mkdir()
    files = synthetic_qwen(tmp_path / "yes")
    doc = run(files, {}, tmp_path / "out")
    lines = doc["reading"]
    assert (
        lines[0]
        == "Qwen full: agrees with Qwen: yes (share at or above 0.5 = 0.0001%, share at or above 0.2 = 0.0599%)"
    )
    assert lines[1].startswith("Qwen 4-bit: agrees with Qwen: yes (share at or above 0.5 = ")
    disagree = run(synthetic_qwen(tmp_path / "no", ge05=500, ge02=8000), {}, tmp_path / "out2")
    assert (
        "agrees with Qwen: no (share at or above 0.5 = 0.0500%, share at or above 0.2 = 0.8000%)"
        in disagree["reading"][0]
    )


# ---- the rows -----------------------------------------------------------------------------------------------------


def test_the_qwen_rows_are_computed_by_hand_from_the_files(tmp_path):
    doc = run(synthetic_qwen(tmp_path), {}, tmp_path / "out")
    full, control = doc["rows"]
    assert (full["layers"], full["experts"], full["top_k"]) == (2, 256, 8)
    assert full["level0"]["difference ratio both"] == pytest.approx(0.95)  # mean of 0.9 and 1.0
    assert full["pairs"]["counts"] == {"ge_0.1": 5000, "ge_0.2": 599, "ge_0.5": 1}
    assert full["pairs"]["shares"]["ge_0.2"] == pytest.approx(599 / PAIRS)
    assert full["removal"]["25"]["selection_calibration"] == pytest.approx(0.25)  # (0.2 + 0.3) / 2
    assert full["removal"]["50"]["gate_calibration"] == pytest.approx(0.4)  # (0.3 + 0.5) / 2
    assert "75" not in full["removal"]
    assert full["new_rows"]["S1-avg"] == {
        "rows": 2, "groups_without_row": 0, "layers_with_no_row": [], "experts_without_row": 0, "share_new": 0.0,
        "share_members": pytest.approx(0.85),
    }  # fmt: skip
    assert full["never_selected"] == {"total": 2, "layers_with_any": 1, "layers": {"0": 2, "1": 0}}
    assert any("A0.29" in n and "no group is without a row" in n for n in full["notes"])
    assert any("never selected" in n and "Level 1" in n for n in full["notes"])
    assert control["never_selected"] == full["never_selected"]  # the same calibration run
    assert full["new_rows"]["S4-avg"]["rows"] == 8
    assert full["new_rows"]["S4-avg"]["share_new"] == pytest.approx((0 + 0.01 + 0.02 + 0.03 + 0.4) / 8)
    assert control["removal"] is None and control["new_rows"] is None and control["short"] == "Qwen 4-bit"


def test_a_new_model_row_comes_from_its_two_files(results, tmp_path):
    kind, world = results
    files = synthetic_qwen(tmp_path)
    doc = run(files, {kind: world}, tmp_path / "out")
    row = doc["rows"][2]
    tier2 = json.loads((world / "tier2.json").read_text())
    pooled_pairs = tier2["pairs"]["pooled"]
    assert row["short"] == kind and row["layers"] == 3 and row["experts"] == 16
    assert row["pairs"]["pairs"] == pooled_pairs["pairs"] == 3 * 120
    assert row["pairs"]["counts"]["ge_0.2"] == pooled_pairs["all"]["ge_0.2"]
    assert set(row["removal"]) == {"25", "50", "75"} and set(row["new_rows"]) == {"S1-avg", "S4-avg"}
    assert row["new_rows"]["S1-avg"]["rows"] == 3 and row["new_rows"]["S4-avg"]["rows"] == 12
    mean = sum(layer["removal"]["50"]["shares"]["selection_calibration"] for layer in tier2["layers"].values()) / 3
    assert row["removal"]["50"]["selection_calibration"] == pytest.approx(mean)
    assert doc["reading"][2].startswith(f"{kind}: agrees with Qwen: ")


def test_a_group_with_no_row_counts_as_zero_in_the_means_and_is_reported(results, tmp_path):
    """A0.29: a group whose members were never selected gets no row, counts as a new-row share of 0, and is reported."""
    kind, world = results
    edited = tmp_path / "edited"
    shutil.copytree(world, edited, ignore=shutil.ignore_patterns("calibration"))
    doc = json.loads((edited / "tier2.json").read_text())
    layers = sorted(doc["layers"], key=int)
    group = doc["layers"][layers[1]]["rows"]["S4-avg"][2]
    group.update({"no_row": True, "member_ids": [3, 5, 9]})  # whatever share_new says, a group without a row is a 0
    group["share_new"] = 0.5
    (edited / "tier2.json").write_text(json.dumps(doc))
    summary = run(synthetic_qwen(tmp_path), {kind: edited}, tmp_path / "out")
    row = summary["rows"][2]["new_rows"]
    every = [g for layer in doc["layers"].values() for g in layer["rows"]["S4-avg"]]
    assert row["S4-avg"]["rows"] == 12 and row["S4-avg"]["groups_without_row"] == 1
    assert row["S4-avg"]["layers_with_no_row"] == [int(layers[1])] and row["S4-avg"]["experts_without_row"] == 3
    assert row["S4-avg"]["share_new"] == pytest.approx(
        sum(0.0 if g.get("no_row") else g["share_new"] for g in every) / 12
    )
    assert row["S4-avg"]["share_members"] == pytest.approx(sum(g["share_members"] for g in every) / 12)
    assert row["S1-avg"]["groups_without_row"] == 0
    text = (tmp_path / "out" / "summary.md").read_text()
    assert f"{kind}: S4-avg has 1 groups without a row (members never selected) in layers {layers[1]}" in text
    never = summary["rows"][2]["never_selected"]
    assert (
        never["total"] == doc["never_selected"]["total"]
        and never["layers_with_any"] == doc["never_selected"]["layers_with_any"]
    )


def test_the_table_has_a_row_per_model_and_the_reading_lines(results, tmp_path):
    kind, world = results
    run(synthetic_qwen(tmp_path), {kind: world}, tmp_path / "out")
    text = (tmp_path / "out" / "summary.md").read_text()
    table = [line for line in text.split("## Shared component (A0.30)")[0].splitlines() if line.startswith("| ")]
    assert len(table) == 1 + 3  # the header and three rows; the separator line starts with `|-`
    assert any(line.startswith("| Qwen full |") for line in table) and any(
        line.startswith(f"| {kind} |") for line in table
    )
    assert "## Reading convention of A0.28" in text and "agrees with Qwen:" in text
    assert text.count("agrees with Qwen:") == 3
    assert "n/a" in text  # the control has no (b) and (c)
    assert "SHA-256" in text


def test_the_summary_is_deterministic_and_a_changed_file_is_refused(results, tmp_path):
    kind, world = results
    files = synthetic_qwen(tmp_path)
    run(files, {kind: world}, tmp_path / "a")
    run(files, {kind: world}, tmp_path / "b")
    for name in ("summary.json", "summary.md"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    (tmp_path / "b" / "summary.md").write_text("old")
    with pytest.raises(Exception, match="exists and differs"):
        run(files, {kind: world}, tmp_path / "b")


# ---- refusals -----------------------------------------------------------------------------------------------------


def test_a_missing_file_is_refused_with_its_name(tmp_path):
    files = synthetic_qwen(tmp_path)
    files["level1"] = tmp_path / "absent.json"
    with pytest.raises(fs.SummaryError, match=r"absent\.json not found"):
        run(files, {}, tmp_path / "out")


def test_a_file_that_is_not_json_is_refused(tmp_path):
    files = synthetic_qwen(tmp_path)
    files["pairs"].write_text("{")
    with pytest.raises(fs.SummaryError, match=r"pairs\.json: not a JSON file"):
        run(files, {}, tmp_path / "out")


def test_a_file_without_a_needed_key_is_refused_with_the_key(tmp_path):
    files = synthetic_qwen(tmp_path)
    doc = json.loads(files["share"].read_text())
    del doc["stock"]["S4-avg.r50"]
    files["share"].write_text(json.dumps(doc))
    with pytest.raises(fs.SummaryError, match=r"share\.json: `stock\.S4-avg\.r50` is missing"):
        run(files, {}, tmp_path / "out")
    (tmp_path / "sub").mkdir()
    files2 = synthetic_qwen(tmp_path / "sub")
    doc = json.loads(files2["pairs"].read_text())
    del doc["pooled"]
    files2["pairs"].write_text(json.dumps(doc))
    with pytest.raises(fs.SummaryError, match=r"pairs\.json: `pooled` is missing"):
        run(files2, {}, tmp_path / "out2")


def test_level_files_with_other_layers_are_refused(tmp_path):
    files = synthetic_qwen(tmp_path)
    doc = json.loads(files["level1"].read_text())
    del doc["layers"]["1"]
    files["level1"].write_text(json.dumps(doc))
    with pytest.raises(fs.SummaryError, match=r"level1\.json: its layers are not those of"):
        run(files, {}, tmp_path / "out")


def test_a_result_folder_of_another_model_or_other_layers_is_refused(results, tmp_path):
    kind, world = results
    other = "nemotron" if kind == "gemma4" else "gemma4"
    files = synthetic_qwen(tmp_path)
    with pytest.raises(fs.SummaryError, match=f"not {other!r}"):
        run(files, {other: world}, tmp_path / "out")
    broken = tmp_path / "broken"
    shutil.copytree(world, broken, ignore=shutil.ignore_patterns("calibration"))
    doc = json.loads((broken / "tier2.json").read_text())
    del doc["layers"][next(iter(doc["layers"]))]
    (broken / "tier2.json").write_text(json.dumps(doc))
    with pytest.raises(fs.SummaryError, match="its layers are not those of"):
        run(files, {kind: broken}, tmp_path / "out2")


def test_the_command_line(results, tmp_path, capsys):
    kind, world = results
    files = synthetic_qwen(tmp_path)
    args = [
        "--level0", str(files["level0"]), "--pairs", str(files["pairs"]), "--level1", str(files["level1"]),
        "--share", str(files["share"]), "--control", str(files["control"]), "--out", str(tmp_path / "o"),
    ]  # fmt: skip
    assert fs.main([*args, "--model", f"{kind}={world}"]) == 0 and (tmp_path / "o" / "summary.md").is_file()
    assert fs.main([*args, "--model", "nofolder"]) == 2
    assert "expected NAME=FOLDER" in capsys.readouterr().err
    assert fs.main([args[0], str(tmp_path / "zzz.json"), *args[2:]]) == 2


# ---- the shared-component measures (A0.30) --------------------------------------------------------------------------


def write_shared(
    path: Path, ge05: int, ge02: int, ge01: int = 400, mean_cosine: float = 0.38, share: float = 0.12
) -> Path:
    doc = {
        "model": "synthetic",
        "layers": {"0": {"layer": 0}, "1": {"layer": 1}},
        "pairs": {"pooled": pooled(ge05, ge02, ge01)},
        "expert_cosine": {
            "n": 512,
            "q05": 0.1,
            "q25": 0.2,
            "q50": 0.38,
            "q75": 0.5,
            "q95": 0.6,
            "mean": mean_cosine,
        },
        "norm_share": {"mean": share, "min": share / 2, "max": share * 2},
    }
    path.write_text(json.dumps(doc))
    return path


def run_with_shared(files, models, out, tmp_path, *, full=(0, 1000), q4=(100, 2000)):
    shared = {
        "qwen_full": write_shared(tmp_path / "shared_full.json", *full),
        "qwen_4bit": write_shared(tmp_path / "shared_4bit.json", *q4),
    }
    return fs.run_summary(
        files["level0"], files["pairs"], files["level1"], files["share"], files["control"], models, out,
        shared_qwen_full=shared["qwen_full"], shared_qwen_4bit=shared["qwen_4bit"],
    )  # fmt: skip


def test_the_centered_reading_lines_apply_the_convention_to_the_centered_pairs_in_their_own_lines(tmp_path):
    doc = run_with_shared(synthetic_qwen(tmp_path), {}, tmp_path / "out", tmp_path)
    assert doc["centered_reading"] == [
        "Qwen full: centered pairs: agrees with Qwen: yes "
        "(share at or above 0.5 = 0.0000%, share at or above 0.2 = 0.1000%)",
        "Qwen 4-bit: centered pairs: agrees with Qwen: no "
        "(share at or above 0.5 = 0.0100%, share at or above 0.2 = 0.2000%)",
    ]
    assert doc["reading"][0].startswith("Qwen full: agrees with Qwen: yes")  # the raw lines are not touched
    text = (tmp_path / "out" / "summary.md").read_text()
    assert "## Centered pairs, reading convention of A0.30" in text and "Qwen 4-bit: centered pairs: agrees" in text


def test_the_shared_table_has_a_row_per_model_and_the_numbers_of_the_files(tmp_path):
    doc = run_with_shared(synthetic_qwen(tmp_path), {}, tmp_path / "out", tmp_path, full=(5, 1500, 7000))
    full = doc["rows"][0]["shared"]
    assert full["pairs"]["counts"] == {"ge_0.1": 7000, "ge_0.2": 1500, "ge_0.5": 5}
    assert full["pairs"]["shares"]["ge_0.2"] == pytest.approx(1500 / PAIRS)
    assert full["expert_cosine"]["mean"] == 0.38 and full["norm_share"]["mean"] == 0.12
    text = (tmp_path / "out" / "summary.md").read_text()
    table = text.split("## Shared component (A0.30)")[1].split("## ")[0]
    rows = [line for line in table.splitlines() if line.startswith("| Qwen")]
    assert len(rows) == 2 and "1,500 (0.1500%)" in rows[0] and "0.380" in rows[0] and "0.120" in rows[0]


def test_a_row_without_shared_measures_says_n_a_and_has_no_centered_line(tmp_path):
    doc = fs.run_summary(
        *[synthetic_qwen(tmp_path)[k] for k in ("level0", "pairs", "level1", "share", "control")], {}, tmp_path / "out"
    )
    assert doc["rows"][0]["shared"] is None and doc["centered_reading"] == []
    text = (tmp_path / "out" / "summary.md").read_text()
    assert "n/a" in text.split("## Shared component (A0.30)")[1].split("## ")[0]


def test_a_shared_file_with_another_pair_count_than_the_raw_counts_is_refused(tmp_path):
    files = synthetic_qwen(tmp_path)
    bad = write_shared(tmp_path / "bad.json", 0, 10)
    doc = json.loads(bad.read_text())
    doc["pairs"]["pooled"]["pairs"] = 12345
    bad.write_text(json.dumps(doc))
    with pytest.raises(
        fs.SummaryError, match=r"bad\.json: the centered pairs have 12,345 pairs, the raw pair counts 1,000,000"
    ):
        fs.run_summary(
            files["level0"], files["pairs"], files["level1"], files["share"], files["control"], {}, tmp_path / "out",
            shared_qwen_full=bad,
        )  # fmt: skip


def test_a_new_model_takes_its_shared_file_from_its_result_folder(results, folder, tmp_path):
    from expert_soup import feas_models_shared as sh

    kind, world = results
    sh.run_shared_model(kind, folder, world, min_coselected=2)
    doc = run_with_shared(synthetic_qwen(tmp_path), {kind: world}, tmp_path / "out", tmp_path)
    row = doc["rows"][2]
    shared = json.loads((world / "shared.json").read_text())
    assert row["shared"]["pairs"]["counts"]["ge_0.2"] == shared["pairs"]["pooled"]["all"]["ge_0.2"]
    assert row["shared"]["norm_share"]["mean"] == pytest.approx(shared["norm_share"]["mean"])
    assert doc["centered_reading"][2].startswith(f"{kind}: centered pairs: agrees with Qwen: ")
    assert len(doc["centered_reading"]) == 3
