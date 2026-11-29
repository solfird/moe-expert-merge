"""The precision control of A0.28: the dequantized 4-bit weights of Qwen, the Level 0 measures and the pair counts from
them, next to the values on file. Tiny Qwen model converted with the study's recipe."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from test_feas_pairs import cli_world  # noqa: F401

pytestmark = pytest.mark.mlx
pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup import feas_pairs as fp  # noqa: E402
from expert_soup import feasibility  # noqa: E402
from expert_soup.calibrate import CalibrationFolder  # noqa: E402
from expert_soup.feas_level0 import h3_statistics  # noqa: E402
from expert_soup.feas_models_control import ControlError, main, run_control  # noqa: E402
from expert_soup.models.base import ModelError  # noqa: E402
from expert_soup.models.qwen4bit import Qwen4bitFolder  # noqa: E402
from expert_soup.tiny import layer_tensors  # noqa: E402


@pytest.fixture(scope="module")
def files(cli_world, tmp_path_factory):  # noqa: F811
    """The 'on file' results of the tiny model: Level 0 and the pairs of step 1 from the vendor weights."""
    root, vendor, cal = cli_world
    out = tmp_path_factory.mktemp("on_file")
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
    return root / "full", cal, out / "level0.json", out / "pairs.json"


def test_the_reader_returns_the_dequantized_weights_in_the_vendor_layout(files, wide_model):
    folder, *_ = files
    qwen = Qwen4bitFolder(folder)
    assert qwen.layers == (0, 1) and qwen.num_experts == 8 and qwen.top_k == 2
    w, original = qwen.layer(0), layer_tensors(wide_model, 0)
    assert w.router.dtype == torch.float32 and w.gate_up_proj.shape == original.gate_up_proj.shape
    for name in ("router", "gate_up_proj", "down_proj", "shared_gate_proj", "shared_up_proj", "shared_down_proj"):
        a, b = getattr(w, name), getattr(original, name).float()
        assert a.shape == b.shape
        assert float((a - b).norm() / b.norm()) < 0.12, name  # 4 bits: about 0.07
    width = original.down_proj.shape[2]
    first_rows, last_rows = w.gate_up_proj[:, :width], w.gate_up_proj[:, width:]
    gate, up = original.gate_up_proj[:, :width], original.gate_up_proj[:, width:]
    assert float((first_rows - gate).norm()) < float((first_rows - up).norm())  # the gate comes first
    assert float((last_rows - up).norm()) < float((last_rows - gate).norm())


def test_a_layer_that_is_not_a_moe_layer_and_an_unknown_activation_are_refused(files, tmp_path):
    folder, *_ = files
    with pytest.raises(ModelError, match="layer 9 is not a MoE layer"):
        Qwen4bitFolder(folder).layer(9)
    copy = tmp_path / "m"
    shutil.copytree(folder, copy)
    config = json.loads((copy / "config.json").read_text())
    (config.get("text_config") or config)["hidden_act"] = "gelu"
    (copy / "config.json").write_text(json.dumps(config))
    with pytest.raises(ModelError, match="hidden_act 'gelu'"):
        Qwen4bitFolder(copy)


def test_the_control_computes_both_sets_from_the_dequantized_weights(files, tmp_path):
    folder, cal, level0, pairs = files
    doc = run_control(folder, cal, level0, pairs, tmp_path)
    qwen, run = Qwen4bitFolder(folder), CalibrationFolder(cal, draw=1)
    w = qwen.layer(1)
    direct = h3_statistics(w.gate_up_proj, w.down_proj)
    assert doc["tier1"]["layers"]["1"]["raw"]["ratio"]["both"]["q50"] == pytest.approx(
        float(np.median(direct.ratio["both"])), rel=1e-5
    )
    stats = run.layer_stats(1)
    expected = fp.analyze_layer(
        1, w, run.probe(1), stats.counts(), stats.reap_scores(), stats.coselect_counts, n_keep=4
    ).record()
    assert doc["pairs"]["layers"][1]["all"] == expected["all"]
    assert doc["pairs"]["pooled"]["pairs"] == 2 * 28
    assert doc["pairs"]["pooled"]["shares"]["all"]["ge_0.1"] == pytest.approx(
        doc["pairs"]["pooled"]["all"]["ge_0.1"] / 56
    )


def test_the_full_precision_values_are_read_from_the_files_on_file(files, tmp_path):
    folder, cal, level0, pairs = files
    doc = run_control(folder, cal, level0, pairs, tmp_path)
    on_file = json.loads(pairs.read_text())
    assert doc["full_precision"]["pairs"]["pooled"]["all"] == on_file["pooled"]["all"]
    names = set(doc["tier1"]["level0"])
    assert names == set(doc["full_precision"]["level0"]) == {
        "difference ratio gate_up", "difference ratio down", "difference ratio both",
        "sign agreement gate_up", "sign agreement down", "sign agreement both",
        "weight cosine both", "mean-expert ratio both",
    }  # fmt: skip
    layers = {int(k): v for k, v in json.loads(level0.read_text())["layers"].items()}
    assert doc["full_precision"]["level0"]["weight cosine both"] == pytest.approx(
        float(np.mean([layers[k]["raw"]["cosine"]["both"]["q50"] for k in layers]))
    )
    assert doc["meta"]["inputs"]["level0_sha256"] and doc["meta"]["inputs"]["pairs_sha256"]
    text = (tmp_path / "qwen-4bit-control.md").read_text()
    assert "full precision (on file)" in text and "4-bit weights" in text and "Level 0, raw weights" in text


def test_the_control_is_deterministic_and_a_different_file_is_refused(files, tmp_path):
    folder, cal, level0, pairs = files
    run_control(folder, cal, level0, pairs, tmp_path / "a")
    run_control(folder, cal, level0, pairs, tmp_path / "b")
    for name in ("qwen-4bit-control.json", "qwen-4bit-control.md"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    (tmp_path / "b" / "qwen-4bit-control.md").write_text("changed")
    with pytest.raises(Exception, match="exists and differs"):
        run_control(folder, cal, level0, pairs, tmp_path / "b")


@pytest.mark.parametrize(
    ("which", "edit", "message"),
    [
        ("level0", lambda d: d["layers"].pop("1"), r"level0\.json: its layers are not the MoE layers"),
        ("pairs", lambda d: d["layers"].pop(), r"pairs\.json: its layers or its expert count"),
        ("pairs", lambda d: d["settings"].__setitem__("experts", 64), r"pairs\.json: its layers or its expert count"),
    ],
)
def test_a_file_on_file_that_does_not_fit_the_folder_is_refused(files, tmp_path, which, edit, message):
    folder, cal, level0, pairs = files
    copies = {"level0": tmp_path / "level0.json", "pairs": tmp_path / "pairs.json"}
    shutil.copy(level0, copies["level0"])
    shutil.copy(pairs, copies["pairs"])
    doc = json.loads(copies[which].read_text())
    edit(doc)
    copies[which].write_text(json.dumps(doc))
    with pytest.raises(ControlError, match=message):
        run_control(folder, cal, copies["level0"], copies["pairs"], tmp_path / "out")
    assert not (tmp_path / "out" / "qwen-4bit-control.json").exists()


def test_a_calibration_for_other_layers_and_a_missing_file_are_refused(files, tmp_path):
    folder, cal, level0, pairs = files
    with pytest.raises(ControlError, match=r"meta\.D1\.json not found|no finished run"):
        run_control(folder, tmp_path / "nowhere", level0, pairs, tmp_path)
    with pytest.raises(ControlError, match=r"missing\.json not found"):
        run_control(folder, cal, tmp_path / "missing.json", pairs, tmp_path)


def test_the_command_line_writes_the_files_and_reports_an_error_with_exit_code_2(files, tmp_path, capsys):
    folder, cal, level0, pairs = files
    args = [
        "--folder",
        str(folder),
        "--calibration",
        str(cal),
        "--level0",
        str(level0),
        "--pairs",
        str(pairs),
        "--out",
        str(tmp_path),
    ]
    assert main(args) == 0 and (tmp_path / "qwen-4bit-control.json").is_file()
    assert main([*args[:6], "--pairs", str(tmp_path / "no.json"), "--out", str(tmp_path / "o")]) == 2
    assert "error:" in capsys.readouterr().err


def test_the_pair_counts_of_the_control_move_when_the_weights_do(files, tmp_path):
    """The comparison is not vacuous: with the 4-bit weights the counts need not equal the full-precision ones, and the
    document carries both so that a reader sees the difference."""
    folder, cal, level0, pairs = files
    doc = run_control(folder, cal, level0, pairs, tmp_path)
    assert set(doc["comparison"]["largest_layer_difference_of_a_count"]) == {"ge_0.1", "ge_0.2", "ge_0.5"}
    assert Path(tmp_path / "qwen-4bit-control.resources.json").is_file()


def test_a_calibration_run_for_other_layers_is_refused(files, tmp_path):
    folder, cal, level0, pairs = files
    other = tmp_path / "cal"
    shutil.copytree(cal, other)
    meta = json.loads((other / "meta.D1.json").read_text())
    meta["layers"] = meta["layers"][:1]
    (other / "meta.D1.json").write_text(json.dumps(meta))
    with pytest.raises(ControlError, match="the calibration run covers layers"):
        run_control(folder, other, level0, pairs, tmp_path / "out")


def test_the_pairs_of_the_control_are_those_of_step_1_on_the_dequantized_weights_in_every_field(files, tmp_path):
    folder, cal, level0, pairs = files
    doc = run_control(folder, cal, level0, pairs, tmp_path)
    qwen, run = Qwen4bitFolder(folder), CalibrationFolder(cal, draw=1)
    stats = run.layer_stats(0)
    expected = fp.analyze_layer(
        0, qwen.layer(0), run.probe(0), stats.counts(), stats.reap_scores(), stats.coselect_counts, n_keep=4
    ).record()
    assert doc["pairs"]["layers"][0] == expected  # the REAP flags of the top pairs are those of 50% removed


def test_a_folder_whose_tensors_hold_other_experts_than_its_config_says_is_refused(files, tmp_path):
    folder, *_ = files
    copy = tmp_path / "m"
    shutil.copytree(folder, copy)
    config = json.loads((copy / "config.json").read_text())
    (config.get("text_config") or config)["num_experts"] = 4
    (copy / "config.json").write_text(json.dumps(config))
    with pytest.raises(ModelError, match="holds 8 router rows and 8 experts, the config says 4"):
        Qwen4bitFolder(copy).layer(0)
