"""The command lines of the calibration runner, the plan maker, the assembler and the redirect writer, chained as the
lead will run them on the real model: calibrate, then make_plan, then assemble (family A) or write the redirect spec
(family B). Every arm of A0.2 except B-cluster (on hold, A0.18) goes through the chain at both rates on the tiny model.

The tiny model has 8 experts, so 25% removes 2 and the arms that cluster the removed experts in 4 groups (B-rep4,
B-soup4) have too few removed experts at that rate: the plan maker refuses them with the layer named, and the test
says so."""

import contextlib
import json
from pathlib import Path

import pytest
from assemble_support import raw_tensors, write_vendor_folder
from calibrate_support import DRAW, FakeSource, FakeTokenizer, item_file

from expert_soup.plan import ARMS, plans_from_json

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup import assemble, calibrate, make_plan, redirect_writer  # noqa: E402
from expert_soup.assemble import assemble_folder  # noqa: E402
from expert_soup.calibrate import CalibrationFolder  # noqa: E402
from expert_soup.mlx_side import (  # noqa: E402
    RECIPE_4BIT,
    LoadedModel,
    compare_kept_experts,
    convert_checkpoint,
    load_folder,
)

BUILDABLE = [a for a in ARMS if a != "B-cluster"]
TARGET = {25: 6, 50: 4}


@pytest.fixture(scope="module")
def world(tmp_path_factory, wide_model):
    root = tmp_path_factory.mktemp("clis")
    vendor = write_vendor_folder(wide_model, root / "vendor", dtype="float32", layout="vendor")
    full = convert_checkpoint(vendor, root / "full", RECIPE_4BIT)
    return root, vendor, full


@contextlib.contextmanager
def patched_calibration():
    """The CLI of `calibrate` with the fake dataset source, the fake tokenizer and a probe of 16 positions."""
    from expert_soup import mlx_side

    real_settings, real_load = calibrate.CalibrationSettings, mlx_side.load_folder

    def small_probe(*args, **kwargs):
        return real_settings(*args, probe_size=16, **kwargs)

    def load(path):
        loaded = real_load(path)
        return LoadedModel(loaded.model, FakeTokenizer(), {"eos_token_id": 1})

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(calibrate, "CalibrationSettings", small_probe)
        patch.setattr("soup_eval.items.pinned_source", lambda revisions: FakeSource())
        patch.setattr(mlx_side, "load_folder", load)
        yield


@pytest.fixture()
def patched():
    with patched_calibration():
        yield


def calibration_args(full: Path, out: Path, items: Path, *extra: str) -> list[str]:
    return ["--model", str(full), "--draw", str(DRAW), "--max-new-tokens", "6", "--out", str(out),
            "--items", str(items), *extra]  # fmt: skip


@pytest.fixture(scope="module")
def cal(tmp_path_factory, world):
    """One finished calibration run of the tiny 4-bit model, written by the command line."""
    _, _, full = world
    root = tmp_path_factory.mktemp("chain_cal")
    with patched_calibration():
        assert calibrate.main(calibration_args(full, root / "cal", item_file(root / "items"))) == 0
    return root / "cal"


def run_calibration_cli(world, tmp_path: Path, *extra: str) -> int:
    _, _, full = world
    return calibrate.main(calibration_args(full, tmp_path / "cal", item_file(tmp_path / "items"), *extra))


def test_the_calibration_command_line_runs_stops_and_continues(world, tmp_path, patched, capsys):
    assert run_calibration_cli(world, tmp_path, "--stop-after", "4") == 0
    assert "stopped, 4 of 9 prompts" in capsys.readouterr().out
    assert run_calibration_cli(world, tmp_path) == 0
    assert "complete, 9 of 9 prompts" in capsys.readouterr().out
    meta = json.loads((tmp_path / "cal" / "meta.D1.json").read_text())
    assert meta["item_file"]["name"] == "calibration.D1.json" and meta["category_counts"]["general"]
    assert meta["identity"]["config_sha256"] and meta["identity"]["mlx-lm"] == "0.32.2"
    assert run_calibration_cli(world, tmp_path) == 2  # a finished run is not run again
    assert "meta.D1.json" in capsys.readouterr().err


def test_the_calibration_command_line_refuses_an_item_file_that_does_not_exist(world, tmp_path, patched, capsys):
    _, _, full = world
    code = calibrate.main(
        ["--model", str(full), "--draw", "3", "--max-new-tokens", "6", "--out", str(tmp_path / "cal"),
         "--items", str(tmp_path / "no_items")]
    )  # fmt: skip
    assert code == 2 and "calibration.D3.json" in capsys.readouterr().err


def plan_args(world, cal_dir: Path, arm: str, rate: int, out: Path, *extra: str) -> list[str]:
    _, vendor, _ = world
    return ["--vendor", str(vendor), "--calibration", str(cal_dir), "--arm", arm, "--rate", str(rate),
            "--draw", str(DRAW), "--vendor-revision", "tiny", "--out", str(out), *extra]  # fmt: skip


def hope_file(cal_dir: Path, rate: int, out: Path) -> Path:
    """A prune set in the format of `hope solve`: here the experts that the run selected least, per layer."""
    folder = CalibrationFolder(cal_dir)
    obj = {}
    for layer in folder.layers:
        counts = folder.layer_inputs(layer).counts.tolist()
        order = sorted(range(len(counts)), key=lambda e: (counts[e], e))
        obj[str(layer)] = sorted(order[: 8 - TARGET[rate]])
    out.write_text(json.dumps(obj))
    return out


@pytest.mark.parametrize("rate", [25, 50])
@pytest.mark.parametrize("arm", BUILDABLE)
def test_calibrate_then_make_plan_then_assemble_or_write_redirect_for_every_arm(
    world, cal, tmp_path, capsys, arm, rate
):
    _, vendor, full = world
    extra = ["--hope-pruned", str(hope_file(cal, rate, tmp_path / "pruned.json"))] if arm == "P-HOPE" else []
    code = make_plan.main(plan_args(world, cal, arm, rate, tmp_path / "plan.json", *extra))
    if arm in ("B-rep4", "B-soup4") and rate == 25:
        assert code == 2 and "layer 0" in capsys.readouterr().err  # 2 removed experts cannot make 4 groups
        assert not (tmp_path / "plan.json").exists()
        return
    assert code == 0, capsys.readouterr().err
    plans = plans_from_json((tmp_path / "plan.json").read_text())
    assert {p.arm for p in plans} == {arm} and {p.target_experts for p in plans} == {TARGET[rate]}
    capsys.readouterr()
    if plans[0].family == "A":
        out = tmp_path / "assembled"
        code = assemble.main(
            ["--vendor", str(vendor), "--full", str(full), "--plan", str(tmp_path / "plan.json"),
             "--calibration", str(cal), "--out", str(out)]
        )  # fmt: skip
        assert code == 0, capsys.readouterr().err
        assert compare_kept_experts(full, out, plans).mismatches == []  # I7 on the files the chain wrote
        assert load_folder(out).config["text_config"]["num_experts"] == TARGET[rate]  # I3, loads with stock mlx-lm
        direct = assemble_folder(vendor, full, plans, CalibrationFolder(cal).layer_inputs, tmp_path / "direct")
        assert raw_tensors(out) == raw_tensors(direct.out)
        return
    code = redirect_writer.main(
        ["--vendor", str(vendor), "--plan", str(tmp_path / "plan.json"), "--calibration", str(cal),
         "--out", str(tmp_path / "spec"), "--max-tensor-gib", "1"]
    )  # fmt: skip
    assert code == 0, capsys.readouterr().err
    from soup_eval.redirect_io import load_redirect_specs

    specs = load_redirect_specs(tmp_path / "spec" / "redirect.json")
    kinds = {"B-zero": "zero", "B-const": "const", "B-rep4": "extra", "B-soup1": "extra", "B-soup4": "extra"}
    for plan in plans:
        replacements = specs[plan.layer].replacements
        assert sorted(replacements) == list(plan.removed)
        assert {r.kind for r in replacements.values()} == {kinds[arm]}


def test_the_assemble_command_line_refuses_an_existing_output_and_a_plan_for_other_layers(world, cal, tmp_path, capsys):
    _, vendor, full = world
    assert make_plan.main(plan_args(world, cal, "P-REAP", 25, tmp_path / "plan.json")) == 0
    (tmp_path / "there").mkdir()
    args = ["--vendor", str(vendor), "--full", str(full), "--plan", str(tmp_path / "plan.json"),
            "--calibration", str(cal)]  # fmt: skip
    capsys.readouterr()
    assert assemble.main([*args, "--out", str(tmp_path / "there")]) == 2
    assert "there" in capsys.readouterr().err
    obj = json.loads((tmp_path / "plan.json").read_text())
    obj["layers"] = obj["layers"][:1]
    (tmp_path / "one.json").write_text(json.dumps(obj))
    args[args.index("--plan") + 1] = str(tmp_path / "one.json")
    assert assemble.main([*args, "--out", str(tmp_path / "o")]) == 2
    assert "layers" in capsys.readouterr().err and not (tmp_path / "o").exists()


def test_a_family_a_plan_is_refused_by_the_redirect_writer_and_a_family_b_plan_by_the_assembler(
    world, cal, tmp_path, capsys
):
    _, vendor, full = world
    assert make_plan.main(plan_args(world, cal, "S1-avg", 25, tmp_path / "a.json")) == 0
    assert make_plan.main(plan_args(world, cal, "B-soup1", 50, tmp_path / "b.json")) == 0
    capsys.readouterr()
    code = redirect_writer.main(
        ["--vendor", str(vendor), "--plan", str(tmp_path / "a.json"), "--calibration", str(cal),
         "--out", str(tmp_path / "x"), "--max-tensor-gib", "1"]
    )  # fmt: skip
    assert code == 2 and "family A" in capsys.readouterr().err
    code = assemble.main(
        ["--vendor", str(vendor), "--full", str(full), "--plan", str(tmp_path / "b.json"),
         "--calibration", str(cal), "--out", str(tmp_path / "y")]
    )  # fmt: skip
    assert code == 2 and "family B" in capsys.readouterr().err


def test_the_redirect_writer_command_line_refuses_a_tensor_file_over_its_limit(world, cal, tmp_path, capsys):
    _, vendor, _ = world
    assert make_plan.main(plan_args(world, cal, "B-soup4", 50, tmp_path / "plan.json")) == 0
    capsys.readouterr()
    code = redirect_writer.main(
        ["--vendor", str(vendor), "--plan", str(tmp_path / "plan.json"), "--calibration", str(cal),
         "--out", str(tmp_path / "small"), "--max-tensor-gib", "0.000001"]
    )  # fmt: skip
    assert code == 2 and "limit" in capsys.readouterr().err and not (tmp_path / "small").exists()
