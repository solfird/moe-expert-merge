"""The assembler: a 4-bit MLX folder of a family A arm, built layer by layer from the vendor's full-precision tensors
and the Full model's own 4-bit conversion, with no full-precision checkpoint written.

The decisive test: for every family A arm the assembled folder equals `convert_checkpoint(save_pretrained(build))`
tensor by tensor and byte by byte (names, dtypes, shapes, raw bytes, read by `assemble_support.raw_tensors`, which does
not import the assembler). The other tests are the guards: each one fails when the guard it names is removed."""

import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from assemble_support import raw_files, raw_tensors, rounded_to_bf16, write_vendor_folder
from mlx_support import calibrate, plan_all, save_checkpoint, stock_model

from expert_soup.plan import FAMILY_A_ARMS, FAMILY_B_ARMS, plans_to_json

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
mlx_lm = pytest.importorskip("mlx_lm")

from expert_soup import assemble  # noqa: E402
from expert_soup.assemble import AssembleError, assemble_folder  # noqa: E402
from expert_soup.mlx_side import RECIPE_4BIT, compare_kept_experts, convert_checkpoint  # noqa: E402

N = 6
MANIFEST = "assembly.json"


def inputs_of(calibrated):
    return lambda layer: calibrated[layer].inputs


def reference_folder(root: Path, model, calibrated, arm: str, target: int = N) -> tuple[Path, list]:
    """The tested path: build, `save_pretrained`, convert with the fixed recipe."""
    plans = plan_all(calibrated, arm, target)
    built_model, _ = stock_model(model, calibrated, plans)
    save_checkpoint(built_model, root / "hf")
    return convert_checkpoint(root / "hf", root / "reference", RECIPE_4BIT), plans


class World:
    """A tiny model, its vendor folder, its Full 4-bit conversion and its calibration statistics."""

    def __init__(self, root: Path, model, calibrated, *, dtype: str, layout: str) -> None:
        self.root, self.model, self.calibrated = root, model, calibrated
        self.vendor = write_vendor_folder(model, root / "vendor", dtype=dtype, layout=layout)
        self.full = convert_checkpoint(self.vendor, root / "full", RECIPE_4BIT)

    def run(self, tmp_path: Path, arm: str, target: int = N, **kwargs):
        plans = plan_all(self.calibrated, arm, target)
        out = tmp_path / "assembled"
        report = assemble_folder(self.vendor, self.full, plans, inputs_of(self.calibrated), out, **kwargs)
        return out, plans, report


@pytest.fixture(scope="module")
def flat_world(tmp_path_factory, wide_model, wide_calibrated):
    return World(tmp_path_factory.mktemp("flat"), wide_model, wide_calibrated, dtype="float32", layout="flat")


@pytest.fixture(scope="module")
def vendor_world(tmp_path_factory, wide_model, wide_calibrated):
    return World(tmp_path_factory.mktemp("vendor"), wide_model, wide_calibrated, dtype="float32", layout="vendor")


@pytest.fixture(scope="module")
def bf16_world(tmp_path_factory, wide_model):
    """What the real vendor folder holds: bf16 tensors. The reference model holds the same values as float32."""
    rounded = rounded_to_bf16(wide_model)
    return World(tmp_path_factory.mktemp("bf16"), rounded, calibrate(rounded), dtype="bfloat16", layout="vendor")


# ---- the decisive test: equal to convert(save_pretrained(build)) --------------------------------------------------


@pytest.mark.parametrize("arm", FAMILY_A_ARMS)
def test_the_assembled_folder_is_the_converted_build_byte_for_byte_flat_layout(tmp_path, flat_world, arm):
    """Same config layout as the reference: every file is identical, the manifest is the only extra file."""
    reference, _ = reference_folder(tmp_path, flat_world.model, flat_world.calibrated, arm)
    out, _, _ = flat_world.run(tmp_path, arm)
    expected, got = raw_files(reference), raw_files(out)
    assert got.pop(MANIFEST), "the manifest is missing"
    assert sorted(got) == sorted(expected)
    assert [name for name in expected if got[name] != expected[name]] == []


@pytest.mark.parametrize("arm", FAMILY_A_ARMS)
def test_the_assembled_tensors_are_the_converted_build_from_a_bf16_vendor_folder(tmp_path, bf16_world, arm):
    reference, _ = reference_folder(tmp_path, bf16_world.model, bf16_world.calibrated, arm)
    out, _, _ = bf16_world.run(tmp_path, arm)
    expected, got = raw_tensors(reference), raw_tensors(out)
    assert sorted(got) == sorted(expected)
    assert [name for name in expected if got[name] != expected[name]] == []
    assert len(expected) > 90, "the comparison must cover the whole model"


@pytest.mark.parametrize("arm", ["P-REAP", "M-fold", "S4-avg", "S4-TIES"])
def test_the_assembled_tensors_are_the_converted_build_from_a_vendor_layout_folder(tmp_path, vendor_world, arm):
    reference, _ = reference_folder(tmp_path, vendor_world.model, vendor_world.calibrated, arm)
    out, _, _ = vendor_world.run(tmp_path, arm)
    assert raw_tensors(out) == raw_tensors(reference)


@pytest.mark.parametrize("arm, target", [("S4-avg", 5), ("S1-avg", 7), ("P-REAP", 4), ("P-freq", 8)])
def test_other_expert_counts_give_the_converted_build(tmp_path, flat_world, arm, target):
    reference, _ = reference_folder(tmp_path, flat_world.model, flat_world.calibrated, arm, target)
    out, _, _ = flat_world.run(tmp_path, arm, target)
    assert raw_tensors(out) == raw_tensors(reference)
    config = json.loads((out / "config.json").read_text())
    assert config["num_experts"] == target


def test_keeping_every_expert_gives_back_the_full_conversion(tmp_path, flat_world):
    out, _, _ = flat_world.run(tmp_path, "P-REAP", 8)
    assert raw_tensors(out) == raw_tensors(flat_world.full)


def test_a_family_b_plan_is_refused(tmp_path, flat_world):
    plans = plan_all(flat_world.calibrated, "B-zero", N)
    with pytest.raises(AssembleError, match="family B"):
        assemble_folder(flat_world.vendor, flat_world.full, plans, inputs_of(flat_world.calibrated), tmp_path / "o")
    assert not (tmp_path / "o").exists()
    assert set(FAMILY_B_ARMS)  # the arms exist: the refusal is not for a typo


# ---- what the result is ---------------------------------------------------------------------------------------


def test_stock_mlx_lm_loads_the_folder_and_it_computes_what_the_reference_folder_computes(tmp_path, flat_world):
    reference, _ = reference_folder(tmp_path, flat_world.model, flat_world.calibrated, "S4-avg")
    out, plans, _ = flat_world.run(tmp_path, "S4-avg")
    loaded = mlx_lm.load(str(out))[0]  # no custom code
    expected = mlx_lm.load(str(reference))[0]
    assert loaded.language_model.args.num_experts == N
    ids = mx.array(torch.randint(0, 64, (2, 30), generator=torch.Generator().manual_seed(3)).numpy())
    assert mx.array_equal(loaded(ids), expected(ids))
    for layer in range(2):  # I3
        block = loaded.language_model.model.layers[layer].mlp
        assert block.gate.weight.shape[0] == block.switch_mlp.gate_proj.weight.shape[0] == N
        assert block.switch_mlp.down_proj.weight.shape[0] == N
    assert len(plans) == 2


def test_the_kept_experts_pass_invariant_i7_with_the_committed_comparison(tmp_path, flat_world):
    out, plans, _ = flat_world.run(tmp_path, "S4-avg")
    seen = compare_kept_experts(flat_world.full, out, plans)
    assert seen.mismatches == []
    assert seen.compared == 2 * (N - 4) * 4 * 3  # 2 layers x 2 kept x (3 expert tensors + router) x 3 parts


def test_no_full_precision_tensor_is_written(tmp_path, flat_world):
    out, _, _ = flat_world.run(tmp_path, "S4-avg")
    tensors = raw_tensors(out)
    full = raw_tensors(flat_world.full)
    assert not [name for name in tensors if name.endswith(("experts.gate_up_proj", "experts.down_proj"))]
    assert {dtype for dtype, _, _ in tensors.values()} <= {dtype for dtype, _, _ in full.values()}
    names = [n for n in tensors if ".mlp.switch_mlp." in n and n.endswith(".weight")]
    assert names and all(tensors[n][0] == "U32" for n in names)


def test_the_config_gets_the_new_expert_count_in_the_text_config_of_a_vendor_layout_folder(tmp_path, vendor_world):
    out, _, _ = vendor_world.run(tmp_path, "P-REAP")
    config = json.loads((out / "config.json").read_text())
    before = json.loads((vendor_world.full / "config.json").read_text())
    assert config["text_config"]["num_experts"] == N
    assert before["text_config"]["num_experts"] == 8
    config["text_config"]["num_experts"] = 8
    assert config == before  # nothing else changed


def test_the_index_lists_every_tensor_once_in_the_file_that_holds_it(tmp_path, flat_world):
    out, _, _ = flat_world.run(tmp_path, "S4-avg", max_shard_bytes=40_000)
    index = json.loads((out / "model.safetensors.index.json").read_text())
    files = sorted({p.name for p in out.glob("model*.safetensors")})
    assert len(files) > 2 and all("-of-" in f for f in files)
    held = {f: set(raw_tensors_of_file(out / f)) for f in files}
    assert {n for names in held.values() for n in names} == set(index["weight_map"])
    assert all(n in held[f] for n, f in index["weight_map"].items())
    assert index["metadata"]["total_size"] == sum(len(b) for _, _, b in raw_tensors(out).values())


def raw_tensors_of_file(path: Path) -> dict:
    folder = path.parent / f".only_{path.name}"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(path.read_bytes())
    try:
        return raw_tensors(folder)
    finally:
        shutil.rmtree(folder)


def test_a_folder_in_several_shards_holds_the_same_tensors_as_the_reference_and_loads(tmp_path, flat_world):
    reference, _ = reference_folder(tmp_path, flat_world.model, flat_world.calibrated, "M-fold")
    out, _, report = flat_world.run(tmp_path, "M-fold", max_shard_bytes=40_000)
    assert len(report.shards) > 2
    assert raw_tensors(out) == raw_tensors(reference)
    assert all(size <= 40_000 for _, size in report.shards)
    ids = mx.array([[3, 9, 27, 1, 5, 7]])
    assert mx.array_equal(mlx_lm.load(str(out))[0](ids), mlx_lm.load(str(reference))[0](ids))


def test_the_report_gives_sizes_and_memory_peaks(tmp_path, flat_world):
    out, plans, report = flat_world.run(tmp_path, "S4-avg")
    assert report.arm == "S4-avg" and report.num_experts == N and report.layers == (0, 1)
    assert report.total_size == sum(len(b) for _, _, b in raw_tensors(out).values())
    assert report.peak_mlx_bytes > 0 and report.peak_rss_bytes > 0
    assert report.kept_tensors_checked == 2 * (N - 4) * 4 * 3
    assert report.out == out and len(plans) == 2


def test_the_manifest_records_the_inputs_and_the_choices_the_protocol_does_not_fix(tmp_path, flat_world):
    out, plans, _ = flat_world.run(tmp_path, "S4-avg")
    manifest = json.loads((out / MANIFEST).read_text())
    assert manifest["arm"] == "S4-avg" and manifest["num_experts"] == N and manifest["layers"] == [0, 1]
    assert manifest["plan_sha256"] and manifest["quantization"] == {"group_size": 64, "bits": 4, "mode": "affine"}
    assert manifest["layer_origins"]["0"]["new"] == [list(g) for g in plans[0].groups]
    assert any("order" in c for c in manifest["choices"])


# ---- determinism --------------------------------------------------------------------------------------------------


def test_assembling_twice_gives_identical_bytes_in_every_file(tmp_path, flat_world):
    first, _, _ = flat_world.run(tmp_path / "a", "S4-TIES")
    second, _, _ = flat_world.run(tmp_path / "b", "S4-TIES")
    assert raw_files(first) == raw_files(second)


# ---- lazy reads, atomic output, refusals --------------------------------------------------------------------------


def test_only_the_tensors_of_the_moe_layers_are_read_from_the_vendor_folder_one_layer_at_a_time(
    tmp_path, vendor_world, monkeypatch
):
    reads: list[str] = []
    real = assemble.safe_open

    class Spy:
        def __init__(self, path, framework):
            self.handle = real(path, framework=framework)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self.handle.__exit__(*exc)

        def get_tensor(self, name):
            reads.append(name)
            return self.handle.get_tensor(name)

        def keys(self):
            return self.handle.keys()

    monkeypatch.setattr(assemble, "safe_open", lambda path, framework: Spy(path, framework))
    vendor_world.run(tmp_path, "S4-avg")
    layers = [int(n.split(".layers.")[1].split(".")[0]) for n in reads]
    assert layers == sorted(layers), "layers are read one after the other"
    assert len(reads) == 2 * 7  # 7 tensors of the MoE block, 2 layers, each read once
    assert all(".mlp." in n for n in reads), "nothing but the MoE blocks is read: no attention, embedding or head"


def test_an_existing_output_folder_is_never_overwritten_and_nothing_is_built_first(tmp_path, flat_world):
    out = tmp_path / "assembled"
    out.mkdir()
    (out / "keep.txt").write_text("keep")
    plans = plan_all(flat_world.calibrated, "S4-avg", N)
    calls = []

    def inputs(layer: int):
        calls.append(layer)
        return flat_world.calibrated[layer].inputs

    with pytest.raises(FileExistsError):
        assemble_folder(flat_world.vendor, flat_world.full, plans, inputs, out)
    assert [p.name for p in out.iterdir()] == ["keep.txt"] and calls == []


def test_a_failure_in_a_later_layer_leaves_no_folder_under_the_final_name_and_no_temporary_one(tmp_path, flat_world):
    plans = plan_all(flat_world.calibrated, "S4-avg", N)
    seen_temp: list[bool] = []

    def inputs(layer: int):
        seen_temp.append(any(p.name.startswith(".assembled.assemble-") for p in tmp_path.iterdir()))
        if layer == 1:
            raise RuntimeError("statistics of layer 1 are missing")
        return flat_world.calibrated[layer].inputs

    with pytest.raises(RuntimeError, match="layer 1"):
        assemble_folder(flat_world.vendor, flat_world.full, plans, inputs, tmp_path / "assembled")
    assert seen_temp and all(seen_temp), "the build happens in a sibling folder of the final name"
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".assembled") or p.name == "assembled"] == []


def test_the_finished_folder_appears_under_its_final_name_in_one_rename(tmp_path, flat_world, monkeypatch):
    renames: list[tuple[Path, Path]] = []
    real = Path.rename

    def spy(self, target):
        renames.append((Path(self), Path(target)))
        return real(self, target)

    monkeypatch.setattr(Path, "rename", spy)
    out, _, _ = flat_world.run(tmp_path, "P-REAP")
    assert renames == [(renames[0][0], out)] and renames[0][0].parent == out.parent


def test_the_size_of_the_folder_is_known_before_it_is_written_and_the_free_disk_is_checked(
    tmp_path, flat_world, monkeypatch
):
    out, _, report = flat_world.run(tmp_path / "first", "S4-avg")
    assert (
        assemble.planned_total_size(flat_world.full, N)
        == report.total_size
        == sum(len(b) for _, _, b in raw_tensors(out).values())
    )
    assert assemble.planned_total_size(flat_world.full, 8) == sum(
        len(b) for _, _, b in raw_tensors(flat_world.full).values()
    )  # keeping every expert is the Full conversion
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(assemble.shutil, "disk_usage", lambda path: usage(10**9, 10**9 - 1000, 1000))
    calls = []

    def inputs(layer: int):
        calls.append(layer)
        return flat_world.calibrated[layer].inputs

    plans = plan_all(flat_world.calibrated, "S4-avg", N)
    with pytest.raises(AssembleError, match=rf"needs {report.total_size} bytes, 1000 are free"):
        assemble_folder(flat_world.vendor, flat_world.full, plans, inputs, tmp_path / "second" / "out")
    assert calls == [] and not (tmp_path / "second").exists()


def test_a_plan_for_other_layers_than_the_model_has_is_refused(tmp_path, flat_world):
    plans = plan_all(flat_world.calibrated, "P-REAP", N)[:1]
    with pytest.raises(AssembleError, match="layers"):
        assemble_folder(flat_world.vendor, flat_world.full, plans, inputs_of(flat_world.calibrated), tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_a_plan_for_another_expert_count_than_the_model_has_is_refused(tmp_path, flat_world):
    plans = plan_all(flat_world.calibrated, "P-REAP", N)
    wrong = [  # the same plan for a model of 16 experts: the 8 extra ids are removed
        type(p)(p.layer, p.arm, 16, p.target_experts, p.kept, p.removed + tuple(range(8, 16)), (), (), p.recipe)
        for p in plans
    ]
    with pytest.raises(AssembleError, match="8 experts"):
        assemble_folder(flat_world.vendor, flat_world.full, wrong, inputs_of(flat_world.calibrated), tmp_path / "o")


def test_an_empty_plan_is_refused(tmp_path, flat_world):
    with pytest.raises(AssembleError, match="plan"):
        assemble_folder(flat_world.vendor, flat_world.full, [], inputs_of(flat_world.calibrated), tmp_path / "o")


def copy_folder(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def test_a_full_conversion_with_another_recipe_is_refused(tmp_path, flat_world):
    full = copy_folder(flat_world.full, tmp_path / "full8")
    config = json.loads((full / "config.json").read_text())
    config["quantization"]["bits"] = 8
    (full / "config.json").write_text(json.dumps(config))
    plans = plan_all(flat_world.calibrated, "P-REAP", N)
    with pytest.raises(AssembleError, match="quantization"):
        assemble_folder(flat_world.vendor, full, plans, inputs_of(flat_world.calibrated), tmp_path / "o")


def test_a_full_conversion_with_a_per_layer_quantization_entry_is_refused(tmp_path, flat_world):
    full = copy_folder(flat_world.full, tmp_path / "fullr8")
    config = json.loads((full / "config.json").read_text())
    config["quantization"]["language_model.model.layers.0.mlp.gate"] = {"group_size": 64, "bits": 8}
    (full / "config.json").write_text(json.dumps(config))
    plans = plan_all(flat_world.calibrated, "P-REAP", N)
    with pytest.raises(AssembleError, match="quantization"):
        assemble_folder(flat_world.vendor, full, plans, inputs_of(flat_world.calibrated), tmp_path / "o")


def test_a_full_conversion_made_from_other_weights_than_the_vendor_folder_is_refused_with_the_expert_named(
    tmp_path, wide_model, wide_calibrated, flat_world
):
    """The kept experts are copied from the Full conversion. If it was not made from this vendor folder the copy would
    be wrong without a sign, so every kept expert is checked against a fresh quantization of the vendor tensors."""
    other = rounded_to_bf16(wide_model)
    with torch.no_grad():
        other.model.layers[1].mlp.experts.gate_up_proj[2, :4] += 0.5  # expert 2 of layer 1, a gate row
    changed = write_vendor_folder(other, tmp_path / "other_vendor", layout="flat")
    full = convert_checkpoint(changed, tmp_path / "other_full", RECIPE_4BIT)
    plans = plan_all(wide_calibrated, "P-REAP", 8)  # every expert is kept, so expert 2 is certainly compared
    with pytest.raises(AssembleError, match=r"layer 1.*expert 2.*gate_proj"):
        assemble_folder(flat_world.vendor, full, plans, inputs_of(wide_calibrated), tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_a_router_row_that_differs_from_the_vendor_folder_is_refused_with_the_row_named(
    tmp_path, wide_model, wide_calibrated, flat_world
):
    other = rounded_to_bf16(wide_model)
    with torch.no_grad():
        other.model.layers[0].mlp.gate.weight[5] += 0.5
    changed = write_vendor_folder(other, tmp_path / "other_vendor", layout="flat")
    full = convert_checkpoint(changed, tmp_path / "other_full", RECIPE_4BIT)
    plans = plan_all(wide_calibrated, "P-REAP", 8)
    with pytest.raises(AssembleError, match=r"layer 0.*expert 5.*gate\.weight"):
        assemble_folder(flat_world.vendor, full, plans, inputs_of(wide_calibrated), tmp_path / "o")


def test_a_vendor_folder_without_one_tensor_is_refused_with_the_file_and_the_tensor_named(tmp_path, vendor_world):
    vendor = copy_folder(vendor_world.vendor, tmp_path / "vendor")
    index_path = vendor / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    del index["weight_map"]["model.language_model.layers.1.mlp.experts.down_proj"]
    index_path.write_text(json.dumps(index))
    plans = plan_all(vendor_world.calibrated, "P-REAP", N)
    with pytest.raises(AssembleError, match=r"layers\.1\.mlp\.experts\.down_proj") as error:
        assemble_folder(vendor, vendor_world.full, plans, inputs_of(vendor_world.calibrated), tmp_path / "o")
    assert str(vendor) in str(error.value)


def test_a_vendor_folder_with_one_file_missing_is_refused(tmp_path, vendor_world):
    vendor = copy_folder(vendor_world.vendor, tmp_path / "vendor")
    next(vendor.glob("model.safetensors-00002-*")).unlink()
    plans = plan_all(vendor_world.calibrated, "P-REAP", N)
    with pytest.raises(AssembleError, match="00002"):
        assemble_folder(vendor, vendor_world.full, plans, inputs_of(vendor_world.calibrated), tmp_path / "o")


def test_a_vendor_folder_with_one_tensor_per_expert_is_refused(tmp_path, wide_model, wide_calibrated, flat_world):
    per_expert = save_checkpoint(wide_model, tmp_path / "per_expert", original_format=True)
    plans = plan_all(wide_calibrated, "P-REAP", N)
    with pytest.raises(AssembleError, match="one tensor per expert"):
        assemble_folder(per_expert, flat_world.full, plans, inputs_of(wide_calibrated), tmp_path / "o")


def test_a_vendor_folder_with_a_tensor_of_the_wrong_shape_is_refused(tmp_path, wide_model, wide_calibrated, flat_world):
    """The vendor router has 8 rows; claim 9 experts in the vendor config."""
    vendor = copy_folder(flat_world.vendor, tmp_path / "vendor")
    config = json.loads((vendor / "config.json").read_text())
    config["num_experts"] = 9
    (vendor / "config.json").write_text(json.dumps(config))
    plans = plan_all(wide_calibrated, "P-REAP", N)
    with pytest.raises(AssembleError, match="9"):
        assemble_folder(vendor, flat_world.full, plans, inputs_of(wide_calibrated), tmp_path / "o")


def test_a_full_folder_with_a_subfolder_is_refused_not_half_copied(tmp_path, flat_world):
    full = copy_folder(flat_world.full, tmp_path / "full_dir")
    (full / "extra").mkdir()
    plans = plan_all(flat_world.calibrated, "P-REAP", N)
    with pytest.raises(AssembleError, match="extra"):
        assemble_folder(flat_world.vendor, full, plans, inputs_of(flat_world.calibrated), tmp_path / "o")


def test_a_full_folder_that_mlx_lm_cannot_load_is_refused_with_the_folder_named(tmp_path, flat_world):
    """The order of the tensors comes from the model that mlx-lm loads from the Full folder (strict loading)."""
    full = copy_folder(flat_world.full, tmp_path / "full_cut")
    tensors = mx.load(str(full / "model.safetensors"))
    del tensors["language_model.model.layers.0.input_layernorm.weight"]
    mx.save_safetensors(str(full / "model.safetensors"), tensors, metadata={"format": "mlx"})
    plans = plan_all(flat_world.calibrated, "P-REAP", N)
    with pytest.raises(AssembleError, match="mlx-lm cannot load") as error:
        assemble_folder(flat_world.vendor, full, plans, inputs_of(flat_world.calibrated), tmp_path / "o")
    assert str(full) in str(error.value) and not (tmp_path / "o").exists()


def test_a_tensor_that_mlx_lm_drops_when_it_loads_would_vanish_from_the_output_so_it_is_refused(tmp_path, flat_world):
    """`sanitize` of mlx-lm drops the `mtp.` head; a Full folder that still holds it must not lose it silently."""
    full = copy_folder(flat_world.full, tmp_path / "full_mtp")
    rewrite_full(full, lambda t: t.update({"mtp.fc.weight": mx.zeros((4, 4))}))
    plans = plan_all(flat_world.calibrated, "P-REAP", N)
    with pytest.raises(AssembleError, match=r"in the folder only \['mtp\.fc\.weight'\]") as error:
        assemble_folder(flat_world.vendor, full, plans, inputs_of(flat_world.calibrated), tmp_path / "o")
    assert str(full) in str(error.value) and not (tmp_path / "o").exists()


def test_a_statistic_that_the_arm_needs_and_the_provider_lacks_stops_the_build(tmp_path, flat_world):
    plans = plan_all(flat_world.calibrated, "S4-avg", N)
    no_counts = lambda layer: replace(flat_world.calibrated[layer].inputs, counts=None)  # noqa: E731
    with pytest.raises(ValueError, match="counts"):
        assemble_folder(flat_world.vendor, flat_world.full, plans, no_counts, tmp_path / "o")
    assert not (tmp_path / "o").exists()


# ---- the shard rule is the one of mlx-lm ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_the_shard_rule_is_the_one_of_mlx_lm(seed):
    from mlx_lm.utils import make_shards

    rng = torch.Generator().manual_seed(seed)
    sizes = {f"t{i}": int(torch.randint(1, 4, (1,), generator=rng)) * (1 << 29) for i in range(14)}
    expected = make_shards({k: SimpleNamespace(nbytes=v) for k, v in sizes.items()}, max_file_size_gb=2)
    assert assemble.plan_shards(sizes, 2 << 30) == [list(shard) for shard in expected]


def test_a_tensor_larger_than_the_limit_gets_a_shard_of_its_own():
    assert assemble.plan_shards({"a": 5, "b": 100, "c": 5}, 10) == [["a"], ["b"], ["c"]]
    assert assemble.plan_shards({}, 10) == []


def test_the_manifest_is_the_only_file_that_is_not_in_the_reference(tmp_path, flat_world):
    reference, _ = reference_folder(tmp_path, flat_world.model, flat_world.calibrated, "S4-avg")
    out, _, _ = flat_world.run(tmp_path, "S4-avg")
    assert sorted(set(raw_files(out)) - set(raw_files(reference))) == [MANIFEST]
    assert plans_to_json(plan_all(flat_world.calibrated, "S4-avg", N))  # the manifest hash is of this text


# ---- the readers refuse what they cannot read, each with a message that names the folder -----------------------


def mini_vendor(path: Path, *, experts: int = 4, prefix: str = "model.language_model.", **config) -> Path:
    """A vendor-like folder of random tensors, two MoE layers, hidden 8, expert width 4, in one file."""
    from safetensors.torch import save_file

    path.mkdir(parents=True)
    h, i = 8, 4
    tensors = {}
    for layer in range(2):
        base = f"{prefix}layers.{layer}.mlp."
        tensors[base + "gate.weight"] = torch.randn(experts, h)
        tensors[base + "experts.gate_up_proj"] = torch.randn(experts, 2 * i, h)
        tensors[base + "experts.down_proj"] = torch.randn(experts, h, i)
        for name, shape in (("gate_proj", (i, h)), ("up_proj", (i, h)), ("down_proj", (h, i))):
            tensors[base + f"shared_expert.{name}.weight"] = torch.randn(*shape)
        tensors[base + "shared_expert_gate.weight"] = torch.randn(1, h)
    save_file(tensors, path / "model.safetensors", {"format": "pt"})
    text = {"num_experts": experts, "num_experts_per_tok": 2, "hidden_act": "silu", **config}
    (path / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe", "text_config": text}))
    return path


def test_the_vendor_reader_finds_the_moe_layers_and_reads_one_layer(tmp_path):
    vendor = assemble.VendorFolder(mini_vendor(tmp_path / "v"))
    assert vendor.layers == (0, 1) and vendor.prefix == "model.language_model." and vendor.top_k == 2
    w = vendor.layer(1)
    assert w.router.shape == (4, 8) and w.gate_up_proj.shape == (4, 8, 8) and w.down_proj.shape == (4, 8, 4)
    assert w.num_experts == 4 and w.top_k == 2
    flat = assemble.VendorFolder(mini_vendor(tmp_path / "f", prefix="model."))
    assert flat.prefix == "model." and flat.layers == (0, 1)


def test_the_vendor_reader_gives_dtype_and_shape_from_the_header(tmp_path):
    vendor = assemble.VendorFolder(mini_vendor(tmp_path / "v"))
    name = vendor.names(1)["gate_up_proj"]
    assert vendor.tensor_info(name) == ("F32", (4, 8, 8))


def test_the_vendor_reader_refuses_a_layer_that_is_not_a_moe_layer(tmp_path):
    vendor = assemble.VendorFolder(mini_vendor(tmp_path / "v"))
    with pytest.raises(AssembleError, match="layer 7"):
        vendor.layer(7)


@pytest.mark.parametrize(
    "change, message",
    [({"hidden_act": "gelu"}, "silu"), ({"num_experts_per_tok": None}, "num_experts_per_tok")],
)
def test_the_vendor_reader_refuses_a_config_it_cannot_use(tmp_path, change, message):
    folder = mini_vendor(tmp_path / "v")
    config = json.loads((folder / "config.json").read_text())
    config["text_config"].update(change)
    if change.get("num_experts_per_tok", 1) is None:
        del config["text_config"]["num_experts_per_tok"]
    (folder / "config.json").write_text(json.dumps(config))
    with pytest.raises(AssembleError, match=message):
        assemble.VendorFolder(folder)


def test_the_vendor_reader_refuses_a_folder_without_config_or_weights(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(AssembleError, match=r"config\.json"):
        assemble.VendorFolder(tmp_path / "empty")
    folder = mini_vendor(tmp_path / "v")
    (folder / "model.safetensors").unlink()
    with pytest.raises(AssembleError, match=r"model\.safetensors"):
        assemble.VendorFolder(folder)


def test_the_vendor_reader_refuses_a_folder_without_stacked_experts(tmp_path):
    from safetensors.torch import save_file

    folder = tmp_path / "v"
    folder.mkdir()
    save_file({"model.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2)}, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps({"num_experts": 4, "num_experts_per_tok": 2, "hidden_act": "silu"}))
    with pytest.raises(AssembleError, match="no stacked MoE experts"):
        assemble.VendorFolder(folder)


def test_the_vendor_reader_refuses_stacked_experts_under_two_prefixes(tmp_path):
    folder = mini_vendor(tmp_path / "v")
    index = {"weight_map": {}}
    from safetensors import safe_open

    with safe_open(str(folder / "model.safetensors"), framework="pt") as handle:
        for name in handle.keys():  # noqa: SIM118
            index["weight_map"][name] = "model.safetensors"
            index["weight_map"][name.replace("model.language_model.", "model.")] = "model.safetensors"
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(AssembleError, match="several prefixes"):
        assemble.VendorFolder(folder)


def test_the_vendor_reader_refuses_tensors_whose_shapes_disagree_with_each_other(tmp_path):
    from safetensors.torch import load_file, save_file

    folder = mini_vendor(tmp_path / "v")
    tensors = load_file(folder / "model.safetensors")
    name = "model.language_model.layers.1.mlp.experts.down_proj"
    tensors[name] = torch.randn(4, 8, 5)  # width 5 against 2 * 4 rows of gate_up
    save_file(tensors, folder / "model.safetensors", {"format": "pt"})
    with pytest.raises(AssembleError, match=r"layers\.1\.mlp\.experts\.gate_up_proj"):
        assemble.VendorFolder(folder).layer(1)


def test_the_full_reader_refuses_a_folder_without_an_index_or_without_tensors(tmp_path, flat_world):
    full = copy_folder(flat_world.full, tmp_path / "full_noindex")
    (full / "model.safetensors.index.json").unlink()
    with pytest.raises(AssembleError, match=r"model\.safetensors\.index\.json"):
        assemble.FullFolder(full)
    empty = copy_folder(flat_world.full, tmp_path / "full_empty")
    (empty / "model.safetensors").unlink()
    with pytest.raises(AssembleError, match=r"no model\*\.safetensors"):
        assemble.FullFolder(empty)
    with pytest.raises(AssembleError, match=r"config\.json"):
        assemble.FullFolder(tmp_path)


def rewrite_full(folder: Path, edit) -> None:
    tensors = mx.load(str(folder / "model.safetensors"))
    edit(tensors)
    mx.save_safetensors(str(folder / "model.safetensors"), tensors, metadata={"format": "mlx"})


def test_the_full_reader_refuses_a_layer_that_lacks_one_of_its_twelve_tensors(tmp_path, flat_world):
    full = copy_folder(flat_world.full, tmp_path / "full_cut")
    rewrite_full(full, lambda t: t.pop("language_model.model.layers.1.mlp.gate.biases"))
    with pytest.raises(AssembleError, match=r"layer 1 has no tensor .*gate\.biases"):
        assemble.FullFolder(full)


def test_the_full_reader_refuses_layers_with_different_expert_counts(tmp_path, flat_world):
    full = copy_folder(flat_world.full, tmp_path / "full_uneven")
    key = "language_model.model.layers.1.mlp.switch_mlp.gate_proj.weight"
    rewrite_full(full, lambda t: t.update({key: t[key][:7]}))
    with pytest.raises(AssembleError, match="expert count"):
        assemble.FullFolder(full)


def test_a_plan_and_a_vendor_folder_with_fewer_moe_layers_than_the_full_conversion_are_refused(tmp_path, flat_world):
    vendor = copy_folder(flat_world.vendor, tmp_path / "vendor")
    from safetensors.torch import load_file, save_file

    tensors = {k: v for k, v in load_file(vendor / "model.safetensors").items() if ".layers.1.mlp.experts." not in k}
    save_file(tensors, vendor / "model.safetensors", {"format": "pt"})
    plans = plan_all(flat_world.calibrated, "P-REAP", N)[:1]
    with pytest.raises(AssembleError, match="Full conversion has"):
        assemble_folder(vendor, flat_world.full, plans, inputs_of(flat_world.calibrated), tmp_path / "o")


def test_a_plan_with_two_arms_is_refused(tmp_path, flat_world):
    mixed = [plan_all(flat_world.calibrated, "P-REAP", N)[0], plan_all(flat_world.calibrated, "P-freq", N)[1]]
    with pytest.raises(AssembleError, match="plan"):
        assemble_folder(flat_world.vendor, flat_world.full, mixed, inputs_of(flat_world.calibrated), tmp_path / "o")


def test_a_plan_below_top_k_is_refused(tmp_path, flat_world):
    plans = plan_all(flat_world.calibrated, "P-REAP", 1)  # the tiny model selects 2 experts per token
    with pytest.raises(AssembleError, match="top_k"):
        assemble_folder(flat_world.vendor, flat_world.full, plans, inputs_of(flat_world.calibrated), tmp_path / "o")


# ---- the read-back check of the written folder ----------------------------------------------------------------


def test_the_read_back_check_catches_a_wrong_size_a_wrong_shape_and_a_missing_tensor(tmp_path, flat_world, monkeypatch):
    real_count = assemble._count
    monkeypatch.setattr(assemble, "_count", lambda shape: real_count(shape) + 1)
    with pytest.raises(AssembleError, match="bytes"):
        flat_world.run(tmp_path / "size", "P-REAP")
    monkeypatch.undo()

    real_pack = assemble._Packer.pack

    def wrong_shape(self, layer, plan, w, inputs):
        out = real_pack(self, layer, plan, w, inputs)
        key = f"{self.full.layer_keys[layer]}gate.scales"
        out[key] = out[key].reshape(1, -1)  # the same bytes, the shape of one row instead of one row per expert
        return out

    monkeypatch.setattr(assemble._Packer, "pack", wrong_shape)
    with pytest.raises(AssembleError, match="shape"):
        flat_world.run(tmp_path / "shape", "P-REAP")
    monkeypatch.undo()

    real_save = mx.save_safetensors

    def drop_one(path, tensors, metadata=None):
        real_save(path, dict(list(tensors.items())[:-1]), metadata=metadata)

    monkeypatch.setattr(mx, "save_safetensors", drop_one)
    with pytest.raises(AssembleError, match="were planned"):
        flat_world.run(tmp_path / "missing", "P-REAP")
    for name in ("size", "shape", "missing"):
        assert not list((tmp_path / name).iterdir())  # nothing left under the final name or beside it


# ---- memory does not grow with the number of layers ----------------------------------------------------------


def deep_model(layers: int):
    """The wide tiny model with `layers` layers (random weights): per-layer sizes do not change, the total does."""
    from transformers import Qwen3_5MoeForCausalLM

    from expert_soup.tiny import tiny_config

    config = tiny_config(8, quantizable=True)
    config.num_hidden_layers = layers
    config.layer_types = ["linear_attention", "full_attention"] * (layers // 2)
    torch.manual_seed(1)
    model = Qwen3_5MoeForCausalLM(config)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.bfloat16().float())
    return model.eval()


def test_peak_mlx_memory_does_not_grow_with_the_number_of_layers(tmp_path):
    """The shard limit and the one-layer-at-a-time build bound the peak: a model six times deeper has the same peak."""
    peaks, totals = {}, {}
    for layers in (2, 12):
        model = deep_model(layers)
        world = World(tmp_path / f"d{layers}", model, calibrate(model), dtype="bfloat16", layout="vendor")
        _, _, report = world.run(tmp_path / f"d{layers}", "S4-avg", max_shard_bytes=30_000)
        peaks[layers], totals[layers] = report.peak_mlx_bytes, report.total_size
    assert totals[12] > 4 * totals[2], "the deep model must be much larger"
    assert peaks[12] < 1.5 * peaks[2], peaks


# ---- guards found by the mutation check ------------------------------------------------------------------------


def test_the_integrity_check_compares_bits_not_values_so_a_negative_zero_is_a_difference(
    tmp_path, wide_model, wide_calibrated
):
    """An all-zero router row quantizes to a bias of +0.0. A copy with -0.0 has the same value and other bytes."""
    import numpy as np

    other = rounded_to_bf16(wide_model)
    with torch.no_grad():
        other.model.layers[0].mlp.gate.weight[3] = 0
    vendor = write_vendor_folder(other, tmp_path / "vendor", layout="flat", dtype="bfloat16")
    full = convert_checkpoint(vendor, tmp_path / "full", RECIPE_4BIT)
    key = "language_model.model.layers.0.mlp.gate.biases"

    def negative_zero(tensors):
        raw = np.array(tensors[key].view(mx.uint16))
        assert raw[3].tolist() == [0], "the fixture must give a bias of +0.0"
        raw[3] = 0x8000
        tensors[key] = mx.array(raw).view(mx.bfloat16)

    rewrite_full(full, negative_zero)
    calibrated = calibrate(other)
    plans = plan_all(calibrated, "P-REAP", 8)
    with pytest.raises(AssembleError, match=r"layer 0, expert 3, gate\.biases"):
        assemble_folder(vendor, full, plans, inputs_of(calibrated), tmp_path / "o")


def test_an_output_folder_that_appears_during_the_build_is_not_replaced_by_the_rename(tmp_path, flat_world):
    """`rename` onto an empty directory succeeds on POSIX, so the last check before it is what refuses."""
    plans = plan_all(flat_world.calibrated, "S4-avg", N)
    out = tmp_path / "assembled"

    def inputs(layer: int):
        if layer == 1:
            out.mkdir()  # someone else creates the final folder while layer 1 is being built
        return flat_world.calibrated[layer].inputs

    with pytest.raises(FileExistsError):
        assemble_folder(flat_world.vendor, flat_world.full, plans, inputs, out)
    assert list(out.iterdir()) == [] and [p.name for p in tmp_path.iterdir()] == ["assembled"]


def test_the_vendor_reader_refuses_a_router_whose_row_count_disagrees_with_the_config(tmp_path):
    vendor = assemble.VendorFolder(mini_vendor(tmp_path / "v", num_experts=5))
    with pytest.raises(AssembleError, match=r"4 router rows, the config says 5"):
        vendor.layer(0)
