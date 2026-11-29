"""The redirect spec writer of family B: from a whole-model plan, the vendor tensors and the statistics, the JSON and
safetensors files that `soup_eval/redirect_io.py` reads. Test: write, read back through `redirect_io`, install on the
tiny MLX model and compare with the slow reference of `reference.py` for every family B arm."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from assemble_support import raw_files, write_vendor_folder
from mlx_support import plan_all

from expert_soup.build import build_redirect_layer
from expert_soup.plan import DESIGN_ONLY_ARMS, FAMILY_A_ARMS, FAMILY_B_ARMS
from expert_soup.reference import redirect_reference
from expert_soup.tiny import layer_tensors

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup.assemble import VendorFolder  # noqa: E402
from expert_soup.mlx_redirect import RedirectMoE, redirected  # noqa: E402
from expert_soup.mlx_side import ConvertRecipe, convert_checkpoint, load_folder  # noqa: E402
from expert_soup.redirect_writer import (  # noqa: E402
    RedirectWriterError,
    estimate_tensor_bytes,
    write_redirect,
)
from soup_eval.redirect_io import load_redirect_specs  # noqa: E402

FP32 = ConvertRecipe(quantize=False, dtype="float32")
SCALE_TOL = 1e-5  # share of the largest magnitude, as in tests/test_mlx_redirect.py
BIG = 1 << 40
ARMS = [
    ("B-zero", 3), ("B-zero", 6), ("B-const", 3), ("B-const", 6), ("B-rep4", 3), ("B-soup1", 3), ("B-soup1", 6),
    ("B-soup4", 3), ("B-cluster", 3), ("B-cluster", 6), ("B-soup4-TIES", 3), ("B-soup4-align", 3),
]  # fmt: skip


@pytest.fixture(scope="module")
def world(tmp_path_factory, wide_model, wide_calibrated):
    root = tmp_path_factory.mktemp("redirect_writer")
    vendor = write_vendor_folder(wide_model, root / "vendor", dtype="float32", layout="vendor")
    full = convert_checkpoint(vendor, root / "fp32", FP32)
    return vendor, load_folder(full), wide_calibrated, wide_model


def inputs_of(calibrated):
    return lambda layer: calibrated[layer].inputs


def to_torch(a: "mx.array") -> torch.Tensor:
    return torch.from_numpy(np.array(a.astype(mx.float32)))


def assert_close(got: torch.Tensor, expected: torch.Tensor) -> None:
    assert float((got - expected).abs().max()) <= SCALE_TOL * max(float(expected.abs().max()), 1e-9)


def by_expert(index: torch.Tensor, gates: torch.Tensor):
    order = torch.sort(index, dim=-1).indices
    return torch.gather(index, -1, order), torch.gather(gates, -1, order)


def test_every_family_b_arm_and_every_design_only_arm_is_covered_by_the_cases_below():
    assert {arm for arm, _ in ARMS} == set(FAMILY_B_ARMS) | set(DESIGN_ONLY_ARMS)


@pytest.mark.parametrize("arm, target", ARMS)
def test_written_read_back_installed_and_equal_to_the_slow_reference(tmp_path, world, arm, target):
    vendor, loaded, calibrated, model = world
    plans = plan_all(calibrated, arm, target)
    report = write_redirect(vendor, plans, inputs_of(calibrated), tmp_path / "spec", max_tensor_bytes=BIG)
    specs = load_redirect_specs(report.spec_path)  # the reader of the harness
    assert sorted(specs) == [0, 1] and report.layers == (0, 1)
    with redirected(loaded.model, specs):  # installed on the tiny MLX model, as the harness does
        for layer in range(2):
            w = layer_tensors(model, layer)
            spec = specs[layer]
            built = build_redirect_layer(plans[layer], w, calibrated[layer].inputs).spec
            assert dict(spec.replacements) == dict(built.replacements)  # what answers each removed expert
            for name in ("constants", "extra_gate_up", "extra_down"):
                a, b = getattr(spec, name), getattr(built, name)
                assert (a is None) == (b is None)
                if a is not None:
                    assert a.dtype == b.dtype and torch.equal(a, b)
            hidden = torch.randn(83, 64, generator=torch.Generator().manual_seed(40 + layer))
            block = loaded.model.layers[layer].mlp
            assert isinstance(block, RedirectMoE)
            parts = block.parts(mx.array(hidden.numpy()))
            ref = redirect_reference(hidden, w, spec)
            index, gates = by_expert(to_torch(parts.index).long(), to_torch(parts.gates))
            ref_index, ref_gates = by_expert(ref.top_k_index, ref.top_k_weights)
            assert torch.equal(index, ref_index)
            assert_close(gates, ref_gates)
            assert_close(to_torch(parts.routed), ref.routed)
            assert_close(to_torch(parts.shared), ref.shared)
            assert_close(to_torch(parts.output), ref.output)
            assert spec.replacements, "the arm must replace something, or the comparison checks nothing"
    assert not isinstance(loaded.model.layers[0].mlp, RedirectMoE)  # taken off again


@pytest.mark.parametrize("arm", DESIGN_ONLY_ARMS)
def test_a_design_only_spec_holds_the_recipe_of_its_arm_on_the_groups_of_b_soup4(tmp_path, world, arm):
    """A0.26: same kept set and groups as B-soup4, only the recipe differs. Written, read back, compared."""
    from expert_soup.recipes import aligned_average, best_member, ties_merge, uniform_average

    vendor, _, calibrated, model = world
    soup = plan_all(calibrated, "B-soup4", 3)
    plans = plan_all(calibrated, arm, 3)
    report = write_redirect(vendor, plans, inputs_of(calibrated), tmp_path / "spec", max_tensor_bytes=BIG)
    reference = write_redirect(vendor, soup, inputs_of(calibrated), tmp_path / "soup", max_tensor_bytes=BIG)
    specs, base = load_redirect_specs(report.spec_path), load_redirect_specs(reference.spec_path)
    differs = False
    for layer in range(2):
        w, inputs = layer_tensors(model, layer), calibrated[layer].inputs
        assert (plans[layer].kept, plans[layer].groups) == (soup[layer].kept, soup[layer].groups)
        assert dict(specs[layer].replacements) == dict(base[layer].replacements)  # the same group answers each expert
        for g, group in enumerate(plans[layer].groups):
            index = torch.tensor(group)
            if arm == "B-soup4-TIES":
                gate_up, down = ties_merge(w.gate_up_proj[index], w.down_proj[index], trim=0.2, sign_rule="mass")
            else:
                best = best_member(inputs.reap[index])
                gate_up, down = aligned_average(
                    w.gate_up_proj[index], w.down_proj[index], inputs.probe, w.act_fn, reference=best
                )
            assert torch.equal(specs[layer].extra_gate_up[g], gate_up.to(w.gate_up_proj.dtype))
            assert torch.equal(specs[layer].extra_down[g], down.to(w.down_proj.dtype))
            mean_gate_up, _ = uniform_average(w.gate_up_proj[index], w.down_proj[index])
            assert torch.equal(base[layer].extra_gate_up[g], mean_gate_up.to(w.gate_up_proj.dtype))
            differs |= len(group) > 1 and not torch.equal(specs[layer].extra_gate_up[g], base[layer].extra_gate_up[g])
    assert differs, "no group of two or more members: the recipe would not show"


def test_the_written_files_are_exactly_what_the_contract_writer_writes(tmp_path, world):
    """The module goes through `write_redirect_specs` of the harness: same JSON and same tensor file, byte for byte."""
    from soup_eval.redirect_io import write_redirect_specs

    vendor, _, calibrated, model = world
    plans = plan_all(calibrated, "B-soup4", 3)
    report = write_redirect(vendor, plans, inputs_of(calibrated), tmp_path / "spec", max_tensor_bytes=BIG)
    specs = {i: build_redirect_layer(plans[i], layer_tensors(model, i), calibrated[i].inputs).spec for i in range(2)}
    (tmp_path / "direct").mkdir()
    write_redirect_specs(tmp_path / "direct" / "redirect.json", specs)
    assert (report.spec_path).read_bytes() == (tmp_path / "direct" / "redirect.json").read_bytes()
    assert (report.tensor_path).read_bytes() == (tmp_path / "direct" / "redirect.safetensors").read_bytes()


def test_the_json_names_the_tensor_file_and_its_hash_and_lists_every_removed_expert(tmp_path, world):
    vendor, _, calibrated, _ = world
    plans = plan_all(calibrated, "B-const", 3)
    report = write_redirect(vendor, plans, inputs_of(calibrated), tmp_path / "spec", max_tensor_bytes=BIG)
    obj = json.loads(report.spec_path.read_text())
    assert sorted(obj) == ["layers", "tensors", "tensors_sha256", "version"] and obj["version"] == 1
    assert obj["tensors"] == report.tensor_path.name == "redirect.safetensors"
    for layer, plan in enumerate(plans):
        replacements = obj["layers"][str(layer)]["replacements"]
        assert sorted(map(int, replacements)) == list(plan.removed)
        assert all(r["kind"] == "const" for r in replacements.values())


def test_the_estimate_of_the_tensor_bytes_is_the_size_of_what_is_written(tmp_path, world):
    from safetensors import safe_open

    vendor, _, calibrated, _ = world
    for arm, target in ARMS:
        plans = plan_all(calibrated, arm, target)
        report = write_redirect(vendor, plans, inputs_of(calibrated), tmp_path / f"{arm}{target}", max_tensor_bytes=BIG)
        with safe_open(str(report.tensor_path), framework="pt") as handle:
            written = sum(handle.get_tensor(k).numel() * handle.get_tensor(k).element_size() for k in handle.keys())  # noqa: SIM118
        assert report.tensor_bytes == written == estimate_tensor_bytes(VendorFolder(vendor), plans), (arm, target)


def test_writing_twice_gives_the_same_bytes(tmp_path, world):
    vendor, _, calibrated, _ = world
    plans = plan_all(calibrated, "B-soup4", 3)
    write_redirect(vendor, plans, inputs_of(calibrated), tmp_path / "a", max_tensor_bytes=BIG)
    write_redirect(vendor, plans, inputs_of(calibrated), tmp_path / "b", max_tensor_bytes=BIG)
    assert raw_files(tmp_path / "a") == raw_files(tmp_path / "b")


def test_the_manifest_records_the_plan_and_the_choices(tmp_path, world):
    vendor, _, calibrated, _ = world
    plans = plan_all(calibrated, "B-soup1", 3)
    report = write_redirect(vendor, plans, inputs_of(calibrated), tmp_path / "spec", max_tensor_bytes=BIG)
    manifest = json.loads((tmp_path / "spec" / "manifest.json").read_text())
    assert manifest["arm"] == "B-soup1" and manifest["layers"] == [0, 1] and manifest["plan_sha256"]
    assert manifest["tensor_bytes"] == report.tensor_bytes
    assert any("dtype" in c for c in manifest["choices"])


def test_an_existing_output_folder_is_never_overwritten_and_nothing_is_built_first(tmp_path, world):
    vendor, _, calibrated, _ = world
    (tmp_path / "spec").mkdir()
    (tmp_path / "spec" / "keep.txt").write_text("keep")
    calls = []

    def inputs(layer: int):
        calls.append(layer)
        return calibrated[layer].inputs

    with pytest.raises(FileExistsError):
        write_redirect(vendor, plan_all(calibrated, "B-zero", 3), inputs, tmp_path / "spec", max_tensor_bytes=BIG)
    assert [p.name for p in (tmp_path / "spec").iterdir()] == ["keep.txt"] and calls == []


def test_an_output_folder_that_appears_during_the_build_is_not_replaced_by_the_rename(tmp_path, world):
    vendor, _, calibrated, _ = world
    out = tmp_path / "spec"

    def inputs(layer: int):
        if layer == 1:
            out.mkdir()
        return calibrated[layer].inputs

    with pytest.raises(FileExistsError):
        write_redirect(vendor, plan_all(calibrated, "B-soup4", 3), inputs, out, max_tensor_bytes=BIG)
    assert list(out.iterdir()) == [] and [p.name for p in tmp_path.iterdir()] == ["spec"]


def test_a_failure_in_a_later_layer_leaves_nothing_under_the_final_name_or_beside_it(tmp_path, world):
    vendor, _, calibrated, _ = world
    plans = plan_all(calibrated, "B-soup4", 3)

    def inputs(layer: int):
        if layer == 1:
            raise RuntimeError("statistics of layer 1 are missing")
        return calibrated[layer].inputs

    with pytest.raises(RuntimeError, match="layer 1"):
        write_redirect(vendor, plans, inputs, tmp_path / "spec", max_tensor_bytes=BIG)
    assert list(tmp_path.iterdir()) == []


def test_the_finished_folder_appears_in_one_rename(tmp_path, world, monkeypatch):
    vendor, _, calibrated, _ = world
    renames = []
    real = Path.rename

    def spy(self, target):
        renames.append((Path(self), Path(target)))
        return real(self, target)

    monkeypatch.setattr(Path, "rename", spy)
    write_redirect(
        vendor, plan_all(calibrated, "B-zero", 3), inputs_of(calibrated), tmp_path / "spec", max_tensor_bytes=BIG
    )
    assert len(renames) == 1 and renames[0][1] == tmp_path / "spec" and renames[0][0].parent == tmp_path


def test_a_stock_format_plan_is_refused(tmp_path, world):
    vendor, _, calibrated, _ = world
    plans = plan_all(calibrated, "P-REAP", 6)
    with pytest.raises(RedirectWriterError, match="family A"):
        write_redirect(vendor, plans, inputs_of(calibrated), tmp_path / "spec", max_tensor_bytes=BIG)
    assert set(FAMILY_A_ARMS) and list(tmp_path.iterdir()) == []


def test_a_plan_for_other_layers_than_the_vendor_folder_has_is_refused(tmp_path, world):
    vendor, _, calibrated, _ = world
    with pytest.raises(RedirectWriterError, match="layers"):
        write_redirect(
            vendor,
            plan_all(calibrated, "B-zero", 3)[:1],
            inputs_of(calibrated),
            tmp_path / "spec",
            max_tensor_bytes=BIG,
        )
    with pytest.raises(RedirectWriterError, match="plan"):
        write_redirect(vendor, [], inputs_of(calibrated), tmp_path / "spec", max_tensor_bytes=BIG)


def test_a_mixed_plan_is_refused(tmp_path, world):
    vendor, _, calibrated, _ = world
    mixed = [plan_all(calibrated, "B-zero", 3)[0], plan_all(calibrated, "B-const", 3)[1]]
    with pytest.raises(RedirectWriterError, match="plan"):
        write_redirect(vendor, mixed, inputs_of(calibrated), tmp_path / "spec", max_tensor_bytes=BIG)


def test_a_tensor_file_that_would_not_fit_in_memory_is_refused_before_any_layer_is_read(tmp_path, world):
    """`load_redirect_specs` reads the whole tensor file into memory, so the size has a limit that the caller sets."""
    vendor, _, calibrated, _ = world
    plans = plan_all(calibrated, "B-cluster", 3)
    needed = estimate_tensor_bytes(VendorFolder(vendor), plans)
    reads = []

    def inputs(layer: int):
        reads.append(layer)
        return calibrated[layer].inputs

    with pytest.raises(RedirectWriterError, match=str(needed)):
        write_redirect(vendor, plans, inputs, tmp_path / "spec", max_tensor_bytes=needed - 1)
    assert reads == [] and list(tmp_path.iterdir()) == []
    write_redirect(vendor, plans, inputs, tmp_path / "ok", max_tensor_bytes=needed)  # exactly at the limit is allowed


def test_the_limit_is_required_and_positive(tmp_path, world):
    vendor, _, calibrated, _ = world
    plans = plan_all(calibrated, "B-zero", 3)
    with pytest.raises(TypeError):
        write_redirect(vendor, plans, inputs_of(calibrated), tmp_path / "spec")  # type: ignore[call-arg]
    with pytest.raises(RedirectWriterError, match="max_tensor_bytes"):
        write_redirect(vendor, plans, inputs_of(calibrated), tmp_path / "spec", max_tensor_bytes=0)


def test_the_estimate_for_the_real_model_shapes():
    """Qwen3.5-35B-A3B: hidden 2048, width 512, 40 layers. One extra expert in bf16 is 3 x 2048 x 512 x 2 bytes."""
    from expert_soup import redirect_writer

    per_extra = 3 * 2048 * 512 * 2
    assert redirect_writer.extra_expert_bytes(2048, 512, 2) == per_extra == 6_291_456
    assert redirect_writer.layer_tensor_bytes("B-soup4", 4, 128, 2048, 512, 2) == 4 * per_extra
    assert redirect_writer.layer_tensor_bytes("B-const", 0, 128, 2048, 512, 2) == 128 * 2048 * 4
    assert redirect_writer.layer_tensor_bytes("B-zero", 0, 128, 2048, 512, 2) == 0
    assert redirect_writer.layer_tensor_bytes("B-cluster", 128, 128, 2048, 512, 2) == 128 * per_extra
