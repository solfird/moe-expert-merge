"""The shared-component check of A0.30: the mean output over the experts of a layer, the pair counts on the outputs
minus that mean (centered pairs), the cosine of each expert's output with the mean output, and the share of the
summed squared norm that the mean output carries. By hand, against brute-force definitions, and through the tools on
the tiny models."""

from __future__ import annotations

import json
import math
import shutil

import numpy as np
import pytest
import torch
from models_fixtures import *  # noqa: F403
from models_fixtures import KINDS  # noqa: F401
from models_support import EXPERTS
from test_feas_pairs import cli_world as qwen_world  # noqa: F401

pytestmark = pytest.mark.mlx
pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup import feas_models as fm  # noqa: E402
from expert_soup import feas_models_shared as sh  # noqa: E402
from expert_soup import feas_pairs as fp  # noqa: E402
from expert_soup import feasibility  # noqa: E402
from expert_soup.calibrate import CalibrationFolder  # noqa: E402
from expert_soup.feas_defs import FeasibilityError  # noqa: E402
from expert_soup.models import get_adapter  # noqa: E402


def fixed_outputs(experts=5, tokens=12, hidden=6, seed=0, common=2.0):
    """Outputs of `experts` experts on `tokens` tokens: a part every expert shares (scaled by `common`) plus its own."""
    generator = torch.Generator().manual_seed(seed)
    shared = torch.randn(tokens, hidden, generator=generator) * common
    own = torch.randn(experts, tokens, hidden, generator=generator)
    return shared[None] + own  # (E, T, H)


def layer_of(outputs, **changes):
    experts, tokens, _ = outputs.shape
    kwargs = {
        "layer": 3, "experts": experts, "probe_size": tokens, "top_k": 2,
        "counts": torch.arange(1, experts + 1), "reap": torch.arange(experts, dtype=torch.float64),
        "calibration_coselect": torch.zeros(experts, experts, dtype=torch.long), "n_keep": experts // 2,
        "min_coselected": 2,
    }  # fmt: skip
    kwargs.update(changes)
    x = torch.arange(tokens, dtype=torch.float32)[:, None]  # the "expert input": a token number

    def outputs_of(chunk):
        return outputs[:, chunk[:, 0].long()]

    top = torch.topk(outputs.norm(dim=-1).T, 2, dim=-1).indices  # a selection that depends on the token
    selected = torch.zeros(tokens, experts, dtype=torch.bool).scatter_(1, top, True)
    return sh.shared_layer(outputs_of, x, selected, chunk_tokens=5, **kwargs), selected


# ---- the three measures by hand -----------------------------------------------------------------------------------


def test_the_three_measures_by_hand_on_two_experts_and_two_tokens():
    # token 0: both experts output (1, 0): all of it is shared. token 1: they output (1, 0) and (-1, 0): the mean is 0.
    outputs = torch.tensor([[[1.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [-1.0, 0.0]]])
    result, _ = layer_of(outputs, n_keep=1, top_k=1)
    np.testing.assert_allclose(result.expert_cosine, [0.5, 0.5])  # (1 + 0) / 2: a zero mean output has cosine 0
    assert result.norm_share == pytest.approx(
        (2 * 1.0 + 2 * 0.0) / (2 + 2)
    )  # E |m|^2 summed over the tokens / sum |f|^2
    # centered: token 0 has outputs 0 (cosine 0), token 1 has (1, 0) and (-1, 0) (cosine -1): mean -0.5
    assert result.pairs.cosine[0] == pytest.approx(-0.5)


def test_an_expert_that_outputs_zero_has_cosine_zero_with_everything():
    outputs = torch.zeros(3, 4, 2)
    outputs[0] = torch.tensor([[1.0, 2.0]] * 4)
    outputs[1] = torch.tensor([[1.0, 2.0]] * 4)
    result, _ = layer_of(outputs, n_keep=1, top_k=1)
    assert result.expert_cosine[2] == 0.0 and result.expert_cosine[0] > 0.9
    assert math.isfinite(result.norm_share)


def test_a_layer_whose_outputs_are_all_zero_has_a_norm_share_of_zero_and_no_nan():
    result, _ = layer_of(torch.zeros(3, 4, 2), n_keep=1, top_k=1)
    assert result.norm_share == 0.0 and not np.isnan(result.expert_cosine).any() and result.pairs.cosine.shape == (3,)


# ---- against brute force ------------------------------------------------------------------------------------------


def brute_force(outputs, selected, minimum):
    experts, tokens, _ = outputs.shape
    f = outputs.double()
    mean = f.mean(dim=0)  # (T, H) the mean output over the experts
    g = f - mean
    first, second = np.triu_indices(experts, 1)
    cos_pairs = np.zeros(len(first))
    co_sum, co_n = np.zeros(len(first)), np.zeros(len(first), dtype=int)
    for k, (i, j) in enumerate(zip(first, second, strict=True)):
        per_token = []
        for t in range(tokens):
            a, b = g[i, t], g[j, t]
            na, nb = a.norm(), b.norm()
            c = float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0
            per_token.append(c)
            if selected[t, i] and selected[t, j]:
                co_sum[k] += c
                co_n[k] += 1
        cos_pairs[k] = np.mean(per_token)
    expert_cos = np.zeros(experts)
    for e in range(experts):
        values = []
        for t in range(tokens):
            nf, nm = f[e, t].norm(), mean[t].norm()
            values.append(float(f[e, t] @ mean[t] / (nf * nm)) if nf > 0 and nm > 0 else 0.0)
        expert_cos[e] = np.mean(values)
    share = float(experts * (mean**2).sum() / (f**2).sum())
    return cos_pairs, co_sum, co_n, expert_cos, share


def test_every_measure_equals_a_brute_force_run_of_its_definition():
    outputs = fixed_outputs()
    result, selected = layer_of(outputs)
    cos_pairs, co_sum, co_n, expert_cos, share = brute_force(outputs, selected.numpy(), 2)
    np.testing.assert_allclose(result.pairs.cosine, cos_pairs, atol=1e-6)
    np.testing.assert_array_equal(result.pairs.probe_tokens, co_n)
    ok = co_n > 0
    np.testing.assert_allclose(result.pairs.cosine_coselected[ok], co_sum[ok] / co_n[ok], atol=1e-6)
    np.testing.assert_allclose(result.expert_cosine, expert_cos, atol=1e-6)
    assert result.norm_share == pytest.approx(share, rel=1e-6)


def test_the_squared_norms_split_into_the_mean_and_the_centered_outputs():
    """sum |f|^2 = E |m|^2 + sum |g|^2 because the centered outputs add up to zero, so the share is in [0, 1]."""
    outputs = fixed_outputs(common=0.0)
    mean = outputs.mean(dim=0)
    centered = outputs - mean
    assert float((outputs**2).sum()) == pytest.approx(
        float(outputs.shape[0] * (mean**2).sum() + (centered**2).sum()), rel=1e-5
    )
    low, _ = layer_of(fixed_outputs(common=0.0))
    high, _ = layer_of(fixed_outputs(common=5.0))
    assert 0 <= low.norm_share < high.norm_share <= 1.0 and high.norm_share > 0.9


def test_outputs_that_share_a_direction_look_related_raw_and_unrelated_centered():
    """The point of the measure: a common component gives high raw cosines and centered cosines around zero."""
    outputs = fixed_outputs(experts=8, tokens=40, hidden=16, common=4.0)
    raw = []
    for i in range(8):
        for j in range(i + 1, 8):
            a, b = outputs[i], outputs[j]
            raw.append(float(((a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))).mean()))
    result, _ = layer_of(outputs, n_keep=4)
    assert min(raw) > 0.5 and float(np.abs(result.pairs.cosine).max()) < 0.4
    assert result.expert_cosine.min() > 0.5  # every expert's output points along the mean output


def test_the_centering_is_over_all_the_experts_of_the_layer_and_not_the_selected_ones():
    outputs = fixed_outputs()
    seen = []
    real = sh.pair_cosine_sums_from_outputs

    def spy(outputs_of, probe, experts, selected, chunk_tokens=256):
        seen.append(outputs_of(probe[:3]).sum(dim=0).abs().max().item())  # the sum over experts of the centered outputs
        return real(outputs_of, probe, experts, selected, chunk_tokens)

    import expert_soup.feas_models_shared as module

    module.pair_cosine_sums_from_outputs = spy
    try:
        layer_of(outputs)
    finally:
        module.pair_cosine_sums_from_outputs = real
    assert seen and seen[0] < 1e-4  # centered outputs add up to zero over all the experts


def test_the_selection_mask_must_fit_the_probe():
    outputs = fixed_outputs()
    with pytest.raises(Exception, match="selection mask has shape"):
        sh.shared_layer(
            lambda c: outputs[:, c[:, 0].long()], torch.arange(12.0)[:, None], torch.zeros(3, 5, dtype=torch.bool),
            layer=0, experts=5, probe_size=12, top_k=2, counts=torch.ones(5, dtype=torch.long),
            reap=torch.zeros(5, dtype=torch.float64), calibration_coselect=torch.zeros(5, 5, dtype=torch.long),
            n_keep=2,
            min_coselected=2,
        )  # fmt: skip


# ---- the tools ----------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def results(world, folder, kind):
    return kind, world


def test_the_model_tool_writes_the_files_and_the_layers_equal_a_direct_run(results, folder):
    kind, world = results
    doc = sh.run_shared_model(kind, folder, world)
    assert (world / "shared.json").is_file() and (world / "shared.md").is_file()
    adapter = get_adapter(kind, folder)
    run = CalibrationFolder(world / "calibration", draw=1)
    layer = adapter.layers[1]
    lw, probe = adapter.layer(layer), run.probe(layer).float()
    x = adapter.expert_input(probe, lw)
    outputs = adapter.expert_outputs(x, lw)
    selected = adapter.selection_mask(adapter.route(probe, lw))
    cos_pairs, _, _, expert_cos, share = brute_force(outputs, selected.numpy(), 20)
    record = doc["layers"][str(layer)]
    assert record["norm_share"] == pytest.approx(share, rel=1e-5)
    assert record["expert_cosine"]["mean"] == pytest.approx(float(expert_cos.mean()), abs=1e-5)
    pairs = next(p for p in doc["pairs"]["layers"] if p["layer"] == layer)
    assert pairs["all"]["max"] == pytest.approx(float(cos_pairs.max()), abs=1e-5)
    assert pairs["all"]["ge_0.1"] == int((cos_pairs >= 0.1).sum())
    assert doc["pairs"]["pooled"]["pairs"] == 3 * EXPERTS * (EXPERTS - 1) // 2


def test_the_model_tool_needs_a_passed_parity_and_is_deterministic(results, folder, calibrated, tmp_path):
    kind, world = results
    out = tmp_path / "model"
    shutil.copytree(calibrated, out / "calibration")
    with pytest.raises(fm.ModelsError, match="run `parity` first"):
        sh.run_shared_model(kind, folder, out)
    sh.run_shared_model(kind, folder, world)
    first = (world / "shared.json").read_bytes(), (world / "shared.md").read_bytes()
    again = tmp_path / "again"
    shutil.copytree(world, again)
    for name in ("shared.json", "shared.md", "shared.resources.json"):
        (again / name).unlink(missing_ok=True)
    sh.run_shared_model(kind, folder, again)
    assert (again / "shared.json").read_bytes() == first[0] and (again / "shared.md").read_bytes() == first[1]
    with pytest.raises(FeasibilityError, match="exists and differs"):
        sh.run_shared_model(kind, folder, world, hf_repo="other/repo")


def test_the_text_names_the_three_measures_and_the_reading_of_the_centered_pairs(results, folder):
    kind, world = results
    sh.run_shared_model(kind, folder, world)
    text = (world / "shared.md").read_text()
    assert "Centered pairs" in text and "Cosine of each expert's output with the mean output" in text
    assert "norm share" in text.lower() and "No reading is fixed" in text


def test_the_shares_of_the_centered_pairs_are_in_the_file(results, folder):
    kind, world = results
    sh.run_shared_model(kind, folder, world)
    doc = json.loads((world / "shared.json").read_text())
    pooled = doc["pairs"]["pooled"]
    assert set(pooled["shares"]["all"]) == {"ge_0.1", "ge_0.2", "ge_0.5"}
    assert 0 <= doc["norm_share"]["mean"] <= 1 and doc["norm_share"]["min"] <= doc["norm_share"]["max"]
    assert doc["expert_cosine"]["n"] == 3 * EXPERTS


# ---- Qwen: vendor weights or the dequantized 4-bit weights ----------------------------------------------------------


@pytest.fixture(scope="module")
def qwen_files(qwen_world, tmp_path_factory):  # noqa: F811
    root, vendor, cal = qwen_world
    out = tmp_path_factory.mktemp("qwen_shared")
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
    assert feasibility.run_level0(feasibility.Level0Config(vendor, out)).complete
    return root, vendor, cal, out


def test_the_qwen_tool_reads_the_vendor_weights_and_equals_a_direct_run(qwen_files, tmp_path):
    from expert_soup.assemble import VendorFolder
    from expert_soup.reference import expert_forward

    _, vendor, cal, out = qwen_files
    doc = sh.run_shared_qwen("vendor", vendor, cal, tmp_path, name="Qwen full", raw_pairs=out / "pairs.json")
    w = VendorFolder(vendor).layer(0)
    run = CalibrationFolder(cal, draw=1)
    probe = run.probe(0).float()
    outputs = torch.stack(
        [expert_forward(probe, w.gate_up_proj[e], w.down_proj[e], w.act_fn) for e in range(w.num_experts)]
    )
    selected = fp.probe_selection(probe, w.router, w.top_k)
    cos_pairs, _, _, expert_cos, share = brute_force(outputs, selected.numpy(), 20)
    assert doc["layers"]["0"]["norm_share"] == pytest.approx(share, rel=1e-5)
    assert doc["layers"]["0"]["expert_cosine"]["mean"] == pytest.approx(float(expert_cos.mean()), abs=1e-5)
    assert doc["pairs"]["layers"][0]["all"]["max"] == pytest.approx(float(cos_pairs.max()), abs=1e-5)
    assert (tmp_path / "shared.json").is_file()


def test_the_qwen_tool_reads_the_dequantized_4_bit_weights_too(qwen_files, tmp_path):
    root, _, cal, _ = qwen_files
    doc = sh.run_shared_qwen("mlx-4bit", root / "full", cal, tmp_path, name="Qwen 4-bit")
    assert doc["meta"]["settings"]["weights"] == "dequantized 4-bit" and set(doc["layers"]) == {"0", "1"}


def test_the_qwen_tool_refuses_raw_pairs_made_from_other_inputs_than_the_vendor_folder(qwen_files, tmp_path):
    _, vendor, cal, out = qwen_files
    bad = json.loads((out / "pairs.json").read_text())
    bad["inputs"]["vendor_config_sha256"] = "0" * 64
    (tmp_path / "pairs.json").write_text(json.dumps(bad))
    with pytest.raises(FeasibilityError, match="made from another vendor folder"):
        sh.run_shared_qwen("vendor", vendor, cal, tmp_path / "o", name="Qwen full", raw_pairs=tmp_path / "pairs.json")
    other = json.loads((out / "pairs.json").read_text())
    other["inputs"]["calibration_meta_sha256"] = "0" * 64
    (tmp_path / "pairs2.json").write_text(json.dumps(other))
    with pytest.raises(FeasibilityError, match="made from another calibration run"):
        sh.run_shared_qwen("vendor", vendor, cal, tmp_path / "o2", name="Qwen full", raw_pairs=tmp_path / "pairs2.json")


def test_an_unknown_weights_kind_and_a_missing_folder_are_refused(qwen_files, tmp_path):
    _, vendor, cal, _ = qwen_files
    with pytest.raises(FeasibilityError, match="weights kind 'gguf'"):
        sh.run_shared_qwen("gguf", vendor, cal, tmp_path, name="x")
    with pytest.raises(FeasibilityError):
        sh.run_shared_qwen("vendor", tmp_path / "nowhere", cal, tmp_path, name="x")


def test_the_command_line(results, folder, qwen_files, tmp_path, capsys):
    kind, world = results
    args = ["model", "--model", kind, "--folder", str(folder), "--out", str(tmp_path / "m")]
    shutil.copytree(world, tmp_path / "m", ignore=shutil.ignore_patterns("shared*"))
    assert sh.main(args) == 0 and (tmp_path / "m" / "shared.json").is_file()
    assert sh.main(["model", "--model", kind, "--folder", str(tmp_path / "nope"), "--out", str(tmp_path / "m")]) == 2
    assert "error:" in capsys.readouterr().err
    _, vendor, cal, _ = qwen_files
    assert (
        sh.main(
            [
                "qwen",
                "--weights",
                "vendor",
                "--folder",
                str(vendor),
                "--calibration",
                str(cal),
                "--name",
                "Qwen full",
                "--out",
                str(tmp_path / "q"),
            ]
        )
        == 0
    )


def test_a_probe_or_statistics_that_do_not_fit_the_layer_are_refused():
    outputs = fixed_outputs()
    with pytest.raises(Exception, match="the selection counts have shape"):
        layer_of(outputs, counts=torch.ones(3, dtype=torch.long))


def test_a_calibration_run_for_other_layers_than_the_qwen_folder_is_refused(qwen_files, tmp_path):
    _, vendor, cal, _ = qwen_files
    other = tmp_path / "cal"
    shutil.copytree(cal, other)
    meta = json.loads((other / "meta.D1.json").read_text())
    meta["layers"] = meta["layers"][:1]
    (other / "meta.D1.json").write_text(json.dumps(meta))
    with pytest.raises(FeasibilityError, match="the calibration run covers layers"):
        sh.run_shared_qwen("vendor", vendor, other, tmp_path / "o", name="Qwen full")


def test_the_raw_pair_counts_are_read_from_a_tier_2_file_and_from_a_control_file(results, folder, tmp_path):
    from expert_soup import feas_models_tiers as tiers

    kind, world = results
    copy = tmp_path / "model"
    shutil.copytree(world, copy, ignore=shutil.ignore_patterns("shared*", "tier*"))
    tier2 = tiers.run_tier2(kind, folder, copy, "tiny/repo", min_coselected=2)
    doc = sh.run_shared_model(kind, folder, copy)  # the default raw file is tier2.json of the folder
    assert doc["raw_pairs"]["pairs"] == tier2["pairs"]["pooled"]["pairs"]
    assert doc["raw_pairs"]["all"]["ge_0.1"] == tier2["pairs"]["pooled"]["all"]["ge_0.1"]
    control = tmp_path / "control.json"
    control.write_text(json.dumps({"pairs": {"pooled": tier2["pairs"]["pooled"], "layers": []}}))
    assert sh.read_raw(control)["pairs"] == tier2["pairs"]["pooled"]["pairs"]
    with pytest.raises(FeasibilityError, match="no pooled pair counts"):
        junk = tmp_path / "junk.json"
        junk.write_text("{}")
        sh.read_raw(junk)
    with pytest.raises(FeasibilityError, match=r"nowhere\.json not found"):
        sh.read_raw(tmp_path / "nowhere.json")
