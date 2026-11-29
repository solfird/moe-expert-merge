"""The feasibility look of amendment A0.17: Level 0 (H3 on the weights) and Level 1 (one small calibration pass).

Every statistic is checked against a hand-computed or brute-force value on small tensors; the lazy reader against a
full read; the arms against the whole-model paths already tested (the stock transformers class for family A, the MLX
redirect block for family B); resumption and determinism byte for byte. Synthetic tensors and the tiny fixture only,
no network, nothing from the real model.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from calibrate_support import FakeSource, FakeTokenizer, item_file
from mlx_support import calibrate as tiny_calibrate
from mlx_support import save_checkpoint
from safetensors.torch import save_file
from scipy import stats as scipy_stats

from expert_soup import feas_defs, feas_level0, feas_level1, feas_reader, feas_render, feas_state, feasibility
from expert_soup.build import LayerInputs, build_redirect_layer, build_stock_layer
from expert_soup.feas_defs import FeasibilityError
from expert_soup.feas_level0 import H3Stats, align_in_place, distribution, h3_statistics, pair_values
from expert_soup.feas_reader import FeasReaderError, VendorReader
from expert_soup.feasibility import Level0Config, Level1Config
from expert_soup.recipes import permute_hidden_units
from expert_soup.reference import (
    RedirectSpec,
    Replacement,
    expert_forward,
    moe_block_reference,
    redirect_reference,
    router_probabilities,
    select_top_k,
)
from expert_soup.select import kept_by_reap, plan_layer
from expert_soup.stats import LayerStats, probe_similarity
from expert_soup.tiny import make_tiny_model, with_layers
from expert_soup.weights import MoEWeights

# ---- a synthetic vendor folder ---------------------------------------------------------------------------------

E, H, I_, S, TOP_K = 6, 8, 4, 5, 2


def make_layer_tensors(seed: int, *, experts: int = E, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def r(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g).to(dtype)

    return {
        "gate.weight": r(experts, H),
        "experts.gate_up_proj": r(experts, 2 * I_, H),
        "experts.down_proj": r(experts, H, I_),
        "shared_expert.gate_proj.weight": r(S, H),
        "shared_expert.up_proj.weight": r(S, H),
        "shared_expert.down_proj.weight": r(H, S),
        "shared_expert_gate.weight": r(1, H),
    }


def write_vendor(
    folder: Path,
    *,
    prefix: str = "model.language_model.",
    layers: tuple[int, ...] = (0, 1, 3),
    experts: int = E,
    dtype: torch.dtype = torch.bfloat16,
    nested_config: bool = True,
    shards: int = 2,
    seed: int = 0,
    activation: str = "silu",
) -> dict[str, torch.Tensor]:
    """Write a vendor-like folder: stacked MoE tensors in `layers`, attention tensors, an index over `shards` files.

    Layer 2 is not a MoE layer (it has no `mlp.experts`), like a dense layer. Returns every tensor written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    g = torch.Generator().manual_seed(seed + 99)
    for layer in layers:
        for name, t in make_layer_tensors(seed + layer, experts=experts, dtype=dtype).items():
            tensors[f"{prefix}layers.{layer}.mlp.{name}"] = t
        tensors[f"{prefix}layers.{layer}.self_attn.q_proj.weight"] = torch.randn(4, H, generator=g).to(dtype)
    tensors[f"{prefix}layers.2.mlp.gate_proj.weight"] = torch.randn(3, H, generator=g).to(dtype)
    tensors["lm_head.weight"] = torch.randn(7, H, generator=g).to(dtype)
    names = sorted(tensors)
    files: dict[str, str] = {}
    for k in range(shards):
        part = names[k::shards]
        file_name = f"model-{k + 1:05d}-of-{shards:05d}.safetensors"
        save_file({n: tensors[n] for n in part}, folder / file_name, metadata={"format": "pt"})
        files.update(dict.fromkeys(part, file_name))
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": files}))
    text = {
        "num_experts": experts,
        "num_experts_per_tok": TOP_K,
        "hidden_act": activation,
        "hidden_size": H,
        "moe_intermediate_size": I_,
    }
    config = {"model_type": "qwen3_5_moe", "text_config": text} if nested_config else {"model_type": "x", **text}
    (folder / "config.json").write_text(json.dumps(config))
    return tensors


@pytest.fixture
def vendor(tmp_path: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    folder = tmp_path / "vendor"
    return folder, write_vendor(folder)


class DataReadSpy:
    """Wraps `safe_open` so that every read of tensor DATA is recorded: `get_tensor`, and indexing of a lazy slice.

    Header reads (`get_slice(name).get_shape()` and `get_dtype()`) move no data and are not recorded.
    """

    def __init__(self, monkeypatch) -> None:
        self.data: list[tuple[str, str]] = []  # (method, tensor name)
        real = feas_reader.safe_open
        spy = self

        class Handle:
            def __init__(self, handle):
                self._h = handle

            def __enter__(self):
                self._h.__enter__()
                return self

            def __exit__(self, *args):
                return self._h.__exit__(*args)

            def keys(self):
                return self._h.keys()

            def get_tensor(self, name):
                spy.data.append(("get_tensor", name))
                return self._h.get_tensor(name)

            def get_slice(self, name):
                piece = self._h.get_slice(name)

                class Piece:
                    def get_shape(self):
                        return piece.get_shape()

                    def get_dtype(self):
                        return piece.get_dtype()

                    def __getitem__(self, item):
                        spy.data.append(("slice", name))
                        return piece[item]

                return Piece()

        monkeypatch.setattr(feas_reader, "safe_open", lambda *a, **k: Handle(real(*a, **k)))

    @property
    def names(self) -> set[str]:
        return {name for _, name in self.data}

    @property
    def methods(self) -> set[str]:
        return {method for method, _ in self.data}


# ---- the lazy reader --------------------------------------------------------------------------------------------


def test_the_reader_finds_the_moe_layers_the_prefix_and_the_config(vendor):
    folder, _ = vendor
    r = VendorReader(folder)
    assert r.layers == (0, 1, 3)  # layer 2 has no stacked experts
    assert r.prefix == "model.language_model."
    assert (r.num_experts, r.top_k) == (E, TOP_K)
    assert r.names(1)["gate_up_proj"] == "model.language_model.layers.1.mlp.experts.gate_up_proj"
    assert r.names(1)["router"] == "model.language_model.layers.1.mlp.gate.weight"


def test_the_reader_also_reads_the_flat_text_only_layout_and_a_single_file(tmp_path):
    write_vendor(tmp_path / "flat", prefix="model.", nested_config=False, shards=1)
    r = VendorReader(tmp_path / "flat")
    assert r.prefix == "model."
    assert r.layers == (0, 1, 3)
    single = tmp_path / "one"
    single.mkdir()
    save_file({f"model.layers.0.mlp.{n}": t for n, t in make_layer_tensors(0).items()}, single / "model.safetensors")
    (single / "config.json").write_text(
        json.dumps({"num_experts": E, "num_experts_per_tok": TOP_K, "hidden_act": "silu", "hidden_size": H})
    )
    assert VendorReader(single).layers == (0,)


def test_a_slice_read_equals_the_same_rows_of_a_full_read(vendor):
    folder, tensors = vendor
    r = VendorReader(folder)
    name = r.names(3)["gate_up_proj"]
    full = tensors[name]
    for start, stop in [(0, E), (0, 1), (2, 5), (E - 1, E)]:
        piece = r.read_rows(name, start, stop)
        assert piece.dtype == torch.bfloat16
        assert torch.equal(piece, full[start:stop])


def test_the_float32_layer_read_equals_the_float32_cast_of_a_full_read_in_every_chunking(vendor):
    folder, tensors = vendor
    r = VendorReader(folder)
    for chunk in (1, 2, 4, E, 100):
        got = r.read_float32(r.names(1)["down_proj"], chunk_rows=chunk)
        assert got.dtype == torch.float32
        assert torch.equal(got, tensors[r.names(1)["down_proj"]].float())


def test_reading_the_experts_of_a_layer_moves_the_data_of_no_other_tensor_and_only_by_slices(vendor, monkeypatch):
    """The real model is 71.9 GB: a layer read must not load a shard, a tensor of another layer or a whole tensor."""
    folder, _ = vendor
    spy = DataReadSpy(monkeypatch)
    r = VendorReader(folder)
    names = r.names(1)
    r.read_float32(names["gate_up_proj"], chunk_rows=2)
    r.read_float32(names["down_proj"], chunk_rows=2)
    assert spy.names == {names["gate_up_proj"], names["down_proj"]}
    assert spy.methods == {"slice"}
    assert len(spy.data) == 2 * (E // 2)  # three chunks of two rows for each of the two tensors, never a whole tensor


def test_the_moe_weights_of_a_layer_hold_the_seven_tensors_in_float32(vendor):
    folder, tensors = vendor
    r = VendorReader(folder)
    w = r.moe_weights(1)
    for field, name in r.names(1).items():
        assert torch.equal(getattr(w, field), tensors[name].float()), field
    assert w.top_k == TOP_K and w.num_experts == E


@pytest.mark.parametrize("missing", ["config.json", "model.safetensors.index.json"])
def test_a_folder_without_its_config_or_index_is_refused_and_the_message_names_the_file(vendor, missing):
    folder, _ = vendor
    (folder / missing).unlink()
    with pytest.raises(FeasReaderError, match=missing.replace(".", r"\.")):
        VendorReader(folder)


def test_a_shard_listed_in_the_index_but_absent_is_refused_with_the_tensor_and_the_file(vendor):
    folder, _ = vendor
    (folder / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(FeasReaderError, match=r"model-00002-of-00002\.safetensors.*(layers\.\d|lm_head)"):
        VendorReader(folder)


def test_one_tensor_per_expert_is_refused_because_the_vendor_layout_is_stacked(tmp_path):
    folder = tmp_path / "per_expert"
    folder.mkdir()
    save_file({"model.layers.0.mlp.experts.0.gate_proj.weight": torch.zeros(2, 2)}, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps({"num_experts": 2, "num_experts_per_tok": 1, "hidden_act": "silu"}))
    with pytest.raises(FeasReaderError, match="one tensor per expert"):
        VendorReader(folder)


def test_a_folder_with_no_moe_layer_is_refused(tmp_path):
    folder = tmp_path / "dense"
    folder.mkdir()
    save_file({"model.layers.0.mlp.gate_proj.weight": torch.zeros(2, 2)}, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps({"num_experts": 2, "num_experts_per_tok": 1, "hidden_act": "silu"}))
    with pytest.raises(FeasReaderError, match="no stacked MoE experts"):
        VendorReader(folder)


def test_an_activation_other_than_silu_and_a_missing_config_key_are_refused(tmp_path):
    write_vendor(tmp_path / "gelu", activation="gelu")
    with pytest.raises(FeasReaderError, match=r"hidden_act 'gelu'"):
        VendorReader(tmp_path / "gelu")
    write_vendor(tmp_path / "nokey")
    config = json.loads((tmp_path / "nokey" / "config.json").read_text())
    del config["text_config"]["num_experts_per_tok"]
    (tmp_path / "nokey" / "config.json").write_text(json.dumps(config))
    with pytest.raises(FeasReaderError, match=r"config\.json.*num_experts_per_tok"):
        VendorReader(tmp_path / "nokey")


def test_a_moe_layer_missing_one_of_its_seven_tensors_is_refused_with_layer_and_tensor(tmp_path):
    folder = tmp_path / "v"
    tensors = write_vendor(folder, shards=1)
    victim = "model.language_model.layers.1.mlp.shared_expert_gate.weight"
    del tensors[victim]
    save_file(tensors, folder / "model-00001-of-00001.safetensors", metadata={"format": "pt"})
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    del index["weight_map"][victim]
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(FeasReaderError, match=r"layer 1.*shared_expert_gate"):
        VendorReader(folder)


def test_expert_count_in_the_config_must_equal_the_rows_of_the_router(tmp_path):
    folder = tmp_path / "v"
    write_vendor(folder)
    config = json.loads((folder / "config.json").read_text())
    config["text_config"]["num_experts"] = E + 1
    (folder / "config.json").write_text(json.dumps(config))
    r = VendorReader(folder)
    with pytest.raises(FeasReaderError, match=r"layer 0.*6 router rows.*7 experts"):
        r.moe_weights(0)


def test_asking_for_a_layer_that_is_not_a_moe_layer_is_refused(vendor):
    folder, _ = vendor
    r = VendorReader(folder)
    with pytest.raises(FeasReaderError, match=r"layer 2 is not a MoE layer"):
        r.moe_weights(2)
    with pytest.raises(FeasReaderError, match=r"layer 2 is not a MoE layer"):
        r.names(2)


def test_a_chunk_of_zero_rows_is_refused(vendor):
    folder, _ = vendor
    r = VendorReader(folder)
    with pytest.raises(ValueError, match="chunk_rows must be at least 1"):
        r.read_float32(r.names(0)["router"], chunk_rows=0)


def test_expert_tensors_whose_shapes_disagree_with_the_router_are_refused_before_any_data_is_read(tmp_path):
    folder = tmp_path / "v"
    tensors = write_vendor(folder, shards=1)
    name = "model.language_model.layers.1.mlp.experts.down_proj"
    tensors[name] = torch.zeros(E, H + 1, I_).bfloat16()
    save_file(tensors, folder / "model-00001-of-00001.safetensors", metadata={"format": "pt"})
    r = VendorReader(folder)
    with pytest.raises(FeasReaderError, match=r"layer 1.*experts\.down_proj.*shape \(6, 9, 4\).*\(6, 8, 4\)"):
        r.moe_weights(1)
    assert r.moe_weights(0).num_experts == E  # the other layers are fine


def test_a_slice_outside_the_tensor_is_refused(vendor):
    folder, _ = vendor
    r = VendorReader(folder)
    name = r.names(0)["router"]
    with pytest.raises(FeasReaderError, match=r"rows 2 to 9.*6 rows"):
        r.read_rows(name, 2, E + 3)
    with pytest.raises(FeasReaderError, match=r"rows 4 to 2"):
        r.read_rows(name, 4, 2)


def test_the_identity_of_a_folder_changes_with_its_config_its_index_and_its_file_sizes(vendor):
    folder, _ = vendor
    a = VendorReader(folder).identity()
    assert set(a) == {"config_sha256", "index_sha256", "files"}
    assert a["files"] == {p.name: p.stat().st_size for p in sorted(folder.glob("*.safetensors"))}
    assert set(a["files"]) == {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
    assert a["index_sha256"] == feas_reader.sha256_file(folder / "model.safetensors.index.json")
    config = json.loads((folder / "config.json").read_text())
    config["extra"] = 1
    (folder / "config.json").write_text(json.dumps(config))
    assert VendorReader(folder).identity() != a


def test_current_rss_is_in_bytes_and_none_when_ps_is_missing(monkeypatch):
    physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    assert 10_000_000 < feas_reader.current_rss_bytes() <= physical
    assert feas_reader.current_rss_bytes() <= feas_reader.peak_rss_bytes() * 1.05  # now cannot exceed the peak
    monkeypatch.setattr(feas_reader.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("ps")))
    assert feas_reader.current_rss_bytes() is None


def test_peak_rss_is_in_bytes_not_in_kilobytes_and_not_above_the_physical_memory():
    physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    assert 10_000_000 < feas_reader.peak_rss_bytes() <= physical  # a Python process with torch is far above 10 MB


def test_definitions_cover_every_arm_and_control_of_level_1():
    assert set(feas_defs.ARM_DEFINITIONS) == set(feas_defs.ARMS_LEVEL1)
    assert set(feas_defs.STOCK_ARMS) | set(feas_defs.REDIRECT_ARMS) == set(feas_defs.ARMS_LEVEL1)
    for soup, controls in feas_defs.CONTROLS.items():
        assert soup in feas_defs.SOUP_ARMS
        assert set(controls) <= set(feas_defs.ARMS_LEVEL1)
    assert set(feas_defs.CONTROLS) == set(feas_defs.SOUP_ARMS)
    assert np.isclose(feas_defs.SPEARMAN_AMAZON, 0.988)


# ---- Level 0: the statistics, against brute force --------------------------------------------------------------


def random_experts(seed: int, experts: int = 5, width: int = 3, hidden: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(experts, 2 * width, hidden, generator=g),
        torch.randn(experts, hidden, width, generator=g),
    )


def brute_force_h3(gate_up: torch.Tensor, down: torch.Tensor) -> dict[str, dict[str, np.ndarray]]:
    """The definitions of the module docstring written as plain loops over experts and pairs, in float64 numpy."""
    experts = gate_up.shape[0]
    flat = {
        "gate_up": gate_up.reshape(experts, -1).double().numpy(),
        "down": down.reshape(experts, -1).double().numpy(),
    }
    flat["both"] = np.concatenate([flat["gate_up"], flat["down"]], axis=1)
    mean32 = {
        "gate_up": gate_up.reshape(experts, -1).mean(0),
        "down": down.reshape(experts, -1).mean(0),
    }  # the float32 mean the module computes: a sign flip within one float32 rounding must not count as a defect
    diffs = {
        "gate_up": (gate_up.reshape(experts, -1) - mean32["gate_up"]).double().numpy(),
        "down": (down.reshape(experts, -1) - mean32["down"]).double().numpy(),
    }
    diffs["both"] = np.concatenate([diffs["gate_up"], diffs["down"]], axis=1)
    out: dict[str, dict[str, np.ndarray]] = {"ratio": {}, "agreement": {}, "cosine": {}}
    for key in ("gate_up", "down", "both"):
        out["ratio"][key] = np.array(
            [np.linalg.norm(diffs[key][e]) / np.linalg.norm(flat[key][e]) for e in range(experts)]
        )
        agree = np.eye(experts)
        cosine = np.eye(experts)
        for i in range(experts):
            for j in range(experts):
                agree[i, j] = np.mean(np.sign(diffs[key][i]) == np.sign(diffs[key][j]))
                cosine[i, j] = flat[key][i] @ flat[key][j] / np.linalg.norm(flat[key][i]) / np.linalg.norm(flat[key][j])
        out["agreement"][key], out["cosine"][key] = agree, cosine
    return out


def assert_h3_equals_brute_force(stats: H3Stats, gate_up: torch.Tensor, down: torch.Tensor) -> None:
    expected = brute_force_h3(gate_up, down)
    for key in ("gate_up", "down", "both"):
        np.testing.assert_allclose(stats.ratio[key], expected["ratio"][key], rtol=1e-5)
        np.testing.assert_allclose(
            pair_values(stats.agreement[key]), pair_values(expected["agreement"][key]), atol=1e-12
        )
        np.testing.assert_allclose(pair_values(stats.cosine[key]), pair_values(expected["cosine"][key]), atol=1e-5)


def assert_distribution_close(got: dict, want: dict) -> None:
    assert set(got) == set(want)
    assert got["n"] == want["n"]
    for key in want:
        assert got[key] == pytest.approx(want[key], rel=1e-5), key


def test_distribution_is_the_five_percentiles_and_the_mean_with_linear_interpolation():
    d = distribution(np.array([5.0, 1.0, 3.0, 2.0, 4.0]))
    assert d == {
        "q05": pytest.approx(1.2),
        "q25": 2.0,
        "q50": 3.0,
        "q75": 4.0,
        "q95": pytest.approx(4.8),
        "mean": 3.0,
        "n": 5,
    }
    assert distribution(np.array([])) is None


def test_difference_ratio_sign_agreement_and_cosine_equal_brute_force_for_every_tensor_choice():
    gate_up, down = random_experts(0)
    assert_h3_equals_brute_force(h3_statistics(gate_up, down), gate_up, down)


def test_exact_zero_differences_count_as_agreement_with_zero_and_disagreement_with_nonzero():
    """Entries equal to the mean exactly: three experts (1, 2, 3) have the mean 2, so expert 1 differs by 0."""
    gate_up = torch.tensor([[[1.0], [5.0]], [[2.0], [5.0]], [[3.0], [5.0]]])  # (3, 2, 1): entries 1,2,3 and 5,5,5
    down = torch.tensor([[1.0], [2.0], [3.0]]).reshape(3, 1, 1)
    stats = h3_statistics(gate_up, down)
    # entries of gate_up: (1,5) (2,5) (3,5) -> differences (-1,0) (0,0) (1,0); down: -1, 0, 1
    # pair (0,1): gate_up entry 0 disagrees (-1 vs 0), entry 1 agrees (0 and 0); down disagrees -> 1 of 3
    assert stats.agreement["both"][0, 1] == pytest.approx(1 / 3)
    assert stats.agreement["both"][0, 2] == pytest.approx(1 / 3)  # (-1 vs 1) disagrees, (0 vs 0) agrees, down disagrees
    assert stats.agreement["gate_up"][0, 1] == pytest.approx(1 / 2)
    assert stats.agreement["down"][0, 1] == 0.0
    assert_h3_equals_brute_force(stats, gate_up, down)


def test_the_agreement_and_cosine_matrices_are_symmetric_with_a_unit_diagonal():
    gate_up, down = random_experts(13)
    stats = h3_statistics(gate_up, down)
    for key in ("gate_up", "down", "both"):
        for matrix in (stats.agreement[key], stats.cosine[key]):
            np.testing.assert_array_equal(np.diagonal(matrix), np.ones(5))
            np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)


def test_the_mean_expert_ratio_is_the_norm_of_the_mean_over_the_mean_of_the_norms():
    gate_up, down = random_experts(1, experts=7)
    stats = h3_statistics(gate_up, down)
    mean_gu, mean_dn = gate_up.mean(0).double(), down.mean(0).double()
    norms_gu = gate_up.reshape(7, -1).double().norm(dim=1)
    norms_dn = down.reshape(7, -1).double().norm(dim=1)
    assert stats.norm_of_mean["gate_up"] == pytest.approx(float(mean_gu.norm()), rel=1e-5)
    assert stats.mean_of_norms["gate_up"] == pytest.approx(float(norms_gu.mean()), rel=1e-5)
    assert stats.norm_of_mean["both"] == pytest.approx(
        float((mean_gu.norm() ** 2 + mean_dn.norm() ** 2).sqrt()), rel=1e-5
    )
    both_norms = (norms_gu**2 + norms_dn**2).sqrt()
    assert stats.mean_of_norms["both"] == pytest.approx(float(both_norms.mean()), rel=1e-5)


def test_experts_that_cancel_have_a_mean_expert_far_smaller_than_their_norms_and_a_ratio_of_one():
    gate_up, down = random_experts(2, experts=4)
    gate_up = torch.cat([gate_up[:2], -gate_up[:2]])
    down = torch.cat([down[:2], -down[:2]])
    stats = h3_statistics(gate_up, down)
    assert stats.norm_of_mean["both"] < 1e-6 * stats.mean_of_norms["both"]
    np.testing.assert_allclose(stats.ratio["both"], 1.0, atol=1e-6)  # the difference from a zero mean is the expert


def test_the_statistics_do_not_depend_on_how_the_entries_are_chunked():
    gate_up, down = random_experts(3, experts=6, width=5, hidden=7)
    whole = h3_statistics(gate_up, down, chunk_entries=10**6)
    for chunk in (1, 7, 64):
        part = h3_statistics(gate_up, down, chunk_entries=chunk)
        for key in ("gate_up", "down", "both"):
            np.testing.assert_allclose(part.ratio[key], whole.ratio[key], rtol=1e-5)
            np.testing.assert_array_equal(part.agreement[key], whole.agreement[key])  # exact counts
            np.testing.assert_allclose(part.cosine[key], whole.cosine[key], atol=1e-5)


def test_an_expert_with_all_zero_weights_is_refused_because_its_ratio_is_undefined():
    gate_up, down = random_experts(4)
    gate_up[3] = 0
    down[3] = 0
    with pytest.raises(FeasibilityError, match="expert 3 has all-zero weights"):
        h3_statistics(gate_up, down, where="layer 17")
    with pytest.raises(FeasibilityError, match="layer 17"):
        h3_statistics(gate_up, down, where="layer 17")


def test_an_expert_with_one_all_zero_tensor_is_refused_naming_the_tensor():
    gate_up, down = random_experts(4)
    down[2] = 0
    with pytest.raises(FeasibilityError, match=r"layer 9: expert 2 has all-zero weights in down_proj"):
        h3_statistics(gate_up, down, where="layer 9")
    gate_up, down = random_experts(4)
    gate_up[1] = 0
    with pytest.raises(FeasibilityError, match=r"layer 9: expert 1 has all-zero weights in gate_up_proj"):
        h3_statistics(gate_up, down, where="layer 9")


def test_a_single_expert_has_no_pair_and_is_refused():
    gate_up, down = random_experts(5, experts=1)
    with pytest.raises(FeasibilityError, match="at least two experts"):
        h3_statistics(gate_up, down)


def test_a_gate_up_with_an_odd_number_of_rows_or_mismatched_expert_counts_is_refused():
    gate_up, down = random_experts(6)
    with pytest.raises(FeasibilityError, match="2 x width rows"):
        h3_statistics(gate_up[:, :5], down)
    with pytest.raises(FeasibilityError, match=r"5 experts.*4 experts"):
        h3_statistics(gate_up, down[:4])


# ---- Level 0: weight-matched alignment ----------------------------------------------------------------------------


def permuted_copy_layer(seed: int = 0, width: int = 6, hidden: int = 9, noise: float = 0.0):
    """Four experts; expert 1 is expert 0 with its hidden units permuted by `perm` (plus optional noise)."""
    gate_up, down = random_experts(seed, experts=4, width=width, hidden=hidden)
    perm = torch.randperm(width, generator=torch.Generator().manual_seed(seed + 50))
    while torch.equal(perm, torch.arange(width)):
        perm = torch.randperm(width, generator=torch.Generator().manual_seed(seed + 51))
    gate_up[1], down[1] = permute_hidden_units(gate_up[0], down[0], perm)
    if noise:
        gate_up[1] += noise * torch.randn(gate_up[1].shape, generator=torch.Generator().manual_seed(7))
    return gate_up, down, perm


def test_a_permuted_copy_of_the_reference_is_matched_back_exactly():
    gate_up, down, _ = permuted_copy_layer()
    before = h3_statistics(gate_up, down)
    assert before.cosine["both"][0, 1] < 0.9 and before.agreement["both"][0, 1] < 0.9
    report = align_in_place(gate_up, down, reference=0)
    assert torch.equal(gate_up[1], gate_up[0]) and torch.equal(down[1], down[0])
    after = h3_statistics(gate_up, down)
    assert after.agreement["both"][0, 1] == 1.0  # the two differences from the mean are identical
    assert after.cosine["both"][0, 1] == pytest.approx(1.0, abs=1e-6)
    assert report.after[1] == pytest.approx(1.0, abs=1e-6)  # every unit is paired with its twin
    assert report.before[1] < 0.5  # unit u with unit u: unrelated


def test_the_matching_reads_the_up_rows_as_well_as_the_gate_rows():
    """Every unit has the same gate row, so only the up rows say which unit is which."""
    gate_up, down = random_experts(21, experts=3, width=7, hidden=11)
    gate_up[:, :7] = gate_up[0, :1, :]  # the gate row of every unit of every expert is the first one of expert 0
    perm = torch.tensor([3, 0, 6, 1, 5, 2, 4])
    gate_up[1], down[1] = permute_hidden_units(gate_up[0], down[0], perm)
    align_in_place(gate_up, down, reference=0)
    assert torch.equal(gate_up[1], gate_up[0]) and torch.equal(down[1], down[0])


def test_the_matching_recovers_the_planted_permutation_in_the_presence_of_noise():
    gate_up, down, perm = permuted_copy_layer(seed=3, width=12, hidden=40, noise=0.05)
    original = gate_up[1].clone(), down[1].clone()
    align_in_place(gate_up, down, reference=0)
    expected = permute_hidden_units(original[0], original[1], torch.argsort(perm))  # undo the planted permutation
    assert torch.equal(gate_up[1], expected[0]) and torch.equal(down[1], expected[1])


def test_alignment_leaves_the_function_of_every_expert_unchanged_and_the_reference_untouched():
    gate_up, down = random_experts(8, experts=4, width=6, hidden=9)
    before = gate_up.clone(), down.clone()
    x = torch.randn(11, 9, generator=torch.Generator().manual_seed(1))
    align_in_place(gate_up, down, reference=2)
    assert torch.equal(gate_up[2], before[0][2]) and torch.equal(down[2], before[1][2])
    for e in range(4):
        got = expert_forward(x, gate_up[e], down[e], torch.nn.functional.silu)
        want = expert_forward(x, before[0][e], before[1][e], torch.nn.functional.silu)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    assert not torch.equal(gate_up[0], before[0][0])  # a random expert does get permuted


def test_alignment_never_lowers_the_matched_correlation_and_is_reported_per_expert():
    gate_up, down = random_experts(9, experts=5, width=8, hidden=12)
    report = align_in_place(gate_up, down, reference=0)
    assert report.before.shape == report.after.shape == (5,)
    assert (report.after >= report.before - 1e-6).all()
    assert report.before[0] == report.after[0] == pytest.approx(1.0, abs=1e-6)  # the reference with itself


def test_the_reference_must_be_an_expert_of_the_layer():
    gate_up, down = random_experts(10)
    with pytest.raises(FeasibilityError, match="reference expert 9"):
        align_in_place(gate_up, down, reference=9)


def test_aligned_statistics_equal_brute_force_on_the_permuted_experts():
    gate_up, down = random_experts(11, experts=5, width=6, hidden=8)
    align_in_place(gate_up, down, reference=1)
    assert_h3_equals_brute_force(h3_statistics(gate_up, down), gate_up, down)


# ---- Level 0: the record of one layer -----------------------------------------------------------------------------


def test_the_layer_record_holds_raw_and_aligned_distributions_and_does_not_change_its_inputs():
    gate_up, down = random_experts(12, experts=6, width=6, hidden=8)
    snapshot = gate_up.clone(), down.clone()
    record = feas_level0.analyze_layer0(gate_up, down, layer=4, reference=0)
    assert torch.equal(gate_up, snapshot[0]) and torch.equal(down, snapshot[1])
    assert record["layer"] == 4 and record["experts"] == 6 and record["pairs"] == 15
    assert record["reference_expert"] == 0
    expected = brute_force_h3(*snapshot)
    for key in ("gate_up", "down", "both"):
        assert_distribution_close(record["raw"]["ratio"][key], distribution(expected["ratio"][key]))
        assert record["raw"]["agreement"][key]["mean"] == pytest.approx(pair_values(expected["agreement"][key]).mean())
        assert record["raw"]["agreement"][key]["n"] == 15
    assert set(record["raw"]["mean_expert"]) == {"gate_up", "down", "both"}
    assert set(record["aligned"]) == {"ratio", "agreement", "cosine", "mean_expert", "matched_correlation"}
    assert set(record["aligned"]["matched_correlation"]) == {"before", "after"}
    aligned_gate_up, aligned_down = snapshot[0].clone(), snapshot[1].clone()
    align_in_place(aligned_gate_up, aligned_down, reference=0)
    want = brute_force_h3(aligned_gate_up, aligned_down)
    assert record["aligned"]["agreement"]["both"]["mean"] == pytest.approx(
        pair_values(want["agreement"]["both"]).mean()
    )
    json.dumps(record, allow_nan=False)  # plain numbers only, no NaN


# ---- Level 0: the run, the state, the files ---------------------------------------------------------------------


def level0_config(vendor_folder: Path, out: Path, **kw) -> Level0Config:
    return Level0Config(vendor=vendor_folder, out=out, **kw)


def read_bytes(folder: Path, *names: str) -> dict[str, bytes]:
    return {n: (folder / n).read_bytes() for n in names}


LEVEL0_FILES = ("level0.json", "level0.md")


def test_level_0_writes_one_record_per_moe_layer_that_equals_the_statistics_of_that_layer(vendor, tmp_path, capsys):
    folder, tensors = vendor
    out = tmp_path / "out"
    outcome = feasibility.run_level0(level0_config(folder, out))
    assert outcome.complete and outcome.done == 3
    data = json.loads((out / "level0.json").read_text())
    assert data["format"] == feas_state.FORMAT and data["level"] == 0
    assert sorted(data["layers"], key=int) == ["0", "1", "3"]
    prefix = "model.language_model.layers.1.mlp.experts."
    want = feas_level0.analyze_layer0(
        tensors[prefix + "gate_up_proj"].float(), tensors[prefix + "down_proj"].float(), layer=1, reference=0
    )
    assert data["layers"]["1"] == json.loads(json.dumps(want))
    meta = data["meta"]
    assert meta["layers"] == [0, 1, 3] and meta["experts_per_layer"] == E and meta["pairs_per_layer"] == 15
    assert meta["settings"]["reference_expert"] == 0
    assert "weight-matched alignment, not the probe alignment of A0.3" in " ".join(meta["deviations"])
    assert "all pairs" in " ".join(meta["deviations"])
    for key in ("commit", "dirty", "software", "identity", "script"):
        assert key in meta
    assert (out / "level0.md").read_text().startswith("# Feasibility look, Level 0")
    printed = capsys.readouterr().out
    assert "layer 3" in printed and "resident memory now" in printed and "peak of the process" in printed
    assert feasibility.main(["render", str(out / "level0.json")]) == 0
    assert capsys.readouterr().out == (out / "level0.md").read_text()  # the file and a later render agree


def test_level_0_aligns_to_the_reference_expert_that_is_asked_for(vendor, tmp_path):
    folder, tensors = vendor
    feasibility.run_level0(level0_config(folder, tmp_path / "out", reference_expert=2))
    data = json.loads((tmp_path / "out" / "level0.json").read_text())
    prefix = "model.language_model.layers.1.mlp.experts."
    want = feas_level0.analyze_layer0(
        tensors[prefix + "gate_up_proj"].float(), tensors[prefix + "down_proj"].float(), layer=1, reference=2
    )
    assert data["layers"]["1"] == json.loads(json.dumps(want))
    assert data["layers"]["1"]["reference_expert"] == 2 and data["meta"]["settings"]["reference_expert"] == 2
    other = feas_level0.analyze_layer0(
        tensors[prefix + "gate_up_proj"].float(), tensors[prefix + "down_proj"].float(), layer=1, reference=0
    )
    assert data["layers"]["1"]["aligned"] != json.loads(json.dumps(other))["aligned"]  # the reference matters


def test_level_0_moves_the_data_of_the_two_expert_tensors_of_each_moe_layer_and_nothing_else(
    vendor, tmp_path, monkeypatch
):
    folder, _ = vendor
    spy = DataReadSpy(monkeypatch)
    feasibility.run_level0(level0_config(folder, tmp_path / "out"))
    assert spy.names == {
        f"model.language_model.layers.{layer}.mlp.experts.{part}"
        for layer in (0, 1, 3)
        for part in ("gate_up_proj", "down_proj")
    }
    assert spy.methods == {"slice"}


def test_level_0_twice_gives_the_same_bytes(vendor, tmp_path):
    folder, _ = vendor
    feasibility.run_level0(level0_config(folder, tmp_path / "a"))
    feasibility.run_level0(level0_config(folder, tmp_path / "b"))
    assert read_bytes(tmp_path / "a", *LEVEL0_FILES) == read_bytes(tmp_path / "b", *LEVEL0_FILES)


def test_level_0_stopped_after_one_layer_and_continued_gives_the_bytes_of_an_uninterrupted_run(
    vendor, tmp_path, monkeypatch
):
    folder, _ = vendor
    feasibility.run_level0(level0_config(folder, tmp_path / "straight"))
    out = tmp_path / "resumed"
    first = feasibility.run_level0(level0_config(folder, out, stop_after=1))
    assert not first.complete and first.done == 1
    assert not (out / "level0.json").exists()  # the final files exist only when every layer is done
    calls: list[int] = []
    real = feas_level0.analyze_layer0
    monkeypatch.setattr(
        feas_level0, "analyze_layer0", lambda g, d, *, layer, **k: calls.append(layer) or real(g, d, layer=layer, **k)
    )
    second = feasibility.run_level0(level0_config(folder, out))
    assert second.complete and calls == [1, 3]  # layer 0 was not computed again
    assert read_bytes(out, *LEVEL0_FILES) == read_bytes(tmp_path / "straight", *LEVEL0_FILES)


def test_a_layer_file_made_with_other_settings_or_another_folder_is_refused_and_named(vendor, tmp_path):
    folder, _ = vendor
    out = tmp_path / "out"
    feasibility.run_level0(level0_config(folder, out, stop_after=1))
    with pytest.raises(FeasibilityError, match=r"layer_000\.json.*reference_expert"):
        feasibility.run_level0(level0_config(folder, out, reference_expert=2))
    config = json.loads((folder / "config.json").read_text())
    config["extra"] = 1
    (folder / "config.json").write_text(json.dumps(config))
    with pytest.raises(FeasibilityError, match=r"layer_000\.json.*other inputs"):
        feasibility.run_level0(level0_config(folder, out))


def test_an_existing_result_that_differs_from_the_new_one_is_not_overwritten(vendor, tmp_path):
    folder, _ = vendor
    out = tmp_path / "out"
    feasibility.run_level0(level0_config(folder, out))
    feasibility.run_level0(level0_config(folder, out))  # identical: fine
    (out / "level0.json").write_text("{}")
    with pytest.raises(FeasibilityError, match=r"level0\.json exists and differs"):
        feasibility.run_level0(level0_config(folder, out))


def test_the_reference_expert_must_exist_before_anything_is_read(vendor, tmp_path, monkeypatch):
    folder, _ = vendor
    spy = DataReadSpy(monkeypatch)
    with pytest.raises(FeasibilityError, match="reference expert 6"):
        feasibility.run_level0(level0_config(folder, tmp_path / "out", reference_expert=E))
    assert spy.data == [] and not (tmp_path / "out" / "level0").exists()


def test_the_resource_file_records_seconds_and_peak_memory_of_each_layer_apart_from_the_result(vendor, tmp_path):
    folder, _ = vendor
    out = tmp_path / "out"
    feasibility.run_level0(level0_config(folder, out))
    res = json.loads((out / "level0.resources.json").read_text())
    assert sorted(res["layers"], key=int) == ["0", "1", "3"]
    assert all(v["seconds"] >= 0 and v["peak_rss_bytes"] > 0 and v["rss_bytes"] > 0 for v in res["layers"].values())
    assert "not deterministic" in res["note"]
    assert "seconds" not in (out / "level0.json").read_text()


def test_a_broken_tensor_stops_level_0_and_names_the_layer(tmp_path):
    folder = tmp_path / "v"
    tensors = write_vendor(folder, shards=1)
    name = "model.language_model.layers.1.mlp.experts.gate_up_proj"
    tensors[name][2] = 0
    tensors["model.language_model.layers.1.mlp.experts.down_proj"][2] = 0
    save_file(tensors, folder / "model-00001-of-00001.safetensors", metadata={"format": "pt"})
    with pytest.raises(FeasibilityError, match=r"layer 1: expert 2 has all-zero weights"):
        feasibility.run_level0(level0_config(folder, tmp_path / "out"))
    assert (tmp_path / "out" / "level0" / "layer_000.json").exists()  # layer 0 stays done


def test_the_command_line_runs_level_0_and_reports_a_refusal_with_exit_code_2(vendor, tmp_path, capsys):
    folder, _ = vendor
    out = tmp_path / "out"
    assert feasibility.main(["level0", "--vendor", str(folder), "--out", str(out)]) == 0
    assert (out / "level0.md").is_file()
    assert "3 of 3 layers" in capsys.readouterr().out
    assert feasibility.main(["level0", "--vendor", str(tmp_path / "nowhere"), "--out", str(out)]) == 2
    assert "error:" in capsys.readouterr().err


# ---- the Markdown renderer, Level 0 -------------------------------------------------------------------------------


def dist_of(center: float) -> dict:
    return {"q05": center - 0.2, "q25": center - 0.1, "q50": center, "q75": center + 0.1, "q95": center + 0.2,
            "mean": center + 0.01, "n": 15}  # fmt: skip


def fake_level0(layers: list[int]) -> dict:
    """A Level 0 result whose per-layer medians are known functions of the layer number."""

    def block(offset: float, layer: int) -> dict:
        x = (layer / 100) ** 2 + offset
        return {
            "ratio": {"gate_up": dist_of(x + 0.1), "down": dist_of(x + 0.2), "both": dist_of(x + 0.3)},
            "agreement": {"gate_up": dist_of(x + 0.4), "down": dist_of(x + 0.5), "both": dist_of(x + 0.6)},
            "cosine": {"gate_up": dist_of(x), "down": dist_of(x), "both": dist_of(x + 0.7)},
            "mean_expert": {
                k: {"norm_of_mean": 1.0, "mean_of_norms": 2.0, "ratio": x + 0.8} for k in ("gate_up", "down", "both")
            },
        }

    records = {}
    for layer in layers:
        aligned = block(0.05, layer)
        aligned["matched_correlation"] = {"before": dist_of(layer / 1000), "after": dist_of(0.5 + layer / 1000)}
        records[str(layer)] = {"layer": layer, "experts": 256, "pairs": 32640, "reference_expert": 0,
                               "raw": block(0.0, layer), "aligned": aligned}  # fmt: skip
    meta = {"layers": layers, "experts_per_layer": 256, "pairs_per_layer": 32640, "settings": {"reference_expert": 0},
            "deviations": ["weight-matched alignment, not the probe alignment of A0.3", "all pairs"],
            "commit": "abc123", "dirty": False}  # fmt: skip
    return {"format": 1, "level": 0, "meta": meta, "layers": records}


def table_rows(markdown: str, heading: str) -> list[list[str]]:
    """The rows (cells, header included) of the first table after the line that starts with `heading`."""
    lines = markdown.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    rows = []
    for line in lines[start + 1 :]:
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif rows:
            break
    return [r for r in rows if not set("".join(r)) <= set("-: ")]


def test_layers_are_grouped_as_first_8_middle_last_8_and_all():
    groups = dict(feas_render.layer_groups(list(range(40))))
    assert groups["first 8 (layers 0 to 7)"] == list(range(8))
    assert groups["middle (layers 8 to 31)"] == list(range(8, 32))
    assert groups["last 8 (layers 32 to 39)"] == list(range(32, 40))
    assert groups["all 40 layers"] == list(range(40))
    assert len(groups) == 4


@pytest.mark.parametrize("n, labels", [
    (15, ["all 15 layers"]),
    (16, ["first 8 (layers 0 to 7)", "last 8 (layers 8 to 15)", "all 16 layers"]),
    (17, ["first 8 (layers 0 to 7)", "middle (layers 8 to 8)", "last 8 (layers 9 to 16)", "all 17 layers"]),
])  # fmt: skip
def test_the_layer_groups_of_a_small_model_drop_the_groups_that_would_be_empty_or_repeat_the_whole(n, labels):
    assert [label for label, _ in feas_render.layer_groups(list(range(n)))] == labels


def test_the_level_0_tables_hold_the_mean_over_the_layers_of_a_group_of_the_per_layer_medians():
    layers = list(range(20))
    markdown = feas_render.render_level0(fake_level0(layers))
    rows = table_rows(markdown, "## Raw weights")
    assert rows[0][0] == "layers" and len(rows[0]) == 9
    by_label = {r[0]: r for r in rows[1:]}

    def mean_of(group: list[int], offset: float) -> str:
        return f"{np.mean([(layer / 100) ** 2 + offset for layer in group]):.3f}"

    first, last, middle = layers[:8], layers[12:], layers[8:12]
    assert by_label["first 8 (layers 0 to 7)"][1:] == [
        mean_of(first, o) for o in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    ]
    assert by_label["middle (layers 8 to 11)"][3] == mean_of(middle, 0.3)
    assert by_label["last 8 (layers 12 to 19)"][6] == mean_of(last, 0.6)
    assert by_label["all 20 layers"][1] == mean_of(layers, 0.1)
    assert by_label["smallest over layers"][3] == f"{0.3:.3f}"  # layer 0
    assert by_label["largest over layers"][3] == f"{0.19**2 + 0.3:.3f}"  # layer 19
    aligned = table_rows(markdown, "## After weight-matched alignment")
    assert len(aligned[0]) == 11 and aligned[0][-2:] == ["matched correlation before", "matched correlation after"]
    all_row = {r[0]: r for r in aligned[1:]}["all 20 layers"]
    assert all_row[1] == mean_of(layers, 0.15)
    assert all_row[-2] == f"{np.mean([layer / 1000 for layer in layers]):.3f}"
    assert all_row[-1] == f"{np.mean([0.5 + layer / 1000 for layer in layers]):.3f}"


def test_the_level_0_spread_table_gives_the_mean_over_layers_of_q05_q50_q95_raw_and_aligned():
    layers = list(range(20))
    rows = table_rows(feas_render.render_level0(fake_level0(layers)), "## Spread within a layer")
    by_name = {r[0]: r for r in rows[1:]}
    x = np.mean([(layer / 100) ** 2 for layer in layers])
    assert by_name["difference ratio, both tensors"][1:] == [
        f"{x + 0.3 - 0.2:.3f}", f"{x + 0.3:.3f}", f"{x + 0.3 + 0.2:.3f}",
        f"{x + 0.35 - 0.2:.3f}", f"{x + 0.35:.3f}", f"{x + 0.35 + 0.2:.3f}",
    ]  # fmt: skip
    assert set(by_name) == {
        "difference ratio, both tensors",
        "sign agreement, both tensors",
        "weight cosine, both tensors",
    }


def test_the_level_0_summary_defines_every_statistic_and_states_status_and_deviation():
    markdown = feas_render.render_level0(fake_level0(list(range(3))))
    for sentence in feas_defs.LEVEL0_DEFINITIONS.values():
        assert sentence in markdown
    assert markdown.startswith("# Feasibility look, Level 0")
    assert "Exploratory (A0.17)" in markdown and "supports no claim" in markdown
    assert "weight-matched alignment, not the probe alignment of A0.3" in markdown
    assert "abc123" in markdown
    rows = table_rows(markdown, "## Raw weights")
    assert [r[0] for r in rows[1:]] == ["all 3 layers", "smallest over layers", "largest over layers"]


def test_rendering_is_a_pure_function_of_the_result():
    data = fake_level0(list(range(20)))
    assert feas_render.render_level0(data) == feas_render.render_level0(json.loads(json.dumps(data)))


# ---- Level 1: synthetic layers and the fast routed outputs ----------------------------------------------------------


SE, SH, SI, SK = 16, 12, 6, 3  # experts, hidden size, expert width, top-k of the synthetic layer
ACT = torch.nn.functional.silu


@dataclass
class Syn:
    w: MoEWeights
    stats: LayerStats
    probe: torch.Tensor
    constants: torch.Tensor
    similarity: torch.Tensor
    hidden: torch.Tensor

    @property
    def inputs(self) -> LayerInputs:
        return LayerInputs(
            counts=self.stats.counts(), reap=self.stats.reap_scores(), probe=self.probe, constants=self.constants
        )


def synthetic_layer(seed: int = 0, *, tokens: int = 240, probe_n: int = 48, router_scale: float = 0.7) -> Syn:
    g = torch.Generator().manual_seed(seed)

    def r(*shape: int, scale: float = 0.5) -> torch.Tensor:
        return torch.randn(*shape, generator=g) * scale

    w = MoEWeights(
        router=r(SE, SH, scale=router_scale),
        gate_up_proj=r(SE, 2 * SI, SH),
        down_proj=r(SE, SH, SI),
        shared_gate_proj=r(5, SH),
        shared_up_proj=r(5, SH),
        shared_down_proj=r(SH, 5),
        shared_expert_gate=r(1, SH),
        top_k=SK,
    )
    hidden = r(tokens, SH, scale=1.0)
    index, gates = select_top_k(router_probabilities(hidden, w.router), SK)
    stats = LayerStats(SE, SH)
    stats.update(hidden, index, gates, w.gate_up_proj, w.down_proj, ACT)
    probe = hidden[:probe_n].clone()
    similarity = probe_similarity(probe, w.gate_up_proj, w.down_proj, ACT)
    return Syn(w, stats, probe, stats.constants(), similarity, hidden)


@pytest.fixture(scope="module")
def syn() -> Syn:
    return synthetic_layer(0)


def n_kept(rate_percent: int) -> int:
    return SE - SE * rate_percent // 100


def plan_for(syn: Syn, arm: str, rate_percent: int):
    return plan_layer(
        arm, 5, SE, n_kept(rate_percent), counts=syn.stats.counts(), reap=syn.stats.reap_scores(),
        similarity=syn.similarity,
    )  # fmt: skip


def test_the_full_pass_equals_the_slow_reference_of_the_vendor_block(syn):
    full = feas_level1.full_pass(syn.probe, syn.w)
    ref = moe_block_reference(syn.probe, syn.w)
    assert torch.equal(full.index, ref.top_k_index)
    torch.testing.assert_close(full.gates, ref.top_k_weights, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(full.outputs, ref.expert_outputs, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(full.routed, ref.routed, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(full.probs, ref.router_probabilities, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("arm", feas_defs.STOCK_ARMS)
@pytest.mark.parametrize("rate", [25, 50])
def test_the_stock_routed_output_of_every_family_a_arm_equals_the_slow_reference_on_the_built_layer(syn, arm, rate):
    plan = plan_for(syn, arm, rate)
    built = build_stock_layer(plan, syn.w, syn.inputs)
    assert built.router.shape[0] == n_kept(rate)  # N rows, stock format
    w_built = built.as_weights(syn.w)
    got = feas_level1.stock_routed(syn.probe, w_built)
    torch.testing.assert_close(got, moe_block_reference(syn.probe, w_built).routed, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("arm", ["B-zero", "B-const", "B-rep4", "B-soup1", "B-soup4"])
@pytest.mark.parametrize("rate", [25, 50])
def test_the_fast_redirect_output_of_every_family_b_arm_equals_the_slow_reference(syn, arm, rate):
    spec = build_redirect_layer(plan_for(syn, arm, rate), syn.w, syn.inputs).spec
    full = feas_level1.full_pass(syn.probe, syn.w)
    got = feas_level1.fast_redirect_routed(syn.probe, full, syn.w, spec)
    torch.testing.assert_close(got, redirect_reference(syn.probe, syn.w, spec).routed, rtol=1e-5, atol=1e-6)
    replaced = torch.tensor(sorted(spec.replacements))
    assert torch.isin(full.index, replaced).any(), "no probe token selects a removed expert: the test checks nothing"


def test_b_zero_loses_the_gates_of_the_removed_experts_and_does_not_renormalize(syn):
    full = feas_level1.full_pass(syn.probe, syn.w)
    spec = RedirectSpec({e: Replacement("zero") for e in (0, 1, 2, 3, 4, 5, 6, 7)})
    got = feas_level1.fast_redirect_routed(syn.probe, full, syn.w, spec)
    kept_only = (full.gates * (full.index >= 8)).unsqueeze(-1) * full.outputs
    torch.testing.assert_close(got, kept_only.sum(dim=1), rtol=1e-6, atol=1e-7)


def test_a_redirect_spec_with_an_original_replacement_is_refused_because_the_arms_never_make_one(syn):
    full = feas_level1.full_pass(syn.probe, syn.w)
    spec = RedirectSpec({0: Replacement("original", 1)})
    with pytest.raises(FeasibilityError, match="replacement kind 'original'"):
        feas_level1.fast_redirect_routed(syn.probe, full, syn.w, spec)


# ---- Level 1: error and cosine against the full layer -------------------------------------------------------------


def test_layer_error_and_cosine_equal_the_hand_computed_values():
    full = torch.tensor([[3.0, 4.0], [0.0, 2.0], [1.0, 0.0]])
    arm = torch.tensor([[3.0, 4.0], [0.0, 0.0], [-1.0, 0.0]])
    got = feas_level1.compare_routed(arm, full, where="layer 7")
    # errors: 0/5, 2/2, 2/1 -> mean 1.0; cosines: 1, 0 (zero output), -1 -> mean 0
    assert got.error == pytest.approx(1.0)
    assert got.cosine == pytest.approx(0.0)
    assert got.zero_tokens == 1
    scaled = feas_level1.compare_routed(2 * full, full, where="layer 7")
    assert scaled.error == pytest.approx(1.0) and scaled.cosine == pytest.approx(1.0) and scaled.zero_tokens == 0
    same = feas_level1.compare_routed(full, full, where="layer 7")
    assert same.error == 0.0 and same.cosine == pytest.approx(1.0)
    orthogonal = feas_level1.compare_routed(torch.tensor([[0.0, 1.0]]), torch.tensor([[1.0, 0.0]]), where="layer 7")
    assert orthogonal.error == pytest.approx(2**0.5) and orthogonal.cosine == pytest.approx(0.0)


def test_a_probe_token_whose_full_routed_output_is_zero_is_refused_with_layer_and_token():
    full = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    with pytest.raises(FeasibilityError, match=r"layer 7: probe token 1.*routed output of norm 0"):
        feas_level1.compare_routed(full, full, where="layer 7")
    with pytest.raises(FeasibilityError, match="same shape"):
        feas_level1.compare_routed(full[:1], full, where="layer 7")


# ---- Level 1: shares, Spearman, entropy, pairs --------------------------------------------------------------------


def test_removed_shares_equal_the_hand_computed_values():
    full = feas_level1.FullPass(
        probs=torch.zeros(2, 4), index=torch.tensor([[0, 1], [2, 3]]), gates=torch.tensor([[0.6, 0.4], [0.7, 0.3]]),
        outputs=torch.zeros(2, 2, 1), routed=torch.zeros(2, 1),
    )  # fmt: skip
    shares = feas_level1.removed_shares(full, removed=[1, 3], experts=4)
    assert shares["gate"] == pytest.approx((0.4 + 0.3) / 2)
    assert shares["selection"] == pytest.approx(2 / 4)
    assert feas_level1.removed_shares(full, removed=[], experts=4) == {"gate": 0.0, "selection": 0.0}
    assert feas_level1.removed_shares(full, removed=[0, 1, 2, 3], experts=4) == {"gate": 1.0, "selection": 1.0}


def test_removed_shares_from_the_calibration_statistics_use_the_gate_sums_and_the_selection_counts():
    stats = LayerStats(4, 2)
    stats.gate_sums = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    stats.coselect_counts = torch.diag(torch.tensor([10, 20, 30, 40]))
    shares = feas_level1.removed_shares_from_stats(stats, removed=[0, 3])
    assert shares == {"gate": pytest.approx(5 / 10), "selection": pytest.approx(50 / 100)}


def test_spearman_equals_the_hand_computed_value_with_ties_and_none_for_a_constant_vector():
    assert feas_level1.spearman(np.array([1.0, 2, 3, 4, 5]), np.array([1.0, 2, 3, 5, 4])) == pytest.approx(0.9)
    assert feas_level1.spearman(np.array([1.0, 2, 3]), np.array([3.0, 2, 1])) == pytest.approx(-1.0)
    a, b = np.array([0.0, 0, 1, 2, 3, 0]), np.array([0.0, 0, 5, 4, 9, 0])  # three tied zeros in both
    assert feas_level1.spearman(a, b) == pytest.approx(scipy_stats.spearmanr(a, b).statistic)
    assert feas_level1.spearman(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0])) is None


def test_r1_of_a_layer_is_the_spearman_of_the_reap_score_and_the_diagonal_of_f():
    stats = LayerStats(5, 2)
    stats.coselect_counts = torch.diag(torch.tensor([4, 2, 5, 1, 0]))
    stats.norm_prod_sums = torch.diag(torch.tensor([8.0, 4.0, 10.0, 3.0, 0.0], dtype=torch.float64))
    stats.gate_norm_sums = torch.tensor([2.0, 1.5, 3.0, 0.4, 0.0], dtype=torch.float64)
    r1 = feas_level1.r1_layer(stats)
    np.testing.assert_allclose(r1["f_diag"], [2.0, 2.0, 2.0, 3.0, 0.0])  # norm_prod_sums / counts
    np.testing.assert_allclose(r1["reap"], [0.5, 0.75, 0.6, 0.4, 0.0])  # gate_norm_sums / counts
    assert r1["spearman"] == pytest.approx(scipy_stats.spearmanr(r1["f_diag"], r1["reap"]).statistic)
    assert r1["n_selected"] == 4 and r1["n_experts"] == 5
    pooled = feas_level1.pooled_spearman([r1, r1])
    assert pooled["spearman"] == pytest.approx(scipy_stats.spearmanr(r1["f_diag"] * 2, r1["reap"] * 2).statistic)
    assert pooled["n_points"] == 10


def test_routing_entropy_equals_the_hand_computed_bits_and_the_ratio_to_log2_of_the_experts():
    probs = torch.tensor([[0.25, 0.25, 0.25, 0.25], [0.5, 0.25, 0.25, 0.0], [1.0, 0.0, 0.0, 0.0]])
    bits = feas_level1.entropy_bits(probs)
    np.testing.assert_allclose(bits.numpy(), [2.0, 1.5, 0.0], atol=1e-6)
    summary = feas_level1.routing_entropy(probs)
    assert summary["bits_mean"] == pytest.approx(3.5 / 3)
    assert summary["ratio"] == pytest.approx(3.5 / 3 / 2)  # log2(4) = 2


def test_within_and_across_group_pairs_are_taken_from_the_similarity_matrix_by_hand():
    sim = torch.arange(36, dtype=torch.float32).reshape(6, 6)
    sim = (sim + sim.T) / 2  # symmetric: sim[i, j] = (6i + j + 6j + i) / 2 = 3.5 (i + j)
    within, across = feas_level1.pair_values_by_group(sim, [(0, 1, 2), (4, 5)])
    np.testing.assert_allclose(sorted(within), sorted(3.5 * np.array([1, 2, 3, 9])))  # pairs (0,1) (0,2) (1,2) (4,5)
    cross = [3.5 * (i + j) for i in (0, 1, 2) for j in (4, 5)]
    np.testing.assert_allclose(sorted(across), sorted(cross))
    within_one, across_one = feas_level1.pair_values_by_group(sim, [(3,), (4,)])
    assert len(within_one) == 0 and len(across_one) == 1
    assert feas_level1.pair_values_by_group(sim, [(2, 3)])[1].size == 0  # one group: no across pair


# ---- Level 1: the record of one layer -----------------------------------------------------------------------------


def mean_relative_error(arm: torch.Tensor, full: torch.Tensor) -> float:
    return float(
        np.mean(
            [
                np.linalg.norm(a - f) / np.linalg.norm(f)
                for a, f in zip(arm.double().numpy(), full.double().numpy(), strict=True)
            ]
        )
    )


def analyze(syn: Syn, **kw) -> dict:
    return feas_level1.analyze_layer1(
        syn.w, syn.stats, syn.probe, syn.constants, layer=5, similarity=syn.similarity, **kw
    )


@pytest.fixture(scope="module")
def record(syn) -> dict:
    return analyze(syn)


def test_the_layer_record_has_the_blocks_of_a0_17_for_both_rates_and_every_arm(record):
    assert record["layer"] == 5 and record["experts"] == SE and record["top_k"] == SK
    assert record["tokens"] == {"probe": 48, "calibration": 240}
    assert set(record["rates"]) == {"25", "50"}
    for pct, rate in record["rates"].items():
        assert rate["experts_kept"] == n_kept(int(pct)) and rate["experts_removed"] == SE - n_kept(int(pct))
        assert list(rate["arms"]) == list(feas_defs.ARMS_LEVEL1)  # the order of the columns of A0.17
        for arm in rate["arms"].values():
            assert set(arm) == {"error", "cosine", "zero_tokens"}
        assert set(rate["shares"]) == {"gate_probe", "selection_probe", "gate_calibration", "selection_calibration"}
    assert set(record["routing"]) == {"entropy_bits_mean", "entropy_ratio"}
    assert set(record["r1"]) == {"spearman", "n_selected", "n_experts", "f_diag", "reap"}
    assert record["pairs"]["all"]["n"] == SE * (SE - 1) // 2
    json.dumps(record, allow_nan=False)


def test_p_reap_and_b_zero_errors_equal_the_slow_reference_computed_with_plain_loops(syn, record):
    full = moe_block_reference(syn.probe, syn.w).routed
    for pct in (25, 50):
        kept = list(kept_by_reap(syn.stats.reap_scores(), n_kept(pct)))
        pruned = MoEWeights(
            router=syn.w.router[kept], gate_up_proj=syn.w.gate_up_proj[kept], down_proj=syn.w.down_proj[kept],
            shared_gate_proj=syn.w.shared_gate_proj, shared_up_proj=syn.w.shared_up_proj,
            shared_down_proj=syn.w.shared_down_proj, shared_expert_gate=syn.w.shared_expert_gate, top_k=SK,
        )  # fmt: skip
        want = moe_block_reference(syn.probe, pruned).routed
        got = record["rates"][str(pct)]["arms"]["P-REAP"]
        assert got["error"] == pytest.approx(mean_relative_error(want, full), rel=1e-4)
        removed = [e for e in range(SE) if e not in kept]
        zero = redirect_reference(syn.probe, syn.w, RedirectSpec({e: Replacement("zero") for e in removed})).routed
        assert record["rates"][str(pct)]["arms"]["B-zero"]["error"] == pytest.approx(
            mean_relative_error(zero, full), rel=1e-4
        )
        cos = np.mean(
            [
                float(zero[t] @ full[t] / zero[t].norm() / full[t].norm())
                for t in range(zero.shape[0])
                if zero[t].norm() > 0
            ]
        )
        assert cos > 0.5  # the layer is not degenerate: a removed expert changes the output, it does not erase it


def test_every_other_arm_error_equals_the_slow_reference_on_the_built_layer(syn, record):
    full = moe_block_reference(syn.probe, syn.w).routed
    for pct in (25, 50):
        for arm in ("S1-avg", "S4-avg", "S4-rep", "S4-align"):
            w_built = build_stock_layer(plan_for(syn, arm, pct), syn.w, syn.inputs).as_weights(syn.w)
            want = moe_block_reference(syn.probe, w_built).routed
            got = record["rates"][str(pct)]["arms"][arm]
            assert got["error"] == pytest.approx(mean_relative_error(want, full), rel=1e-4, abs=1e-6), (arm, pct)
        for arm in ("B-const", "B-rep4", "B-soup1", "B-soup4"):
            spec = build_redirect_layer(plan_for(syn, arm, pct), syn.w, syn.inputs).spec
            want = redirect_reference(syn.probe, syn.w, spec).routed
            got = record["rates"][str(pct)]["arms"][arm]
            assert got["error"] == pytest.approx(mean_relative_error(want, full), rel=1e-4, abs=1e-6), (arm, pct)


def test_the_arms_differ_from_each_other_so_that_the_comparison_above_can_tell_them_apart(record):
    arms = record["rates"]["50"]["arms"]
    errors = {arm: arms[arm]["error"] for arm in arms}
    assert len({round(v, 9) for v in errors.values()}) == len(errors)  # eleven different numbers
    assert errors["B-const"] != errors["B-zero"] and errors["B-soup4"] != errors["B-rep4"]
    assert errors["S1-avg"] != errors["S1-rep"] and errors["S4-avg"] != errors["S4-align"]
    assert record["rates"]["25"]["arms"]["B-rep4"]["error"] < 1e-6  # four removed experts, four groups: each its own


def test_the_shares_equal_a_count_on_the_slow_reference_and_on_the_statistics(syn, record):
    ref = moe_block_reference(syn.probe, syn.w)
    for pct in (25, 50):
        kept = set(kept_by_reap(syn.stats.reap_scores(), n_kept(pct)))
        removed = [e for e in range(SE) if e not in kept]
        selected = ref.top_k_index.numpy()
        gates = ref.top_k_weights.numpy()
        hit = np.isin(selected, removed)
        shares = record["rates"][str(pct)]["shares"]
        assert shares["selection_probe"] == pytest.approx(hit.mean())
        assert shares["gate_probe"] == pytest.approx((gates * hit).sum() / gates.sum(), rel=1e-5)
        counts = syn.stats.counts().numpy()
        assert shares["selection_calibration"] == pytest.approx(counts[removed].sum() / counts.sum())
        assert shares["gate_calibration"] == pytest.approx(
            syn.stats.gate_sums.numpy()[removed].sum() / syn.stats.gate_sums.numpy().sum()
        )
        assert 0 < shares["gate_probe"] < 1


def test_r1_entropy_and_pair_blocks_of_the_record_equal_their_definitions(syn, record):
    f_diag = np.diagonal(syn.stats.pair_matrix().numpy())
    reap = syn.stats.reap_scores().numpy()
    assert record["r1"]["spearman"] == pytest.approx(scipy_stats.spearmanr(reap, f_diag).statistic)
    probs = router_probabilities(syn.probe, syn.w.router).double().numpy()
    bits = -(probs * np.log2(probs)).sum(axis=1).mean()
    assert record["routing"]["entropy_bits_mean"] == pytest.approx(bits, rel=1e-5)
    assert record["routing"]["entropy_ratio"] == pytest.approx(bits / np.log2(SE), rel=1e-5)
    sim = syn.similarity.double().numpy()
    assert record["pairs"]["all"]["mean"] == pytest.approx(sim[np.triu_indices(SE, 1)].mean(), rel=1e-6)
    for pct in (25, 50):
        rate = record["rates"][str(pct)]
        groups = plan_for(syn, "S4-avg", pct).groups
        assert rate["pairs"]["s4_group_sizes"] == [len(g) for g in groups]
        within = [sim[i, j] for g in groups for a, i in enumerate(g) for j in g[a + 1 :]]
        across = [sim[i, j] for a, g in enumerate(groups) for h in groups[a + 1 :] for i in g for j in h]
        assert rate["pairs"]["s4_within"]["mean"] == pytest.approx(np.mean(within), rel=1e-6)
        assert rate["pairs"]["s4_across"]["n"] == len(across)
        groups_b = plan_for(syn, "B-soup4", pct).groups
        assert rate["pairs"]["b4_group_sizes"] == [len(g) for g in groups_b]
        removed = plan_for(syn, "P-REAP", pct).removed
        assert rate["pairs"]["removed"]["n"] == len(removed) * (len(removed) - 1) // 2


def test_the_record_is_the_same_whether_the_similarity_is_given_or_computed_and_across_calls(syn, record):
    computed = feas_level1.analyze_layer1(syn.w, syn.stats, syn.probe, syn.constants, layer=5)
    assert feas_state.canonical_json(computed) == feas_state.canonical_json(record)
    assert feas_state.canonical_json(analyze(syn)) == feas_state.canonical_json(record)


def test_a_rate_that_removes_a_fractional_number_of_experts_is_refused(syn):
    with pytest.raises(FeasibilityError, match=r"30% of 16 experts"):
        analyze(syn, rates=(30,))


def test_a_probe_of_another_hidden_size_is_refused_with_the_layer(syn):
    with pytest.raises(FeasibilityError, match=r"layer 5: the probe has hidden size 5, the layer has 12"):
        feas_level1.analyze_layer1(syn.w, syn.stats, syn.probe[:, :5], syn.constants, layer=5)


def test_statistics_or_constants_of_another_layer_shape_are_refused_with_the_layer(syn):
    other = LayerStats(SE // 2, SH)
    with pytest.raises(FeasibilityError, match=r"layer 5: the statistics are for 8 experts, the layer has 16"):
        feas_level1.analyze_layer1(syn.w, other, syn.probe, syn.constants, layer=5)
    with pytest.raises(FeasibilityError, match=r"layer 5: the constants have shape \(16, 5\), expected \(16, 12\)"):
        feas_level1.analyze_layer1(syn.w, syn.stats, syn.probe, syn.constants[:, :5], layer=5)


def test_a_group_of_experts_never_selected_stops_the_build_and_names_layer_rate_and_arm():
    """A0.13: no fallback is defined. Experts 8 to 15 get no router weight, so no token ever selects them."""
    s = synthetic_layer(1)
    router = s.w.router.clone()
    router[:8, 0] += 6.0
    router[8:] = 0.0
    hidden = s.hidden.clone()
    hidden[:, 0] = 1.0
    w = MoEWeights(**{**s.w.__dict__, "router": router})
    index, gates = select_top_k(router_probabilities(hidden, router), SK)
    stats = LayerStats(SE, SH)
    stats.update(hidden, index, gates, w.gate_up_proj, w.down_proj, ACT)
    assert int(stats.counts()[8:].sum()) == 0 and int(stats.counts()[:8].min()) > 0
    with pytest.raises(FeasibilityError, match=r"layer 5, 25% removed, arm S1-avg.*never selected"):
        feas_level1.analyze_layer1(w, stats, hidden[:48], stats.constants(), layer=5)


# ---- Level 1: the arms against the whole-model paths already tested --------------------------------------------------


TINY_E = 16  # 16 experts, top-2: 25% removed leaves 12, 50% leaves 8, and the S4 arms keep at least 4


@pytest.fixture(scope="module")
def tiny16():
    model = make_tiny_model(seed=0, num_experts=TINY_E)
    return model, tiny_calibrate(model)


def layer_inputs_of(cal) -> LayerInputs:
    return LayerInputs(
        counts=cal.stats.counts(), reap=cal.stats.reap_scores(), probe=cal.inputs.probe, constants=cal.stats.constants()
    )


def layer_record_of(cal, layer: int) -> dict:
    return feas_level1.analyze_layer1(
        cal.weights, cal.stats, cal.inputs.probe, cal.stats.constants(), layer=layer, similarity=cal.similarity
    )


def error_against(arm_routed: torch.Tensor, full_routed: torch.Tensor) -> float:
    return mean_relative_error(arm_routed, full_routed)


@pytest.mark.parametrize("arm", feas_defs.STOCK_ARMS)
@pytest.mark.parametrize("rate", [25, 50])
def test_family_a_layer_error_equals_the_error_through_a_built_stock_transformers_model(tiny16, arm, rate):
    """The built model is the stock `Qwen3_5MoeForCausalLM` with N experts and N router rows, no custom code."""
    base, cals = tiny16
    n = TINY_E - TINY_E * rate // 100
    layers = {}
    for i, cal in enumerate(cals):
        inputs = layer_inputs_of(cal)
        plan = plan_layer(arm, i, TINY_E, n, counts=inputs.counts, reap=inputs.reap, similarity=cal.similarity)
        layers[i] = build_stock_layer(plan, cal.weights, inputs).as_weights(cal.weights)
    model = with_layers(base, layers)
    assert model.config.num_experts == n
    for i, cal in enumerate(cals):
        x = cal.inputs.probe
        with torch.no_grad():
            _, scores, index = model.model.layers[i].mlp.gate(x)
            got = model.model.layers[i].mlp.experts(x, index, scores)
            _, full_scores, full_index = base.model.layers[i].mlp.gate(x)
            full = base.model.layers[i].mlp.experts(x, full_index, full_scores)
        want = error_against(got, full)
        record = layer_record_of(cal, i)["rates"][str(rate)]["arms"][arm]
        assert record["error"] == pytest.approx(want, rel=1e-4, abs=1e-6), (arm, rate, i)
        assert want > 1e-3, "the arm changed nothing: the comparison checks nothing"


@pytest.fixture(scope="module")
def tiny16_mlx(tmp_path_factory, tiny16):
    pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    from expert_soup.mlx_side import ConvertRecipe, convert_checkpoint, load_folder

    root = tmp_path_factory.mktemp("feas_fp32")
    base, _ = tiny16
    save_checkpoint(base, root / "hf")
    convert_checkpoint(root / "hf", root / "fp32", ConvertRecipe(quantize=False, dtype="float32"))
    return load_folder(root / "fp32")


@pytest.mark.mlx
@pytest.mark.parametrize("arm", feas_defs.REDIRECT_ARMS)
@pytest.mark.parametrize("rate", [25, 50])
def test_family_b_layer_error_equals_the_error_through_the_mlx_redirect_block(tiny16, tiny16_mlx, arm, rate):
    import mlx.core as mx

    from expert_soup.mlx_redirect import RedirectMoE
    from expert_soup.mlx_side import block_parts, moe_blocks

    _, cals = tiny16
    n = TINY_E - TINY_E * rate // 100
    for i, cal in enumerate(cals):
        inputs = layer_inputs_of(cal)
        plan = plan_layer(arm, i, TINY_E, n, counts=inputs.counts, reap=inputs.reap, similarity=cal.similarity)
        spec = build_redirect_layer(plan, cal.weights, inputs).spec
        block = moe_blocks(tiny16_mlx.model)[i]
        x = mx.array(cal.inputs.probe.numpy())
        got = torch.from_numpy(np.array(RedirectMoE(block, spec).parts(x).routed))
        full = torch.from_numpy(np.array(block_parts(block, x).routed))
        want = error_against(got, full)
        record = layer_record_of(cal, i)["rates"][str(rate)]["arms"][arm]
        assert record["error"] == pytest.approx(want, rel=1e-3, abs=1e-5), (arm, rate, i)
        if not (arm in ("B-rep4", "B-soup4") and rate == 25):  # four removed experts, four groups: each its own
            assert want > 1e-3, "the arm changed nothing: the comparison checks nothing"


# ---- the Markdown renderer, Level 1 -------------------------------------------------------------------------------


def fake_arm_error(arm: str, layer: int, pct: int) -> float:
    """Known errors: P-REAP 0.50; S1-avg beats it in even layers; S1-rep beats S1-avg from layer 10 on; and so on."""
    table = {
        "P-REAP": 0.50, "B-zero": 0.60, "B-const": 0.45, "B-rep4": 0.40 if layer < 12 else 0.30,
        "B-soup1": 0.35 if layer % 3 else 0.55, "B-soup4": 0.30 + layer / 100,
        "S1-avg": 0.40 if layer % 2 == 0 else 0.60, "S1-rep": 0.45 if layer < 10 else 0.35,
        "S4-avg": 0.48, "S4-rep": 0.52, "S4-align": 0.47 if layer < 5 else 0.53,
    }  # fmt: skip
    return table[arm] + (0.01 if pct == 50 else 0.0)


def fake_level1(layers: list[int]) -> dict:
    records = {}
    for layer in layers:
        rates = {}
        for pct, kept in (("25", 192), ("50", 128)):
            rates[pct] = {
                "experts_kept": kept,
                "experts_removed": 256 - kept,
                "shares": {
                    "gate_probe": 0.10 + layer / 100,
                    "selection_probe": 0.20 + layer / 100,
                    "gate_calibration": 0.30 + layer / 100,
                    "selection_calibration": 0.40 + layer / 100,
                },
                "arms": {
                    arm: {"error": fake_arm_error(arm, layer, int(pct)), "cosine": 0.9 - layer / 1000, "zero_tokens": 0}
                    for arm in feas_defs.ARMS_LEVEL1
                },
                "pairs": {
                    "removed": dist_of(0.10 + layer / 1000),
                    "s4_within": dist_of(0.50 + layer / 1000),
                    "s4_across": dist_of(0.20 + layer / 1000) if layer else None,
                    "s4_group_sizes": [10, 10, 10, 10],
                    "b4_within": dist_of(0.60),
                    "b4_across": dist_of(0.25),
                    "b4_group_sizes": [5, 5, 5, 5],
                },
            }
        records[str(layer)] = {
            "layer": layer,
            "experts": 256,
            "top_k": 8,
            "tokens": {"probe": 2048, "calibration": 25000},
            "routing": {"entropy_bits_mean": 6.0, "entropy_ratio": 0.80 + layer / 200},
            "r1": {"spearman": 0.90 + layer / 1000, "n_selected": 250 - layer, "n_experts": 256},
            "pairs": {"all": dist_of(0.05 + layer / 1000)},
            "rates": rates,
        }
    meta = {
        "layers": layers, "commit": "abc123", "dirty": False,
        "settings": {"draw": 1, "per_source": 32, "max_new_tokens": 256, "probe_size": 2048, "rates": [25, 50]},
        "calibration": {"prompts": 96, "generated_tokens": 20000, "prompt_tokens": 5000, "stopped_by_limit": 40},
        "controls": {k: list(v) for k, v in feas_defs.CONTROLS.items()},
        "deviations": ["a deviation"], "choices": ["a choice"],
    }  # fmt: skip
    pooled = {"spearman": 0.9876, "n_points": 256 * len(layers)}
    return {"format": 1, "level": 1, "meta": meta, "layers": records, "pooled": pooled}


def beats(layers: list[int], pct: int, arm: str, other: str) -> int:
    return sum(fake_arm_error(arm, layer, pct) < fake_arm_error(other, layer, pct) for layer in layers)


def test_the_level_1_table_of_a_rate_has_arms_in_columns_and_layer_groups_in_rows_with_error_and_cosine():
    layers = list(range(20))
    markdown = feas_render.render_level1(fake_level1(layers))
    rows = table_rows(markdown, "## Layer error and cosine, 25% removed (192 experts kept)")
    assert rows[0] == ["layers", *feas_defs.ARMS_LEVEL1]
    by_label = {r[0]: r for r in rows[1:]}
    assert list(by_label) == [
        "first 8 (layers 0 to 7)", "middle (layers 8 to 11)", "last 8 (layers 12 to 19)", "all 20 layers",
    ]  # fmt: skip
    for label, group in (("first 8 (layers 0 to 7)", layers[:8]), ("all 20 layers", layers)):
        for col, arm in enumerate(feas_defs.ARMS_LEVEL1, start=1):
            error = np.mean([fake_arm_error(arm, layer, 25) for layer in group])
            cosine = np.mean([0.9 - layer / 1000 for layer in group])
            assert by_label[label][col] == f"{error:.3f} / {cosine:.3f}", (label, arm)
    rows50 = table_rows(markdown, "## Layer error and cosine, 50% removed (128 experts kept)")
    error50 = np.mean([fake_arm_error("P-REAP", layer, 50) for layer in layers[:8]])
    cosine50 = np.mean([0.9 - layer / 1000 for layer in layers[:8]])
    assert rows50[1][1] == f"{error50:.3f} / {cosine50:.3f}"


def test_the_summary_says_in_how_many_layers_each_soup_arm_beats_p_reap_and_its_control():
    layers = list(range(20))
    markdown = feas_render.render_level1(fake_level1(layers))
    section = markdown.split("## Layer error and cosine, 25% removed")[1].split(
        "## Layer error and cosine, 50% removed"
    )[0]
    lines = {line.split(":")[0].lstrip("- "): line for line in section.splitlines() if line.startswith("- ")}
    assert set(lines) == set(feas_defs.SOUP_ARMS)
    n = len(layers)
    assert lines["S1-avg"] == (
        f"- S1-avg: lower than P-REAP in {beats(layers, 25, 'S1-avg', 'P-REAP')} of {n} layers; "
        f"lower than S1-rep in {beats(layers, 25, 'S1-avg', 'S1-rep')} of {n} layers."
    )
    assert lines["B-soup4"] == (
        f"- B-soup4: lower than P-REAP in {beats(layers, 25, 'B-soup4', 'P-REAP')} of {n} layers; "
        f"lower than B-rep4 in {beats(layers, 25, 'B-soup4', 'B-rep4')} of {n} layers; "
        f"lower than B-const in {beats(layers, 25, 'B-soup4', 'B-const')} of {n} layers."
    )
    assert lines["S4-align"] == (
        f"- S4-align: lower than P-REAP in {beats(layers, 25, 'S4-align', 'P-REAP')} of {n} layers; "
        f"lower than S4-rep in {beats(layers, 25, 'S4-align', 'S4-rep')} of {n} layers."
    )
    # the expected counts are not trivial: the fake errors were chosen so that they differ from arm to arm
    assert beats(layers, 25, "S1-avg", "P-REAP") == 10 and beats(layers, 25, "S1-avg", "S1-rep") == 5
    assert beats(layers, 25, "S4-align", "P-REAP") == 5 and beats(layers, 25, "B-soup1", "B-const") == 13


def test_a_tie_in_error_is_not_counted_as_lower():
    data = fake_level1(list(range(4)))
    for layer in data["layers"].values():
        layer["rates"]["25"]["arms"]["S4-avg"]["error"] = layer["rates"]["25"]["arms"]["S4-rep"]["error"]
    markdown = feas_render.render_level1(data)
    assert "- S4-avg: lower than P-REAP in 0 of 4 layers; lower than S4-rep in 0 of 4 layers." in markdown


def test_the_level_1_summary_defines_every_statistic_states_the_reading_rule_and_the_caveat():
    markdown = feas_render.render_level1(fake_level1(list(range(3))))
    for sentence in feas_defs.LEVEL1_DEFINITIONS.values():
        assert sentence in markdown
    for name, sentence in feas_defs.ARM_DEFINITIONS.items():
        assert f"- **{name}**: {sentence}" in markdown
    assert feas_defs.READING_RULE in markdown and feas_defs.CAVEAT in markdown
    assert markdown.startswith("# Feasibility look, Level 1")
    assert "supports no claim" in markdown and "abc123" in markdown
    assert "Rates: 25% and 50% removed, REAP kept set." in markdown
    assert "Arms (N is the number of experts left, 192 at 25% removed, 128 at 50% removed):" in markdown
    assert "encouraging" in markdown and "discouraging" in markdown
    assert "No label (encouraging or discouraging) is applied" in markdown  # A0.17 gives no rule for counts
    rows = table_rows(markdown, "## Layer error and cosine, 25% removed")
    assert [r[0] for r in rows[1:]] == ["all 3 layers"]


def test_the_routing_table_gives_the_probe_shares_by_layer_group_and_the_calibration_shares_overall():
    layers = list(range(20))
    markdown = feas_render.render_level1(fake_level1(layers))
    rows = table_rows(markdown, "## Routing to the removed experts")
    assert rows[0] == ["layers", "25%: gate mass", "25%: selections", "50%: gate mass", "50%: selections"]
    by_label = {r[0]: r for r in rows[1:]}
    assert by_label["first 8 (layers 0 to 7)"][1] == f"{np.mean([0.10 + layer / 100 for layer in layers[:8]]):.3f}"
    assert by_label["all 20 layers"][4] == f"{np.mean([0.20 + layer / 100 for layer in layers]):.3f}"
    cal_gate = np.mean([0.30 + layer / 100 for layer in layers])
    assert f"gate mass {cal_gate:.3f}" in markdown


def test_the_pair_table_gives_the_distribution_over_pairs_averaged_over_layers_and_skips_missing_values():
    layers = list(range(20))
    markdown = feas_render.render_level1(fake_level1(layers))
    rows = table_rows(markdown, "## Expert-output cosines on the probe")
    assert rows[0] == ["pairs", "q05", "q25", "q50", "q75", "q95", "mean"]
    by_name = {r[0]: r for r in rows[1:]}
    assert len(by_name) == 11
    center = np.mean([0.05 + layer / 1000 for layer in layers])
    assert by_name["all pairs of the layer"][3] == f"{center:.3f}"
    assert by_name["all pairs of the layer"][1] == f"{center - 0.2:.3f}"
    assert by_name["25%: within S4-avg groups"][3] == f"{np.mean([0.50 + layer / 1000 for layer in layers]):.3f}"
    across = np.mean([0.20 + layer / 1000 for layer in layers if layer])  # layer 0 has no across pair
    assert by_name["25%: across S4-avg groups"][3] == f"{across:.3f}"


def test_the_r1_and_entropy_section_gives_pooled_spearman_per_layer_values_and_the_entropy_guideline_count():
    layers = list(range(20))
    markdown = feas_render.render_level1(fake_level1(layers))
    assert "Pooled over 5,120 experts of 20 layers: Spearman 0.988" in markdown
    assert "Amazon" in markdown and "0.988" in markdown
    rows = table_rows(markdown, "## R1 (a) and routing entropy")
    assert rows[0] == ["layers", "Spearman (per layer)", "experts selected at least once", "entropy ratio"]
    by_label = {r[0]: r for r in rows[1:]}
    assert by_label["all 20 layers"][1] == f"{np.mean([0.90 + layer / 1000 for layer in layers]):.3f}"
    assert by_label["all 20 layers"][2] == f"{np.mean([250 - layer for layer in layers]):.1f}"
    assert by_label["all 20 layers"][3] == f"{np.mean([0.80 + layer / 200 for layer in layers]):.3f}"
    above = sum(0.80 + layer / 200 > 0.85 for layer in layers)
    assert f"{above} of 20 layers have an entropy ratio above 0.85" in markdown


def test_a_layer_whose_spearman_is_undefined_is_left_out_of_the_mean_and_counted():
    data = fake_level1(list(range(4)))
    data["layers"]["2"]["r1"]["spearman"] = None
    markdown = feas_render.render_level1(data)
    rows = table_rows(markdown, "## R1 (a) and routing entropy")
    assert {r[0]: r for r in rows[1:]}["all 4 layers"][1] == f"{np.mean([0.9, 0.901, 0.903]):.3f}"
    assert "Spearman undefined (a constant vector) in 1 layers" in markdown


# ---- Level 1: the run (calibration pass, per-layer analysis, files) -----------------------------------------------


L1_E = 16
L1_FILES = ("level1.json", "level1.md")
L1_CALIBRATION = ("completions.D1.jsonl", "hope.D1.h5", "layer_stats.D1.safetensors", "constants.D1.safetensors",
                  "probe.D1.safetensors", "meta.D1.json")  # fmt: skip


def test_the_first_prompts_of_each_source_are_chosen_in_item_file_order(tmp_path):
    items = item_file(tmp_path / "items")
    assert feasibility.select_calibration_ids(items, 1, 2) == [
        ("code", 5), ("code", 0), ("math", 11), ("math", 2), ("general", 3), ("general", 0),
    ]  # fmt: skip
    assert len(feasibility.select_calibration_ids(items, 1, 3)) == 9


def test_asking_for_more_prompts_than_a_source_holds_or_for_none_is_refused(tmp_path):
    items = item_file(tmp_path / "items")
    with pytest.raises(FeasibilityError, match=r"calibration\.D1\.json.*source code has 3 items, 4 asked"):
        feasibility.select_calibration_ids(items, 1, 4)
    with pytest.raises(FeasibilityError, match="at least 1"):
        feasibility.select_calibration_ids(items, 1, 0)
    with pytest.raises(FeasibilityError, match=r"calibration\.D2\.json not found"):
        feasibility.select_calibration_ids(items, 2, 2)


@pytest.fixture(scope="module")
def level1_inputs(tmp_path_factory):
    """A tiny 4-bit MLX model (16 experts, top-2, quantizable) and the vendor-like folder it was converted from."""
    pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    from expert_soup.mlx_side import RECIPE_4BIT, convert_checkpoint

    root = tmp_path_factory.mktemp("level1")
    model = make_tiny_model(seed=0, num_experts=L1_E, quantizable=True)
    save_checkpoint(model, root / "vendor", original_format=False)  # stacked tensors, flat names: the vendor layout
    convert_checkpoint(root / "vendor", root / "mlx4", RECIPE_4BIT)
    item_file(root / "items")
    return root


def level1_config(root: Path, out: Path, **kw) -> Level1Config:
    settings = {"max_new_tokens": 24, "per_source": 2, "probe_size": 16, "items_dir": root / "items"}
    return Level1Config(mlx_model=root / "mlx4", vendor=root / "vendor", out=out, **(settings | kw))


def run_level1(root: Path, out: Path, **kw):
    return feasibility.run_level1(level1_config(root, out, **kw), source=FakeSource(), tokenizer=FakeTokenizer())


@pytest.mark.mlx
def test_level_1_runs_end_to_end_and_each_layer_record_is_the_analysis_of_the_files_it_was_made_from(
    level1_inputs, tmp_path, capsys
):
    from expert_soup.calibrate import CalibrationFolder

    out = tmp_path / "out"
    outcome = run_level1(level1_inputs, out)
    assert outcome.complete and (outcome.prompts_done, outcome.prompts_total) == (6, 6)
    assert (outcome.layers_done, outcome.layers_total) == (2, 2)
    for name in L1_CALIBRATION:
        assert (out / "calibration" / name).is_file(), name
    lines = (out / "calibration" / "completions.D1.jsonl").read_text().splitlines()
    assert [(json.loads(line)["source"], json.loads(line)["id"]) for line in lines] == [
        ("code", 5), ("code", 0), ("math", 11), ("math", 2), ("general", 3), ("general", 0),
    ]  # fmt: skip
    data = json.loads((out / "level1.json").read_text())
    assert data["format"] == feas_state.FORMAT and data["level"] == 1
    assert sorted(data["layers"], key=int) == ["0", "1"]
    meta = data["meta"]
    assert meta["settings"] == {"draw": 1, "per_source": 2, "max_new_tokens": 24, "probe_size": 16, "rates": [25, 50]}
    cal = json.loads((out / "calibration" / "meta.D1.json").read_text())
    assert cal["prompts"]["prompt_tokens"] != cal["completions"]["generated_tokens"]  # the two counts can be told apart
    assert meta["calibration"] == {
        "prompts": 6,
        "by_source": {"code": 2, "math": 2, "general": 2},
        "prompt_tokens": cal["prompts"]["prompt_tokens"],
        "generated_tokens": cal["completions"]["generated_tokens"],
        "stopped_by_limit": cal["completions"]["stopped_by_limit"],
        "stopped_by_eos": cal["completions"]["stopped_by_eos"],
        "empty": cal["completions"]["empty"],
        "ties": {k: cal["ties"][k] for k in ("k", "examined", "count")},
        "meta_sha256": feas_reader.sha256_file(out / "calibration" / "meta.D1.json"),
        "files": cal["files"],
    }
    assert meta["controls"] == {k: list(v) for k, v in feas_defs.CONTROLS.items()}
    assert {"ties", "stopped_by_limit", "prompt_tokens"} <= set(meta["calibration"])
    for key in ("commit", "dirty", "software", "identity", "script", "deviations", "choices"):
        assert key in meta
    assert "first 2 prompts of each source" in " ".join(meta["deviations"])
    folder = CalibrationFolder(out / "calibration", 1)
    reader = VendorReader(level1_inputs / "vendor")
    for layer in (0, 1):
        want = feas_level1.analyze_layer1(
            reader.moe_weights(layer),
            folder.layer_stats(layer),
            folder.probe(layer),
            folder.constants(layer),
            layer=layer,
        )
        got = data["layers"][str(layer)]
        assert got["rates"] == json.loads(json.dumps(want["rates"]))
        assert got["tokens"]["probe"] == 16 and got["tokens"]["calibration"] == folder.layer_stats(layer).total_tokens
        assert "f_diag" not in got["r1"]  # kept in the layer files only; the pooled value is in `pooled`
    assert data["pooled"]["n_points"] == 2 * L1_E
    assert (out / "level1.md").read_text().startswith("# Feasibility look, Level 1")
    printed = capsys.readouterr().out
    assert "level 1, layer 1" in printed and "resident memory now" in printed
    assert feasibility.main(["render", str(out / "level1.json")]) == 0
    assert capsys.readouterr().out == (out / "level1.md").read_text()  # the file and a later render agree


@pytest.mark.mlx
def test_level_1_twice_gives_the_same_bytes(level1_inputs, tmp_path):
    run_level1(level1_inputs, tmp_path / "a")
    run_level1(level1_inputs, tmp_path / "b")
    assert read_bytes(tmp_path / "a", *L1_FILES) == read_bytes(tmp_path / "b", *L1_FILES)
    assert read_bytes(tmp_path / "a" / "calibration", *L1_CALIBRATION) == read_bytes(
        tmp_path / "b" / "calibration", *L1_CALIBRATION
    )


@pytest.mark.mlx
def test_level_1_stopped_in_the_calibration_then_in_the_analysis_and_continued_gives_the_uninterrupted_bytes(
    level1_inputs, tmp_path, monkeypatch
):
    run_level1(level1_inputs, tmp_path / "straight")
    out = tmp_path / "resumed"
    first = run_level1(level1_inputs, out, stop_after_prompts=2)
    assert not first.complete and (first.prompts_done, first.layers_done) == (2, 0)
    assert not (out / "level1").exists()  # the analysis waits for the whole calibration
    second = run_level1(level1_inputs, out, stop_after_layers=1)
    assert not second.complete and (second.prompts_done, second.layers_done) == (6, 1)
    calls: list[int] = []
    real = feas_level1.analyze_layer1
    monkeypatch.setattr(
        feas_level1, "analyze_layer1", lambda *a, layer, **k: calls.append(layer) or real(*a, layer=layer, **k)
    )
    third = run_level1(level1_inputs, out)
    assert third.complete and calls == [1]  # layer 0 was not analyzed again
    assert read_bytes(out, *L1_FILES) == read_bytes(tmp_path / "straight", *L1_FILES)
    assert read_bytes(out / "calibration", *L1_CALIBRATION) == read_bytes(
        tmp_path / "straight" / "calibration", *L1_CALIBRATION
    )


@pytest.mark.mlx
def test_a_second_run_with_other_settings_or_another_model_is_refused_and_the_message_names_the_file(
    level1_inputs, tmp_path
):
    out = tmp_path / "out"
    run_level1(level1_inputs, out, stop_after_prompts=2)
    with pytest.raises(FeasibilityError, match=r"level1\.run\.json.*max_new_tokens = 24, this run has 8"):
        run_level1(level1_inputs, out, max_new_tokens=8)
    with pytest.raises(FeasibilityError, match=r"level1\.run\.json.*per_source = 2, this run has 3"):
        run_level1(level1_inputs, out, per_source=3)
    config = json.loads((level1_inputs / "vendor" / "config.json").read_text())
    copy = tmp_path / "other_vendor"
    shutil.copytree(level1_inputs / "vendor", copy)
    (copy / "config.json").write_text(json.dumps({**config, "extra": 1}))
    with pytest.raises(FeasibilityError, match=r"level1\.run\.json.*other inputs"):
        feasibility.run_level1(
            Level1Config(level1_inputs / "mlx4", copy, out, 24, 2, probe_size=16, items_dir=level1_inputs / "items"),
            source=FakeSource(), tokenizer=FakeTokenizer(),
        )  # fmt: skip


@pytest.mark.mlx
def test_a_layer_file_that_does_not_match_the_calibration_files_is_refused(level1_inputs, tmp_path):
    out = tmp_path / "out"
    run_level1(level1_inputs, out, stop_after_layers=1)
    meta_path = out / "calibration" / "meta.D1.json"
    meta = json.loads(meta_path.read_text())
    meta["files"]["completions.D1.jsonl"] = "0" * 64  # the file is not the one the run recorded
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(FeasibilityError, match=r"completions\.D1\.jsonl was changed"):
        run_level1(level1_inputs, out)


@pytest.mark.mlx
def test_another_item_file_or_another_model_folder_is_refused_on_a_second_call(level1_inputs, tmp_path):
    out = tmp_path / "out"
    run_level1(level1_inputs, out, stop_after_prompts=2)
    items = tmp_path / "items"
    shutil.copytree(level1_inputs / "items", items)
    content = json.loads((items / "calibration.D1.json").read_text())
    content["seed"] += 1
    (items / "calibration.D1.json").write_text(json.dumps(content))
    with pytest.raises(FeasibilityError, match=r"level1\.run\.json.*other inputs"):
        run_level1(level1_inputs, out, items_dir=items)
    model = tmp_path / "mlx4"
    shutil.copytree(level1_inputs / "mlx4", model)
    config = json.loads((model / "config.json").read_text())
    (model / "config.json").write_text(json.dumps({**config, "extra": 1}))
    with pytest.raises(FeasibilityError, match=r"level1\.run\.json.*other inputs"):
        feasibility.run_level1(
            Level1Config(model, level1_inputs / "vendor", out, 24, 2, probe_size=16, items_dir=level1_inputs / "items"),
            source=FakeSource(),
            tokenizer=FakeTokenizer(),
        )


@pytest.mark.mlx
def test_layer_files_made_from_another_calibration_run_are_refused_and_named(level1_inputs, tmp_path):
    out = tmp_path / "out"
    run_level1(level1_inputs, out, stop_after_layers=1)
    meta_path = out / "calibration" / "meta.D1.json"
    meta = json.loads(meta_path.read_text())
    meta["note"] = "a different run of the calibration"  # the files stay valid, the run record is not the same
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(FeasibilityError, match=r"layer_000\.json: made with other inputs"):
        run_level1(level1_inputs, out)


@pytest.mark.mlx
def test_level_1_reads_the_seven_tensors_of_each_moe_layer_by_slices_and_nothing_else(
    level1_inputs, tmp_path, monkeypatch
):
    spy = DataReadSpy(monkeypatch)
    run_level1(level1_inputs, tmp_path / "out")
    reader = VendorReader(level1_inputs / "vendor")
    assert spy.names == {name for layer in reader.layers for name in reader.names(layer).values()}
    assert spy.methods == {"slice"}


@pytest.mark.mlx
def test_vendor_moe_layers_that_differ_from_those_of_the_model_are_refused(level1_inputs, tmp_path):
    other = tmp_path / "vendor"
    write_vendor(other, prefix="model.", nested_config=False, shards=1)  # MoE layers 0, 1 and 3
    with pytest.raises(FeasibilityError, match=r"MoE layers \(0, 1, 3\).*\(0, 1\)"):
        feasibility.run_level1(
            Level1Config(level1_inputs / "mlx4", other, tmp_path / "out", 24, 2, probe_size=16,
                         items_dir=level1_inputs / "items"),
            source=FakeSource(), tokenizer=FakeTokenizer(),
        )  # fmt: skip


@pytest.mark.mlx
def test_the_command_line_of_level_1_reports_a_missing_item_file_with_exit_code_2(level1_inputs, tmp_path, capsys):
    argv = ["level1", "--mlx-model", str(level1_inputs / "mlx4"), "--vendor", str(level1_inputs / "vendor"),
            "--out", str(tmp_path / "out"), "--max-new-tokens", "8", "--items", str(tmp_path / "no_items")]  # fmt: skip
    assert feasibility.main(argv) == 2
    assert "calibration.D1.json" in capsys.readouterr().err


def test_the_command_line_parses_level_1_with_the_defaults_of_a0_17_and_requires_the_token_limit():
    args = feasibility.build_parser().parse_args(
        ["level1", "--mlx-model", "m", "--vendor", "v", "--max-new-tokens", "256"]
    )
    assert (args.per_source, args.draw, args.probe_size, args.max_new_tokens) == (32, 1, 2048, 256)
    with pytest.raises(SystemExit):
        feasibility.build_parser().parse_args(["level1", "--mlx-model", "m", "--vendor", "v"])


def test_the_render_command_prints_the_summary_of_a_result_file(tmp_path, capsys):
    path = tmp_path / "level0.json"
    path.write_text(feas_state.canonical_json(fake_level0(list(range(3)))))
    assert feasibility.main(["render", str(path)]) == 0
    assert capsys.readouterr().out == feas_render.render_level0(fake_level0(list(range(3))))
    path1 = tmp_path / "level1.json"
    path1.write_text(feas_state.canonical_json(fake_level1(list(range(3)))))
    assert feasibility.main(["render", str(path1)]) == 0
    assert capsys.readouterr().out == feas_render.render_level1(fake_level1(list(range(3))))
    (tmp_path / "bad.json").write_text(json.dumps({"level": 7}))
    assert feasibility.main(["render", str(tmp_path / "bad.json")]) == 2
    assert "bad.json" in capsys.readouterr().err


# ---- the docstring and the summaries say the same thing -----------------------------------------------------------


def squash(text: str) -> str:
    return " ".join(text.split())


def test_the_module_docstring_holds_every_definition_and_arm_sentence_word_for_word():
    doc = squash(feasibility.__doc__)
    for sentence in [*feas_defs.LEVEL0_DEFINITIONS.values(), *feas_defs.LEVEL1_DEFINITIONS.values()]:
        assert squash(sentence) in doc, sentence[:60]
    for name, sentence in feas_defs.ARM_DEFINITIONS.items():
        assert squash(f"{name}: {sentence}.") in doc, name
    assert squash(feas_defs.READING_RULE) in doc and squash(feas_defs.CAVEAT) in doc


def test_the_docstring_gives_the_two_command_lines_and_the_estimates():
    doc = feasibility.__doc__
    assert "python -m expert_soup.feasibility level0 --vendor" in doc
    assert "python -m expert_soup.feasibility level1 --mlx-model" in doc and "--max-new-tokens 256" in doc
    assert "Estimates." in doc and "peak 7.3 GiB" in doc and "Choices the protocol does not fix" in doc


def test_every_definition_is_one_sentence():
    for sentence in [*feas_defs.LEVEL0_DEFINITIONS.values(), *feas_defs.LEVEL1_DEFINITIONS.values()]:
        assert sentence.endswith(".") and sentence.count(". ") == 0, sentence[:60]


def test_stacked_experts_under_two_prefixes_are_refused(tmp_path):
    folder = tmp_path / "v"
    folder.mkdir()
    tensors = {
        f"{prefix}layers.0.mlp.{name}": t
        for prefix in ("model.", "model.language_model.")
        for name, t in make_layer_tensors(0).items()
    }
    save_file(tensors, folder / "model.safetensors", metadata={"format": "pt"})
    (folder / "config.json").write_text(
        json.dumps({"num_experts": E, "num_experts_per_tok": TOP_K, "hidden_act": "silu", "hidden_size": H})
    )
    with pytest.raises(FeasReaderError, match=r"several prefixes \['model\.', 'model\.language_model\.'\]"):
        VendorReader(folder)


# ---- files: canonical JSON, result files, layer store ---------------------------------------------------------------


def test_canonical_json_sorts_keys_indents_ends_with_a_newline_and_refuses_nan():
    assert feas_state.canonical_json({"b": 1, "a": [1, 2]}) == '{\n  "a": [\n    1,\n    2\n  ],\n  "b": 1\n}\n'
    with pytest.raises(ValueError, match="Out of range float values"):
        feas_state.canonical_json({"x": float("nan")})


def test_a_result_is_written_once_and_an_identical_second_write_is_a_no_op(tmp_path):
    path = tmp_path / "sub" / "result.json"
    feas_state.write_result(path, "a\n")
    mtime = path.stat().st_mtime_ns
    feas_state.write_result(path, "a\n")
    assert path.read_text() == "a\n" and path.stat().st_mtime_ns == mtime
    with pytest.raises(FeasibilityError, match=r"result\.json exists and differs"):
        feas_state.write_result(path, "b\n")
    assert path.read_text() == "a\n"


def test_the_layer_store_round_trips_a_record_and_lists_the_finished_layers(tmp_path):
    inputs = {"settings": {"k": 1}, "identity": {"folder": "x"}}
    store = feas_state.LayerStore(tmp_path / "layers", inputs)
    assert store.done() == []
    store.save(7, {"a": [1.5, 2.5]})
    store.save(2, {"a": [3.5]})
    assert store.done() == [2, 7]
    assert store.load(7) == {"a": [1.5, 2.5]}
    assert store.path(7).name == "layer_007.json"


@pytest.mark.parametrize(
    "content",
    [
        "{}",
        "[]",
        "5",
        "null",
        "not json",
        '{"inputs": {"settings": {}, "identity": {}}}',
        '{"inputs": {"settings": {}, "identity": {}}, "layer": 1}',
        '{"layer": 1, "record": {}}',
        '{"inputs": {"settings": {}, "identity": {}}, "record": {}}',
    ],
)
def test_a_file_in_the_layer_folder_that_is_not_a_layer_file_is_refused_and_named(tmp_path, content):
    store = feas_state.LayerStore(tmp_path, {"settings": {}, "identity": {}})
    (tmp_path / "layer_001.json").write_text(content)
    with pytest.raises(FeasibilityError, match=r"layer_001\.json is not a layer file"):
        store.done()


def test_a_layer_file_whose_name_and_layer_differ_is_refused(tmp_path):
    store = feas_state.LayerStore(tmp_path, {"settings": {}, "identity": {}})
    store.save(5, {"a": 1})
    store.path(5).rename(store.path(6))
    with pytest.raises(FeasibilityError, match=r"layer_006\.json holds layer 5"):
        store.done()


def test_the_layer_store_refuses_a_file_made_with_other_settings_and_says_which(tmp_path):
    store = feas_state.LayerStore(tmp_path, {"settings": {"a": 1, "b": 2}, "identity": {"f": 1}})
    store.save(0, {})
    with pytest.raises(FeasibilityError, match=r"layer_000\.json: made with b = 2, this run has 3"):
        feas_state.LayerStore(tmp_path, {"settings": {"a": 1, "b": 3}, "identity": {"f": 1}}).done()
    with pytest.raises(FeasibilityError, match=r"layer_000\.json: made with other inputs"):
        feas_state.LayerStore(tmp_path, {"settings": {"a": 1, "b": 2}, "identity": {"f": 2}}).done()


def test_the_provenance_of_a_result_names_the_commit_the_sources_and_the_software():
    git = feas_state.git_state()
    assert set(git) == {"commit", "dirty"}
    assert git["commit"] is None or len(git["commit"]) == 40
    hashes = feas_state.script_hashes()
    assert "expert_soup/feasibility.py" in hashes and "expert_soup/feas_level1.py" in hashes
    assert all(len(h) == 64 for h in hashes.values())
    assert set(feas_state.software_versions(("torch", "numpy"))) == {"torch", "numpy"}
    assert feas_state.git_state(Path("/nonexistent-folder-for-git")) == {"commit": None, "dirty": None}


def test_the_next_prompts_of_each_source_are_chosen_when_the_first_ones_are_skipped(tmp_path):
    """A0.32: a second calibration draw takes the next unused prompts of the sources of the first."""
    items = item_file(tmp_path / "items")
    assert feasibility.select_calibration_ids(items, 1, 1, skip=1) == [("code", 0), ("math", 2), ("general", 0)]
    assert feasibility.select_calibration_ids(items, 1, 2, skip=1) == [
        ("code", 0), ("code", 9), ("math", 2), ("math", 7), ("general", 0), ("general", 8),
    ]  # fmt: skip
    first = set(feasibility.select_calibration_ids(items, 1, 1))
    assert not first & set(feasibility.select_calibration_ids(items, 1, 2, skip=1))


def test_skipping_past_the_end_of_a_source_or_by_a_negative_number_is_refused(tmp_path):
    items = item_file(tmp_path / "items")
    with pytest.raises(FeasibilityError, match=r"source code has 3 items, 3 asked after 1 skipped"):
        feasibility.select_calibration_ids(items, 1, 3, skip=1)
    with pytest.raises(FeasibilityError, match="skip must not be negative"):
        feasibility.select_calibration_ids(items, 1, 1, skip=-1)
