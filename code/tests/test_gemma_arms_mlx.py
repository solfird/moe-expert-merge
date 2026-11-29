"""The Gemma 4 arms of A0.32 on the tiny Gemma snapshot: the slow reference of each arm against an assembled layer and
by hand, the MLX modules against the slow reference, the parity check, the run of the harness."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from models_fixtures import *  # noqa: F403
from models_fixtures import KINDS  # noqa: F401

pytestmark = pytest.mark.mlx
pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup import gemma_arms as ga  # noqa: E402
from expert_soup.build import LayerInputs  # noqa: E402
from expert_soup.models import get_adapter  # noqa: E402
from expert_soup.models.base import gelu_tanh  # noqa: E402
from expert_soup.select import plan_layer  # noqa: E402
from expert_soup.stats import probe_similarity_from_outputs  # noqa: E402

TARGET = 8  # of the 16 experts of the tiny model: 50% removed
ARMS = ("P-REAP", "B-zero", "B-soup1", "B-soup4-align", "S1-avg", "S1-rep", "S1-zero")


@pytest.fixture(scope="module")
def kind():
    return "gemma4"


@pytest.fixture(scope="module")
def adapter(folder):
    return get_adapter("gemma4", folder)


@pytest.fixture(scope="module")
def lw(adapter):
    return adapter.layer(adapter.layers[1])


def hidden_states(adapter, tokens: int = 24, seed: int = 3) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(tokens, adapter.hidden_size, generator=g) * 2


def layer_arm(adapter, lw, arm: str, target: int = TARGET, seed: int = 7) -> ga.LayerArm:
    """The layer of `arm` on the tiny layer: counts and REAP scores are random, the groups come from the similarity of
    the expert outputs on random hidden states."""
    g = torch.Generator().manual_seed(seed)
    e = lw.num_experts
    counts = torch.randint(1, 50, (e,), generator=g)
    reap = torch.rand(e, generator=g)
    x = adapter.expert_input(hidden_states(adapter, 32, seed), lw)
    similarity = probe_similarity_from_outputs(lambda c: adapter.expert_outputs(c, lw), x, e, 16)
    plan = plan_layer(arm, lw.layer, e, target, counts=counts, reap=reap, similarity=similarity)
    inputs = LayerInputs(counts=counts, reap=reap, probe=x, constants=None)
    return ga.build_layer_arm(plan, ga.gemma_weights(adapter, lw), inputs, lw.extras["per_expert_scale"].float())


def assembled(lw, la: ga.LayerArm):
    """The layer of a stock arm as a model of its own: the kept experts, then the new experts, with their rows and
    scales. `ids[s]` is the id of slot s in the index space of the arm (E + k for a new expert)."""
    kept = [e for e in range(la.experts) if e not in set(la.removed)]
    ids = list(kept)
    gate, up, down = (lw.experts[n][kept] for n in ("gate_proj", "up_proj", "down_proj"))
    router, scale = lw.router[kept], lw.extras["per_expert_scale"][kept].float()
    if la.extras:
        width = la.extra_down.shape[2]
        gate = torch.cat([gate, la.extra_gate_up[:, :width].float()])
        up = torch.cat([up, la.extra_gate_up[:, width:].float()])
        down = torch.cat([down, la.extra_down.float()])
        router = torch.cat([router, la.new_rows.float()])
        scale = torch.cat([scale, la.new_scale.float()])
        ids += [la.experts + k for k in range(la.extras)]
    small = dataclasses.replace(
        lw, router=router, experts={"gate_proj": gate, "up_proj": up, "down_proj": down},
        extras={**lw.extras, "per_expert_scale": scale},
    )  # fmt: skip
    return small, torch.tensor(ids)


@pytest.mark.parametrize("arm", ["P-REAP", "S1-avg", "S1-rep", "S1-zero"])
def test_a_stock_arm_is_the_layer_of_the_assembled_model(adapter, lw, arm):
    la = layer_arm(adapter, lw, arm)
    h = hidden_states(adapter)
    got = ga.arm_reference(adapter, lw, la, ga.STOCK, h)
    small, ids = assembled(lw, la)
    want = adapter.reference(h, small)
    assert torch.equal(got.index, ids[want.index])
    for name in ("gates", "routed", "shared", "output"):
        torch.testing.assert_close(getattr(got, name), getattr(want, name), rtol=0, atol=0)
    assert got.scores.shape == (h.shape[0], la.experts + la.extras)
    assert bool(torch.isinf(got.scores[:, list(la.removed)]).all()) and bool(
        (got.scores[:, list(la.removed)] < 0).all()
    )


def test_a_soup_row_can_be_selected_by_the_stock_reference(adapter, lw):
    la = layer_arm(adapter, lw, "S1-avg")
    big = dataclasses.replace(la, new_rows=la.new_rows * 0 + 50.0 * torch.sign(lw.router.mean(dim=0)))
    h = hidden_states(adapter)
    got = ga.arm_reference(adapter, lw, big, ga.STOCK, h)
    assert bool((got.index == la.experts).any()), "the soup slot never appeared in the top-k"


def test_b_zero_drops_the_slots_of_removed_experts_and_keeps_the_original_gates(adapter, lw):
    la = layer_arm(adapter, lw, "B-zero")
    h = hidden_states(adapter)
    got = ga.arm_reference(adapter, lw, la, ga.REDIRECT, h)
    full = adapter.reference(h, lw)
    assert torch.equal(got.index, full.index)
    torch.testing.assert_close(got.gates, full.gates, rtol=0, atol=0)
    kept = torch.tensor([[int(e) not in set(la.removed) for e in row] for row in full.index])
    want = (full.gates[..., None] * kept[..., None] * full.expert_outputs).sum(dim=1)
    torch.testing.assert_close(got.routed, want, rtol=0, atol=1e-6)
    assert bool((~kept).any()), "no removed expert was selected: the test says nothing"


@pytest.mark.parametrize("arm", ["B-soup1", "B-soup4-align"])
def test_a_soup_answers_its_group_with_the_sum_of_the_gates(adapter, lw, arm):
    la = layer_arm(adapter, lw, arm)
    h = hidden_states(adapter)
    got = ga.arm_reference(adapter, lw, la, ga.REDIRECT, h)
    full = adapter.reference(h, lw)
    x2 = adapter.expert_input(h, lw)
    width = la.extra_down.shape[2]
    want = torch.zeros_like(got.routed)
    for t in range(h.shape[0]):
        for s in range(full.index.shape[1]):
            e = int(full.index[t, s])
            if e not in set(la.removed):
                want[t] += full.gates[t, s] * full.expert_outputs[t, s]
        for k, group in enumerate(la.groups):
            total = sum(float(full.gates[t, s]) for s in range(full.index.shape[1]) if int(full.index[t, s]) in group)
            if total:
                gu, dn = la.extra_gate_up[k].float(), la.extra_down[k].float()
                soup = dn @ (gelu_tanh(gu[:width] @ x2[t]) * (gu[width:] @ x2[t]))
                want[t] += total * soup
    torch.testing.assert_close(got.routed, want, rtol=0, atol=1e-5)
    assert torch.equal(got.index, full.index)
    torch.testing.assert_close(got.shared, full.shared, rtol=0, atol=0)


def test_the_output_of_an_arm_adds_the_dense_branch_and_the_normalized_routed_sum(adapter, lw):
    from expert_soup.models.base import rms_norm

    la = layer_arm(adapter, lw, "B-soup1")
    h = hidden_states(adapter)
    got = ga.arm_reference(adapter, lw, la, ga.REDIRECT, h)
    expected = got.shared + rms_norm(got.routed, lw.extras["post_ff2"], adapter.eps)
    torch.testing.assert_close(got.output, expected, rtol=0, atol=1e-6)


def test_a_redirect_arm_refuses_a_stock_mode_and_the_reverse(adapter, lw):
    h = hidden_states(adapter, 2)
    with pytest.raises(ga.ArmError, match="mode"):
        ga.arm_reference(adapter, lw, layer_arm(adapter, lw, "B-zero"), "sideways", h)
    with pytest.raises(ga.ArmError, match="router row"):
        ga.arm_reference(adapter, lw, layer_arm(adapter, lw, "B-soup1"), ga.STOCK, h)


# ---- the MLX modules ---------------------------------------------------------------------------------------------

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from expert_soup import mlx_gemma_arms as mga  # noqa: E402


def run_module(module, h: torch.Tensor) -> dict[str, np.ndarray]:
    out = module(mx.array(h.numpy()))
    return {k: np.array(v.astype(mx.float32)) for k, v in out.items()}


def sorted_by_expert(index: np.ndarray, gates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(index, axis=-1)
    return np.take_along_axis(index, order, -1), np.take_along_axis(gates, order, -1)


def nothing_removed(la: ga.LayerArm) -> ga.LayerArm:
    return ga.LayerArm(la.layer, la.experts, ())


@pytest.mark.parametrize("mode", [ga.STOCK, ga.REDIRECT])
def test_an_arm_that_removes_nothing_is_the_model_to_the_bit(adapter, lw, mode):
    h = hidden_states(adapter)
    full = run_module(adapter.mlx_module(lw), h)
    arm = adapter.mlx_module(
        lw, wrap=mga.wrap_arm(nothing_removed(layer_arm(adapter, lw, "B-zero")), mode, quantize=False)
    )
    got = run_module(arm, h)
    for name in ("index", "gates", "routed", "shared", "output"):
        assert np.array_equal(got[name], full[name]), name


def test_the_default_module_of_the_adapter_is_unchanged_by_an_identity_wrap(adapter, lw):
    h = hidden_states(adapter)
    a = run_module(adapter.mlx_module(lw), h)
    b = run_module(adapter.mlx_module(lw, wrap=lambda router, experts: (router, experts)), h)
    for name in a:
        assert np.array_equal(a[name], b[name]), name


def test_a_stock_arm_never_selects_a_removed_expert(adapter, lw):
    la = layer_arm(adapter, lw, "P-REAP")
    got = run_module(
        adapter.mlx_module(lw, wrap=mga.wrap_arm(la, ga.STOCK, quantize=False)), hidden_states(adapter, 64)
    )
    assert not set(np.unique(got["index"]).tolist()) & set(la.removed)


def test_a_stock_soup_is_selected_when_its_row_scores_high(adapter, lw):
    la = layer_arm(adapter, lw, "S1-avg")
    row = 50.0 * torch.sign(lw.router.mean(dim=0))[None]
    big = dataclasses.replace(la, new_rows=row)
    got = run_module(adapter.mlx_module(lw, wrap=mga.wrap_arm(big, ga.STOCK, quantize=False)), hidden_states(adapter))
    assert (got["index"] == la.experts).any(), "the soup slot never appeared in the top-k"
    assert got["index"].max() == la.experts  # the new expert has the id E, after the 16 originals


def test_a_redirect_arm_keeps_the_original_selection_and_gates(adapter, lw):
    la = layer_arm(adapter, lw, "B-soup4-align")
    h = hidden_states(adapter)
    full = run_module(adapter.mlx_module(lw), h)
    got = run_module(adapter.mlx_module(lw, wrap=mga.wrap_arm(la, ga.REDIRECT, quantize=False)), h)
    assert np.array_equal(got["index"], full["index"]) and np.array_equal(got["gates"], full["gates"])
    assert not np.allclose(got["routed"], full["routed"])  # removed experts are served by the soups


@pytest.mark.parametrize("arm", ARMS)
def test_the_module_of_an_arm_is_the_slow_reference_within_the_tolerance_of_a0_19(adapter, lw, arm):
    mode = ga.mode_of(arm)
    la = layer_arm(adapter, lw, arm)
    h = hidden_states(adapter)
    ref = ga.arm_reference(adapter, lw, la, mode, h)
    got = run_module(adapter.mlx_module(lw, wrap=mga.wrap_arm(la, mode, quantize=False)), h)
    ri, rg = sorted_by_expert(ref.index.numpy(), ref.gates.numpy())
    gi, gg = sorted_by_expert(got["index"].astype(np.int64), got["gates"])
    assert np.array_equal(ri, gi)
    for want, have in ((rg, gg), (ref.routed.numpy(), got["routed"]), (ref.shared.numpy(), got["shared"]),
                       (ref.output.numpy(), got["output"])):  # fmt: skip
        assert np.abs(want - have).max() <= 1e-5 * np.abs(want).max()


# ---- on a loaded model -------------------------------------------------------------------------------------------

from expert_soup.mlx_side import load_folder  # noqa: E402


@pytest.fixture(scope="module")
def qadapter(qfolder):
    return get_adapter("gemma4", qfolder)


@pytest.fixture(scope="module")
def loaded(qfolder):
    return load_folder(qfolder).model


def model_spec(qadapter, arm: str, removed_nothing: bool = False) -> ga.ArmSpec:
    layers = {}
    for n in qadapter.layers:
        la = layer_arm(qadapter, qadapter.layer(n), arm)
        layers[n] = nothing_removed(la) if removed_nothing else la
    return ga.ArmSpec(arm, 50, 1, ga.mode_of(arm), layers)


def logits_of(model) -> np.ndarray:
    out = model(mx.array([[1, 2, 3, 4, 5, 6, 7, 8]]))
    return np.array(out.astype(mx.float32))


@pytest.mark.parametrize("arm", ["B-zero", "P-REAP"])
def test_a_model_that_removes_nothing_gives_the_same_logits_to_the_bit(qadapter, loaded, arm):
    before = logits_of(loaded)
    with mga.armed(loaded, model_spec(qadapter, arm, removed_nothing=True)):
        inside = logits_of(loaded)
    assert np.array_equal(before, inside)
    assert np.array_equal(before, logits_of(loaded))


@pytest.mark.parametrize("arm", ["P-REAP", "B-soup1", "B-soup4-align", "S1-avg", "S1-rep"])
def test_an_arm_changes_the_logits_and_takes_itself_off(qadapter, loaded, arm):
    before = logits_of(loaded)
    originals = [(layer.router, layer.experts) for layer in loaded.layers]
    with mga.armed(loaded, model_spec(qadapter, arm)):
        inside = logits_of(loaded)
        assert not np.array_equal(before, inside)
        assert np.isfinite(inside).all()
    assert all(layer.router is r and layer.experts is e for layer, (r, e) in zip(loaded.layers, originals, strict=True))
    assert np.array_equal(before, logits_of(loaded))


def test_an_arm_is_taken_off_when_the_block_raises(qadapter, loaded):
    originals = [layer.experts for layer in loaded.layers]
    with pytest.raises(RuntimeError, match="boom"), mga.armed(loaded, model_spec(qadapter, "B-soup1")):
        raise RuntimeError("boom")
    assert all(layer.experts is e for layer, e in zip(loaded.layers, originals, strict=True))


def test_the_soups_and_the_new_rows_are_quantized_like_what_they_sit_beside(qadapter, loaded):
    import mlx.nn as nn

    originals = mga.install_arm(loaded, model_spec(qadapter, "S1-avg"))
    try:
        layer = loaded.layers[qadapter.layers[0]]
        like = layer.experts.switch_glu.gate_proj
        extra = layer.experts.extras[0]
        for linear in (extra.gate_proj, extra.up_proj, extra.down_proj):
            assert isinstance(linear, nn.QuantizedLinear)
            assert (linear.bits, linear.group_size) == (like.bits, like.group_size)
        assert isinstance(layer.router.new_proj, nn.QuantizedLinear)
        assert (layer.router.new_proj.bits, layer.router.new_proj.group_size) == (
            layer.router.proj.bits,
            layer.router.proj.group_size,
        )
        assert extra.gate_proj.scales.dtype == like.scales.dtype
    finally:
        mga.restore_arm(loaded, originals)


def test_a_spec_that_does_not_fit_leaves_the_model_untouched(qadapter, loaded):
    spec = model_spec(qadapter, "B-soup1")
    layers = dict(spec.layers)
    layers.pop(qadapter.layers[0])
    before = [(layer.router, layer.experts) for layer in loaded.layers]
    with pytest.raises(ga.ArmError, match="MoE layers"):
        mga.install_arm(loaded, ga.ArmSpec(spec.arm, 50, 1, spec.mode, layers))
    wrong = dict(spec.layers)
    first = wrong[qadapter.layers[0]]
    wrong[qadapter.layers[0]] = ga.LayerArm(first.layer, first.experts + 1, ())
    with pytest.raises(ga.ArmError, match="experts"):
        mga.install_arm(loaded, ga.ArmSpec(spec.arm, 50, 1, spec.mode, wrong))
    assert all(layer.router is r and layer.experts is e for layer, (r, e) in zip(loaded.layers, before, strict=True))


def test_a_mode_that_is_neither_stock_nor_redirect_is_refused():
    with pytest.raises(ga.ArmError, match="mode"):
        mga.wrap_arm(ga.LayerArm(0, 4, ()), "sideways", quantize=False)


# ---- parity (I6, A0.32) ------------------------------------------------------------------------------------------

import json  # noqa: E402
from dataclasses import replace  # noqa: E402

from expert_soup import gemma_arms_parity as gap  # noqa: E402


def write_spec(adapter, tmp_path, arm: str, rate: int = 50, name: str | None = None):
    layers = {n: layer_arm(adapter, adapter.layer(n), arm) for n in adapter.layers}
    path = tmp_path / f"{name or arm}.json"
    ga.write_arm_spec(path, arm, rate, 1, layers, plan_sha256="0" * 64, provenance={"test": True})
    return path


@pytest.fixture
def spec_of(adapter, tmp_path):
    def make(arm: str, rate: int = 50):
        return write_spec(adapter, tmp_path, arm, rate)

    return make


@pytest.mark.parametrize("arm", ARMS)
def test_parity_of_every_arm_passes_on_the_tiny_model_and_writes_its_file(spec_of, folder, calibrated, arm):
    path = spec_of(arm)
    doc = gap.run_arm_parity(path, folder, calibrated)
    assert doc["passed"], doc["summary"]
    assert gap.parity_path(path).is_file()
    assert [r["layer"] for r in doc["rows"]] == sorted({0, 1, 2})
    for row in doc["rows"]:
        assert row["within"] and row["mismatches_not_at_tie_slow"] == 0 and row["mismatches_not_at_tie_fast"] == 0
        assert set(row["max_abs_diff"]) == {"gates", "routed", "shared", "output", "fast_gates"}
    assert doc["arm"] == arm and doc["tie_rule"].startswith("A0.31")


def test_parity_is_never_written_twice(spec_of, folder, calibrated):
    path = spec_of("B-zero")
    gap.run_arm_parity(path, folder, calibrated)
    with pytest.raises(FileExistsError):
        gap.run_arm_parity(path, folder, calibrated)


def test_parity_fails_when_the_reference_routed_sum_is_wrong(spec_of, folder, calibrated, monkeypatch):
    original = ga.arm_reference

    def wrong(adapter, lw, la, mode, hidden):
        ref = original(adapter, lw, la, mode, hidden)
        return replace(ref, routed=ref.routed * 1.05)

    monkeypatch.setattr(ga, "arm_reference", wrong)
    doc = gap.run_arm_parity(spec_of("B-soup1"), folder, calibrated)
    assert not doc["passed"] and "outside the tolerance" in doc["summary"]


def test_parity_fails_when_the_reference_selects_other_experts(spec_of, folder, calibrated, monkeypatch):
    original = ga.arm_reference

    def other(adapter, lw, la, mode, hidden):
        ref = original(adapter, lw, la, mode, hidden)
        index = ref.index.clone()
        index[:, 0] = (index[:, 0] + 1) % la.experts
        return replace(ref, index=index)

    monkeypatch.setattr(ga, "arm_reference", other)
    doc = gap.run_arm_parity(spec_of("P-REAP"), folder, calibrated)
    assert not doc["passed"] and any(r["selection_mismatches_slow"] > 0 for r in doc["rows"])


def test_parity_fails_when_the_vectorized_routing_selects_other_experts(spec_of, folder, calibrated, monkeypatch):
    original = ga.arm_route

    def other(adapter, lw, la, mode, hidden):
        routing = original(adapter, lw, la, mode, hidden)
        index = routing.index.clone()
        index[:, 0] = (index[:, 0] + 1) % la.experts
        return replace(routing, index=index)

    monkeypatch.setattr(ga, "arm_route", other)
    doc = gap.run_arm_parity(spec_of("S1-avg"), folder, calibrated)
    assert not doc["passed"] and any(r["selection_mismatches_fast"] > 0 for r in doc["rows"])


def test_parity_fails_when_the_module_gates_differ_on_a_token_with_equal_sets(spec_of, folder, calibrated, monkeypatch):
    original = ga.arm_reference

    def wrong(adapter, lw, la, mode, hidden):
        ref = original(adapter, lw, la, mode, hidden)
        return replace(ref, gates=ref.gates * 1.05)

    monkeypatch.setattr(ga, "arm_reference", wrong)
    doc = gap.run_arm_parity(spec_of("B-zero"), folder, calibrated)
    assert not doc["passed"]
    assert doc["rows"][0]["max_abs_diff"]["gates"] > doc["rows"][0]["limit"]["gates"]


def test_parity_needs_a_calibration_that_covers_the_layers_of_the_model(spec_of, folder, tmp_path):
    with pytest.raises(gap.ArmParityError, match="calibration"):
        gap.run_arm_parity(spec_of("B-zero"), folder, tmp_path / "nowhere")


def test_a_spec_for_another_layer_set_is_refused(adapter, folder, calibrated, tmp_path):
    layers = {n: layer_arm(adapter, adapter.layer(n), "B-zero") for n in adapter.layers[:2]}
    path = tmp_path / "short.json"
    ga.write_arm_spec(path, "B-zero", 50, 1, layers, plan_sha256="0" * 64, provenance={})
    with pytest.raises(gap.ArmParityError, match="layer"):
        gap.run_arm_parity(path, folder, calibrated)


def test_an_arm_runs_only_after_its_parity_passed(spec_of, folder, calibrated):
    path = spec_of("B-soup1")
    with pytest.raises(gap.ArmParityError, match="not found"):
        gap.require_arm_parity(path, folder)
    doc = gap.run_arm_parity(path, folder, calibrated)
    assert gap.require_arm_parity(path, folder)["passed"] is doc["passed"] is True


def edit_parity(path, change):
    target = gap.parity_path(path)
    doc = json.loads(target.read_text())
    change(doc)
    target.write_text(json.dumps(doc))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(passed=False), "did not pass"),
        (lambda d: d["inputs"].update(spec_sha256="0" * 64), "another spec"),
        (lambda d: d["inputs"].update(model={"revision": "x"}), "another model"),
    ],
)
def test_a_parity_file_that_does_not_fit_is_refused(spec_of, folder, calibrated, change, message):
    path = spec_of("B-soup1")
    gap.run_arm_parity(path, folder, calibrated)
    edit_parity(path, change)
    with pytest.raises(gap.ArmParityError, match=message):
        gap.require_arm_parity(path, folder)


# ---- the generator of the harness --------------------------------------------------------------------------------

from soup_eval import mlx_generator  # noqa: E402
from soup_eval.items import Item  # noqa: E402


class WordTokenizer:
    """The tokenizer of a run on the tiny model: any text is three fixed ids, ids decode to numbers."""

    eos_token_ids = frozenset({63})

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def encode(self, text, **kwargs):
        return [2, 5, 9]

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


ITEM = Item("math", "design", 1, {})


def generate(folder, spec_path, tokens: int = 10):
    with mlx_generator.open_generator(folder, spec_path, tokenizer_wrapper=lambda _: WordTokenizer()) as generator:
        return generator.generate(ITEM, "go", tokens)


def test_an_arm_is_run_by_the_harness_only_after_its_parity_passed(spec_of, folder, calibrated):
    path = spec_of("B-soup1")
    with pytest.raises(gap.ArmParityError, match="not found"):
        generate(folder, path)
    assert gap.run_arm_parity(path, folder, calibrated)["passed"]
    assert len(generate(folder, path).token_ids) == 10


def test_the_harness_generator_is_the_arm_installed_on_the_model_and_takes_it_off(adapter, spec_of, folder, calibrated):
    plain = generate(folder, None)
    for arm in ("S1-avg", "B-soup4-align"):
        path = spec_of(arm)
        gap.run_arm_parity(path, folder, calibrated)
        via_harness = generate(folder, path)
        model = load_folder(folder).model
        with mga.armed(model, ga.load_arm_spec(path)):
            from soup_eval.mlx_generator import MlxGenerator

            by_hand = MlxGenerator(model, WordTokenizer(), None).generate(ITEM, "go", 10)
        assert via_harness == by_hand
        assert generate(folder, None) == plain


# ---- parity at an exact tie (A0.31) ---------------------------------------------------------------------------------


def tied_first_token(result, top_k: int):
    """`result` (a reference or a routing) with token 0 selecting the (k+1)-th expert in place of the k-th, the two with
    equal ranking values, and gates that differ: the case A0.31 says cannot be compared."""
    order = torch.sort(result.scores[0], descending=True).indices
    a, b = int(order[top_k - 1]), int(order[top_k])
    index, scores, gates = result.index.clone(), result.scores.clone(), result.gates.clone()
    index[0, (index[0] == a).nonzero().flatten()] = b
    scores[0, b] = scores[0, a]
    gates[0] = gates[0] * 1.5
    return replace(result, index=index, scores=scores, gates=gates)


@pytest.mark.parametrize("arm", ["S1-avg", "B-soup1"])
def test_parity_passes_when_the_reference_differs_at_an_exact_tie_with_other_gates(
    spec_of, folder, calibrated, monkeypatch, arm
):
    original, top_k = ga.arm_reference, get_adapter("gemma4", folder).top_k
    monkeypatch.setattr(ga, "arm_reference", lambda *a: tied_first_token(original(*a), top_k))
    doc = gap.run_arm_parity(spec_of(arm), folder, calibrated)
    row = doc["rows"][0]
    assert row["tie_mismatches_slow"] >= 1 and row["mismatches_not_at_tie_slow"] == 0
    assert row["max_abs_diff"]["gates"] <= row["limit"]["gates"]
    assert doc["passed"], doc["summary"]


@pytest.mark.parametrize("arm", ["S1-avg", "B-soup1"])
def test_parity_passes_when_the_routing_differs_at_an_exact_tie_with_other_gates(
    spec_of, folder, calibrated, monkeypatch, arm
):
    original, top_k = ga.arm_route, get_adapter("gemma4", folder).top_k
    monkeypatch.setattr(ga, "arm_route", lambda *a: tied_first_token(original(*a), top_k))
    doc = gap.run_arm_parity(spec_of(arm), folder, calibrated)
    row = doc["rows"][0]
    assert row["tie_mismatches_fast"] >= 1 and row["mismatches_not_at_tie_fast"] == 0
    assert row["max_abs_diff"]["fast_gates"] <= row["limit"]["fast_gates"]
    assert doc["passed"], doc["summary"]


def test_parity_still_compares_the_gates_of_a_token_with_equal_sets(spec_of, folder, calibrated, monkeypatch):
    original = ga.arm_route

    def scaled(adapter, lw, la, mode, hidden):
        routing = original(adapter, lw, la, mode, hidden)
        gates = routing.gates.clone()
        gates[1] = gates[1] * 1.5  # token 1: the sets are equal, the gates are not
        return replace(routing, gates=gates)

    monkeypatch.setattr(ga, "arm_route", scaled)
    doc = gap.run_arm_parity(spec_of("B-zero"), folder, calibrated)
    assert not doc["passed"] and doc["rows"][0]["max_abs_diff"]["fast_gates"] > doc["rows"][0]["limit"]["fast_gates"]


def test_a_calibration_of_other_layers_than_the_model_is_refused(spec_of, folder, calibrated, tmp_path):
    import shutil

    other = tmp_path / "cal"
    shutil.copytree(calibrated, other)
    meta = json.loads((other / "meta.D1.json").read_text())
    meta["layers"] = meta["layers"][:2]
    (other / "meta.D1.json").write_text(json.dumps(meta))
    with pytest.raises(gap.ArmParityError, match="covers layers"):
        gap.run_arm_parity(spec_of("B-zero"), folder, other)


def test_the_zero_slot_of_s1_zero_adds_nothing_whatever_its_scale_and_its_selection(adapter, lw):
    """The routed sum of S1-zero is the sum over the kept experts it selects, the gates of the other slots untouched."""
    la = layer_arm(adapter, lw, "S1-zero")
    big = replace(
        la, new_rows=50.0 * torch.sign(lw.router.mean(dim=0))[None]
    )  # the slot is in the top-k of most tokens
    other = replace(big, new_scale=big.new_scale * 7)
    h = hidden_states(adapter)
    a, b = (ga.arm_reference(adapter, lw, x, ga.STOCK, h) for x in (big, other))
    assert bool((a.index == la.experts).any())
    torch.testing.assert_close(a.routed, b.routed, rtol=0, atol=0)
    kept = a.index < la.experts
    full_gates = torch.where(kept, a.gates, torch.zeros(()))
    small, ids = ga.assembled_layer(lw, big)
    ref = adapter.reference(h, small)
    want = (ref.expert_outputs * torch.where(ids[ref.index] < la.experts, ref.gates, torch.zeros(()))[..., None]).sum(1)
    torch.testing.assert_close(a.routed, want, rtol=0, atol=1e-6)
    assert float(full_gates.sum()) > 0
