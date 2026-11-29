"""The Nemotron arms of A0.36 on the tiny Nemotron snapshot: the slow reference of each arm against the adapter's
reference of an assembled layer and by hand, the MLX modules against the slow reference, the parity check, the run of
the harness."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace

import pytest
import torch
from models_fixtures import *  # noqa: F403
from models_fixtures import KINDS  # noqa: F401

pytestmark = pytest.mark.mlx
pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402

from expert_soup import mlx_nemotron_arms as mna  # noqa: E402
from expert_soup import nemotron_arms as na  # noqa: E402
from expert_soup import nemotron_arms_parity as nap  # noqa: E402
from expert_soup.build import LayerInputs  # noqa: E402
from expert_soup.mlx_side import load_folder  # noqa: E402
from expert_soup.models import get_adapter  # noqa: E402
from expert_soup.models.base import LayerWeights  # noqa: E402
from expert_soup.select import plan_layer  # noqa: E402
from expert_soup.stats import probe_similarity_from_outputs  # noqa: E402

TARGET = 8  # of the 16 experts of the tiny model: 50% removed
ARMS = ("P-REAP", "B-zero", "B-soup1", "B-soup4-align")


@pytest.fixture(scope="module")
def kind():
    return "nemotron"


@pytest.fixture(scope="module")
def adapter(folder):
    return get_adapter("nemotron", folder)


@pytest.fixture(scope="module")
def lw(adapter):
    return adapter.layer(adapter.layers[1])


def hidden_states(adapter, tokens: int = 24, seed: int = 3) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(tokens, adapter.hidden_size, generator=g) * 2


def layer_arm(adapter, lw, arm: str, target: int = TARGET, seed: int = 7) -> na.LayerArm:
    """The layer of `arm` on the tiny layer: counts and REAP scores are random, the groups come from the similarity of
    the expert outputs on random hidden states."""
    g = torch.Generator().manual_seed(seed)
    e = lw.num_experts
    counts = torch.randint(1, 50, (e,), generator=g)
    reap = torch.rand(e, generator=g)
    x = adapter.expert_input(hidden_states(adapter, 32, seed), lw)
    similarity = probe_similarity_from_outputs(lambda c: adapter.expert_outputs(c, lw), x, e, 16)
    plan = plan_layer(arm, lw.layer, e, target, counts=counts, reap=reap, similarity=similarity)
    return na.build_layer_arm(plan, na.nemotron_weights(adapter, lw), LayerInputs(counts, reap, x, None))


# ---- the slow reference against the adapter's own ------------------------------------------------------------------


def test_a_stock_arm_is_the_layer_of_the_assembled_model(adapter, lw):
    la = layer_arm(adapter, lw, "P-REAP")
    kept = [e for e in range(la.experts) if e not in set(la.removed)]
    small = LayerWeights(
        lw.layer, lw.router[kept], lw.bias[kept], {k: v[kept] for k, v in lw.experts.items()}, lw.extras
    )
    h = hidden_states(adapter)
    got = na.arm_reference(adapter, lw, la, na.STOCK, h)
    want = adapter.reference(h, small)
    assert torch.equal(got.index, torch.tensor(kept)[want.index])
    for name in ("gates", "routed", "shared", "output"):
        torch.testing.assert_close(getattr(got, name), getattr(want, name), rtol=1e-6, atol=1e-6)
    assert bool((got.scores[:, list(la.removed)] == float("-inf")).all())


def test_b_zero_is_the_adapters_reference_without_the_removed_slots(adapter, lw):
    la = layer_arm(adapter, lw, "B-zero")
    h = hidden_states(adapter)
    got = na.arm_reference(adapter, lw, la, na.REDIRECT, h)
    full = adapter.reference(h, lw)
    assert torch.equal(got.index, full.index)
    torch.testing.assert_close(got.gates, full.gates, rtol=0, atol=0)
    kept = torch.tensor([[int(e) not in set(la.removed) for e in row] for row in full.index])
    want = (full.gates[..., None] * kept[..., None] * full.expert_outputs).sum(dim=1)
    torch.testing.assert_close(got.routed, want, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(got.shared, full.shared, rtol=0, atol=0)
    assert bool((~kept).any()), "no removed expert was selected: the test says nothing"


# ---- the MLX modules -----------------------------------------------------------------------------------------------


def run_module(module, h: torch.Tensor) -> dict[str, np.ndarray]:
    out = module(mx.array(h.numpy()))
    return {k: np.array(v.astype(mx.float32)) for k, v in out.items()}


def sorted_by_expert(index: np.ndarray, gates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(index, axis=-1)
    return np.take_along_axis(index, order, -1), np.take_along_axis(gates, order, -1)


def nothing_removed(la: na.LayerArm) -> na.LayerArm:
    return na.LayerArm(la.layer, la.experts, ())


@pytest.mark.parametrize("mode", [na.STOCK, na.REDIRECT])
def test_an_arm_that_removes_nothing_is_the_model_to_the_bit(adapter, lw, mode):
    h = hidden_states(adapter)
    full = run_module(adapter.mlx_module(lw), h)
    arm = adapter.mlx_module(
        lw, wrap=mna.wrap_arm(nothing_removed(layer_arm(adapter, lw, "B-zero")), mode, quantize=False)
    )
    got = run_module(arm, h)
    for name in ("index", "gates", "routed", "shared", "output"):
        assert np.array_equal(got[name], full[name]), name


class _Identity:
    """A wrapper that runs the module as the adapter's default `run` does."""

    def __init__(self, moe) -> None:
        self.moe = moe

    def parts(self, h):
        index, gates = self.moe.gate(h)
        routed = (self.moe.switch_mlp(h, index) * gates[..., None]).sum(axis=-2)
        return {"index": index, "gates": gates, "routed": routed, "shared": self.moe.shared_experts(h),
                "output": self.moe(h)}  # fmt: skip

    def __call__(self, h):
        return self.moe(h)


def test_the_default_module_of_the_adapter_is_unchanged_by_an_identity_wrap(adapter, lw):
    h = hidden_states(adapter)
    a = run_module(adapter.mlx_module(lw), h)
    b = run_module(adapter.mlx_module(lw, wrap=_Identity), h)
    for name in a:
        assert np.array_equal(a[name], b[name]), name


def test_a_stock_arm_never_selects_a_removed_expert_and_gates_over_the_six_that_remain(adapter, lw):
    la = layer_arm(adapter, lw, "P-REAP")
    h = hidden_states(adapter, 64)
    got = run_module(adapter.mlx_module(lw, wrap=mna.wrap_arm(la, na.STOCK, quantize=False)), h)
    assert not set(np.unique(got["index"]).tolist()) & set(la.removed)
    np.testing.assert_allclose(got["gates"].sum(-1), 2.5, rtol=1e-5)
    full = run_module(adapter.mlx_module(lw), h)
    assert not np.array_equal(np.sort(got["index"], -1), np.sort(full["index"], -1))  # a removal changed a selection


def test_a_redirect_arm_keeps_the_original_selection_and_gates(adapter, lw):
    la = layer_arm(adapter, lw, "B-soup4-align")
    h = hidden_states(adapter)
    full = run_module(adapter.mlx_module(lw), h)
    got = run_module(adapter.mlx_module(lw, wrap=mna.wrap_arm(la, na.REDIRECT, quantize=False)), h)
    assert np.array_equal(got["index"], full["index"]) and np.array_equal(got["gates"], full["gates"])
    assert not np.allclose(got["routed"], full["routed"])  # removed experts are served by the soups


@pytest.mark.parametrize("arm", ARMS)
def test_the_module_of_an_arm_is_the_slow_reference_within_the_tolerance_of_a0_19(adapter, lw, arm):
    mode = na.mode_of(arm)
    la = layer_arm(adapter, lw, arm)
    h = hidden_states(adapter)
    ref = na.arm_reference(adapter, lw, la, mode, h)
    got = run_module(adapter.mlx_module(lw, wrap=mna.wrap_arm(la, mode, quantize=False)), h)
    ri, rg = sorted_by_expert(ref.index.numpy(), ref.gates.numpy())
    gi, gg = sorted_by_expert(got["index"].astype(np.int64), got["gates"])
    assert np.array_equal(ri, gi)
    for want, have in ((rg, gg), (ref.routed.numpy(), got["routed"]), (ref.shared.numpy(), got["shared"]),
                       (ref.output.numpy(), got["output"])):  # fmt: skip
        assert np.abs(want - have).max() <= 1e-5 * np.abs(want).max()


def test_a_soup_that_is_selected_by_no_token_adds_exactly_nothing(adapter, lw):
    """A soup is dense, so a token that selects none of its group must get exactly zero from it, even when the soup
    output is not finite."""
    la = layer_arm(adapter, lw, "B-soup1")
    h = hidden_states(adapter)
    huge = replace(la, extra_fc1=la.extra_fc1 * 1e30)  # the soup overflows to inf on every token
    got = run_module(adapter.mlx_module(lw, wrap=mna.wrap_arm(huge, na.REDIRECT, quantize=False)), h)
    ref = na.arm_reference(adapter, lw, nothing_removed(la), na.REDIRECT, h)
    removed = set(la.removed)
    unselected = [t for t in range(h.shape[0]) if not set(ref.index[t].tolist()) & removed]
    assert unselected, "every token selects a removed expert: the test says nothing"
    assert np.isfinite(got["routed"][unselected]).all()


def test_a_mode_that_is_neither_stock_nor_redirect_is_refused_and_so_is_a_stock_soup(adapter, lw):
    with pytest.raises(na.ArmError, match="mode"):
        mna.wrap_arm(na.LayerArm(0, 4, ()), "sideways", quantize=False)
    soup = layer_arm(adapter, lw, "B-soup1")
    with pytest.raises(na.ArmError, match="no soup"):
        mna.wrap_arm(soup, na.STOCK, quantize=False)(None)


# ---- on a loaded model ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qadapter(qfolder):
    return get_adapter("nemotron", qfolder)


@pytest.fixture(scope="module")
def loaded(qfolder):
    return load_folder(qfolder).model


def model_spec(qadapter, arm: str, removed_nothing: bool = False) -> na.ArmSpec:
    layers = {}
    for n in qadapter.layers:
        la = layer_arm(qadapter, qadapter.layer(n), arm)
        layers[n] = nothing_removed(la) if removed_nothing else la
    return na.ArmSpec(arm, 50, 1, na.mode_of(arm), layers)


def logits_of(model) -> np.ndarray:
    out = model(mx.array([[1, 2, 3, 4, 5, 6, 7, 8]]))
    return np.array(out.astype(mx.float32))


def mixers(model) -> list:
    return [layer.mixer for layer in model.layers]


@pytest.mark.parametrize("arm", ["B-zero", "P-REAP", "B-soup1"])
def test_a_model_that_removes_nothing_gives_the_same_logits_to_the_bit(qadapter, loaded, arm):
    before = logits_of(loaded)
    with mna.armed(loaded, model_spec(qadapter, arm, removed_nothing=True)):
        inside = logits_of(loaded)
    assert np.array_equal(before, inside)
    assert np.array_equal(before, logits_of(loaded))


@pytest.mark.parametrize("arm", ARMS)
def test_an_arm_changes_the_logits_and_takes_itself_off(qadapter, loaded, arm):
    before = logits_of(loaded)
    originals = mixers(loaded)
    with mna.armed(loaded, model_spec(qadapter, arm)):
        inside = logits_of(loaded)
        assert not np.array_equal(before, inside)
        assert np.isfinite(inside).all()
    assert all(a is b for a, b in zip(mixers(loaded), originals, strict=True))
    assert np.array_equal(before, logits_of(loaded))


def test_an_arm_is_taken_off_when_the_block_raises(qadapter, loaded):
    originals = mixers(loaded)
    with pytest.raises(RuntimeError, match="boom"), mna.armed(loaded, model_spec(qadapter, "B-soup1")):
        raise RuntimeError("boom")
    assert all(a is b for a, b in zip(mixers(loaded), originals, strict=True))


def test_only_the_moe_layers_are_replaced(qadapter, loaded):
    originals = mixers(loaded)
    with mna.armed(loaded, model_spec(qadapter, "B-zero")):
        inside = mixers(loaded)
        for i, (a, b) in enumerate(zip(inside, originals, strict=True)):
            assert (a is not b) == (i in qadapter.layers)


def test_the_soups_are_quantized_like_the_experts_they_sit_beside(qadapter, loaded):
    originals = mna.install_arm(loaded, model_spec(qadapter, "B-soup4-align"))
    try:
        mixer = loaded.layers[qadapter.layers[0]].mixer
        like = mixer.switch_mlp.fc1
        assert len(mixer.soups) == 4
        for soup in mixer.soups:
            for linear in (soup.fc1, soup.fc2):
                assert isinstance(linear, nn.QuantizedLinear)
                assert (linear.bits, linear.group_size) == (like.bits, like.group_size)
        assert mixer.soups[0].fc1.scales.dtype == like.scales.dtype
    finally:
        mna.restore_arm(loaded, originals)


def test_a_spec_that_does_not_fit_leaves_the_model_untouched(qadapter, loaded):
    spec = model_spec(qadapter, "B-soup1")
    layers = dict(spec.layers)
    layers.pop(qadapter.layers[0])
    before = mixers(loaded)
    with pytest.raises(na.ArmError, match="MoE layers"):
        mna.install_arm(loaded, na.ArmSpec(spec.arm, 50, 1, spec.mode, layers))
    wrong = dict(spec.layers)
    first = wrong[qadapter.layers[0]]
    wrong[qadapter.layers[0]] = na.LayerArm(first.layer, first.experts + 1, ())
    with pytest.raises(na.ArmError, match="experts"):
        mna.install_arm(loaded, na.ArmSpec(spec.arm, 50, 1, spec.mode, wrong))
    assert all(a is b for a, b in zip(mixers(loaded), before, strict=True))


# ---- parity (I6, A0.36) --------------------------------------------------------------------------------------------


def write_spec(adapter, tmp_path, arm: str, rate: int = 50, name: str | None = None):
    layers = {n: layer_arm(adapter, adapter.layer(n), arm) for n in adapter.layers}
    path = tmp_path / f"{name or arm}.json"
    na.write_arm_spec(path, arm, rate, 1, layers, plan_sha256="0" * 64, provenance={"test": True})
    return path


@pytest.fixture
def spec_of(adapter, tmp_path):
    def make(arm: str, rate: int = 50):
        return write_spec(adapter, tmp_path, arm, rate)

    return make


@pytest.mark.parametrize("arm", ARMS)
def test_parity_of_every_arm_passes_on_the_tiny_model_and_writes_its_file(spec_of, folder, calibrated, arm):
    path = spec_of(arm)
    doc = nap.run_arm_parity(path, folder, calibrated)
    assert doc["passed"], doc["summary"]
    assert nap.parity_path(path).is_file()
    assert [r["layer"] for r in doc["rows"]] == [1, 3, 5]
    for row in doc["rows"]:
        assert row["within"] and row["mismatches_not_at_tie_slow"] == 0 and row["mismatches_not_at_tie_fast"] == 0
        assert set(row["max_abs_diff"]) == {"gates", "routed", "shared", "output", "fast_gates"}
    assert doc["arm"] == arm and doc["model"] == "nemotron" and doc["tie_rule"].startswith("A0.31")


def test_parity_is_never_written_twice(spec_of, folder, calibrated):
    path = spec_of("B-zero")
    nap.run_arm_parity(path, folder, calibrated)
    with pytest.raises(FileExistsError):
        nap.run_arm_parity(path, folder, calibrated)


def test_parity_fails_when_the_reference_routed_sum_is_wrong(spec_of, folder, calibrated, monkeypatch):
    original = na.arm_reference

    def wrong(adapter, lw, la, mode, hidden):
        ref = original(adapter, lw, la, mode, hidden)
        return replace(ref, routed=ref.routed * 1.05)

    monkeypatch.setattr(na, "arm_reference", wrong)
    doc = nap.run_arm_parity(spec_of("B-soup1"), folder, calibrated)
    assert not doc["passed"] and "outside the tolerance" in doc["summary"]


def test_parity_fails_when_the_reference_selects_other_experts(spec_of, folder, calibrated, monkeypatch):
    original = na.arm_reference

    def other(adapter, lw, la, mode, hidden):
        ref = original(adapter, lw, la, mode, hidden)
        index = ref.index.clone()
        index[:, 0] = (index[:, 0] + 1) % la.experts
        return replace(ref, index=index)

    monkeypatch.setattr(na, "arm_reference", other)
    doc = nap.run_arm_parity(spec_of("P-REAP"), folder, calibrated)
    assert not doc["passed"] and any(r["selection_mismatches_slow"] > 0 for r in doc["rows"])


def test_parity_fails_when_the_vectorized_routing_selects_other_experts(spec_of, folder, calibrated, monkeypatch):
    original = na.arm_route

    def other(adapter, lw, la, mode, hidden):
        routing = original(adapter, lw, la, mode, hidden)
        index = routing.index.clone()
        index[:, 0] = (index[:, 0] + 1) % la.experts
        return replace(routing, index=index)

    monkeypatch.setattr(na, "arm_route", other)
    doc = nap.run_arm_parity(spec_of("B-soup1"), folder, calibrated)
    assert not doc["passed"] and any(r["selection_mismatches_fast"] > 0 for r in doc["rows"])


def test_parity_fails_when_the_module_gates_differ_on_a_token_with_equal_sets(spec_of, folder, calibrated, monkeypatch):
    original = na.arm_reference

    def wrong(adapter, lw, la, mode, hidden):
        ref = original(adapter, lw, la, mode, hidden)
        return replace(ref, gates=ref.gates * 1.05)

    monkeypatch.setattr(na, "arm_reference", wrong)
    doc = nap.run_arm_parity(spec_of("B-zero"), folder, calibrated)
    assert not doc["passed"]
    assert doc["rows"][0]["max_abs_diff"]["gates"] > doc["rows"][0]["limit"]["gates"]


def test_parity_fails_when_the_shared_expert_of_the_module_differs(spec_of, folder, calibrated, monkeypatch):
    original = na.arm_reference

    def wrong(adapter, lw, la, mode, hidden):
        ref = original(adapter, lw, la, mode, hidden)
        return replace(ref, shared=ref.shared + 1.0)

    monkeypatch.setattr(na, "arm_reference", wrong)
    doc = nap.run_arm_parity(spec_of("P-REAP"), folder, calibrated)
    assert not doc["passed"] and doc["rows"][0]["max_abs_diff"]["shared"] > doc["rows"][0]["limit"]["shared"]


def test_parity_needs_a_calibration_that_covers_the_layers_of_the_model(spec_of, folder, tmp_path):
    with pytest.raises(nap.ArmParityError, match="calibration"):
        nap.run_arm_parity(spec_of("B-zero"), folder, tmp_path / "nowhere")


def test_a_spec_for_another_layer_set_is_refused(adapter, folder, calibrated, tmp_path):
    layers = {n: layer_arm(adapter, adapter.layer(n), "B-zero") for n in adapter.layers[:2]}
    path = tmp_path / "short.json"
    na.write_arm_spec(path, "B-zero", 50, 1, layers, plan_sha256="0" * 64, provenance={})
    with pytest.raises(nap.ArmParityError, match="layer"):
        nap.run_arm_parity(path, folder, calibrated)
    assert not nap.parity_path(path).exists()


def test_a_calibration_of_other_layers_than_the_model_is_refused(spec_of, folder, calibrated, tmp_path):
    other = tmp_path / "cal"
    shutil.copytree(calibrated, other)
    meta = json.loads((other / "meta.D1.json").read_text())
    meta["layers"] = meta["layers"][:2]
    (other / "meta.D1.json").write_text(json.dumps(meta))
    with pytest.raises(nap.ArmParityError, match="covers layers"):
        nap.run_arm_parity(spec_of("B-zero"), folder, other)


def test_an_arm_runs_only_after_its_parity_passed(spec_of, folder, calibrated):
    path = spec_of("B-soup1")
    with pytest.raises(nap.ArmParityError, match="not found"):
        nap.require_arm_parity(path, folder)
    doc = nap.run_arm_parity(path, folder, calibrated)
    assert nap.require_arm_parity(path, folder)["passed"] is doc["passed"] is True


def edit_parity(path, change):
    target = nap.parity_path(path)
    doc = json.loads(target.read_text())
    change(doc)
    target.write_text(json.dumps(doc))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(passed=False), "did not pass"),
        (lambda d: d["inputs"].update(spec_sha256="0" * 64), "another spec"),
        (lambda d: d["inputs"].update(model={"revision": "x"}), "another model"),
        (lambda d: d.update(model="gemma4"), "another model"),
    ],
)
def test_a_parity_file_that_does_not_fit_is_refused(spec_of, folder, calibrated, change, message):
    path = spec_of("B-soup1")
    nap.run_arm_parity(path, folder, calibrated)
    edit_parity(path, change)
    with pytest.raises(nap.ArmParityError, match=message):
        nap.require_arm_parity(path, folder)


def test_a_changed_spec_invalidates_its_parity_file(spec_of, folder, calibrated):
    path = spec_of("B-zero")
    nap.run_arm_parity(path, folder, calibrated)
    obj = json.loads(path.read_text())
    obj["provenance"] = {"edited": True}
    path.write_text(json.dumps(obj))
    with pytest.raises(nap.ArmParityError, match="another spec"):
        nap.require_arm_parity(path, folder)


# ---- the generator of the harness ----------------------------------------------------------------------------------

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


@pytest.fixture
def tiny_stop_ids(monkeypatch):
    """The tiny tokenizer stops at id 63 (the real one at 2 and 11, `mna.STOP_IDS`)."""
    monkeypatch.setattr(mna, "STOP_IDS", (63,))


def generate(folder, spec_path, tokens: int = 10):
    with mlx_generator.open_generator(folder, spec_path, tokenizer_wrapper=lambda _: WordTokenizer()) as generator:
        return generator.generate(ITEM, "go", tokens)


def test_an_arm_is_run_by_the_harness_only_after_its_parity_passed(spec_of, folder, calibrated, tiny_stop_ids):
    path = spec_of("B-soup1")
    with pytest.raises(nap.ArmParityError, match="not found"):
        generate(folder, path)
    assert nap.run_arm_parity(path, folder, calibrated)["passed"]
    assert len(generate(folder, path).token_ids) == 10


def test_the_harness_refuses_a_model_whose_stop_ids_are_not_2_and_11(spec_of, folder, calibrated):
    assert mna.STOP_IDS == (2, 11)
    path = spec_of("B-zero")
    nap.run_arm_parity(path, folder, calibrated)
    with pytest.raises(na.ArmError, match=r"stop ids \[63\].*\[2, 11\]"):
        generate(folder, path)


def test_the_harness_generator_is_the_arm_installed_on_the_model_and_takes_it_off(
    spec_of, folder, calibrated, tiny_stop_ids
):
    from soup_eval.mlx_generator import MlxGenerator

    plain = generate(folder, None)
    for arm in ("P-REAP", "B-soup4-align"):
        path = spec_of(arm)
        nap.run_arm_parity(path, folder, calibrated)
        via_harness = generate(folder, path)
        model = load_folder(folder).model
        with mna.armed(model, na.load_arm_spec(path)):
            by_hand = MlxGenerator(model, WordTokenizer(), None).generate(ITEM, "go", 10)
        assert via_harness == by_hand
        assert generate(folder, None) == plain


def test_the_harness_sends_a_nemotron_spec_to_the_nemotron_code_and_a_gemma_one_to_the_gemma_code(
    spec_of, folder, calibrated, tmp_path, monkeypatch
):
    path = spec_of("B-zero")
    assert mlx_generator.arm_spec_model(path) == "nemotron"
    gemma = tmp_path / "gemma.json"
    gemma.write_text('{"kind": "model-arm-spec", "model": "gemma4"}')
    assert mlx_generator.arm_spec_model(gemma) == "gemma4"
    noname = tmp_path / "noname.json"
    noname.write_text('{"kind": "model-arm-spec"}')
    assert mlx_generator.arm_spec_model(noname) is None


# ---- parity at an exact tie (A0.31) --------------------------------------------------------------------------------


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


@pytest.mark.parametrize("arm", ["P-REAP", "B-soup1"])
def test_parity_passes_when_the_reference_differs_at_an_exact_tie_with_other_gates(
    spec_of, folder, calibrated, monkeypatch, arm
):
    original, top_k = na.arm_reference, get_adapter("nemotron", folder).top_k
    monkeypatch.setattr(na, "arm_reference", lambda *a: tied_first_token(original(*a), top_k))
    doc = nap.run_arm_parity(spec_of(arm), folder, calibrated)
    row = doc["rows"][0]
    assert row["tie_mismatches_slow"] >= 1 and row["mismatches_not_at_tie_slow"] == 0
    assert row["max_abs_diff"]["gates"] <= row["limit"]["gates"]
    assert doc["passed"], doc["summary"]


def test_parity_still_compares_the_gates_of_a_token_with_equal_sets(spec_of, folder, calibrated, monkeypatch):
    original = na.arm_route

    def scaled(adapter, lw, la, mode, hidden):
        routing = original(adapter, lw, la, mode, hidden)
        gates = routing.gates.clone()
        gates[1] = gates[1] * 1.5  # token 1: the sets are equal, the gates are not
        return replace(routing, gates=gates)

    monkeypatch.setattr(na, "arm_route", scaled)
    doc = nap.run_arm_parity(spec_of("B-zero"), folder, calibrated)
    assert not doc["passed"] and doc["rows"][0]["max_abs_diff"]["fast_gates"] > doc["rows"][0]["limit"]["fast_gates"]
