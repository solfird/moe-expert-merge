"""The A0.28 tool: the facts sheet, the calibration pass with the adapters' taps, the parity check I6 and the refusals
that keep a number from existing without it. Tiny synthetic models, no real weights, no network."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from calibrate_support import FakeSource, FakeTokenizer
from models_fixtures import *  # noqa: F403
from models_fixtures import KINDS, calibration_config  # noqa: F401
from models_support import EXPERTS, build_tiny

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup import feas_models as fm  # noqa: E402
from expert_soup.calibrate import CalibrationFolder  # noqa: E402
from expert_soup.feas_defs import FeasibilityError  # noqa: E402
from expert_soup.feasibility import select_calibration_ids  # noqa: E402
from expert_soup.models import get_adapter  # noqa: E402
from expert_soup.models.base import ModelError, sort_by_expert  # noqa: E402
from expert_soup.models.facts import Cite, mlx_lm_file, resolve  # noqa: E402

# ---- the facts sheet ----------------------------------------------------------------------------------------------


def test_the_facts_sheet_names_the_revision_and_every_fact_of_the_amendment(qfolder, kind, tmp_path):
    path = fm.run_facts(kind, qfolder, "tiny/repo", tmp_path)
    text = path.read_text()
    assert f"Snapshot revision: `{'c' * 40}`" in text
    for title in (
        "Number of MoE layers", "Experts per layer", "Experts selected per token", "Shared or always-on experts",
        "Tensors of one expert", "Gate rule", "Calibration prompt",
    ):  # fmt: skip
        assert f"## {title}" in text


def test_every_line_cited_holds_the_text_that_is_quoted(qfolder, kind, tmp_path):
    text = fm.run_facts(kind, qfolder, "tiny/repo", tmp_path).read_text()
    cites = re.findall(r"- Code: `(mlx_lm/models/[\w.]+):(\d+)(?:-(\d+))?`: `(.*)`$", text, flags=re.MULTILINE)
    assert len(cites) >= 8
    for file, first, last, quoted in cites:
        lines = mlx_lm_file(Path(file).name).read_text().splitlines()
        wanted = quoted.split(" / ")[0].strip()
        assert lines[int(first) - 1].strip().startswith(wanted[:60].rstrip(".")), (file, first, wanted)
        assert int(last or first) >= int(first)


def test_the_facts_sheet_is_deterministic_and_a_changed_one_is_refused(qfolder, kind, tmp_path):
    first = fm.run_facts(kind, qfolder, "tiny/repo", tmp_path).read_bytes()
    assert fm.run_facts(kind, qfolder, "tiny/repo", tmp_path).read_bytes() == first
    with pytest.raises(FeasibilityError, match=r"exists and differs"):
        fm.run_facts(kind, qfolder, "other/repo", tmp_path)


def test_a_snippet_that_is_not_in_the_file_stops_the_sheet_with_the_file_and_the_snippet(tmp_path):
    with pytest.raises(ModelError, match=r"gemma4_text\.py.*'no such line'"):
        resolve(Cite("mlx_lm/models/gemma4_text.py", "no such line"), tmp_path)


def test_a_citation_resolves_a_span_and_an_anchor(tmp_path):
    label, first, last, lines = resolve(
        Cite(
            "mlx_lm/models/gemma4_text.py",
            "x = mx.fast.rms_norm(",
            "return top_k_indices, top_k_weights",
            after="class Router",
        ),
        tmp_path,
    )
    assert (
        label == "mlx_lm/models/gemma4_text.py"
        and last > first
        and "rms_norm" in lines[0]
        and "top_k_weights" in lines[-1]
    )
    with pytest.raises(ModelError, match="anchor 'class NoSuch'"):
        resolve(Cite("mlx_lm/models/gemma4_text.py", "x", after="class NoSuch"), tmp_path)
    with pytest.raises(ModelError, match="'no end' is not in the file after line"):
        resolve(Cite("mlx_lm/models/gemma4_text.py", "class Router", "no end"), tmp_path)


def test_a_missing_chat_template_stops_the_sheet(qfolder, kind, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(qfolder, copy)
    (copy / "chat_template.jinja").unlink()
    with pytest.raises(fm.ModelsError, match=r"chat_template\.jinja not found"):
        fm.run_facts(kind, copy, "tiny/repo", tmp_path / "out")


def test_a_folder_that_does_not_exist_is_refused(tmp_path):
    with pytest.raises(fm.ModelsError, match="is not a folder"):
        fm.run_facts("gemma4", tmp_path / "nope", "x", tmp_path)


# ---- the calibration pass -----------------------------------------------------------------------------------------


def test_the_calibration_writes_the_files_of_a_run_and_the_statistics_of_every_moe_layer(calibrated, folder, kind):
    run = CalibrationFolder(calibrated, draw=1)
    adapter = get_adapter(kind, folder)
    assert run.layers == adapter.layers
    meta = run.meta
    assert meta["prompts"]["count"] == 9 and meta["identity"]["adapter"] == kind
    assert meta["identity"]["model"]["revision"] == "c" * 40
    total = meta["prompts"]["prompt_tokens"] + meta["completions"]["generated_tokens"]
    for layer in adapter.layers:
        stats = run.layer_stats(layer)
        assert stats.total_tokens == total
        assert int(stats.counts().sum()) == total * adapter.top_k  # every token selects k experts
        assert tuple(run.probe(layer).shape) == (16, adapter.hidden_size)
        assert tuple(stats.output_sums.shape) == (EXPERTS, adapter.hidden_size)


def test_the_probe_is_the_state_the_router_reads_so_the_gate_rule_on_it_selects_only_what_was_counted(
    calibrated, folder, kind
):
    """The probe rows are tokens of the run: for every expert, the probe tokens that the adapter's gate rule sends to it
    cannot outnumber the selections the model's taps counted over the whole run (a probe of the wrong state, for
    Gemma 4 the experts' normalized input, would break this in some expert)."""
    run, adapter = CalibrationFolder(calibrated, draw=1), get_adapter(kind, folder)
    for layer in adapter.layers:
        routing = adapter.route(run.probe(layer).float(), adapter.layer(layer))
        on_probe = torch.bincount(routing.index.flatten(), minlength=EXPERTS)
        assert bool((run.layer_stats(layer).counts() >= on_probe).all()) and int(on_probe.sum()) == 16 * adapter.top_k


def test_the_statistics_equal_a_direct_run_of_the_model_with_the_taps(calibrated, folder, kind, items):
    """One prompt, no limit on checkpoints: the counts of the run equal the counts of the same prompts through the
    taps by hand (the sums that `LayerStats` keeps are the ones tested in test_stats)."""
    from mlx_lm.utils import load_model

    from expert_soup import calibrate
    from expert_soup.mlx_taps import greedy_generate

    adapter = get_adapter(kind, folder)
    model, _ = load_model(folder)
    texts = calibrate.load_calibration_texts(items, 1, FakeSource())
    prompts = calibrate.prompts_from_texts(FakeTokenizer(), texts)
    counts = {layer: np.zeros(EXPERTS, dtype=np.int64) for layer in adapter.layers}

    def sink(layer, x, parts):
        counts[layer] += np.bincount(np.array(parts.index).reshape(-1), minlength=EXPERTS)

    with adapter.tapped(model, sink):
        for prompt in prompts:
            greedy_generate(model, prompt.token_ids, 6, {1})
    run = CalibrationFolder(calibrated, draw=1)
    for layer in adapter.layers:
        assert np.array_equal(run.layer_stats(layer).counts().numpy(), counts[layer])


def test_a_run_that_stops_and_continues_gives_the_bytes_of_one_that_does_not(folder, kind, items, tmp_path, calibrated):
    out = tmp_path / "calibration"
    cfg = calibration_config(folder, kind, out, items)
    done, _ = fm.run_calibration(
        calibration_config(folder, kind, out, items, stop_after=4), source=FakeSource(), tokenizer=FakeTokenizer()
    )
    assert done == 4
    assert fm.run_calibration(cfg, source=FakeSource(), tokenizer=FakeTokenizer()) == (9, 9)
    for name in ("layer_stats.D1.safetensors", "probe.D1.safetensors", "completions.D1.jsonl", "meta.D1.json"):
        assert (out / name).read_bytes() == (calibrated / name).read_bytes()


def test_the_pass_stops_when_the_taps_change_the_logits(folder, kind, items, tmp_path, monkeypatch):
    from contextlib import contextmanager

    adapter_class = type(get_adapter(kind, folder))
    original = adapter_class.tapped

    @contextmanager
    def altering(self, model, sink):
        with original(self, model, sink):
            layer = model.layers[self.layers[0]]
            holder = layer.experts if kind == "gemma4" else layer.mixer
            inner = holder.__call__

            class Broken:
                def __getattr__(self, name):
                    return getattr(holder, name)

                def __call__(self, *args):
                    return inner(*args) * 1.001

            if kind == "gemma4":
                layer.experts = Broken()
            else:
                layer.mixer = Broken()
            yield

    monkeypatch.setattr(adapter_class, "tapped", altering)
    with pytest.raises(fm.ModelsError, match="computes other logits than the untapped one"):
        fm.run_calibration(
            calibration_config(folder, kind, tmp_path / "c", items), source=FakeSource(), tokenizer=FakeTokenizer()
        )


def test_a_finished_run_is_not_overwritten(calibrated, folder, kind, items):
    with pytest.raises(FileExistsError):
        fm.run_calibration(
            calibration_config(folder, kind, calibrated, items), source=FakeSource(), tokenizer=FakeTokenizer()
        )


def test_the_cache_limit_is_set_for_the_pass_and_put_back(folder, kind, items, tmp_path, monkeypatch):
    seen = []
    real = mx.set_cache_limit

    def spy(limit):
        seen.append(limit)
        return real(limit)

    monkeypatch.setattr(mx, "set_cache_limit", spy)
    fm.run_calibration(
        calibration_config(folder, kind, tmp_path / "c", items, stop_after=1),
        source=FakeSource(),
        tokenizer=FakeTokenizer(),
    )
    assert seen[0] == int(fm.CACHE_LIMIT_GIB * 2**30) and len(seen) == 2 and seen[1] != seen[0]


# ---- parity (invariant I6) ----------------------------------------------------------------------------------------


@pytest.fixture
def parity_world(calibrated, folder, kind, tmp_path):
    out = tmp_path / "model"
    shutil.copytree(calibrated, out / "calibration")
    return kind, folder, out


def test_parity_passes_on_the_tiny_model_and_writes_its_file(parity_world):
    kind, folder, out = parity_world
    doc = fm.run_parity(kind, folder, out)
    assert doc["passed"] and (out / "parity.json").is_file()
    assert [r["layer"] for r in doc["rows"]] == list(get_adapter(kind, folder).layers)
    for row in doc["rows"]:
        assert row["selection_mismatches_slow"] == 0 and row["selection_mismatches_fast"] == 0 and row["within"]
        assert row["slow_tokens"] == 16 and row["fast_tokens"] == 16
        assert set(row["max_abs_diff"]) == {"gates", "routed", "shared", "output", "expert_outputs", "fast_gates"}
        assert row["smallest_gap_at_kth_place"] >= 0


def test_the_layers_of_the_parity_check_are_the_first_the_middle_and_the_last(folder, kind):
    adapter = get_adapter(kind, folder)
    assert fm.parity_layers(adapter) == sorted({adapter.layers[0], adapter.layers[1], adapter.layers[-1]})

    class Many:
        layers = tuple(range(0, 60, 2))

    assert fm.parity_layers(Many()) == [0, 30, 58]  # type: ignore[arg-type]


def test_parity_fails_and_says_so_when_the_reference_gates_are_wrong(parity_world, monkeypatch):
    kind, folder, out = parity_world
    adapter_class = type(get_adapter(kind, folder))
    original = adapter_class.reference

    def wrong(self, hidden, lw):
        ref = original(self, hidden, lw)
        from dataclasses import replace

        return replace(ref, gates=ref.gates * 1.05)

    monkeypatch.setattr(adapter_class, "reference", wrong)
    doc = fm.run_parity(kind, folder, out)
    assert not doc["passed"] and "outside the tolerance" in doc["summary"]
    with pytest.raises(fm.ModelsError, match="parity did not pass"):
        fm.require_parity(kind, folder, out)


def test_parity_fails_when_the_fast_routing_selects_other_experts(parity_world, monkeypatch):
    kind, folder, out = parity_world
    adapter_class = type(get_adapter(kind, folder))
    original = adapter_class.route

    def other(self, hidden, lw):
        routing = original(self, hidden, lw)
        from dataclasses import replace

        index = routing.index.clone()
        index[:, 0] = (index[:, 0] + 1) % EXPERTS
        return replace(routing, index=index)

    monkeypatch.setattr(adapter_class, "route", other)
    doc = fm.run_parity(kind, folder, out)
    assert not doc["passed"] and any(r["selection_mismatches_fast"] > 0 for r in doc["rows"])


def test_parity_fails_when_the_fast_expert_outputs_differ_from_the_reference(parity_world, monkeypatch):
    kind, folder, out = parity_world
    adapter_class = type(get_adapter(kind, folder))
    original = adapter_class.expert_outputs
    monkeypatch.setattr(adapter_class, "expert_outputs", lambda self, x, lw: original(self, x, lw) * 1.01)
    doc = fm.run_parity(kind, folder, out)
    assert not doc["passed"] and not all(r["within"] for r in doc["rows"])


def test_parity_needs_a_calibration_that_covers_the_layers_of_the_model(parity_world, tmp_path):
    kind, _, out = parity_world
    other = "nemotron" if kind == "gemma4" else "gemma4"
    other_folder = build_tiny(other, tmp_path / "other", quantize=False, dtype="float32")
    with pytest.raises(fm.ModelsError, match="the calibration run covers layers"):
        fm.run_parity(other, other_folder, out)


def test_parity_without_a_calibration_is_refused(folder, kind, tmp_path):
    with pytest.raises(fm.ModelsError, match=r"meta\.D1\.json not found|no finished run"):
        fm.run_parity(kind, folder, tmp_path)


def test_require_parity_accepts_a_passed_file_and_refuses_the_rest(parity_world, tmp_path):
    kind, folder, out = parity_world
    with pytest.raises(fm.ModelsError, match="not found: run `parity` first"):
        fm.require_parity(kind, folder, out)
    fm.run_parity(kind, folder, out)
    assert fm.require_parity(kind, folder, out)["passed"]
    # another snapshot
    other = tmp_path / "other"
    shutil.copytree(folder, other)
    config = json.loads((other / "config.json").read_text())
    config["touched"] = True
    (other / "config.json").write_text(json.dumps(config))
    with pytest.raises(fm.ModelsError, match="another model or another snapshot"):
        fm.require_parity(kind, other, out)
    # another calibration run
    meta = out / "calibration" / "meta.D1.json"
    doc = json.loads(meta.read_text())
    doc["touched"] = True
    meta.write_text(json.dumps(doc))
    with pytest.raises(fm.ModelsError, match="made from another calibration run"):
        fm.require_parity(kind, folder, out)


# ---- the command line ---------------------------------------------------------------------------------------------


def test_the_command_line_runs_the_facts_step_and_refuses_a_missing_folder(qfolder, folder, kind, tmp_path, capsys):
    out = tmp_path / "m"
    assert fm.main(["facts", "--model", kind, "--folder", str(qfolder), "--out", str(out), "--repo", "tiny/r"]) == 0
    assert (out / "facts.md").is_file()
    assert fm.main(["facts", "--model", kind, "--folder", str(tmp_path / "nope"), "--out", str(out)]) == 2
    assert "error:" in capsys.readouterr().err
    assert fm.main(["parity", "--model", kind, "--folder", str(folder), "--out", str(out)]) == 2


def test_sorted_selection_helper_is_the_one_the_comparisons_use():
    index = torch.tensor([[3, 1, 2]])
    gates = torch.tensor([[0.3, 0.1, 0.2]])
    ordered_index, ordered_gates = sort_by_expert(index, gates)
    assert ordered_index.tolist() == [[1, 2, 3]]
    np.testing.assert_allclose(ordered_gates.numpy(), [[0.1, 0.2, 0.3]])


def test_parity_fails_when_the_slow_reference_selects_other_experts(parity_world, monkeypatch):
    kind, folder, out = parity_world
    adapter_class = type(get_adapter(kind, folder))
    original = adapter_class.reference

    def other(self, hidden, lw):
        from dataclasses import replace

        ref = original(self, hidden, lw)
        index = ref.index.clone()
        index[:, 0] = (index[:, 0] + 1) % EXPERTS
        return replace(ref, index=index)

    monkeypatch.setattr(adapter_class, "reference", other)
    doc = fm.run_parity(kind, folder, out)
    assert not doc["passed"] and any(r["selection_mismatches_slow"] > 0 for r in doc["rows"])


def test_the_tie_counter_counts_ties_on_the_scores_it_is_given():
    from expert_soup.calibrate import TieCounter
    from expert_soup.models.base import RoutedParts

    counter = TieCounter(None, {0: lambda x: mx.zeros_like(x)})  # every row of 4 scores is tied at place 2
    x = mx.array([[[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]]])
    counter.sink(0, x, RoutedParts(mx.zeros((1, 2, 2), dtype=mx.int32), None, None, None))
    assert (counter.examined[0], counter.ties[0], counter.k) == (2, 2, 2)


# ---- the diagnostic of the selections that differ at an exact tie -------------------------------------------------


def test_the_tie_rows_list_the_tokens_where_two_selections_differ_and_say_which_are_exact_ties():
    from expert_soup.feas_models import tie_rows

    # k = 2. Token 0: values 5 3 3 1 -> experts 1 and 2 tie for the second place; the module took 2, the reference 1.
    # Token 1: no tie, the selections agree. Token 2: no tie, but the selections differ (a real mismatch).
    scores = torch.tensor([[1.0, 3.0, 3.0, 5.0], [9.0, 1.0, 2.0, 3.0], [4.0, 1.0, 0.0, 2.0]])
    reference = torch.tensor([[3, 1], [0, 3], [0, 3]])
    module = torch.tensor([[2, 3], [3, 0], [3, 0]])
    module[2] = torch.tensor([0, 1])
    rows = tie_rows(scores, reference, module, 2)
    assert rows["exact_tie_tokens"] == 1 and rows["mismatch_tokens"] == 2
    first, second = rows["mismatches"]
    assert first["token"] == 0 and first["exact_tie"] is True and first["tied_experts"] == [1, 2]
    assert first["reference_selects"] == [1, 3] and first["module_selects"] == [2, 3]
    assert first["ranking_values"] == [3.0, 3.0]
    assert second["token"] == 2 and second["exact_tie"] is False and second["tied_experts"] == [3, 1]
    assert rows["mismatches_not_at_an_exact_tie"] == 1


def test_the_tie_diagnostic_of_a_passing_model_finds_no_mismatch_and_writes_its_own_file(parity_world):
    kind, folder, out = parity_world
    assert fm.run_parity(kind, folder, out)["passed"]
    doc = fm.run_parity_ties(kind, folder, out)
    assert (out / "parity_tie_gates.json").is_file() and doc["model"] == kind
    assert [r["layer"] for r in doc["layers"]] == list(get_adapter(kind, folder).layers)
    assert all(r["mismatch_tokens"] == 0 and r["mismatches"] == [] and r["tokens"] == 16 for r in doc["layers"])
    assert all(r["exact_tie_tokens"] >= 0 for r in doc["layers"])


def test_the_tie_diagnostic_needs_a_calibration_and_does_not_replace_parity(parity_world, tmp_path):
    kind, folder, out = parity_world
    with pytest.raises(fm.ModelsError, match=r"meta\.D1\.json not found|no finished run"):
        fm.run_parity_ties(kind, folder, tmp_path)
    assert not (out / "parity.json").exists()  # nothing here wrote a parity file


# ---- I6 at exact ties (A0.30, corrected by A0.31) -------------------------------------------------------------------


def test_the_selection_comparison_by_hand():
    """k = 3. The ranking values of five tokens and the selections of the reference and of the model's own gate."""
    from expert_soup.feas_models import compare_selection

    ranking = torch.tensor(
        [
            [9.0, 7.0, 5.0, 5.0, 1.0, 0.0],  # token 0: experts 2 and 3 tie at place 3
            [9.0, 7.0, 5.0, 5.0, 1.0, 0.0],  # token 1: the same ranking, the sets are equal
            [9.0, 7.0, 5.0, 4.0, 1.0, 0.0],  # token 2: no tie, the sets differ (expert 2 against expert 3)
            [9.0, 7.0, 5.0, 5.0, 5.0, 0.0],  # token 3: experts 2, 3 and 4 tie at place 3
            [9.0, 7.0, 5.0, 5.0, 1.0, 1.0],  # token 4: tie at place 3, but the model took expert 4 (value 1)
        ]
    )
    reference = torch.tensor([[0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2]])
    module = torch.tensor([[1, 0, 3], [2, 1, 0], [3, 1, 0], [4, 0, 1], [0, 1, 4]])
    result = compare_selection(ranking, reference, module, 3)
    assert result["same"].tolist() == [False, True, False, False, False]
    assert result["tie_only"].tolist() == [True, False, False, True, False]
    assert result["fail"].tolist() == [False, False, True, False, True]
    assert result["exact_tie"].tolist() == [True, True, False, True, True]
    # a pair tied at place k + 1 only: the reference took expert 3 (value 4) and not expert 2 (value 5), a real error
    late = compare_selection(
        torch.tensor([[9.0, 7.0, 5.0, 4.0, 4.0, 0.0]]), torch.tensor([[0, 1, 3]]), torch.tensor([[0, 1, 4]]), 3
    )
    assert late["fail"].tolist() == [True] and late["tie_only"].tolist() == [False]


def test_the_gates_are_compared_expert_by_expert_on_the_common_experts():
    from expert_soup.feas_models import common_gate_difference

    reference_index = torch.tensor([[0, 1, 2], [0, 1, 2]])
    reference_gates = torch.tensor([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]])
    module_index = torch.tensor([[2, 0, 3], [1, 0, 2]])  # token 0: expert 3 instead of 1; token 1: the same set
    module_gates = torch.tensor([[0.2, 0.5, 0.3], [0.3, 0.5, 0.25]])
    # token 0: experts 0 and 2 are common and agree; token 1: expert 2 differs by 0.05
    assert common_gate_difference(reference_index, reference_gates, module_index, module_gates, 4) == pytest.approx(
        0.05
    )
    assert common_gate_difference(reference_index, reference_gates, module_index[:1], module_gates[:1], 4) == 0.0


def test_the_gates_are_compared_only_on_the_tokens_of_the_mask_when_one_is_given():
    """A0.31: the gates of a token where the sets differ are not compared (the gates are normalized over the selected
    experts, so another expert changes every gate of the token)."""
    from expert_soup.feas_models import common_gate_difference

    reference_index = torch.tensor([[0, 1, 2], [0, 1, 2]])
    reference_gates = torch.tensor([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]])
    module_index = torch.tensor([[2, 0, 3], [1, 0, 2]])
    module_gates = torch.tensor([[0.9, 0.1, 0.3], [0.3, 0.5, 0.25]])  # token 0: experts 0 and 2 differ by 0.4 and 0.7
    args = (reference_index, reference_gates, module_index, module_gates, 4)
    assert common_gate_difference(*args) == pytest.approx(0.7)
    assert common_gate_difference(*args, rows=torch.tensor([False, True])) == pytest.approx(0.05)
    assert common_gate_difference(*args, rows=torch.tensor([True, False])) == pytest.approx(0.7)
    assert common_gate_difference(*args, rows=torch.tensor([False, False])) == 0.0


def tie_injected(monkeypatch, adapter_class, *, tied: bool):
    """Make the reference rank experts `a` and `b` (the k-th and the (k+1)-th of token 0) and select `b` instead of
    `a`, with equal ranking values when `tied` and with their own values when not."""
    from dataclasses import replace

    original = adapter_class.route

    def route(self, hidden, lw):
        routing = original(self, hidden, lw)
        order = torch.sort(routing.scores[0], descending=True).indices
        a, b = int(order[self.top_k - 1]), int(order[self.top_k])
        index, scores = routing.index.clone(), routing.scores.clone()
        row = (index[0] == a).nonzero().flatten()
        index[0, row] = b
        if tied:
            scores[0, b] = scores[0, a]
        return replace(routing, index=index, scores=scores)

    monkeypatch.setattr(adapter_class, "route", route)


def test_parity_passes_when_the_selections_differ_only_at_an_exact_tie(parity_world, monkeypatch):
    kind, folder, out = parity_world
    tie_injected(monkeypatch, type(get_adapter(kind, folder)), tied=True)
    doc = fm.run_parity(kind, folder, out)
    assert doc["passed"], doc["summary"]
    row = doc["rows"][0]
    assert row["selection_mismatches_fast"] >= 1 and row["tie_mismatches_fast"] >= 1
    assert row["mismatches_not_at_tie_fast"] == 0 and row["exact_tie_tokens_fast"] >= 1
    assert "tie" in doc["summary"] and doc["tie_rule"].startswith("A0.31")


def test_parity_fails_when_the_selections_differ_and_the_values_are_not_tied(parity_world, monkeypatch):
    kind, folder, out = parity_world
    tie_injected(monkeypatch, type(get_adapter(kind, folder)), tied=False)
    doc = fm.run_parity(kind, folder, out)
    assert not doc["passed"]
    assert doc["rows"][0]["mismatches_not_at_tie_fast"] >= 1 and doc["rows"][0]["tie_mismatches_fast"] == 0


def test_every_row_of_parity_reports_its_tie_counts(parity_world):
    kind, folder, out = parity_world
    doc = fm.run_parity(kind, folder, out)
    for row in doc["rows"]:
        for key in (
            "exact_tie_tokens_slow", "exact_tie_tokens_fast", "tie_mismatches_slow", "tie_mismatches_fast",
            "mismatches_not_at_tie_slow", "mismatches_not_at_tie_fast",
        ):  # fmt: skip
            assert isinstance(row[key], int) and row[key] >= 0


def test_the_tie_rows_carry_the_gates_of_both_selections_when_they_are_given():
    from expert_soup.feas_models import tie_rows

    ranking = torch.tensor([[9.0, 5.0, 5.0, 1.0]])
    reference, module = torch.tensor([[0, 1]]), torch.tensor([[2, 0]])
    rows = tie_rows(
        ranking,
        reference,
        module,
        2,
        reference_gates=torch.tensor([[0.6, 0.4]]),
        module_gates=torch.tensor([[0.3, 0.7]]),
    )
    (mismatch,) = rows["mismatches"]
    assert mismatch["reference_gates"] == {"0": pytest.approx(0.6), "1": pytest.approx(0.4)}
    assert mismatch["module_gates"] == {"2": pytest.approx(0.3), "0": pytest.approx(0.7)}
    assert mismatch["common_gate_difference"] == pytest.approx(0.1)  # expert 0: 0.6 against 0.7
    assert "reference_gates" not in tie_rows(ranking, reference, module, 2)["mismatches"][0]


def test_the_tie_diagnostic_passes_the_gates_of_the_model_to_the_rows(parity_world, monkeypatch):
    kind, folder, out = parity_world
    tie_injected(monkeypatch, type(get_adapter(kind, folder)), tied=True)
    doc = fm.run_parity_ties(kind, folder, out)
    first = doc["layers"][0]
    assert first["mismatch_tokens"] >= 1
    assert {"reference_gates", "module_gates", "common_gate_difference"} <= set(first["mismatches"][0])


def module_tie_with_another_output(monkeypatch, adapter_class):
    """The model's own gate takes expert `b` for expert `a` on token 0, the reference ranks them equal, and the model's
    layer output for that token differs (it used another expert): the output of that token is not comparable."""
    from dataclasses import replace

    import numpy as np

    original_route, original_module = adapter_class.route, adapter_class.mlx_module

    def route(self, hidden, lw):
        routing = original_route(self, hidden, lw)
        order = torch.sort(routing.scores[0], descending=True).indices
        a, b = int(order[self.top_k - 1]), int(order[self.top_k])
        scores = routing.scores.clone()
        scores[0, b] = scores[0, a]
        return replace(routing, scores=scores)

    def mlx_module(self, lw):
        run = original_module(self, lw)

        def wrapped(h):
            out = dict(run(h))
            routing = original_route(self, torch.from_numpy(np.array(h)).float(), lw)
            order = torch.sort(routing.scores[0], descending=True).indices
            a, b = int(order[self.top_k - 1]), int(order[self.top_k])
            index = np.array(out["index"]).copy()
            index[0][index[0] == a] = b
            out["index"] = mx.array(index)
            for key in ("routed", "output"):
                changed = np.array(out[key]).copy()
                changed[0] += 1.0  # another expert, another output
                out[key] = mx.array(changed)
            return out

        return wrapped

    monkeypatch.setattr(adapter_class, "route", route)
    monkeypatch.setattr(adapter_class, "mlx_module", mlx_module)


def test_the_layer_output_of_a_token_where_the_runtimes_took_tied_experts_is_not_compared(parity_world, monkeypatch):
    kind, folder, out = parity_world
    module_tie_with_another_output(monkeypatch, type(get_adapter(kind, folder)))
    doc = fm.run_parity(kind, folder, out)
    row = doc["rows"][0]
    assert (
        row["tie_mismatches_slow"] >= 1 and row["tie_mismatches_fast"] >= 1 and row["mismatches_not_at_tie_slow"] == 0
    )
    assert row["max_abs_diff"]["routed"] < 1e-3 and row["max_abs_diff"]["output"] < 1e-3
    assert doc["passed"], doc["summary"]


def shift_module_gates(monkeypatch, adapter_class, *, token: int, by: float = 0.5):
    """The model's own module returns gates that are `by` too large on `token` (the selection is not touched)."""
    import numpy as np

    original = adapter_class.mlx_module

    def mlx_module(self, lw):
        run = original(self, lw)

        def wrapped(h):
            out = dict(run(h))
            gates = np.array(out["gates"]).copy()
            gates[token] += by
            out["gates"] = mx.array(gates)
            return out

        return wrapped

    monkeypatch.setattr(adapter_class, "mlx_module", mlx_module)


def test_the_gates_of_a_token_where_the_runtimes_took_tied_experts_are_not_compared(parity_world, monkeypatch):
    """A0.31: at a token where the sets differ at a tie, the gates of the common experts may differ (the normalization
    runs over the selected experts); only the exact tie at place k is checked there."""
    kind, folder, out = parity_world
    adapter_class = type(get_adapter(kind, folder))
    module_tie_with_another_output(monkeypatch, adapter_class)
    shift_module_gates(monkeypatch, adapter_class, token=0)
    doc = fm.run_parity(kind, folder, out)
    row = doc["rows"][0]
    assert row["tie_mismatches_slow"] >= 1 and row["tie_mismatches_fast"] >= 1
    assert row["exact_tie_tokens_slow"] >= 1 and row["exact_tie_tokens_fast"] >= 1
    assert row["max_abs_diff"]["gates"] < row["limit"]["gates"]
    assert row["max_abs_diff"]["fast_gates"] < row["limit"]["fast_gates"]
    assert doc["passed"], doc["summary"]


def test_the_gates_of_a_token_with_equal_sets_are_still_compared(parity_world, monkeypatch):
    kind, folder, out = parity_world
    adapter_class = type(get_adapter(kind, folder))
    module_tie_with_another_output(monkeypatch, adapter_class)  # token 0: the sets differ at a tie
    shift_module_gates(monkeypatch, adapter_class, token=1)  # token 1: equal sets, other gates
    doc = fm.run_parity(kind, folder, out)
    row = doc["rows"][0]
    assert row["max_abs_diff"]["gates"] > row["limit"]["gates"]
    assert row["max_abs_diff"]["fast_gates"] > row["limit"]["fast_gates"]
    assert not doc["passed"] and "outside the tolerance" in doc["summary"]


# ---- a second calibration draw (A0.32): the next unused prompts of the sources of draw D1 ---------------------------


def test_a_second_draw_takes_the_next_prompts_of_the_first_draws_sources_and_is_named_draw_2(
    folder, kind, items, tmp_path
):
    out = tmp_path / "second" / "calibration"
    cfg = calibration_config(folder, kind, out, items, draw=2, item_draw=1, skip=1, per_source=2)
    assert fm.run_calibration(cfg, source=FakeSource(), tokenizer=FakeTokenizer()) == (6, 6)
    run = CalibrationFolder(out, draw=2)
    assert run.meta["draw"] == 2 and run.meta["prompts"]["count"] == 6
    assert (
        run.meta["item_draw"] == 1 and run.meta["skip"] == 1 and run.meta["item_file"]["name"] == "calibration.D1.json"
    )
    assert run.meta["probe"]["seed"] == 2
    wanted = [list(pair) for pair in select_calibration_ids(items, 1, 2, skip=1)]
    lines = [json.loads(line) for line in (out / "completions.D2.jsonl").read_text().splitlines()]
    assert [[r["source"], r["id"]] for r in lines] == wanted
    assert not {tuple(w) for w in wanted} & set(select_calibration_ids(items, 1, 1))


def test_a_first_draw_records_that_it_skipped_nothing(calibrated):
    meta = CalibrationFolder(calibrated, draw=1).meta
    assert meta["item_draw"] == 1 and meta["skip"] == 0


def test_the_calibrate_command_takes_the_draw_the_item_draw_and_the_skip():
    args = fm.build_parser().parse_args(
        [
            "calibrate",
            "--model",
            "gemma4",
            "--folder",
            "f",
            "--out",
            "o",
            "--draw",
            "2",
            "--item-draw",
            "1",
            "--skip",
            "32",
        ]
    )
    assert (args.draw, args.item_draw, args.skip) == (2, 1, 32)
    default = fm.build_parser().parse_args(["calibrate", "--model", "gemma4", "--folder", "f", "--out", "o"])
    assert (default.draw, default.item_draw, default.skip) == (1, None, 0)
