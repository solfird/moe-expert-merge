"""The calibration runner: one draw of calibration prompts through the 4-bit model with the taps, greedy completions,
per-layer statistics (our file, and HOPE's HDF5 file), constants, the shared probe, the completions file of the leakage
audit, the count of exact ties at the k-th place of the top-k, and a meta file. Resumable per prompt, deterministic.

The tests run on the tiny 4-bit fixture with a fake item file and a fake dataset source (no network)."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from calibrate_support import DRAW, IDS, REPOS, FakeSource, FakeTokenizer, item_file, tables
from mlx_support import save_checkpoint

from expert_soup.stats import LayerStats

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup import calibrate  # noqa: E402
from expert_soup.calibrate import (  # noqa: E402
    CalibrationError,
    CalibrationFolder,
    CalibrationSettings,
    TieCounter,
    calibrate_draw,
    load_calibration_texts,
    prompts_from_texts,
    tie_count,
)
from expert_soup.mlx_side import RECIPE_4BIT, convert_checkpoint, load_folder  # noqa: E402
from expert_soup.mlx_taps import (  # noqa: E402
    CalibrationPrompt,
    ProbeSampler,
    StatsCollector,
    eos_ids_of,
    run_calibration,
)

SCALE_TOL = 1e-4  # share of the largest magnitude, as in tests/test_mlx_taps.py (different batching, float32 sums)
PROBE = 16  # the tiny fixture sees far fewer than 2,048 tokens
# ---- the item file ---------------------------------------------------------------------------------------------


def test_the_calibration_texts_are_read_through_the_loader_of_draw_items_in_file_order(tmp_path):
    items = item_file(tmp_path / "items")
    texts = load_calibration_texts(items, DRAW, FakeSource())
    assert [(t.source, t.id) for t in texts] == [(s, i) for s in ("code", "math", "general") for i in IDS[s]]
    data = tables()
    assert texts[0].text == data["code"]["instruction"][5]
    assert texts[3].text == data["math"]["question"][11]
    context_free = [r for r, c in enumerate(data["general"]["context"]) if c == ""]
    assert texts[6].text == data["general"]["instruction"][context_free[3]]  # position 3 after the filter
    assert texts[7].text == data["general"]["instruction"][context_free[0]]


def test_the_text_of_an_item_must_match_its_recorded_hash_and_the_message_names_file_and_item(tmp_path):
    items = item_file(tmp_path / "items")
    data = tables()
    data["math"]["question"][2] = "a different question altogether"
    with pytest.raises(CalibrationError, match=r"calibration\.D1\.json.*math.*item 2.*hash"):
        load_calibration_texts(items, DRAW, FakeSource(data))


def test_a_filtered_item_whose_recorded_row_disagrees_with_its_position_is_refused(tmp_path):
    def edit(content):
        content["sources"][2]["items"][0]["row"] = 3  # position 3 is row 4

    items = item_file(tmp_path / "items", edit=edit)
    with pytest.raises(CalibrationError, match=r"general.*item 3.*row"):
        load_calibration_texts(items, DRAW, FakeSource())


def test_a_dataset_revision_other_than_the_one_in_the_file_is_refused(tmp_path):
    items = item_file(tmp_path / "items")
    other = FakeSource(revisions={REPOS["code"]: "changed", REPOS["math"]: "rev-math", REPOS["general"]: "rev-general"})
    with pytest.raises(CalibrationError, match="revision"):
        load_calibration_texts(items, DRAW, other)


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda c: c.update(role="design"), "role"),
        (lambda c: c.update(draw=2), "draw"),
        (lambda c: c.update(count=10), "count"),
        (lambda c: c["sources"].pop(), "sources"),
        (lambda c: c["sources"][0].update(name="poetry"), "poetry"),
        (lambda c: c["sources"][0].update(dataset="someone/else"), "dataset"),
        (lambda c: c["sources"][1].update(ids=[1, 2, 3]), "ids"),
        (lambda c: c["sources"][1].update(count=4), "count"),
    ],
)
def test_an_item_file_that_is_not_a_calibration_draw_of_the_protocol_is_refused(tmp_path, edit, message):
    items = item_file(tmp_path / "items", edit=edit)
    with pytest.raises(CalibrationError, match=message):
        load_calibration_texts(items, DRAW, FakeSource())


def test_a_missing_item_file_is_refused_with_its_path(tmp_path):
    with pytest.raises(CalibrationError, match=r"calibration\.D4\.json"):
        load_calibration_texts(tmp_path, 4, FakeSource())


def test_prompts_are_the_chat_template_of_the_evaluation_applied_to_the_raw_text(tmp_path):
    items = item_file(tmp_path / "items")
    texts = load_calibration_texts(items, DRAW, FakeSource())
    prompts = prompts_from_texts(FakeTokenizer(), texts)
    assert [(p.source, p.id) for p in prompts] == [(t.source, t.id) for t in texts]
    expected = FakeTokenizer().encode("<u> " + texts[0].text + " <a>", add_special_tokens=False)
    assert list(prompts[0].token_ids) == expected


# ---- ties at the k-th place -----------------------------------------------------------------------------------


def test_a_tie_at_the_kth_place_is_equality_of_the_kth_and_the_next_probability():
    probs = mx.array([[0.4, 0.2, 0.2, 0.1, 0.1], [0.4, 0.3, 0.2, 0.05, 0.05], [0.25, 0.25, 0.25, 0.25, 0.0]])
    assert tie_count(probs, 1) == (3, 1)  # only row 2 has places 1 and 2 equal
    assert tie_count(probs, 2) == (3, 2)  # row 0: 0.2 = 0.2 at places 2 and 3; row 2: 0.25 = 0.25
    assert tie_count(probs, 3) == (3, 1)  # row 2 only: 0.2 against 0.1 (row 0) and 0.05 (row 1) are not ties
    assert tie_count(probs, 4) == (3, 2)  # row 0: 0.1 = 0.1 at places 4 and 5; row 1: 0.05 = 0.05; row 2: 0.25 > 0


def test_ties_are_counted_on_the_probabilities_of_the_models_own_dtype():
    """bf16 has 8 bits of mantissa: two probabilities of float32 that differ by 1e-4 are one value in bf16."""
    a = mx.array([[0.5, 0.2000, 0.2001, 0.1]], dtype=mx.float32)
    assert tie_count(a, 2) == (1, 0)
    assert tie_count(a.astype(mx.bfloat16), 2) == (1, 1)


def test_a_tie_needs_a_next_place():
    with pytest.raises(ValueError, match="experts"):
        tie_count(mx.ones((2, 4)), 4)


@pytest.fixture(scope="module")
def q4(tmp_path_factory, wide_model):
    root = tmp_path_factory.mktemp("calibrate")
    save_checkpoint(wide_model, root / "hf")
    convert_checkpoint(root / "hf", root / "q4", RECIPE_4BIT)
    return root / "q4"


@pytest.fixture()
def model(q4):
    return load_folder(q4)


def test_every_token_ties_when_the_router_gives_every_expert_the_same_score(q4, tmp_path):
    """Router rows all zero: all 8 probabilities are equal, so every token ties at the 2nd place of the top-2."""
    from mlx.utils import tree_flatten, tree_unflatten

    loaded = load_folder(q4)
    flat = dict(tree_flatten(loaded.model.parameters()))
    for layer in range(2):
        for part in ("weight", "scales", "biases"):  # the router is quantized: zero the packed form and its scales
            key = f"language_model.model.layers.{layer}.mlp.gate.{part}"
            flat[key] = mx.zeros_like(flat[key])
    loaded.model.update(tree_unflatten(list(flat.items())))
    counter = TieCounter(loaded.model)
    from expert_soup.mlx_taps import tapped

    with tapped(loaded.model, counter.sink):
        loaded.model(mx.array([[3, 9, 27, 1, 5, 7, 8]]))
    assert counter.examined == {0: 7, 1: 7} and counter.ties == {0: 7, 1: 7}


def test_the_tie_counter_counts_on_the_stock_model_and_resets_nothing_between_calls(model):
    from expert_soup.mlx_taps import tapped

    counter = TieCounter(model.model)
    ids = mx.array([[3, 9, 27, 1, 5, 7, 8, 12]])
    with tapped(model.model, counter.sink):
        model.model(ids)
        model.model(ids)
    assert counter.examined == {0: 16, 1: 16}
    assert all(0 <= counter.ties[layer] <= 16 for layer in (0, 1))


# ---- the run -------------------------------------------------------------------------------------------------


def settings(**kwargs) -> CalibrationSettings:
    return CalibrationSettings(**{"draw": DRAW, "max_new_tokens": 5, "probe_size": PROBE, **kwargs})


def make_prompts(tmp_path: Path) -> list[CalibrationPrompt]:
    items = item_file(tmp_path / "items")
    return prompts_from_texts(FakeTokenizer(), load_calibration_texts(items, DRAW, FakeSource()))


def run(model, prompts, out: Path, **kwargs):
    config = kwargs.pop("config", {})
    return calibrate_draw(
        model.model,
        prompts,
        kwargs.pop("settings", settings()),
        out,
        eos_ids=eos_ids_of(FakeTokenizer(), config),
        decode=FakeTokenizer().decode,
        identity={"model": "tiny"},
        **kwargs,
    )


def final_files(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}


def test_a_run_writes_the_documented_files_and_removes_its_state(model, tmp_path):
    result = run(model, make_prompts(tmp_path), tmp_path / "out")
    assert result.complete and result.done == 9 and result.total == 9
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "completions.D1.jsonl",
        "constants.D1.safetensors",
        "hope.D1.h5",
        "layer_stats.D1.safetensors",
        "meta.D1.json",
        "probe.D1.safetensors",
    ]


def test_the_statistics_equal_those_of_the_committed_collector_on_the_same_prompts(model, tmp_path):
    """Same prompts, same generation: the totals equal `StatsCollector` of `mlx_taps` (counts exactly, sums up to the
    float rounding of the batching), and the shared probe is the same set of tokens."""
    prompts = make_prompts(tmp_path)
    run(model, prompts, tmp_path / "out")
    reference = StatsCollector(model.model, probe_size=PROBE, probe_seed=DRAW)
    records = run_calibration(
        model.model,
        prompts,
        max_new_tokens=5,
        eos_ids=eos_ids_of(FakeTokenizer()),
        decode=FakeTokenizer().decode,
        collector=reference,
    )
    folder = CalibrationFolder(tmp_path / "out")
    expected = reference.finish()
    for layer in range(2):
        got, want = folder.layer_stats(layer), expected[layer]
        assert got.total_tokens == want.total_tokens > 0
        assert torch.equal(got.coselect_counts, want.coselect_counts)
        for name in ("norm_prod_sums", "gate_sums", "norm_sums", "gate_norm_sums", "output_sums"):
            a, b = getattr(got, name), getattr(want, name)
            assert float((a - b).abs().max()) <= SCALE_TOL * max(float(b.abs().max()), 1e-9), name
        probe = folder.probe(layer)
        assert torch.equal(probe, reference.probe(layer))
        assert folder.probe_positions(layer).tolist() == reference.probe_indices(layer).tolist()
    assert folder.probe_positions(0).tolist() == folder.probe_positions(1).tolist(), "every layer reads one set"
    assert len(set(folder.probe_positions(0).tolist())) == PROBE
    lines = (tmp_path / "out" / "completions.D1.jsonl").read_text().splitlines()
    assert [json.loads(line)["text"] for line in lines] == [r.text for r in records]


def test_the_completions_file_is_read_by_the_leakage_audit(model, tmp_path):
    from soup_eval.items import draw_items

    draw_items()  # puts tools/ on sys.path
    import leakage_audit

    run(model, make_prompts(tmp_path), tmp_path / "out")
    read = leakage_audit.read_completions(tmp_path / "out" / "completions.D1.jsonl")
    assert sorted(read) == sorted((s, i) for s in IDS for i in IDS[s])
    assert all(isinstance(text, str) for text in read.values())


def test_the_hope_file_holds_the_statistics_in_the_format_of_hope(model, tmp_path):
    run(model, make_prompts(tmp_path), tmp_path / "out")
    folder = CalibrationFolder(tmp_path / "out")
    with h5py.File(tmp_path / "out" / "hope.D1.h5") as f:
        assert sorted(f, key=lambda n: int(n.split("_")[1])) == ["layer_0", "layer_1"]
        for layer in range(2):
            stats = folder.layer_stats(layer)
            group = f[f"layer_{layer}"]
            assert int(group["total_tokens"][()]) == stats.total_tokens
            assert np.array_equal(group["coselect_counts"][()], stats.coselect_counts.numpy())
            assert np.array_equal(group["norm_prod_sums"][()], stats.norm_prod_sums.numpy())
            assert group["gate_norm_sums"].dtype == np.float64


def test_the_layer_inputs_are_what_the_build_reads(model, tmp_path):
    run(model, make_prompts(tmp_path), tmp_path / "out")
    folder = CalibrationFolder(tmp_path / "out")
    inputs = folder.layer_inputs(1)
    stats = folder.layer_stats(1)
    assert inputs.counts.dtype == torch.int64 and torch.equal(inputs.counts, stats.counts())
    assert inputs.reap.dtype == torch.float64 and torch.equal(inputs.reap, stats.reap_scores())
    assert inputs.constants.dtype == torch.float32 and inputs.constants.shape == (8, 64)
    assert torch.equal(inputs.constants, stats.constants())
    assert inputs.probe.dtype == torch.float32 and inputs.probe.shape == (PROBE, 64)


def test_the_meta_file_records_the_settings_the_counts_and_the_ties(model, tmp_path):
    run(model, make_prompts(tmp_path), tmp_path / "out", extra_meta=calibrate.item_file_meta(tmp_path / "items", DRAW))
    meta = json.loads((tmp_path / "out" / "meta.D1.json").read_text())
    assert meta["draw"] == 1 and meta["probe"] == {"size": PROBE, "seed": 1, "positions_per_layer": PROBE}
    assert meta["settings"]["max_new_tokens"] == 5 and meta["prompts"]["count"] == 9
    assert meta["prompts"]["by_source"] == {"code": 3, "math": 3, "general": 3}
    assert meta["prompts"]["order"] == "item file order: code, math, general"
    assert meta["completions"]["stopped_by_limit"] + meta["completions"]["stopped_by_eos"] == 9
    assert meta["ties"]["k"] == 2 and set(meta["ties"]["per_layer"]) == {"0", "1"}
    assert meta["ties"]["examined"] == sum(v["examined"] for v in meta["ties"]["per_layer"].values()) > 0
    assert meta["ties"]["count"] == sum(v["ties"] for v in meta["ties"]["per_layer"].values())
    assert meta["category_counts"] == {"general": {"brainstorming": 2, "open_qa": 1}}
    assert meta["item_file"]["name"] == "calibration.D1.json" and len(meta["item_file"]["sha256"]) == 64
    assert meta["identity"] == {"model": "tiny"}
    assert set(meta["files"]) == {
        "completions.D1.jsonl",
        "constants.D1.safetensors",
        "hope.D1.h5",
        "layer_stats.D1.safetensors",
        "probe.D1.safetensors",
    }
    for name, digest in meta["files"].items():
        assert hashlib.sha256((tmp_path / "out" / name).read_bytes()).hexdigest() == digest


def test_the_probe_is_2048_positions_with_the_draw_number_as_seed_unless_told_otherwise():
    default = CalibrationSettings(draw=3, max_new_tokens=4)
    assert default.probe_size == 2048 == calibrate.PROBE_SIZE
    assert calibrate.probe_seed(3) == 3
    assert ProbeSampler(default.probe_size, calibrate.probe_seed(3)).seed == 3


# ---- determinism and resumption ------------------------------------------------------------------------------------


def test_two_runs_give_the_same_bytes_in_every_file(model, tmp_path):
    prompts = make_prompts(tmp_path)
    run(model, prompts, tmp_path / "a")
    run(model, prompts, tmp_path / "b")
    assert final_files(tmp_path / "a") == final_files(tmp_path / "b")


@pytest.mark.parametrize("every", [1, 2, 4])
def test_a_run_stopped_after_some_prompts_and_resumed_equals_an_uninterrupted_run(model, tmp_path, every):
    prompts = make_prompts(tmp_path)
    run(model, prompts, tmp_path / "whole", settings=settings(checkpoint_every=every))
    first = run(model, prompts, tmp_path / "cut", settings=settings(checkpoint_every=every), stop_after=3)
    assert not first.complete and first.done == 3
    assert not any(p.name.endswith((".h5", ".jsonl")) for p in (tmp_path / "cut").iterdir()), "nothing final yet"
    second = run(model, prompts, tmp_path / "cut", settings=settings(checkpoint_every=every))
    assert second.complete and second.done == 9
    assert final_files(tmp_path / "cut") == final_files(tmp_path / "whole")
    assert not (tmp_path / "cut" / "_state").exists()


def test_a_crash_inside_a_prompt_loses_that_prompt_only(model, tmp_path):
    prompts = make_prompts(tmp_path)
    run(model, prompts, tmp_path / "whole")
    calls = {"n": 0}

    def decode(ids):
        calls["n"] += 1
        if calls["n"] == 4:
            raise RuntimeError("the machine went to sleep")
        return FakeTokenizer().decode(ids)

    with pytest.raises(RuntimeError, match="sleep"):
        calibrate_draw(
            model.model, prompts, settings(), tmp_path / "crash", eos_ids={1}, decode=decode, identity={"model": "tiny"}
        )
    progress = json.loads((tmp_path / "crash" / "_state" / "progress.json").read_text())
    assert progress["done"] == 3
    run(model, prompts, tmp_path / "crash")
    assert final_files(tmp_path / "crash") == final_files(tmp_path / "whole")


@pytest.mark.parametrize(
    "change, message",
    [
        ({"settings": {"max_new_tokens": 6}}, "max_new_tokens"),
        ({"settings": {"flush_tokens": 7}}, "flush_tokens"),
        ({"identity": {"model": "other"}}, "identity"),
        ({"prompts": "drop"}, "prompts"),
    ],
)
def test_a_resumed_run_must_be_the_run_that_started_the_folder(model, tmp_path, change, message):
    prompts = make_prompts(tmp_path)
    run(model, prompts, tmp_path / "out", stop_after=2)
    kwargs = {}
    if "settings" in change:
        kwargs["settings"] = settings(**change["settings"])
    if "identity" in change:
        kwargs["identity"] = change["identity"]
    use = prompts[:-1] if change.get("prompts") == "drop" else prompts
    with pytest.raises(CalibrationError, match=message):
        calibrate_draw(
            model.model,
            use,
            kwargs.get("settings", settings()),
            tmp_path / "out",
            eos_ids={1},
            decode=FakeTokenizer().decode,
            identity=kwargs.get("identity", {"model": "tiny"}),
        )


def test_a_finished_folder_is_never_overwritten(model, tmp_path):
    prompts = make_prompts(tmp_path)
    run(model, prompts, tmp_path / "out")
    before = final_files(tmp_path / "out")
    with pytest.raises(FileExistsError, match=r"meta\.D1\.json"):
        run(model, prompts, tmp_path / "out")
    assert final_files(tmp_path / "out") == before


def test_a_finished_folder_is_not_continued_even_if_a_state_folder_was_left_beside_it(model, tmp_path):
    """A crash after the meta file was written and before the state was removed leaves both."""
    prompts = make_prompts(tmp_path)
    run(model, prompts, tmp_path / "out")
    before = final_files(tmp_path / "out")
    (tmp_path / "out" / "_state").mkdir()
    (tmp_path / "out" / "_state" / "progress.json").write_text("{}")
    with pytest.raises(FileExistsError, match=r"meta\.D1\.json"):
        run(model, prompts, tmp_path / "out")
    assert final_files(tmp_path / "out") == before


def test_a_final_file_that_is_already_there_stops_the_run_before_any_work(model, tmp_path):
    prompts = make_prompts(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "completions.D1.jsonl").write_text("kept\n")
    with pytest.raises(FileExistsError, match=r"completions\.D1\.jsonl"):
        run(model, prompts, tmp_path / "out")
    assert not (tmp_path / "out" / "_state").exists()
    assert (tmp_path / "out" / "completions.D1.jsonl").read_text() == "kept\n"


def test_the_token_limit_and_the_end_of_sequence_rule_follow_the_taps_module(model, tmp_path):
    prompts = make_prompts(tmp_path)
    run(model, prompts, tmp_path / "zero", settings=settings(max_new_tokens=0))
    meta = json.loads((tmp_path / "zero" / "meta.D1.json").read_text())
    assert meta["completions"]["stopped_by_limit"] == 9 and meta["completions"]["generated_tokens"] == 0
    lines = (tmp_path / "zero" / "completions.D1.jsonl").read_text().splitlines()
    assert all(json.loads(line)["text"] == "" for line in lines)
    with pytest.raises(ValueError, match="max_new_tokens"):
        run(model, prompts, tmp_path / "neg", settings=settings(max_new_tokens=-1))


def test_a_run_with_no_prompt_or_too_few_tokens_for_the_probe_is_refused_before_it_starts_or_when_it_ends(
    model, tmp_path
):
    with pytest.raises(CalibrationError, match="no prompt"):
        run(model, [], tmp_path / "none")
    prompts = make_prompts(tmp_path)
    with pytest.raises(ValueError, match="probe"):
        run(model, prompts[:1], tmp_path / "few", settings=settings(probe_size=10_000))
    assert not any(p.name == "meta.D1.json" for p in (tmp_path / "few").iterdir())


def test_the_same_prompt_twice_is_refused_before_any_work(model, tmp_path):
    prompts = make_prompts(tmp_path)
    with pytest.raises(CalibrationError, match="appears twice"):
        run(model, [*prompts, prompts[0]], tmp_path / "dup")
    assert not (tmp_path / "dup").exists()


def test_the_settings_are_checked():
    for bad in ({"draw": 0}, {"max_new_tokens": -1}, {"probe_size": 0}, {"flush_tokens": 0}, {"checkpoint_every": 0}):
        with pytest.raises(CalibrationError):
            CalibrationSettings(**{"draw": 1, "max_new_tokens": 1, **bad})


# ---- reading a run back --------------------------------------------------------------------------------------


def test_a_calibration_file_changed_after_the_run_is_refused_on_reading(model, tmp_path):
    run(model, make_prompts(tmp_path), tmp_path / "out")
    path = tmp_path / "out" / "constants.D1.safetensors"
    path.write_bytes(path.read_bytes() + b"\x00")
    with pytest.raises(CalibrationError, match=r"constants\.D1\.safetensors.*changed"):
        CalibrationFolder(tmp_path / "out")


def test_a_folder_with_several_draws_needs_the_draw_to_be_named(model, tmp_path):
    out = tmp_path / "out"
    run(model, make_prompts(tmp_path), out)
    items2 = item_file(tmp_path / "items2", draw=2)
    prompts2 = prompts_from_texts(FakeTokenizer(), load_calibration_texts(items2, 2, FakeSource()))
    run(model, prompts2, out, settings=settings(draw=2))
    with pytest.raises(CalibrationError, match="draw"):
        CalibrationFolder(out)
    assert CalibrationFolder(out, draw=2).meta["draw"] == 2
    assert CalibrationFolder(out, draw=2).meta_path == out / "meta.D2.json"
    assert CalibrationFolder(out, draw=1).meta["draw"] == 1
    with pytest.raises(CalibrationError, match="D3"):
        CalibrationFolder(out, draw=3)


def test_a_folder_without_a_meta_file_is_refused(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(CalibrationError, match="meta"):
        CalibrationFolder(tmp_path / "empty")


def test_a_layer_that_is_not_in_the_run_is_refused(model, tmp_path):
    run(model, make_prompts(tmp_path), tmp_path / "out")
    with pytest.raises(CalibrationError, match="layer 5"):
        CalibrationFolder(tmp_path / "out").layer_inputs(5)


def test_the_state_of_the_collector_survives_a_round_trip_exactly(model, tmp_path):
    """The resumption rests on this: save the collector after some prompts, restore it into a new one, and both go on
    to the same totals."""
    prompts = make_prompts(tmp_path)
    ids = {p.id: p for p in prompts}
    assert ids
    a = calibrate.PromptCollector(model.model, probe_size=PROBE, probe_seed=DRAW)
    from expert_soup.mlx_taps import greedy_generate, tapped

    with tapped(model.model, a.sink):
        for p in prompts[:3]:
            greedy_generate(model.model, p.token_ids, 4, {1})
            a.end_prompt()
    b = calibrate.PromptCollector(model.model, probe_size=PROBE, probe_seed=DRAW)
    b.restore(a.state())
    with tapped(model.model, a.sink):
        for p in prompts[3:5]:
            greedy_generate(model.model, p.token_ids, 4, {1})
            a.end_prompt()
    with tapped(model.model, b.sink):
        for p in prompts[3:5]:
            greedy_generate(model.model, p.token_ids, 4, {1})
            b.end_prompt()
    sa, sb = a.state(), b.state()
    assert sorted(sa) == sorted(sb)
    assert all(np.array_equal(sa[k], sb[k]) for k in sa)
    assert any(k.endswith("probe.rows") for k in sa) and any(k.endswith("ties.count") for k in sa)
    assert isinstance(a.finish()[0], LayerStats)
