"""The real-model checks, tested on the tiny fixture. The lead runs them on the real model; here each check is run on a
tiny vendor folder and its tiny 4-bit conversion, once where it must PASS and once for each way it must FAIL.

Every check prints one PASS or FAIL line, writes a JSON result and carries a memory and disk estimate in its help."""

import json
import shutil
import tomllib
from pathlib import Path

import pytest
import torch
from assemble_support import write_vendor_folder
from mlx_support import plan_all

from expert_soup.plan import plans_to_json

pytestmark = pytest.mark.mlx
mx = pytest.importorskip("mlx.core")
mlx_lm = pytest.importorskip("mlx_lm")

from expert_soup import real_checks  # noqa: E402
from expert_soup.assemble import assemble_folder  # noqa: E402
from expert_soup.mlx_side import RECIPE_4BIT, ConvertRecipe, convert_checkpoint  # noqa: E402
from expert_soup.real_checks import CheckRefused, main  # noqa: E402

GIB = 1 << 30


@pytest.fixture(scope="module")
def world(tmp_path_factory, wide_model, wide_calibrated):
    root = tmp_path_factory.mktemp("real_checks")
    vendor = write_vendor_folder(wide_model, root / "vendor", dtype="float32", layout="vendor")
    full = convert_checkpoint(vendor, root / "full", RECIPE_4BIT)
    return root, vendor, full, wide_calibrated


def tokenizer_folder(src: Path, dst: Path) -> Path:
    """The tiny tokenizer files with a chat template that renders `t7 <content> t8` (thinking off adds nothing)."""
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.safetensors", "*.index.json"))
    config = json.loads((dst / "tokenizer_config.json").read_text())
    config["chat_template"] = (
        "{% for m in messages %}t7 {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}t8{% endif %}"
    )
    (dst / "tokenizer_config.json").write_text(json.dumps(config))
    (dst / "config.json").write_text(json.dumps({"eos_token_id": [1]}))
    return dst


# ---- the pinned versions are the ones of pyproject.toml ------------------------------------------------------------


def test_the_pinned_versions_of_the_tokenizer_check_are_the_pins_of_pyproject_and_amendment_a0_14():
    pyproject = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())
    pins = {"transformers": "5.2.0"}
    for requirement in pyproject["project"]["optional-dependencies"]["mlx"]:
        name, version = requirement.split("==")
        pins[name] = version
    for requirement in pyproject["project"]["dependencies"]:
        if requirement.startswith("transformers=="):
            pins["transformers"] = requirement.split("==")[1]
    assert real_checks.PINNED_VERSIONS == pins == {"transformers": "5.2.0", "mlx": "0.32.4", "mlx-lm": "0.32.2"}


# ---- tokenizer -----------------------------------------------------------------------------------------------


def test_the_tokenizer_check_loads_renders_a_fixed_message_and_passes(world, tmp_path):
    folder = tokenizer_folder(world[2], tmp_path / "tok")
    result = real_checks.check_tokenizer(
        folder, message="t5 t6", expected_text="t7 t5 t6 t8", expected_ids=[7, 5, 6, 8], expected_eos={1}
    )
    assert result.passed and result.name == "tokenizer"
    assert result.details["rendered"] == "t7 t5 t6 t8" and result.details["ids"] == [7, 5, 6, 8]
    assert result.details["eos_ids"] == [1] and result.details["versions"]["transformers"] == "5.2.0"


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"expected_text": "t7 t5 t6 t9"}, "rendered"),
        ({"expected_ids": [7, 5, 6, 9]}, "ids"),
        ({"expected_eos": {1, 2}}, "eos_ids"),
        ({"pins": {"transformers": "5.2.1"}}, "versions"),
    ],
)
def test_the_tokenizer_check_fails_on_each_difference_and_names_it(world, tmp_path, kwargs, field):
    base = {"message": "t5 t6", "expected_text": "t7 t5 t6 t8", "expected_ids": [7, 5, 6, 8], "expected_eos": {1}}
    result = real_checks.check_tokenizer(tokenizer_folder(world[2], tmp_path / "tok"), **{**base, **kwargs})
    assert not result.passed and field in result.summary
    assert result.details["rendered"] == "t7 t5 t6 t8", "the rendered text is shown whatever the verdict"


def test_the_expected_values_of_the_real_tokenizer_are_the_ones_computed_from_its_files():
    """Computed offline with the `tokenizers` library from tokenizer.json and the template of Qwen/Qwen3.5-35B-A3B
    (chat_template.jinja, rendered with thinking off); `<|im_end|>` and `<|endoftext|>` are the ids of the
    `eos_token_id` list of generation_config.json."""
    assert real_checks.EXPECTED_TEXT == (
        "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert real_checks.FIXED_MESSAGE == "What is 2 + 2?"
    assert len(real_checks.EXPECTED_IDS) == 20 and real_checks.EXPECTED_IDS[0] == 248045
    assert real_checks.EXPECTED_IDS[11] == 248046 and real_checks.EXPECTED_IDS[-2] == 248069
    assert frozenset({248046, 248044}) == real_checks.EXPECTED_EOS


# ---- convert-full ----------------------------------------------------------------------------------------------


def test_convert_full_converts_with_the_fixed_recipe_and_checks_the_result(world, tmp_path):
    _, vendor, full, _ = world
    result = real_checks.check_convert_full(vendor, tmp_path / "full", free_bytes=10 * GIB)
    assert result.passed, result.summary
    from expert_soup.assemble import FullFolder

    assert FullFolder(tmp_path / "full").num_experts == 8 == result.details["experts"]
    assert result.details["layers"] == 2 and result.details["total_size"] > 0
    from assemble_support import raw_tensors

    assert raw_tensors(tmp_path / "full") == raw_tensors(full)  # the same conversion as the tested path


def test_convert_full_refuses_an_existing_output_and_too_little_disk_before_converting(world, tmp_path):
    _, vendor, _, _ = world
    (tmp_path / "there").mkdir()
    with pytest.raises(FileExistsError):
        real_checks.check_convert_full(vendor, tmp_path / "there", free_bytes=10 * GIB)
    needed = real_checks.estimate_conversion_bytes(vendor)
    with pytest.raises(CheckRefused, match="free"):
        real_checks.check_convert_full(vendor, tmp_path / "out", free_bytes=needed - 1)
    assert not (tmp_path / "out").exists()


def test_convert_full_fails_when_the_converted_folder_does_not_hold_the_fixed_recipe(world, tmp_path):
    _, vendor, _, _ = world

    def eight_bit(src, dst, recipe):
        return convert_checkpoint(src, dst, ConvertRecipe(quantize=True, router_bits=8))

    result = real_checks.check_convert_full(vendor, tmp_path / "out", free_bytes=10 * GIB, convert=eight_bit)
    assert not result.passed and "quantization" in result.summary


def test_the_conversion_estimate_is_a_share_of_the_vendor_size_taken_from_its_index(world):
    _, vendor, _, _ = world
    total = json.loads((vendor / "model.safetensors.index.json").read_text())["metadata"]["total_size"]
    assert real_checks.estimate_conversion_bytes(vendor) == int(total * real_checks.CONVERSION_RATIO)
    assert 0.28 < real_checks.CONVERSION_RATIO <= 0.35  # the public conversion is 20.39 GB of 71.90 GB, 0.284


# ---- compare-public --------------------------------------------------------------------------------------------


def modified_copy(src: Path, dst: Path, edit) -> Path:
    shutil.copytree(src, dst)
    tensors = mx.load(str(dst / "model.safetensors"))
    edit(tensors)
    mx.save_safetensors(str(dst / "model.safetensors"), tensors, metadata={"format": "mlx"})
    return dst


def test_compare_public_passes_on_identical_folders_and_reports_the_bits_of_the_router(world, tmp_path):
    _, _, full, _ = world
    public = shutil.copytree(full, tmp_path / "public")
    result = real_checks.check_compare_public(full, public)
    assert result.passed and result.details["differences"] == []
    assert result.details["tensors"] == {"ours": 92, "public": 92, "compared": 92}
    router = result.details["router_bits"]
    assert router["ours"]["mlp.gate"] == {"4": 2} and router["public"]["mlp.shared_expert_gate"] == {"4": 2}
    assert result.details["per_layer_quantization"] == {"ours": {}, "public": {}}


def test_compare_public_lists_every_kind_of_difference(world, tmp_path):
    _, _, full, _ = world
    key = "language_model.model.layers.1.mlp.switch_mlp.up_proj.weight"

    def edit(tensors):
        tensors[key] = tensors[key] + mx.array(1, dtype=mx.uint32)  # bytes differ
        tensors["language_model.model.layers.0.mlp.gate.scales"] = tensors[
            "language_model.model.layers.0.mlp.gate.scales"
        ].astype(mx.float32)  # dtype differs
        tensors["language_model.model.layers.1.mlp.gate.biases"] = tensors[
            "language_model.model.layers.1.mlp.gate.biases"
        ][:4]  # shape differs
        del tensors["language_model.model.norm.weight"]  # only in ours
        tensors["vision_tower.extra.weight"] = mx.zeros((2, 2))  # only in the public folder

    public = modified_copy(full, tmp_path / "public", edit)
    result = real_checks.check_compare_public(full, public)
    kinds = {d["name"]: d["kind"] for d in result.details["differences"]}
    assert not result.passed
    assert kinds == {
        key: "bytes",
        "language_model.model.layers.0.mlp.gate.scales": "dtype",
        "language_model.model.layers.1.mlp.gate.biases": "shape",
        "language_model.model.norm.weight": "missing in public",
        "vision_tower.extra.weight": "missing in ours",
    }
    changed = next(d for d in result.details["differences"] if d["name"] == key)
    assert changed["differing_bytes"] > 0


def test_compare_public_says_when_the_router_and_the_shared_gate_are_8_bit_in_the_public_folder(world, tmp_path):
    root, vendor, full, _ = world
    public = convert_checkpoint(vendor, root / "public_r8", ConvertRecipe(quantize=True, router_bits=8))
    result = real_checks.check_compare_public(full, public)
    assert not result.passed
    assert result.details["router_bits"]["ours"]["mlp.gate"] == {"4": 2}
    assert result.details["router_bits"]["public"]["mlp.gate"] == {"8": 2}
    assert result.details["router_bits"]["public"]["mlp.shared_expert_gate"] == {"8": 2}
    assert "language_model.model.layers.0.mlp.gate" in result.details["per_layer_quantization"]["public"]
    names = {d["name"] for d in result.details["differences"]}
    assert "language_model.model.layers.0.mlp.gate.weight" in names


# ---- parity (I6 on the weights of a layer) --------------------------------------------------------------------


def test_parity_passes_on_the_tiny_model_for_random_and_captured_hidden_states(world):
    _, vendor, full, _ = world
    result = real_checks.check_parity(
        vendor, full, layers=[0, 1], tokens=40, seed=0, tolerance=1e-5, prompt_ids=[3, 9, 27, 1, 5, 7, 8, 12, 40]
    )
    assert result.passed, result.summary
    rows = result.details["rows"]
    assert {(r["layer"], r["inputs"]) for r in rows} == {(0, "random"), (0, "prompt"), (1, "random"), (1, "prompt")}
    assert all(r["selection_mismatches"] == 0 and r["tokens"] > 0 for r in rows)
    assert {r["tokens"] for r in rows} == {40, 9}
    for name in ("gates", "routed", "shared", "output"):
        assert all(0 <= r["max_abs_diff"][name] <= r["limit"][name] for r in rows)
    assert all(r["gate_sum_deviation"] < 1e-6 for r in rows)
    assert result.details["tolerance"] == 1e-5


def test_parity_fails_when_the_tolerance_is_below_what_the_two_implementations_agree_to(world):
    _, vendor, full, _ = world
    result = real_checks.check_parity(
        vendor, full, layers=[1], tokens=40, seed=0, tolerance=1e-12, prompt_ids=[3, 9, 27, 1, 5]
    )
    assert not result.passed and "exceeds" in result.summary


def test_parity_fails_when_the_reference_selects_other_experts(world, monkeypatch):
    _, vendor, full, _ = world
    real = real_checks.moe_block_reference

    def other_router(hidden, w):
        from dataclasses import replace

        return real(hidden, replace(w, router=torch.flip(w.router, dims=[0])))

    monkeypatch.setattr(real_checks, "moe_block_reference", other_router)
    result = real_checks.check_parity(
        vendor, full, layers=[0], tokens=40, seed=0, tolerance=1e-5, prompt_ids=[3, 9, 27, 1, 5]
    )
    assert not result.passed and "selected" in result.summary
    assert any(r["selection_mismatches"] > 0 for r in result.details["rows"])


def test_parity_refuses_a_layer_that_is_not_a_moe_layer_and_a_prompt_without_tokens(world):
    _, vendor, full, _ = world
    with pytest.raises(CheckRefused, match="layer 5"):
        real_checks.check_parity(vendor, full, layers=[5], tokens=8, seed=0, tolerance=1e-5, prompt_ids=[1, 2])
    with pytest.raises(CheckRefused, match="layers"):
        real_checks.check_parity(vendor, full, layers=[], tokens=8, seed=0, tolerance=1e-5, prompt_ids=[1, 2])
    with pytest.raises(CheckRefused, match="prompt"):
        real_checks.check_parity(vendor, full, layers=[0], tokens=8, seed=0, tolerance=1e-5, prompt_ids=[])


def test_parity_reads_only_the_tensors_of_the_requested_layer(world, monkeypatch):
    _, vendor, full, _ = world
    from expert_soup import assemble

    reads = []
    real = assemble.VendorFolder.layer

    def spy(self, layer):
        reads.append(layer)
        return real(self, layer)

    monkeypatch.setattr(assemble.VendorFolder, "layer", spy)
    real_checks.check_parity(vendor, full, layers=[1], tokens=8, seed=0, tolerance=1e-5, prompt_ids=[3, 9, 27])
    assert reads == [1]


# ---- i7 -------------------------------------------------------------------------------------------------------


def plans_file(tmp_path: Path, calibrated, arm: str, target: int = 6) -> tuple[Path, list]:
    plans = plan_all(calibrated, arm, target)
    path = tmp_path / f"{arm}.json"
    path.write_text(plans_to_json(plans))
    return path, plans


@pytest.fixture()
def assembled(world, tmp_path):
    _, vendor, full, calibrated = world
    plans = plan_all(calibrated, "S4-avg", 6)
    out = tmp_path / "assembled"
    assemble_folder(vendor, full, plans, lambda i: calibrated[i].inputs, out)
    return out, plans


def test_i7_passes_when_every_kept_expert_is_identical_and_counts_what_it_compared(world, assembled):
    _, _, full, _ = world
    out, plans = assembled
    result = real_checks.check_i7(full, out, plans)
    assert result.passed, result.summary
    assert result.details["compared"] == result.details["expected"] == 2 * 2 * 4 * 3
    assert result.details["mismatches"] == [] and result.details["layers"] == 2


def test_i7_fails_and_names_layer_expert_and_tensor_when_a_kept_expert_differs(world, assembled, tmp_path):
    _, _, full, _ = world
    out, plans = assembled
    bad = tmp_path / "bad"
    key = "language_model.model.layers.1.mlp.switch_mlp.down_proj.weight"

    def edit(tensors):
        tensors[key] = mx.concatenate([tensors[key][:1] + mx.array(1, dtype=mx.uint32), tensors[key][1:]])

    modified_copy(out, bad, edit)
    result = real_checks.check_i7(full, bad, plans)
    assert not result.passed
    found = result.details["mismatches"]
    assert found == [{"layer": 1, "expert": plans[1].kept[0], "slot": 0, "tensor": "switch_mlp.down_proj.weight"}]


def test_i7_goes_one_layer_at_a_time_so_nothing_stays_loaded(world, assembled, monkeypatch):
    _, _, full, _ = world
    out, plans = assembled
    from expert_soup import mlx_side

    calls = []
    real = mlx_side.compare_kept_experts

    def spy(a, b, p):
        calls.append([x.layer for x in p])
        return real(a, b, p)

    monkeypatch.setattr(real_checks, "compare_kept_experts", spy)
    real_checks.check_i7(full, out, plans)
    assert calls == [[0], [1]]


def test_i7_fails_when_it_compared_fewer_tensors_than_it_should(world, tmp_path, assembled):
    """An unquantized folder has no scales and no biases: `compare_kept_experts` skips them. That is not a pass."""
    root, vendor, full, _ = world
    out, plans = assembled
    plain = convert_checkpoint(vendor, root / "plain_for_i7", ConvertRecipe(quantize=False))
    result = real_checks.check_i7(plain, plain, plans)
    assert not result.passed and "expected" in result.summary
    assert result.details["compared"] < result.details["expected"]
    assert out.exists() and full.exists()


def test_i7_refuses_a_family_b_plan(world, assembled):
    _, _, full, calibrated = world
    out, _ = assembled
    with pytest.raises(CheckRefused, match="family B"):
        real_checks.check_i7(full, out, plan_all(calibrated, "B-zero", 6))


def test_i7_expects_the_anchors_of_m_fold_to_be_skipped(world, tmp_path):
    _, vendor, full, calibrated = world
    plans = plan_all(calibrated, "M-fold", 6)
    out = tmp_path / "fold"
    assemble_folder(vendor, full, plans, lambda i: calibrated[i].inputs, out)
    result = real_checks.check_i7(full, out, plans)
    assert result.passed
    skipped = sum(len(p.anchors) for p in plans)
    assert skipped > 0 and result.details["expected"] == (2 * 6 - skipped) * 12


# ---- ties ---------------------------------------------------------------------------------------------------


def zero_router_folder(src: Path, dst: Path) -> Path:
    def edit(tensors):
        for layer in range(2):
            for part in ("weight", "scales", "biases"):
                key = f"language_model.model.layers.{layer}.mlp.gate.{part}"
                tensors[key] = mx.zeros_like(tensors[key])

    return modified_copy(src, dst, edit)


def test_ties_counts_every_token_when_the_router_cannot_tell_experts_apart(world, tmp_path):
    _, _, full, _ = world
    folder = zero_router_folder(full, tmp_path / "zero")
    result = real_checks.check_ties(folder, [[3, 9, 27, 1, 5, 7], [8, 12, 40]], max_tokens=64)
    assert result.passed
    assert result.details["examined"] == 2 * 9 and result.details["ties"] == 18
    assert result.details["k"] == 2 and result.details["per_layer"] == {"0": [9, 9], "1": [9, 9]}


def test_ties_on_the_unmodified_tiny_model_counts_within_the_tokens_it_saw(world):
    _, _, full, _ = world
    result = real_checks.check_ties(full, [[3, 9, 27, 1, 5, 7, 8, 12]], max_tokens=64)
    assert result.passed and result.details["examined"] == 16
    assert 0 <= result.details["ties"] <= 16 and result.details["tokens"] == 8


def test_ties_fails_when_the_taps_did_not_see_every_token_at_every_layer(world, monkeypatch):
    """The count is only a count if every (layer, token) pair was examined: a tap that missed a layer is a FAIL."""
    from expert_soup.calibrate import TieCounter

    _, _, full, _ = world
    real = TieCounter.sink

    def skip_layer_1(self, layer, x, parts):
        if layer != 1:
            real(self, layer, x, parts)

    monkeypatch.setattr(TieCounter, "sink", skip_layer_1)
    result = real_checks.check_ties(full, [[3, 9, 27, 1, 5, 7, 8, 12]], max_tokens=64)
    assert not result.passed and "examined" in result.summary


def test_ties_refuses_a_sequence_longer_than_the_limit_and_empty_input(world):
    _, _, full, _ = world
    with pytest.raises(CheckRefused, match="limit"):
        real_checks.check_ties(full, [[1] * 9], max_tokens=8)
    with pytest.raises(CheckRefused, match="no tokens"):
        real_checks.check_ties(full, [], max_tokens=8)
    with pytest.raises(CheckRefused, match="no tokens"):
        real_checks.check_ties(full, [[]], max_tokens=8)


# ---- the command line, the memory guard, the result file ---------------------------------------------------------


def run_cli(*argv: str) -> int:
    return main(list(argv))


def test_the_command_line_prints_one_pass_line_and_writes_a_json_result(world, assembled, tmp_path, capsys):
    _, _, full, calibrated = world
    out, _ = assembled
    plan_path, _ = plans_file(tmp_path, calibrated, "S4-avg")
    code = run_cli("i7", "--full", str(full), "--assembled", str(out), "--plan", str(plan_path),
                   "--result", str(tmp_path / "i7.json"))  # fmt: skip
    printed = capsys.readouterr().out.strip().splitlines()
    assert code == 0 and printed[-1].startswith("PASS i7:") and len([ln for ln in printed if "PASS" in ln]) == 1
    result = json.loads((tmp_path / "i7.json").read_text())
    assert result["check"] == "i7" and result["passed"] is True and result["details"]["compared"] == 48
    assert result["environment"]["mlx"] == "0.32.4"


def test_a_failing_check_prints_a_fail_line_and_exits_with_1(world, assembled, tmp_path, capsys):
    _, _, full, calibrated = world
    out, _ = assembled
    bad = modified_copy(
        out,
        tmp_path / "bad",
        lambda t: t.update(
            {
                "language_model.model.layers.0.mlp.gate.weight": t["language_model.model.layers.0.mlp.gate.weight"]
                + mx.array(1, dtype=mx.uint32)
            }
        ),
    )
    plan_path, _ = plans_file(tmp_path, calibrated, "S4-avg")
    code = run_cli("i7", "--full", str(full), "--assembled", str(bad), "--plan", str(plan_path),
                   "--result", str(tmp_path / "r.json"))  # fmt: skip
    assert code == 1 and capsys.readouterr().out.strip().splitlines()[-1].startswith("FAIL i7:")
    assert json.loads((tmp_path / "r.json").read_text())["passed"] is False


def test_an_existing_result_file_is_never_overwritten(world, tmp_path, capsys):
    _, _, full, _ = world
    (tmp_path / "r.json").write_text("keep")
    code = run_cli("tokenizer", "--folder", str(full), "--result", str(tmp_path / "r.json"))
    assert code == 2 and "r.json" in capsys.readouterr().err
    assert (tmp_path / "r.json").read_text() == "keep"


def test_a_refusal_exits_with_2_names_the_reason_and_writes_no_result(world, tmp_path, capsys):
    _, _, full, _ = world
    (tmp_path / "t.json").write_text("[]")
    code = run_cli(
        "ties", "--model", str(full), "--tokens-json", str(tmp_path / "t.json"), "--result", str(tmp_path / "r.json")
    )
    assert code == 2 and "no tokens" in capsys.readouterr().err and not (tmp_path / "r.json").exists()


def test_a_check_that_needs_more_memory_than_the_machine_has_is_refused_before_it_starts(
    world, tmp_path, capsys, monkeypatch
):
    _, _, full, _ = world
    monkeypatch.setattr(real_checks, "physical_memory_bytes", lambda: 8 * GIB)
    (tmp_path / "t.json").write_text("[[1, 2, 3]]")
    code = run_cli(
        "ties", "--model", str(full), "--tokens-json", str(tmp_path / "t.json"), "--result", str(tmp_path / "r.json")
    )
    err = capsys.readouterr().err
    assert code == 2 and "24" in err and "8" in err and "memory" in err
    assert not (tmp_path / "r.json").exists()


def test_the_mlx_memory_limit_is_set_below_the_physical_memory_and_put_back(world, tmp_path, monkeypatch):
    _, _, full, _ = world
    seen = []
    real = mx.set_memory_limit

    def spy(limit):
        seen.append(limit)
        return real(limit)

    monkeypatch.setattr(mx, "set_memory_limit", spy)
    monkeypatch.setattr(real_checks, "physical_memory_bytes", lambda: 64 * GIB)
    (tmp_path / "t.json").write_text("[[1, 2, 3]]")
    before = mx.get_memory_limit()
    assert (
        run_cli(
            "ties",
            "--model",
            str(full),
            "--tokens-json",
            str(tmp_path / "t.json"),
            "--result",
            str(tmp_path / "r.json"),
        )
        == 0
    )
    assert seen[0] == int(real_checks.MEMORY_FRACTION * 64 * GIB) and len(seen) == 2
    assert seen[1] == before


@pytest.mark.parametrize("check", ["tokenizer", "convert-full", "compare-public", "parity", "i7", "ties"])
def test_every_check_says_in_its_help_how_much_memory_and_disk_it_needs(check, capsys):
    assert main([check, "--help"]) == 0
    text = capsys.readouterr().out
    assert "Memory:" in text and "Disk:" in text and "estimate" in text.lower()
    assert " ".join(real_checks.ESTIMATES[check].split()) in " ".join(text.split())


def test_the_estimates_state_the_arithmetic_behind_each_number():
    for name, text in real_checks.ESTIMATES.items():
        assert "=" in text and "GiB" in text, name


def test_an_unknown_check_is_a_usage_error(capsys):
    assert run_cli("nonsense") == 2 and "invalid choice" in capsys.readouterr().err
