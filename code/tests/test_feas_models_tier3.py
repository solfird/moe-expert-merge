"""Tier 3 of A0.32 on the tiny Gemma snapshot: the plans, the spec files, the computed sizes."""

from __future__ import annotations

import json

import pytest
from calibrate_support import FakeSource, FakeTokenizer
from models_fixtures import *  # noqa: F403
from models_fixtures import KINDS, calibration_config  # noqa: F401

pytestmark = pytest.mark.mlx
pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup import feas_models_tier3 as t3  # noqa: E402
from expert_soup import gemma_arms as ga  # noqa: E402
from expert_soup.calibrate import CalibrationFolder  # noqa: E402
from expert_soup.feas_defs import FeasibilityError  # noqa: E402
from expert_soup.models import get_adapter  # noqa: E402
from expert_soup.plan import plans_from_json  # noqa: E402
from expert_soup.select import kept_by_reap  # noqa: E402

ARMS_50 = ("P-REAP", "B-zero", "B-soup1", "B-soup4-align", "S1-avg", "S1-rep", "S1-zero")


@pytest.fixture(scope="module")
def kind():
    return "gemma4"


@pytest.fixture(scope="module")
def adapter(folder):
    return get_adapter("gemma4", folder)


def build(folder, calibrated, tmp_path, arm="B-soup1", rate=50, name="out"):
    out = tmp_path / name
    t3.build_arm(folder, calibrated, arm, rate, out)
    return out


@pytest.mark.parametrize("arm", ARMS_50)
def test_every_arm_is_built_at_50_percent_into_a_plan_and_a_spec(folder, calibrated, tmp_path, arm):
    out = build(folder, calibrated, tmp_path, arm)
    plan_path, spec_path = t3.plan_path(out, arm, 50), t3.spec_path(out, arm, 50)
    plans = plans_from_json(plan_path.read_text())
    spec = ga.load_arm_spec(spec_path)
    assert [p.layer for p in plans] == sorted(spec.layers) == [0, 1, 2]
    assert {p.arm for p in plans} == {arm} and spec.arm == arm and spec.rate == 50
    for plan in plans:
        assert spec.layers[plan.layer].removed == plan.removed and spec.layers[plan.layer].groups == plan.groups
    provenance = json.loads(plan_path.read_text())["provenance"]
    assert provenance["arm"] == arm and provenance["rate_percent"] == 50 and provenance["draw"] == 1
    assert json.loads(spec_path.read_text())["plan_sha256"] == ga.sha256_of(plan_path)


def test_the_kept_set_is_the_reap_kept_set_of_the_calibration(folder, calibrated, tmp_path, adapter):
    out = build(folder, calibrated, tmp_path, "B-zero")
    cal = CalibrationFolder(calibrated, draw=1)
    for plan in plans_from_json(t3.plan_path(out, "B-zero", 50).read_text()):
        assert plan.kept == kept_by_reap(cal.layer_inputs(plan.layer).reap, 8)


def test_the_stock_soups_give_up_one_kept_expert_for_their_slot(folder, calibrated, tmp_path):
    out = build(folder, calibrated, tmp_path, "S1-avg")
    for plan in plans_from_json(t3.plan_path(out, "S1-avg", 50).read_text()):
        assert len(plan.kept) == 7 and plan.groups == (plan.removed,)


def test_the_four_groups_are_built_on_the_removed_experts(folder, calibrated, tmp_path):
    out = build(folder, calibrated, tmp_path, "B-soup4-align")
    for plan in plans_from_json(t3.plan_path(out, "B-soup4-align", 50).read_text()):
        assert len(plan.kept) == 8 and len(plan.groups) == 4
        assert sorted(m for g in plan.groups for m in g) == list(plan.removed)


def test_75_percent_removed_keeps_four_experts_of_the_sixteen(folder, calibrated, tmp_path):
    out = build(folder, calibrated, tmp_path, "B-soup1", rate=75)
    assert all(len(p.kept) == 4 for p in plans_from_json(t3.plan_path(out, "B-soup1", 75).read_text()))
    assert ga.load_arm_spec(t3.spec_path(out, "B-soup1", 75)).rate == 75


def test_a_build_is_deterministic_to_the_byte(folder, calibrated, tmp_path):
    a = build(folder, calibrated, tmp_path, "B-soup4-align", name="a")
    b = build(folder, calibrated, tmp_path, "B-soup4-align", name="b")
    assert t3.plan_path(a, "B-soup4-align", 50).read_bytes() == t3.plan_path(b, "B-soup4-align", 50).read_bytes()
    spec_a, spec_b = t3.spec_path(a, "B-soup4-align", 50), t3.spec_path(b, "B-soup4-align", 50)
    assert spec_a.read_text() == spec_b.read_text()
    assert spec_a.with_suffix(".safetensors").read_bytes() == spec_b.with_suffix(".safetensors").read_bytes()


def test_a_build_never_overwrites(folder, calibrated, tmp_path):
    out = build(folder, calibrated, tmp_path, "B-zero")
    with pytest.raises(FileExistsError):
        t3.build_arm(folder, calibrated, "B-zero", 50, out)


def test_an_arm_that_a0_32_does_not_run_at_that_rate_is_refused(folder, calibrated, tmp_path):
    with pytest.raises(ga.ArmError, match="50"):
        t3.build_arm(folder, calibrated, "S1-avg", 75, tmp_path / "x")
    with pytest.raises(ga.ArmError, match="not an arm"):
        t3.build_arm(folder, calibrated, "S4-avg", 50, tmp_path / "y")


def test_a_missing_model_folder_or_calibration_is_refused(folder, calibrated, tmp_path):
    with pytest.raises(t3.Tier3Error, match="folder"):
        t3.build_arm(tmp_path / "none", calibrated, "B-zero", 50, tmp_path / "x")
    with pytest.raises(t3.Tier3Error, match="calibration"):
        t3.build_arm(folder, tmp_path / "none", "B-zero", 50, tmp_path / "y")


# ---- computed sizes ----------------------------------------------------------------------------------------------


def test_sizes_are_computed_from_the_shapes_and_follow_the_arm(qfolder, tmp_path):
    adapter = get_adapter("gemma4", qfolder)
    sizes = {arm: t3.computed_size(adapter, arm, 50) for arm in (*ARMS_50, "Full")}
    full, per = sizes["Full"]["bytes"], sizes["Full"]["expert_bytes"]
    layers, removed = len(adapter.layers), 8
    row = sizes["Full"]["router_row_bytes"]
    assert sizes["P-REAP"]["bytes"] == full - layers * removed * (per + row)
    assert sizes["S1-avg"]["bytes"] == sizes["S1-rep"]["bytes"] == sizes["P-REAP"]["bytes"]  # equal budget
    assert sizes["S1-zero"]["bytes"] == sizes["P-REAP"]["bytes"]
    assert sizes["B-zero"]["bytes"] == sizes["P-REAP"]["bytes"] + layers * removed * row
    assert sizes["B-soup1"]["bytes"] == sizes["B-zero"]["bytes"] + layers * 1 * per
    assert sizes["B-soup4-align"]["bytes"] == sizes["B-zero"]["bytes"] + layers * 4 * per
    assert all(isinstance(v["bytes"], int) for v in sizes.values())
    with pytest.raises(ga.ArmError):
        t3.computed_size(adapter, "S1-avg", 75)


# ---- the prompts the harness sends -------------------------------------------------------------------------------

from soup_eval.items import Item  # noqa: E402


class GemmaLikeTokenizer:
    """Renders the way the template of Gemma 4 does: with thinking off the model turn opens with an empty thought."""

    def __init__(self, honours_thinking: bool = True) -> None:
        self.honours = honours_thinking

    def apply_chat_template(self, messages, **options):
        assert options["tokenize"] is False and options["add_generation_prompt"] is True
        text = f"<bos><|turn>user\n{messages[0]['content']}<turn|>\n<|turn>model\n"
        if self.honours and not options["enable_thinking"]:
            text += "<|channel>thought\n<channel|>"
        return text

    def encode(self, text, add_special_tokens=True):
        return [len(w) for w in text.split()]

    def decode(self, ids):
        return f"{len(ids)} tokens"


FIRST_ITEMS = {
    "math": Item("math", "design", 7, {"question": "What is 2+2?", "answer": "#### 4"}),
    "code": Item("code", "design", 11, {"text": "Add one.", "test_list": ["assert f(1) == 2"]}),
    "short_qa": Item("short_qa", "design", 3, {"context": "Paris is in France.", "question": "Where is Paris?"}),
    "classification": Item("classification", "design", 5, {"text": "Stocks rose.", "label": 2}),
}


def test_the_first_prompt_of_each_family_is_printed_as_the_model_sees_it(tmp_path):
    text = t3.render_prompts(GemmaLikeTokenizer(), FIRST_ITEMS)
    for family, item in FIRST_ITEMS.items():
        assert f"## {family}, item {item.item_id}" in text
    assert "enable_thinking=False" in text and "add_generation_prompt=True" in text
    assert text.count("<|channel>thought\n<channel|>") == 4
    assert "Solve step by step" in text and "Reply with the complete code in one Python code block." in text
    assert "Classify this news item" in text


def test_a_template_that_ignores_the_thinking_switch_is_refused():
    with pytest.raises(t3.Tier3Error, match="enable_thinking"):
        t3.render_prompts(GemmaLikeTokenizer(honours_thinking=False), FIRST_ITEMS)


def test_the_prompts_file_is_written_once_and_a_different_one_is_refused(tmp_path):
    out = tmp_path / "prompts.txt"
    loader = FIRST_ITEMS.__getitem__
    t3.run_prompts(None, tmp_path, out, tokenizer=GemmaLikeTokenizer(), load=loader)
    assert "## math, item 7" in out.read_text()
    t3.run_prompts(None, tmp_path, out, tokenizer=GemmaLikeTokenizer(), load=loader)  # the same content: left alone
    other = {**FIRST_ITEMS, "math": FIRST_ITEMS["code"]}
    with pytest.raises(FeasibilityError, match="differs"):
        t3.run_prompts(None, tmp_path, out, tokenizer=GemmaLikeTokenizer(), load=other.__getitem__)


# ---- the command line --------------------------------------------------------------------------------------------


def test_build_and_parity_from_the_command_line(folder, calibrated, tmp_path, capsys):
    out = tmp_path / "tier3"
    common = ["--folder", str(folder), "--calibration", str(calibrated), "--arm", "S1-rep", "--rate", "50"]
    assert t3.main(["build", *common, "--out", str(out)]) == 0
    assert t3.spec_path(out, "S1-rep", 50).is_file()
    assert t3.main(["parity", *common, "--out", str(out)]) == 0
    assert "PASS" in capsys.readouterr().out
    assert t3.main(["build", *common, "--out", str(out)]) == 2  # the files exist
    assert "exists" in capsys.readouterr().err


def test_the_command_line_names_what_it_refuses(folder, calibrated, tmp_path, capsys):
    bad = ["build", "--folder", str(tmp_path / "none"), "--calibration", str(calibrated), "--arm", "B-zero"]
    assert t3.main([*bad, "--rate", "50", "--out", str(tmp_path / "o")]) == 2
    assert "none" in capsys.readouterr().err
    no_rate = ["build", "--folder", str(folder), "--calibration", str(calibrated), "--arm", "S1-avg"]
    assert t3.main([*no_rate, "--rate", "75", "--out", str(tmp_path / "p")]) == 2
    assert "S1-avg" in capsys.readouterr().err


def test_a_parity_that_fails_exits_with_one_and_says_so(folder, calibrated, tmp_path, monkeypatch, capsys):
    out = tmp_path / "tier3"
    common = ["--folder", str(folder), "--calibration", str(calibrated), "--arm", "B-soup1", "--rate", "50"]
    assert t3.main(["build", *common, "--out", str(out)]) == 0
    original = ga.arm_reference
    monkeypatch.setattr(
        ga,
        "arm_reference",
        lambda *a: original(*a).__class__(
            *(f * 1.1 if i == 3 else f for i, f in enumerate(original(*a).__dict__.values()))
        ),
    )
    assert t3.main(["parity", *common, "--out", str(out)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_a_build_stops_before_any_work_when_its_files_exist(folder, calibrated, tmp_path, monkeypatch):
    out = tmp_path / "out"
    t3.plan_path(out, "B-soup1", 50).parent.mkdir(parents=True)
    t3.plan_path(out, "B-soup1", 50).write_text("a plan is there")

    def work(*args, **kwargs):
        raise RuntimeError("the build started to work")

    monkeypatch.setattr(ga, "build_layer_arm", work)
    with pytest.raises(FileExistsError, match="exists"):
        t3.build_arm(folder, calibrated, "B-soup1", 50, out)


def test_a_calibration_of_other_layers_than_the_model_is_refused_by_the_build(folder, calibrated, tmp_path):
    import shutil

    other = tmp_path / "cal"
    shutil.copytree(calibrated, other)
    meta = json.loads((other / "meta.D1.json").read_text())
    meta["layers"] = meta["layers"][:2]
    (other / "meta.D1.json").write_text(json.dumps(meta))
    with pytest.raises(t3.Tier3Error, match="covers layers"):
        t3.build_arm(folder, other, "B-zero", 50, tmp_path / "x")


def test_the_similarity_is_computed_only_for_the_arms_that_group_by_it(folder, calibrated, tmp_path, monkeypatch):
    calls = []
    original = t3.probe_similarity_from_outputs
    monkeypatch.setattr(t3, "probe_similarity_from_outputs", lambda *a: calls.append(1) or original(*a))
    build(folder, calibrated, tmp_path, "B-soup1", name="a")
    build(folder, calibrated, tmp_path, "S1-avg", name="b")
    assert calls == []
    build(folder, calibrated, tmp_path, "B-soup4-align", name="c")
    assert len(calls) == 3  # one per layer of the tiny model


def test_sizes_refuse_a_model_whose_layers_differ_in_size():
    class Tensor:
        def __init__(self, nbytes):
            self.nbytes = nbytes

    class Folder:
        folder = "fake"

        def __init__(self):
            self.sizes = {}
            for layer, scale in ((0, 1), (1, 2)):
                p = f"{t3.PREFIX}{layer}."
                for m in ("gate_proj", "up_proj", "down_proj"):
                    self.sizes[f"{p}experts.switch_glu.{m}.weight"] = 16 * 10 * scale
                self.sizes[f"{p}router.proj.weight"] = 16 * 4
                self.sizes[f"{p}router.per_expert_scale"] = 16 * 2

        def names(self):
            return sorted(self.sizes)

        def has(self, name):
            return name in self.sizes

        def array(self, name):
            return Tensor(self.sizes[name])

    class Fake:
        folder = Folder()
        num_experts = 16
        layers = (0, 1)

    with pytest.raises(t3.Tier3Error, match="differ in size"):
        t3.computed_size(Fake(), "Full", 0)


# ---- a second calibration draw (A0.32) ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def second(folder, items, tmp_path_factory):
    """A calibration run named draw 2: the next prompts of the sources of draw D1."""
    from expert_soup import feas_models as fm

    out = tmp_path_factory.mktemp("second") / "calibration"
    cfg = calibration_config(folder, "gemma4", out, items, draw=2, item_draw=1, skip=1, per_source=2)
    assert fm.run_calibration(cfg, source=FakeSource(), tokenizer=FakeTokenizer()) == (6, 6)
    return out


def test_a_second_draw_is_built_into_files_named_for_it_and_its_statistics(folder, second, tmp_path):
    out = tmp_path / "tier3.D2"
    t3.build_arm(folder, second, "S1-avg", 50, out, draw=2)
    plan, spec = t3.plan_path(out, "S1-avg", 50, draw=2), t3.spec_path(out, "S1-avg", 50)
    assert plan.name == "S1-avg.r50.D2.plan.json" and plan.is_file()
    provenance = json.loads(plan.read_text())["provenance"]
    assert provenance["draw"] == 2 and provenance["calibration"]["meta_file"] == "meta.D2.json"
    loaded = ga.load_arm_spec(spec)
    assert loaded.draw == 2
    cal = CalibrationFolder(second, draw=2)
    for p in plans_from_json(plan.read_text()):
        assert p.kept == kept_by_reap(cal.layer_inputs(p.layer).reap, 7)


def test_the_first_draw_cannot_be_built_from_the_second_calibration(folder, second, tmp_path):
    with pytest.raises(t3.Tier3Error, match="calibration"):
        t3.build_arm(folder, second, "B-zero", 50, tmp_path / "x")


def test_the_parity_of_a_second_draw_arm_reads_the_calibration_of_its_draw(folder, second, tmp_path):
    from expert_soup.gemma_arms_parity import run_arm_parity

    out = tmp_path / "tier3.D2"
    t3.build_arm(folder, second, "B-soup1", 50, out, draw=2)
    assert run_arm_parity(t3.spec_path(out, "B-soup1", 50), folder, second)["passed"]


def test_build_and_parity_take_the_draw_on_the_command_line(folder, second, tmp_path, capsys):
    out = tmp_path / "tier3.D2"
    common = ["--folder", str(folder), "--calibration", str(second), "--arm", "B-zero", "--rate", "50", "--draw", "2"]
    assert t3.main(["build", *common, "--out", str(out)]) == 0
    assert t3.plan_path(out, "B-zero", 50, draw=2).is_file()
    assert t3.main(["parity", *common, "--out", str(out)]) == 0
