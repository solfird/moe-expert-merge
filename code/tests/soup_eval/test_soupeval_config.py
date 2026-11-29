"""limits.json and judges.json: placeholders say "unset" and any run that reads them while they do must fail loudly."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from soup_eval import config
from soup_eval.schema import FAMILIES

LIMITS = {
    "amendment": "A1",
    "max_new_tokens": {"summary": 120, "math": 512, "code": 512, "short_qa": 32, "classification": 8},
}


def write(path: Path, obj: object) -> Path:
    path.write_text(json.dumps(obj))
    return path


def judge(name: str, vendor: str, model: str) -> dict:
    return {"name": name, "vendor": vendor, "model": model, "usd_per_mtok_in": 0.5, "usd_per_mtok_out": 2.0}


JUDGES = {
    "amendment": "A1",
    "router_url": "https://router.example/v1/chat/completions",
    "api_key_env": "REQUESTY_API_KEY",
    "spend_cap_usd": 5.0,
    "max_completion_tokens": 1500,
    "expected_output_tokens": 300,
    "bytes_per_input_token": 3.0,
    "judges": [
        judge("alpha", "openai", "openai/model-a"),
        judge("beta", "google", "google/model-b"),
        judge("gamma", "mistral", "mistral/model-c"),
    ],
}


def test_the_committed_limits_file_says_unset_and_fails_loudly() -> None:
    raw = json.loads(config.DEFAULT_LIMITS.read_text())
    assert set(raw["max_new_tokens"]) == set(FAMILIES)
    assert all(v == "unset" for v in raw["max_new_tokens"].values())
    with pytest.raises(config.UnsetConfigError, match="unset"):
        config.load_limits()


def test_the_committed_judges_file_says_unset_and_fails_loudly() -> None:
    raw = json.loads(config.DEFAULT_JUDGES.read_text())
    assert len(raw["judges"]) == 3
    with pytest.raises(config.UnsetConfigError, match="unset"):
        config.load_judges()


def test_limits_load(tmp_path: Path) -> None:
    limits = config.load_limits(write(tmp_path / "l.json", LIMITS))
    assert limits.max_new_tokens == LIMITS["max_new_tokens"]
    assert limits.for_family("math") == 512
    assert limits.sha256 and limits.path.name == "l.json"


@pytest.mark.parametrize("family", FAMILIES)
def test_one_unset_family_stops_the_run_and_is_named(tmp_path: Path, family: str) -> None:
    obj = json.loads(json.dumps(LIMITS))
    obj["max_new_tokens"][family] = "unset"
    with pytest.raises(config.UnsetConfigError, match=family):
        config.load_limits(write(tmp_path / "l.json", obj))


def test_an_unset_amendment_field_stops_the_run(tmp_path: Path) -> None:
    obj = {**LIMITS, "amendment": "unset"}
    with pytest.raises(config.UnsetConfigError, match="amendment"):
        config.load_limits(write(tmp_path / "l.json", obj))


@pytest.mark.parametrize("bad", [0, -5, 1.5, True, None, "512"])
def test_a_limit_must_be_a_positive_integer(tmp_path: Path, bad: object) -> None:
    obj = json.loads(json.dumps(LIMITS))
    obj["max_new_tokens"]["math"] = bad
    with pytest.raises(config.ConfigError):
        config.load_limits(write(tmp_path / "l.json", obj))


def test_a_missing_or_extra_family_is_refused(tmp_path: Path) -> None:
    obj = json.loads(json.dumps(LIMITS))
    del obj["max_new_tokens"]["code"]
    with pytest.raises(config.ConfigError, match="code"):
        config.load_limits(write(tmp_path / "l.json", obj))
    obj = json.loads(json.dumps(LIMITS))
    obj["max_new_tokens"]["poetry"] = 5
    with pytest.raises(config.ConfigError, match="poetry"):
        config.load_limits(write(tmp_path / "l.json", obj))


def test_a_missing_file_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(config.ConfigError, match="not found"):
        config.load_limits(tmp_path / "nope.json")


def test_judges_load(tmp_path: Path) -> None:
    judges = config.load_judges(write(tmp_path / "j.json", JUDGES))
    assert [j.name for j in judges.judges] == ["alpha", "beta", "gamma"]
    assert judges.spend_cap_usd == 5.0
    assert judges.api_key_env == "REQUESTY_API_KEY"
    assert judges.judges[0].price_in == pytest.approx(0.5e-6)
    assert judges.judges[0].price_out == pytest.approx(2.0e-6)
    assert judges.max_completion_tokens == 1500


@pytest.mark.parametrize(
    "path_in_json",
    [
        ("spend_cap_usd",),
        ("expected_output_tokens",),
        ("bytes_per_input_token",),
        ("judges", 1, "model"),
        ("judges", 2, "usd_per_mtok_out"),
    ],
)
def test_any_unset_judge_field_stops_the_run(tmp_path: Path, path_in_json: tuple) -> None:
    obj = json.loads(json.dumps(JUDGES))
    node = obj
    for step in path_in_json[:-1]:
        node = node[step]
    node[path_in_json[-1]] = "unset"
    with pytest.raises(config.UnsetConfigError):
        config.load_judges(write(tmp_path / "j.json", obj))


def test_three_judges_three_vendors(tmp_path: Path) -> None:
    obj = json.loads(json.dumps(JUDGES))
    obj["judges"] = obj["judges"][:2]
    with pytest.raises(config.ConfigError, match="three"):
        config.load_judges(write(tmp_path / "j.json", obj))
    obj = json.loads(json.dumps(JUDGES))
    obj["judges"][1]["vendor"] = "OpenAI"
    with pytest.raises(config.ConfigError, match="vendor"):
        config.load_judges(write(tmp_path / "j.json", obj))
    obj = json.loads(json.dumps(JUDGES))
    obj["judges"][1]["name"] = "alpha"
    with pytest.raises(config.ConfigError, match="name"):
        config.load_judges(write(tmp_path / "j.json", obj))


@pytest.mark.parametrize("vendor", ["alibaba", "Qwen", "anthropic", "Anthropic"])
def test_no_judge_from_the_model_vendor_or_the_second_excluded_vendor(tmp_path: Path, vendor: str) -> None:
    obj = json.loads(json.dumps(JUDGES))
    obj["judges"][0]["vendor"] = vendor
    with pytest.raises(config.ConfigError, match="vendor"):
        config.load_judges(write(tmp_path / "j.json", obj))


@pytest.mark.parametrize("model", ["alibaba/qwen3-max", "qwen/qwen3.5", "anthropic/claude-x", "Anthropic/claude-y"])
def test_the_model_id_prefix_is_checked_too(tmp_path: Path, model: str) -> None:
    obj = json.loads(json.dumps(JUDGES))
    obj["judges"][0]["model"] = model
    with pytest.raises(config.ConfigError, match="vendor"):
        config.load_judges(write(tmp_path / "j.json", obj))


def test_the_api_key_variable_is_fixed(tmp_path: Path) -> None:
    obj = json.loads(json.dumps(JUDGES))
    obj["api_key_env"] = "OPENAI_API_KEY"
    with pytest.raises(config.ConfigError, match="REQUESTY_API_KEY"):
        config.load_judges(write(tmp_path / "j.json", obj))


def test_spend_cap_must_be_positive(tmp_path: Path) -> None:
    obj = json.loads(json.dumps(JUDGES))
    obj["spend_cap_usd"] = 0
    with pytest.raises(config.ConfigError, match="spend_cap_usd"):
        config.load_judges(write(tmp_path / "j.json", obj))
