"""`limits.json` (token limits, fixed by amendment A1) and `judges.json` (the jury, fixed by A1).

Both ship with the value "unset". A run that reads a file in which any value says "unset" stops with
`UnsetConfigError`: nothing is chosen on the amendment's behalf.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from soup_eval.schema import FAMILIES

DEFAULT_LIMITS = Path(__file__).with_name("limits.json")
DEFAULT_JUDGES = Path(__file__).with_name("judges.json")
UNSET = "unset"
API_KEY_ENV = "REQUESTY_API_KEY"
# PROTOCOL section 4: no judge from the vendor of the model under test (Alibaba) nor from the second vendor that it
# excludes.
FORBIDDEN_VENDORS = ("alibaba", "alibaba-cloud", "alibabacloud", "qwen", "anthropic")
N_JUDGES = 3


class ConfigError(ValueError):
    """A configuration file that cannot be used."""


class UnsetConfigError(ConfigError):
    """A value of a configuration file still says "unset": the amendment that fixes it has not been applied."""


def _read(path: Path) -> tuple[dict[str, Any], str]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError as error:
        raise ConfigError(f"{path} not found") from error
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ConfigError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(obj, dict):
        raise ConfigError(f"{path} must hold a JSON object")
    return obj, hashlib.sha256(raw).hexdigest()


def _unset_paths(node: Any, where: str = "") -> list[str]:
    if node == UNSET:
        return [where or "<root>"]
    found: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            found += _unset_paths(value, f"{where}.{key}" if where else str(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found += _unset_paths(value, f"{where}[{index}]")
    return found


def _refuse_unset(path: Path, obj: dict[str, Any]) -> None:
    unset = _unset_paths(obj)
    if unset:
        raise UnsetConfigError(
            f"{path.name} still says 'unset' at {', '.join(unset)}: fix it by amendment A1 before any run starts"
        )


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _positive_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and value > 0


@dataclass(frozen=True)
class Limits:
    path: Path
    sha256: str
    amendment: str
    max_new_tokens: dict[str, int]

    def for_family(self, family: str) -> int:
        return self.max_new_tokens[family]


def load_limits(path: Path | None = None) -> Limits:
    path = DEFAULT_LIMITS if path is None else Path(path)
    obj, digest = _read(path)
    _refuse_unset(path, obj)
    tokens = obj.get("max_new_tokens")
    if not isinstance(tokens, dict):
        raise ConfigError(f"{path.name}: max_new_tokens must be an object")
    missing, extra = sorted(set(FAMILIES) - set(tokens)), sorted(set(tokens) - set(FAMILIES))
    if missing or extra:
        raise ConfigError(f"{path.name}: families missing {missing}, unknown {extra}")
    for family, value in tokens.items():
        if not _positive_int(value):
            raise ConfigError(f"{path.name}: the limit of {family} must be a positive integer, got {value!r}")
    if not isinstance(obj.get("amendment"), str):
        raise ConfigError(f"{path.name}: amendment must name the amendment that fixed the values")
    return Limits(path, digest, obj["amendment"], {f: int(tokens[f]) for f in FAMILIES})


@dataclass(frozen=True)
class Judge:
    name: str
    vendor: str
    model: str
    price_in: float  # USD per input token
    price_out: float  # USD per output token


@dataclass(frozen=True)
class JudgesConfig:
    path: Path
    sha256: str
    amendment: str
    router_url: str
    api_key_env: str
    spend_cap_usd: float
    max_completion_tokens: int
    expected_output_tokens: float
    bytes_per_input_token: float
    judges: tuple[Judge, ...]


def _judge(path: Path, index: int, raw: Any) -> Judge:
    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name}: judge {index} must be an object")
    for key in ("name", "vendor", "model"):
        if not isinstance(raw.get(key), str) or not raw[key]:
            raise ConfigError(f"{path.name}: judge {index} needs a text {key}")
    for key in ("usd_per_mtok_in", "usd_per_mtok_out"):
        if not _positive_number(raw.get(key)):
            raise ConfigError(f"{path.name}: judge {index} needs a positive number {key}")
    return Judge(
        raw["name"], raw["vendor"], raw["model"], raw["usd_per_mtok_in"] * 1e-6, raw["usd_per_mtok_out"] * 1e-6
    )


def load_judges(path: Path | None = None) -> JudgesConfig:
    path = DEFAULT_JUDGES if path is None else Path(path)
    obj, digest = _read(path)
    _refuse_unset(path, obj)
    if obj.get("api_key_env") != API_KEY_ENV:
        raise ConfigError(f"{path.name}: the key is read from the environment variable {API_KEY_ENV} only")
    if not isinstance(obj.get("router_url"), str) or not obj["router_url"].startswith("https://"):
        raise ConfigError(f"{path.name}: router_url must be an https URL")
    if not _positive_number(obj.get("spend_cap_usd")):
        raise ConfigError(f"{path.name}: spend_cap_usd must be a positive number")
    if not _positive_int(obj.get("max_completion_tokens")):
        raise ConfigError(f"{path.name}: max_completion_tokens must be a positive integer")
    for key in ("expected_output_tokens", "bytes_per_input_token"):
        if not _positive_number(obj.get(key)):
            raise ConfigError(f"{path.name}: {key} must be a positive number")
    if not isinstance(obj.get("amendment"), str):
        raise ConfigError(f"{path.name}: amendment must name the amendment that fixed the values")
    raw_judges = obj.get("judges")
    if not isinstance(raw_judges, list) or len(raw_judges) != N_JUDGES:
        raise ConfigError(f"{path.name}: the jury is exactly three judges")
    judges = tuple(_judge(path, i, raw) for i, raw in enumerate(raw_judges))
    if len({j.name for j in judges}) != N_JUDGES:
        raise ConfigError(f"{path.name}: the three judges need three distinct names")
    if len({j.vendor.casefold() for j in judges}) != N_JUDGES:
        raise ConfigError(f"{path.name}: the three judges need three distinct vendors")
    for judge in judges:
        for label, text in (("vendor", judge.vendor), ("model id", judge.model.split("/", 1)[0])):
            if text.casefold() in FORBIDDEN_VENDORS:
                raise ConfigError(
                    f"{path.name}: judge {judge.name}: the {label} {text!r} is a forbidden vendor "
                    f"(the model under test or the second excluded vendor), PROTOCOL section 4"
                )
    return JudgesConfig(
        path,
        digest,
        obj["amendment"],
        obj["router_url"],
        obj["api_key_env"],
        float(obj["spend_cap_usd"]),
        obj["max_completion_tokens"],
        float(obj["expected_output_tokens"]),
        float(obj["bytes_per_input_token"]),
        judges,
    )
