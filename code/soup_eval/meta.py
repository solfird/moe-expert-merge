"""`meta.json` of a run folder (PROTOCOL section 9, A0.3).

Records: the model and its revision, the dataset revisions, the library versions, the git commit, the plan file and its
SHA-256, the conversion recipe, the token limits, the prompt templates and the parser version, the sandbox settings,
the start and end times, the host. A run that resumes must be the same run: `begin_session` refuses it otherwise.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

from soup_eval import items as items_module
from soup_eval import prompts, schema
from soup_eval.config import Limits
from soup_eval.sandbox import SandboxLimits

META_SCHEMA = 1
LIBRARIES = ("mlx", "mlx-lm", "transformers", "torch", "numpy", "scipy", "datasets", "safetensors")


class MetaError(ValueError):
    """meta.json cannot be built or read."""


class MetaMismatch(MetaError):
    """A resumed run differs from the run that started the folder."""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _display(path: Path, repo_root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def _git(repo_root: Path) -> dict[str, Any]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def run(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", *args], cwd=repo_root, env=env, capture_output=True, text=True, check=False)
        except OSError:
            return None
        return done.stdout if done.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "dirty": None}
    status = run("status", "--porcelain")
    return {"commit": commit.strip(), "dirty": bool(status and status.strip())}


def _libraries() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _fixed_recipe() -> dict[str, Any] | None:
    try:
        from expert_soup.mlx_side import RECIPE_4BIT
    except ImportError:
        return None
    return dataclasses.asdict(RECIPE_4BIT)


def _model_block(model_dir: Path | None, revision: str | None) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if model_dir is None:
        return None, None
    config_path = Path(model_dir) / "config.json"
    if not config_path.is_file():
        raise MetaError(f"{config_path} not found: {model_dir} is not a model folder")
    config = json.loads(config_path.read_text())
    quantization = config.get("quantization")
    model = {
        "path": str(Path(model_dir).resolve()),
        "revision": revision,
        "config_sha256": file_sha256(config_path),
        "quantization": quantization,
    }
    return model, {"fixed_recipe": _fixed_recipe(), "folder_quantization": quantization}


def _file_block(path: Path | None, label: str, repo_root: Path) -> dict[str, str] | None:
    if path is None:
        return None
    if not Path(path).is_file():
        raise MetaError(f"{label} file {path} not found")
    return {"path": _display(path, repo_root), "sha256": file_sha256(path)}


def collect_meta(
    *,
    role: str,
    arm: str,
    rate: int,
    draw: int,
    families: Sequence[str],
    limits: Limits,
    items_dir: Path,
    model_dir: Path | None,
    model_revision: str | None,
    plan_path: Path | None,
    redirect_path: Path | None,
    repo_root: Path,
    repeat: int = 0,
) -> dict[str, Any]:
    """Everything about the run that does not change while it runs. Times and sessions come from `begin_session`."""
    schema.check_cell(role, arm, rate, draw)
    model, recipe = _model_block(model_dir, model_revision)
    datasets: dict[str, dict[str, Any]] = {}
    item_files: dict[str, dict[str, str]] = {}
    for family in families:
        file = items_module.load_item_file(items_dir, family, role)
        datasets[file.dataset] = {"revision": file.revision, "config": file.config, "split": file.split}
        item_files[family] = {"file": file.path.name, "sha256": file.sha256}
    return {
        "schema": META_SCHEMA,
        "arm": arm,
        "rate": rate,
        "draw": draw,
        "repeat": repeat,
        "role": role,
        "families": list(families),
        "model": model,
        "conversion_recipe": recipe,
        "datasets": datasets,
        "items": item_files,
        "libraries": _libraries(),
        "git": _git(repo_root),
        "plan": _file_block(plan_path, "plan", repo_root),
        "redirect": _file_block(redirect_path, "redirect", repo_root),
        "limits": {
            "file": _display(limits.path, repo_root),
            "sha256": limits.sha256,
            "amendment": limits.amendment,
            "max_new_tokens": dict(limits.max_new_tokens),
        },
        "prompts": {
            "sha256": prompts.prompt_templates_sha256(),
            "parser_version": prompts.PARSER_VERSION,
            "chat": dict(prompts.CHAT_OPTIONS),
        },
        "sandbox": SandboxLimits().as_dict() if "code" in families else None,
        "host": {
            "node": platform.node(),
            "system": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
    }


def _normal(key: str, value: Any) -> Any:
    """The part of a block that must be the same in a resumed run (a path may move, a hash may not)."""
    if key == "repeat":
        return value or 0
    if value is None:
        return None
    if key == "model":
        return {k: value[k] for k in ("revision", "config_sha256", "quantization")}
    if key in ("plan", "redirect"):
        return value["sha256"]
    if key == "limits":
        return {"sha256": value["sha256"], "max_new_tokens": value["max_new_tokens"]}
    return value


_SAME = (
    "arm",
    "rate",
    "draw",
    "repeat",
    "role",
    "model",
    "plan",
    "redirect",
    "limits",
    "prompts",
    "libraries",
    "conversion_recipe",
)


def _check_same(old: Mapping[str, Any], new: Mapping[str, Any]) -> None:
    for key in _SAME:
        if _normal(key, old.get(key)) != _normal(key, new.get(key)):
            raise MetaMismatch(f"this run differs from the one that started the folder in `{key}`")
    for key in ("datasets", "items"):
        for name in set(old.get(key, {})) & set(new.get(key, {})):
            if old[key][name] != new[key][name]:
                raise MetaMismatch(f"this run differs from the one that started the folder in `{key}` of {name}")
    if old.get("sandbox") and new.get("sandbox") and old["sandbox"] != new["sandbox"]:
        raise MetaMismatch("this run differs from the one that started the folder in `sandbox`")


def _read(folder: Path) -> dict[str, Any] | None:
    path = schema.meta_path(folder)
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise MetaError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(obj, dict):
        raise MetaError(f"{path} must hold a JSON object")
    return obj


def _write(folder: Path, obj: Mapping[str, Any]) -> None:
    path = schema.meta_path(folder)
    tmp = path.with_name(".meta.json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")
    os.replace(tmp, path)


def begin_session(folder: Path, static: Mapping[str, Any], *, now: str, limit: int | None) -> dict[str, Any]:
    """Start a session: create meta.json, or check that this run is the one in it and add a session."""
    old = _read(folder)
    session = {"start": now, "end": None, "limit": limit, "written": {}}
    if old is None:
        new: dict[str, Any] = {**static, "start_time": now, "end_time": None, "sessions": [session]}
    else:
        _check_same(old, static)
        families = list(old.get("families", []))
        families += [f for f in static["families"] if f not in families]
        new = {
            **static,
            "families": families,
            "datasets": {**old.get("datasets", {}), **static["datasets"]},
            "items": {**old.get("items", {}), **static["items"]},
            "start_time": old["start_time"],
            "end_time": None,
            "sessions": [*old.get("sessions", []), session],
        }
    _write(folder, new)
    return new


def end_session(folder: Path, *, now: str, written: Mapping[str, int]) -> dict[str, Any]:
    obj = _read(folder)
    if obj is None or not obj.get("sessions"):
        raise MetaError(f"{folder}: no session to end")
    obj["end_time"] = now
    obj["sessions"][-1]["end"] = now
    obj["sessions"][-1]["written"] = dict(written)
    _write(folder, obj)
    return obj
