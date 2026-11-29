"""Files of the feasibility look: canonical JSON, per-layer state with a fingerprint of its inputs, provenance.

A result file is derived: it is written from the per-layer files only, in layer order, as canonical JSON (sorted keys,
two-space indent, no NaN), so a run that stops and resumes gives the bytes of one that does not. A per-layer file
records the inputs it was made from (the settings and the identity of the folders); a later run with other inputs is
refused with a message that names the file and the setting, and nothing is recomputed or overwritten.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Iterable, Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

from expert_soup.feas_defs import FeasibilityError

FORMAT = 1
CODE_ROOT = Path(__file__).resolve().parents[1]  # code/
REPO_ROOT = Path(__file__).resolve().parents[2] / "measurements"  # the study root: items/, runs/, feasibility/


def canonical_json(obj: Any) -> str:
    """Sorted keys, two-space indent, no NaN or infinity, final newline."""
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def write_result(path: Path, text: str) -> None:
    """Write a derived file. An existing file with the same content is left alone; a different one is refused."""
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise FeasibilityError(f"{path} exists and differs from the result of this run: move it away to write it again")
    write_atomic(path, text)


def git_state(root: Path = REPO_ROOT) -> dict[str, Any]:
    """The commit of the repository and whether the working tree has uncommitted changes; None when git cannot say."""

    def run(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        return done.stdout.strip()

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def software_versions(packages: Iterable[str]) -> dict[str, str]:
    return {name: metadata.version(name) for name in packages}


def script_hashes(root: Path = CODE_ROOT) -> dict[str, str]:
    """SHA-256 of the source files of the feasibility look: `feasibility.py` and every `feas_*.py`."""
    folder = root / "expert_soup"
    files = sorted([folder / "feasibility.py", *folder.glob("feas_*.py")])
    return {f"expert_soup/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


class LayerStore:
    """One JSON file per finished layer, `layer_<nnn>.json`, each with the inputs it was made from."""

    def __init__(self, folder: Path, inputs: Mapping[str, Any]) -> None:
        self.folder = folder
        self.inputs = json.loads(canonical_json(dict(inputs)))  # what a file read back would hold

    def path(self, layer: int) -> Path:
        return self.folder / f"layer_{layer:03d}.json"

    def _read(self, path: Path) -> dict[str, Any]:
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise FeasibilityError(f"{path} is not a layer file of this tool ({error})") from error
        if not isinstance(saved, dict) or not {"inputs", "layer", "record"} <= set(saved):
            raise FeasibilityError(f"{path} is not a layer file of this tool (it needs inputs, layer and record)")
        return saved

    def _check(self, path: Path, saved: Mapping[str, Any]) -> None:
        now = self.inputs
        for name, value in now["settings"].items():
            if saved["inputs"]["settings"].get(name) != value:
                raise FeasibilityError(
                    f"{path}: made with {name} = {saved['inputs']['settings'].get(name)!r}, this run has {value!r}"
                )
        if saved["inputs"] != now:
            raise FeasibilityError(
                f"{path}: made with other inputs than this run (the settings are the same; the config, the index or "
                "the files of an input folder are not)"
            )

    def done(self) -> list[int]:
        """The layers with a file, after checking every file against the inputs of this run."""
        layers = []
        for path in sorted(self.folder.glob("layer_*.json")):
            saved = self._read(path)
            if path != self.path(saved["layer"]):
                raise FeasibilityError(f"{path} holds layer {saved['layer']}")
            self._check(path, saved)
            layers.append(saved["layer"])
        return layers

    def load(self, layer: int) -> dict[str, Any]:
        return self._read(self.path(layer))["record"]

    def save(self, layer: int, record: Mapping[str, Any]) -> None:
        write_atomic(self.path(layer), canonical_json({"inputs": self.inputs, "layer": layer, "record": dict(record)}))
