"""Fixtures shared by the tests of the A0.28 tool: tiny Gemma 4 and Nemotron snapshots (float32 and quantized), an
item file, and one finished calibration run per model. `import *` these into a test module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from calibrate_support import FakeSource, FakeTokenizer, item_file
from models_support import build_tiny

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from expert_soup import feas_models as fm

__all__ = ["KINDS", "calibrated", "calibration_config", "folder", "items", "kind", "qfolder", "world"]

TEMPLATES = {
    "gemma4": (
        "{%- if not enable_thinking | default(false) -%}\n    {{- '<|channel>thought\\n<channel|>' -}}\n{%- endif -%}\n"
    ),
    "nemotron": (
        "{%- if enable_thinking %}\n  A\n{%- else %}\n"
        "  {{- '<|im_start|>assistant\\n<think></think>' }}\n{%- endif %}\n"
    ),
}
KINDS = ("gemma4", "nemotron")


@pytest.fixture(scope="module", params=KINDS)
def kind(request):
    return request.param


def _with_template(path: Path, kind: str) -> Path:
    (path / "chat_template.jinja").write_text(TEMPLATES[kind])
    config = json.loads((path / "tokenizer_config.json").read_text())
    config["chat_template"] = "{{ messages[0]['content'] }}{% if add_generation_prompt %} go{% endif %}"
    (path / "tokenizer_config.json").write_text(json.dumps(config))
    return path


@pytest.fixture(scope="module")
def folder(kind, tmp_path_factory):
    """Float32, not quantized: the module and the reference see the same numbers."""
    root = tmp_path_factory.mktemp(f"fm-{kind}") / "snapshots" / ("c" * 40)
    return _with_template(build_tiny(kind, root, quantize=False, dtype="float32"), kind)


@pytest.fixture(scope="module")
def qfolder(kind, tmp_path_factory):
    """Quantized and stored in bf16 like the real snapshots: the facts sheet reads the scales."""
    root = tmp_path_factory.mktemp(f"fq-{kind}") / "snapshots" / ("c" * 40)
    return _with_template(build_tiny(kind, root), kind)


def calibration_config(folder, kind, out, items, **changes):
    values = {
        "max_new_tokens": 6, "per_source": 3, "probe_size": 16, "checkpoint_every": 2, "items_dir": items,
    }  # fmt: skip
    return fm.CalibrateConfig(kind, folder, out, **{**values, **changes})


@pytest.fixture(scope="module")
def items(tmp_path_factory):
    return item_file(tmp_path_factory.mktemp("items"))


@pytest.fixture(scope="module")
def calibrated(folder, kind, items, tmp_path_factory):
    out = tmp_path_factory.mktemp(f"cal-{kind}") / "calibration"
    done, total = fm.run_calibration(
        calibration_config(folder, kind, out, items), source=FakeSource(), tokenizer=FakeTokenizer()
    )
    assert (done, total) == (9, 9)
    return out


@pytest.fixture(scope="module")
def world(calibrated, folder, kind, tmp_path_factory):
    """A model folder of results: the calibration run copied in and the parity check passed."""
    import shutil

    out = tmp_path_factory.mktemp(f"world-{kind}") / "model"
    shutil.copytree(calibrated, out / "calibration")
    assert fm.run_parity(kind, folder, out)["passed"]
    return out
