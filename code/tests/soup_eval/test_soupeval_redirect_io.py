"""The redirect spec file read by `--redirect`. The library has no on-disk format for a `RedirectSpec`, so this one is
defined here: a JSON file and one safetensors file for the tensors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from expert_soup.reference import RedirectSpec, Replacement
from soup_eval import redirect_io


def specs() -> dict[int, RedirectSpec]:
    g = torch.Generator().manual_seed(0)
    return {
        3: RedirectSpec(
            replacements={
                5: Replacement("zero"),
                6: Replacement("const", 0),
                7: Replacement("original", 2),
                8: Replacement("extra", 1),
            },
            constants=torch.randn(1, 4, generator=g),
            extra_gate_up=torch.randn(2, 6, 4, generator=g),
            extra_down=torch.randn(2, 4, 3, generator=g),
        ),
        9: RedirectSpec(replacements={1: Replacement("zero")}),
    }


def test_round_trip(tmp_path: Path) -> None:
    written = specs()
    path = tmp_path / "spec.json"
    redirect_io.write_redirect_specs(path, written)
    got = redirect_io.load_redirect_specs(path)
    assert set(got) == {3, 9}
    assert got[3].replacements == written[3].replacements
    assert got[9].replacements == written[9].replacements
    for name in ("constants", "extra_gate_up", "extra_down"):
        assert torch.equal(getattr(got[3], name), getattr(written[3], name))
    assert got[9].constants is None and got[9].extra_gate_up is None and got[9].extra_down is None


def test_the_json_is_readable_and_names_the_tensor_file_and_its_hash(tmp_path: Path) -> None:
    path = tmp_path / "spec.json"
    redirect_io.write_redirect_specs(path, specs())
    obj = json.loads(path.read_text())
    assert obj["version"] == 1
    assert obj["layers"]["3"]["replacements"]["5"] == {"kind": "zero"}
    assert obj["layers"]["3"]["replacements"]["8"] == {"kind": "extra", "index": 1}
    assert (tmp_path / obj["tensors"]).exists() and len(obj["tensors_sha256"]) == 64


def test_bf16_tensors_survive(tmp_path: Path) -> None:
    s = {
        0: RedirectSpec(
            replacements={1: Replacement("extra", 0)},
            extra_gate_up=torch.randn(1, 6, 4).bfloat16(),
            extra_down=torch.randn(1, 4, 3).bfloat16(),
        )
    }
    redirect_io.write_redirect_specs(tmp_path / "s.json", s)
    got = redirect_io.load_redirect_specs(tmp_path / "s.json")
    assert got[0].extra_gate_up.dtype == torch.bfloat16
    assert torch.equal(got[0].extra_down, s[0].extra_down)


def test_a_changed_tensor_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "spec.json"
    redirect_io.write_redirect_specs(path, specs())
    tensor_file = tmp_path / json.loads(path.read_text())["tensors"]
    tensor_file.write_bytes(tensor_file.read_bytes() + b"\x00")
    with pytest.raises(redirect_io.RedirectSpecError, match="hash"):
        redirect_io.load_redirect_specs(path)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda o: o.update(version=2),
        lambda o: o["layers"]["3"]["replacements"].update({"5": {"kind": "teleport"}}),
        lambda o: o["layers"]["3"]["replacements"].update({"5": {"kind": "zero", "index": 1}}),
        lambda o: o["layers"]["3"]["replacements"].update({"5": {"kind": "extra"}}),
        lambda o: o["layers"]["3"]["replacements"].update({"x": {"kind": "zero"}}),
        lambda o: o["layers"].update({"y": {"replacements": {}}}),
        lambda o: o.pop("layers"),
    ],
)
def test_a_bad_file_is_refused(tmp_path: Path, mutate) -> None:
    path = tmp_path / "spec.json"
    redirect_io.write_redirect_specs(path, specs())
    obj = json.loads(path.read_text())
    mutate(obj)
    path.write_text(json.dumps(obj))
    with pytest.raises(redirect_io.RedirectSpecError):
        redirect_io.load_redirect_specs(path)


def test_a_missing_tensor_for_a_kind_that_needs_it_is_refused(tmp_path: Path) -> None:
    s = {0: RedirectSpec(replacements={1: Replacement("const", 0)})}
    with pytest.raises(redirect_io.RedirectSpecError, match="constants"):
        redirect_io.write_redirect_specs(tmp_path / "s.json", s)


def test_a_missing_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(redirect_io.RedirectSpecError, match="not found"):
        redirect_io.load_redirect_specs(tmp_path / "none.json")
