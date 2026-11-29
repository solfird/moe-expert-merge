"""Amendment A0.28: measurements on Gemma 4 26B A4B and Nemotron 3.5 Lightning 30B A3B. Exploratory, zero spend, no
validation or test item, no generated answer scored. It supports no claim.

    python -m expert_soup.feas_models facts      --model gemma4 --folder <snapshot> --repo <hf name> --out <dir>
    python -m expert_soup.feas_models calibrate  --model gemma4 --folder <snapshot> --out <dir>
    python -m expert_soup.feas_models parity     --model gemma4 --folder <snapshot> --out <dir>
    python -m expert_soup.feas_models tier1      --model gemma4 --folder <snapshot> --out <dir>
    python -m expert_soup.feas_models tier2      --model gemma4 --folder <snapshot> --out <dir>

`<dir>` is `feasibility/models/<model>/`. The order is the one of the amendment: the facts sheet first (no number of the
amendment exists before it), then the calibration pass (96 prompts of draw D1, greedy, 256 new tokens at most, the
model's own chat template with thinking off, a probe of 2,048 tokens), then the parity check I6 on real weights, then
the two tiers. `tier1` and `tier2` refuse to start when `parity.json` is missing, did not pass, or was made from other
inputs than this run: no number counts unless parity passes.

Everything reads the local snapshot of the model, never the hub (`HF_HUB_OFFLINE=1` is expected and the tool refuses a
folder that does not exist). The weights are the dequantized 4-bit weights (the full-precision files are not on disk).

Choices the protocol does not fix are in `CHOICES` and are copied into every result file.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch

from expert_soup.feas_defs import FeasibilityError
from expert_soup.feas_reader import sha256_file
from expert_soup.feas_state import REPO_ROOT, canonical_json, write_result
from expert_soup.models import NAMES, get_adapter
from expert_soup.models.base import Adapter, ModelError

DEFAULT_ITEMS = REPO_ROOT / "items"
DRAW = 1  # A0.28: the 96 prompts of draw D1
PER_SOURCE = 32  # A0.17: the first 32 prompts of each of the three sources
MAX_NEW_TOKENS = 256  # the token limit of Level 1 (A0.20); A0.28 says "the same" calibration
PROBE_SIZE = 2048  # A0.14, A0.28
CHECKPOINT_EVERY = 8  # prompts between two snapshots of the calibration state; it changes no result
CACHE_LIMIT_GIB = 2.0  # soup_eval/mlx_generator.py: DEFAULT_CACHE_LIMIT_GIB
PARITY_TOKENS = 64  # real_checks.check_parity: the default number of tokens of the slow reference
PARITY_TOLERANCE = 1e-5  # real_checks.DEFAULT_TOLERANCE, share of the largest magnitude (A0.19)
HF_REPOS = {
    "gemma4": "mlx-community/gemma-4-26b-a4b-it-4bit",
    "nemotron": "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit",
}

CHOICES = (
    "calibration token limit 256, the value of Level 1 (A0.20); A0.28 says 'the same 96 prompts ... greedy completion' "
    "and gives no limit",
    "the chat template options are those of the harness (`soup_eval.prompts.CHAT_OPTIONS`, thinking off); A0.28 says "
    "'the model's own chat template'",
    "the probe of Gemma 4 stores the residual that enters the router (`h`); the input of the experts is computed from "
    "it with the norm weight of the layer; the probe of Nemotron stores the state that the mixer reads",
    "the gates of the shares of Tier 2 (b) are the gates the model applies (for Gemma 4 the softmax times "
    "`per_expert_scale`, for Nemotron the normalized sigmoid scores times the scaling factor); the shares are ratios",
    "Tier 2 (b) is reported on all calibration tokens (statistics of the run) and on the probe tokens",
    "Tier 1 reports the raw weights only: A0.28 names four measures and no alignment",
    "the parity check uses the first 64 probe tokens for the slow reference and all 2,048 probe tokens for the fast "
    "routing, on the first, the middle and the last MoE layer, with the tolerance of A0.19 (1e-5 of the largest "
    "magnitude)",
    "calibration snapshots are written every 8 prompts (it changes no result)",
    "the tie rule of I6 (A0.30, corrected by A0.31) reads the ranking values of the float32 reference gate "
    "(`adapter.route`); the gates and the layer output are compared on the tokens where the two selected sets are "
    "equal, the shared branch on every token",
    "A0.29 is applied to (c): a group of removed experts none of whose members a calibration token selected gets no "
    'new row, is reported as "no row: members never selected", counts as a new-row share of 0, and keeps the share '
    "of its members in the full model; the groups, layers and experts concerned and the experts never selected per "
    "layer are reported, at the one rate of (c), 50%, and the never-selected experts the REAP set removes at each rate",
)


class ModelsError(FeasibilityError):
    """A request of the A0.28 tool that cannot be served as it is. The message names the file or the item."""


def versions() -> dict[str, str]:
    return {name: metadata.version(name) for name in ("mlx", "mlx-lm", "torch", "transformers", "numpy")}


def adapter_for(model: str, folder: str | Path) -> Adapter:
    if not Path(folder).is_dir():
        raise ModelsError(f"{folder} is not a folder: the local snapshot of the model is read, nothing is downloaded")
    try:
        return get_adapter(model, folder)
    except ModelError as error:
        raise ModelsError(str(error)) from error


# ---- facts --------------------------------------------------------------------------------------------------------


def run_facts(model: str, folder: Path, repo: str, out: Path) -> Path:
    from expert_soup.models.facts import render_facts

    adapter = adapter_for(model, folder)
    try:
        text = render_facts(adapter, repo)
    except ModelError as error:
        raise ModelsError(str(error)) from error
    path = out / "facts.md"
    write_result(path, text + "\n" if not text.endswith("\n") else text)
    return path


# ---- calibration --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrateConfig:
    model: str
    folder: Path
    out: Path
    items_dir: Path = DEFAULT_ITEMS
    max_new_tokens: int = MAX_NEW_TOKENS
    per_source: int = PER_SOURCE
    draw: int = DRAW
    item_draw: int | None = None  # the item file the prompts come from; the draw when None
    skip: int = 0  # prompts of each source that earlier draws used (A0.32: the second draw takes the next ones)
    probe_size: int = PROBE_SIZE
    checkpoint_every: int = CHECKPOINT_EVERY
    cache_limit_gib: float = CACHE_LIMIT_GIB
    stop_after: int | None = None


def run_calibration(cfg: CalibrateConfig, *, source: Any = None, tokenizer: Any = None) -> tuple[int, int]:
    """The calibration pass of A0.28 with the adapter's taps. Returns (prompts done, prompts total).

    `source` and `tokenizer` replace the pinned dataset source and the tokenizer of the folder (the tests use them)."""
    import mlx.core as mx

    from expert_soup import calibrate
    from expert_soup.feasibility import select_calibration_ids
    from expert_soup.mlx_side import load_folder
    from expert_soup.mlx_taps import eos_ids_of

    adapter = adapter_for(cfg.model, cfg.folder)
    items_dir = Path(cfg.items_dir)
    item_draw = cfg.draw if cfg.item_draw is None else cfg.item_draw
    ids = select_calibration_ids(items_dir, item_draw, cfg.per_source, cfg.skip)
    item_path = items_dir / f"calibration.D{item_draw}.json"
    if source is None:
        from soup_eval.items import pinned_source

        blocks = json.loads(item_path.read_text())["sources"]
        source = pinned_source({b["dataset"]: b["revision"] for b in blocks})
    by_key = {(t.source, t.id): t for t in calibrate.load_calibration_texts(items_dir, item_draw, source)}
    previous = mx.set_cache_limit(int(cfg.cache_limit_gib * 2**30))
    try:
        loaded = load_folder(cfg.folder)
        tok = tokenizer if tokenizer is not None else loaded.tokenizer
        prompts = calibrate.prompts_from_texts(tok, [by_key[key] for key in ids])
        _check_taps_change_nothing(adapter, loaded.model, prompts[0].token_ids)

        def decode(generated: list[int]) -> str:
            text = tok.decode(generated)
            mx.clear_cache()  # as `MlxGenerator.generate`: the freed buffers of one prompt are not kept for the next
            return text

        settings = calibrate.CalibrationSettings(
            cfg.draw, cfg.max_new_tokens, probe_size=cfg.probe_size, checkpoint_every=cfg.checkpoint_every
        )
        identity = {
            "adapter": adapter.name,
            "model": adapter.folder.identity(),
            "items_sha256": sha256_file(item_path),
            "layers": list(adapter.layers),
        }
        result = calibrate.calibrate_draw(
            loaded.model, prompts, settings, cfg.out,
            eos_ids=eos_ids_of(tok, loaded.config), decode=decode, identity=identity,
            extra_meta={**calibrate.item_file_meta(items_dir, item_draw), "item_draw": item_draw, "skip": cfg.skip},
            stop_after=cfg.stop_after, adapter=adapter,
        )  # fmt: skip
        del loaded
        mx.clear_cache()
    finally:
        mx.set_cache_limit(previous)
    return result.done, result.total


def _check_taps_change_nothing(adapter: Adapter, model: Any, prompt: Sequence[int]) -> None:
    """A tapped model must compute what the untapped model computes: the logits of the first prompt are compared bit
    for bit before the pass starts, and the pass stops on a difference."""
    import mlx.core as mx

    ids = mx.array(list(prompt))[None]
    plain = np.array(model(ids).astype(mx.float32))
    with adapter.tapped(model, lambda layer, x, parts: None):
        tapped = np.array(model(ids).astype(mx.float32))
    if not np.array_equal(plain, tapped):
        raise ModelsError(
            f"the tapped {adapter.name} model computes other logits than the untapped one on the first prompt "
            f"(largest difference {float(np.abs(plain - tapped).max()):.3e}): the taps are not the model's own lines"
        )


# ---- parity (invariant I6) ----------------------------------------------------------------------------------------


def parity_layers(adapter: Adapter) -> list[int]:
    """The first, the middle and the last MoE layer."""
    layers = adapter.layers
    return sorted({layers[0], layers[len(layers) // 2], layers[-1]})


def _to_torch(a: Any) -> torch.Tensor:
    import mlx.core as mx

    return torch.from_numpy(np.array(a.astype(mx.float32)))


TIE_RULE = (
    "A0.31 (correcting A0.30): I6 passes when, on every probe token, the selected sets are equal or differ only by "
    "experts whose ranking values are exactly equal to the value at place k; the gates and the layer output are "
    "compared on the tokens where the selected sets are equal, within the tolerance of A0.19, since the gates are "
    "normalized over the selected experts and another tied expert changes every gate of the token; per layer, the "
    "tokens with an exact tie at place k and the tokens where the sets differ at such a tie are counted"
)


def compare_selection(
    ranking: torch.Tensor, reference_index: torch.Tensor, module_index: torch.Tensor, top_k: int
) -> dict[str, torch.Tensor]:
    """Per token: `same` (equal selected sets), `tie_only` (the sets differ, and every expert in only one of them has a
    ranking value exactly equal to the value at place k, A0.30 and A0.31), `fail` (the sets differ in another way) and
    `exact_tie` (the values at place k and k+1 are exactly equal, whatever the two selections). `ranking` (T, E) is the
    value the top-k ranks, from the float32 reference gate."""
    in_reference = torch.zeros(ranking.shape, dtype=torch.bool).scatter_(1, reference_index, True)
    in_module = torch.zeros(ranking.shape, dtype=torch.bool).scatter_(1, module_index, True)
    ordered = torch.sort(ranking, dim=-1, descending=True).values
    at_k = ordered[:, top_k - 1 : top_k]
    different = in_reference ^ in_module  # (T, E): experts in one selection only
    same = ~different.any(dim=-1)
    tie_only = ~same & ((~different) | (ranking == at_k)).all(dim=-1)
    return {
        "same": same,
        "tie_only": tie_only,
        "fail": ~same & ~tie_only,
        "exact_tie": ordered[:, top_k - 1] == ordered[:, top_k],
    }


def common_gate_difference(
    reference_index: torch.Tensor,
    reference_gates: torch.Tensor,
    module_index: torch.Tensor,
    module_gates: torch.Tensor,
    experts: int,
    rows: torch.Tensor | None = None,
) -> float:
    """Largest absolute difference between the gates of the two selections over the experts that both select, on the
    tokens where `rows` (T,) is true (every token when it is None). A0.31 compares the gates only where the selected
    sets are equal: the gates are normalized over the selected experts."""
    tokens = reference_index.shape[0]
    ref = torch.zeros(tokens, experts).scatter_(1, reference_index, reference_gates.float())
    own = torch.zeros(tokens, experts).scatter_(1, module_index, module_gates.float())
    both = torch.zeros(tokens, experts, dtype=torch.bool).scatter_(1, reference_index, True)
    both &= torch.zeros(tokens, experts, dtype=torch.bool).scatter_(1, module_index, True)
    if rows is not None:
        both &= rows[:, None]
    return float((ref - own).abs()[both].max()) if bool(both.any()) else 0.0


def _masked_max(a: torch.Tensor, b: torch.Tensor, rows: torch.Tensor) -> float:
    """Largest absolute difference of two (T, H) tensors over the tokens in `rows`; 0 when there is none."""
    return float((a - b).abs()[rows].max()) if bool(rows.any()) else 0.0


def parity_row(adapter: Adapter, lw: Any, probe: torch.Tensor, *, slow_tokens: int, tolerance: float) -> dict[str, Any]:
    """I6 on one layer: the slow reference, the fast routing and the fast expert outputs against the model's own
    modules carrying the same float32 weights, on probe tokens. The selections follow the tie rule of A0.31: the gates
    and the layer output (routed and block output) are compared on the tokens where the selected sets are equal, since
    a tie that the two runtimes resolve differently gives another expert, so another normalization of the gates and
    another output; at the other tokens only the exact tie is checked (`tie_only`); the shared branch does not depend
    on the selection and is compared on every token."""
    import mlx.core as mx

    run = adapter.mlx_module(lw)
    slow = probe[:slow_tokens]
    routing = adapter.route(probe, lw)  # the ranking values of the float32 reference gate
    ref = adapter.reference(slow, lw)
    own = run(mx.array(slow.numpy()))
    own_index, own_gates = _to_torch(own["index"]).long(), _to_torch(own["gates"])
    slow_sel = compare_selection(routing.scores[: slow.shape[0]], ref.index, own_index, adapter.top_k)
    same = slow_sel["same"]
    diffs = {
        "gates": common_gate_difference(ref.index, ref.gates, own_index, own_gates, adapter.num_experts, same),
        "routed": _masked_max(_to_torch(own["routed"]), ref.routed, same),
        "shared": _masked_max(_to_torch(own["shared"]), ref.shared, torch.ones_like(same)),
        "output": _masked_max(_to_torch(own["output"]), ref.output, same),
    }
    scale = {"gates": ref.gates, "routed": ref.routed, "shared": ref.shared, "output": ref.output}
    # the fast expert outputs of the tier-2 code on the slow tokens against the reference of the selected experts
    every = adapter.expert_outputs(adapter.expert_input(slow, lw), lw)
    picked = torch.stack([every[ref.index[t, s], t] for t in range(slow.shape[0]) for s in range(ref.index.shape[1])])
    wanted = ref.expert_outputs.reshape(-1, ref.expert_outputs.shape[-1])
    diffs["expert_outputs"] = float((picked - wanted).abs().max())
    scale["expert_outputs"] = wanted
    limit = {k: tolerance * max(float(v.abs().max()), 1e-9) for k, v in scale.items()}
    # the fast routing on every probe token against the model's own gate
    full = run(mx.array(probe.numpy()))
    full_index, full_gates = _to_torch(full["index"]).long(), _to_torch(full["gates"])
    fast_sel = compare_selection(routing.scores, routing.index, full_index, adapter.top_k)
    fast_gates = common_gate_difference(
        routing.index, routing.gates, full_index, full_gates, adapter.num_experts, fast_sel["same"]
    )
    ranked = torch.sort(routing.scores, dim=-1, descending=True).values
    gap = ranked[:, adapter.top_k - 1] - ranked[:, adapter.top_k]
    mx.clear_cache()
    row = {
        "layer": lw.layer,
        "slow_tokens": int(slow.shape[0]),
        "fast_tokens": int(probe.shape[0]),
        "selection_mismatches_slow": int((~slow_sel["same"]).sum()),
        "selection_mismatches_fast": int((~fast_sel["same"]).sum()),
        "tie_mismatches_slow": int(slow_sel["tie_only"].sum()),
        "tie_mismatches_fast": int(fast_sel["tie_only"].sum()),
        "mismatches_not_at_tie_slow": int(slow_sel["fail"].sum()),
        "mismatches_not_at_tie_fast": int(fast_sel["fail"].sum()),
        "exact_tie_tokens_slow": int(slow_sel["exact_tie"].sum()),
        "exact_tie_tokens_fast": int(fast_sel["exact_tie"].sum()),
        "max_abs_diff": {**diffs, "fast_gates": fast_gates},
        "limit": {**limit, "fast_gates": tolerance * max(float(full_gates.abs().max()), 1e-9)},
        "smallest_gap_at_kth_place": float(gap.min()),
    }
    row["within"] = all(row["max_abs_diff"][k] <= row["limit"][k] for k in row["limit"])
    return row


def run_parity(
    model: str, folder: Path, out: Path, *, slow_tokens: int = PARITY_TOKENS, tolerance: float = PARITY_TOLERANCE
) -> dict[str, Any]:
    """Invariant I6 on the first, the middle and the last MoE layer; writes `parity.json` and returns it."""
    import mlx.core as mx

    from expert_soup.calibrate import CalibrationError, CalibrationFolder

    adapter = adapter_for(model, folder)
    try:
        calibration = CalibrationFolder(out / "calibration", draw=DRAW)
    except CalibrationError as error:
        raise ModelsError(str(error)) from error
    if tuple(calibration.layers) != tuple(adapter.layers):
        raise ModelsError(
            f"{out / 'calibration'}: the calibration run covers layers {calibration.layers}, "
            f"the model has {adapter.layers}"
        )
    previous = mx.set_cache_limit(int(CACHE_LIMIT_GIB * 2**30))
    rows = []
    try:
        for layer in parity_layers(adapter):
            lw = adapter.layer(layer)
            rows.append(
                parity_row(adapter, lw, calibration.probe(layer).float(), slow_tokens=slow_tokens, tolerance=tolerance)
            )
            print(f"parity layer {layer}: within {rows[-1]['within']}", flush=True)
            del lw
            mx.clear_cache()
    finally:
        mx.set_cache_limit(previous)
    failing = sum(r["mismatches_not_at_tie_slow"] + r["mismatches_not_at_tie_fast"] for r in rows)
    outside = [r["layer"] for r in rows if not r["within"]]
    ties = sum(r["tie_mismatches_slow"] + r["tie_mismatches_fast"] for r in rows)
    exact = sum(r["exact_tie_tokens_slow"] + r["exact_tie_tokens_fast"] for r in rows)
    passed = not failing and not outside
    doc = {
        "check": "I6 (A0.28), tie rule of A0.31",
        "model": model,
        "passed": passed,
        "tie_rule": TIE_RULE,
        "summary": (
            f"{len(rows)} layers {[r['layer'] for r in rows]}: same experts selected on every token except {ties} "
            f"tokens where the sets differ only at an exact tie ({exact} tokens have an exact tie at place k), largest "
            f"differences within {tolerance:g} of the largest magnitude"
            if passed
            else f"selections that differ other than at an exact tie: {failing}; layers outside the tolerance {outside}"
        ),
        "tolerance": tolerance,
        "slow_tokens": slow_tokens,
        "rows": rows,
        "inputs": {
            "calibration_meta_sha256": sha256_file(calibration.meta_path),
            "model": adapter.folder.identity(),
        },
        "environment": versions(),
        "choices": list(CHOICES),
    }
    write_result(out / "parity.json", canonical_json(doc))
    return doc


def tie_rows(
    ranking: torch.Tensor,
    reference_index: torch.Tensor,
    module_index: torch.Tensor,
    top_k: int,
    *,
    reference_gates: torch.Tensor | None = None,
    module_gates: torch.Tensor | None = None,
) -> dict[str, Any]:
    """The tokens where the selection of the reference and the selection of the model's own gate differ, with the
    ranking values at the k-th and (k+1)-th place of the token, and whether those two are exactly equal (then the two
    runtimes may resolve the tie differently, A0.14). `ranking` (T, E) is the value the top-k ranks. With the gates of
    the two selections, a mismatch also lists them by expert and the largest difference over the common experts."""
    ref, own = torch.sort(reference_index, dim=-1).values, torch.sort(module_index, dim=-1).values
    differs = (ref != own).any(dim=-1)
    order = torch.sort(ranking, dim=-1, descending=True, stable=True)
    gap = order.values[:, top_k - 1] - order.values[:, top_k]
    rows = []
    for t in differs.nonzero().flatten().tolist():
        pair = [int(order.indices[t, top_k - 1]), int(order.indices[t, top_k])]
        rows.append(
            {
                "token": t,
                "tied_experts": pair,
                "ranking_values": [float(order.values[t, top_k - 1]), float(order.values[t, top_k])],
                "exact_tie": bool(gap[t] == 0),
                "reference_selects": [int(e) for e in ref[t]],
                "module_selects": [int(e) for e in own[t]],
            }
        )
        if reference_gates is not None and module_gates is not None:
            experts = ranking.shape[1]
            rows[-1]["reference_gates"] = {
                str(int(e)): float(g) for e, g in zip(reference_index[t], reference_gates[t], strict=True)
            }
            rows[-1]["module_gates"] = {
                str(int(e)): float(g) for e, g in zip(module_index[t], module_gates[t], strict=True)
            }
            rows[-1]["common_gate_difference"] = common_gate_difference(
                reference_index[t : t + 1],
                reference_gates[t : t + 1],
                module_index[t : t + 1],
                module_gates[t : t + 1],
                experts,
            )
    return {
        "tokens": int(ranking.shape[0]),
        "exact_tie_tokens": int((gap == 0).sum()),
        "mismatch_tokens": len(rows),
        "mismatches_not_at_an_exact_tie": sum(1 for r in rows if not r["exact_tie"]),
        "mismatches": rows,
    }


def run_parity_ties(model: str, folder: Path, out: Path) -> dict[str, Any]:
    """A diagnostic next to I6, with no pass rule: on every probe token of the layers of the parity check, where the
    fast routing and the model's own gate select other experts, whether the ranking values at the k-th place are an
    exact tie. Writes `parity_tie_gates.json`; `parity.json` is not touched."""
    import mlx.core as mx

    from expert_soup.calibrate import CalibrationError, CalibrationFolder

    adapter = adapter_for(model, folder)
    try:
        calibration = CalibrationFolder(out / "calibration", draw=DRAW)
    except CalibrationError as error:
        raise ModelsError(str(error)) from error
    layers = []
    for layer in parity_layers(adapter):
        lw, probe = adapter.layer(layer), calibration.probe(layer).float()
        routing = adapter.route(probe, lw)
        own = adapter.mlx_module(lw)(mx.array(probe.numpy()))
        rows = tie_rows(
            routing.scores,
            routing.index,
            _to_torch(own["index"]).long(),
            adapter.top_k,
            reference_gates=routing.gates,
            module_gates=_to_torch(own["gates"]),
        )
        layers.append({"layer": layer, **rows})
        del lw
        mx.clear_cache()
    doc = {
        "check": "diagnostic next to I6 (A0.28): selections that differ at an exact tie, no pass rule",
        "model": model,
        "top_k": adapter.top_k,
        "layers": layers,
        "inputs": {"calibration_meta_sha256": sha256_file(calibration.meta_path), "model": adapter.folder.identity()},
        "environment": versions(),
    }
    write_result(out / "parity_tie_gates.json", canonical_json(doc))
    return doc


def require_parity(model: str, folder: Path, out: Path) -> dict[str, Any]:
    """`parity.json` of this model and these inputs, passed; `ModelsError` otherwise (no number counts without it)."""
    path = out / "parity.json"
    if not path.is_file():
        raise ModelsError(f"{path} not found: run `parity` first, no number counts unless parity passes")
    doc = json.loads(path.read_text())
    if not doc.get("passed"):
        raise ModelsError(f"{path}: parity did not pass ({doc.get('summary')}): no number counts")
    adapter = adapter_for(model, folder)
    if doc["model"] != model or doc["inputs"]["model"] != adapter.folder.identity():
        raise ModelsError(f"{path}: made for another model or another snapshot than {folder}")
    meta = out / "calibration" / f"meta.D{DRAW}.json"
    if not meta.is_file() or doc["inputs"]["calibration_meta_sha256"] != sha256_file(meta):
        raise ModelsError(f"{path}: made from another calibration run than {meta}")
    return doc


# ---- command line -------------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m expert_soup.feas_models", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--model", required=True, choices=NAMES)
        p.add_argument("--folder", required=True, help="the local snapshot of the model (read, never written)")
        p.add_argument("--out", required=True, help="feasibility/models/<model>/")
        return p

    p = add("facts", "write facts.md")
    p.add_argument("--repo", default=None, help="Hugging Face name of the model (default: the one of A0.28)")
    p = add("calibrate", "the calibration pass: 96 prompts of D1, greedy completions, taps on")
    p.add_argument("--draw", type=int, default=DRAW, help="the draw number of the files and of the probe seed")
    p.add_argument("--item-draw", type=int, default=None, help="the item file of the prompts (default: the draw)")
    p.add_argument("--skip", type=int, default=0, help="prompts of each source to skip (A0.32: the second draw)")
    p.add_argument("--items", default=None, help="item files folder (default: items/ of the repository)")
    p.add_argument("--stop-after", type=int, default=None, help="stop cleanly after this many prompts")
    add("parity", "invariant I6 on the first, the middle and the last MoE layer")
    add("parity-ties", "diagnostic: the selections that differ in the parity layers, and whether they are exact ties")
    p = add("tier1", "Tier 1: the weight measures of Level 0 on the dequantized weights (needs a passed parity.json)")
    p.add_argument("--repo", default=None, help="Hugging Face name of the model (default: the one of A0.28)")
    p = add("tier2", "Tier 2: pair counts, removed shares and new-row shares (needs a passed parity.json)")
    p.add_argument("--repo", default=None, help="Hugging Face name of the model (default: the one of A0.28)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from expert_soup.calibrate import CalibrationError
    from soup_eval.items import ItemError

    args = build_parser().parse_args(argv)
    out = Path(args.out)
    errors = (ModelsError, FeasibilityError, CalibrationError, ItemError, FileExistsError)
    try:
        if args.command == "facts":
            print(run_facts(args.model, Path(args.folder), args.repo or HF_REPOS[args.model], out))
        elif args.command == "calibrate":
            done, total = run_calibration(
                CalibrateConfig(
                    args.model, Path(args.folder), out / "calibration",
                    Path(args.items) if args.items else DEFAULT_ITEMS, stop_after=args.stop_after,
                    draw=args.draw, item_draw=args.item_draw, skip=args.skip,
                )
            )  # fmt: skip
            print(f"{out / 'calibration'}: {done} of {total} prompts")
        elif args.command == "parity":
            doc = run_parity(args.model, Path(args.folder), out)
            print(f"{'PASS' if doc['passed'] else 'FAIL'} I6 {args.model}: {doc['summary']}")
            return 0 if doc["passed"] else 1
        elif args.command == "parity-ties":
            doc = run_parity_ties(args.model, Path(args.folder), out)
            print(
                f"{out / 'parity_tie_gates.json'}: {sum(r['mismatch_tokens'] for r in doc['layers'])} differing tokens"
            )
        elif args.command in ("tier1", "tier2"):
            from expert_soup import feas_models_tiers as tiers

            run = tiers.run_tier1 if args.command == "tier1" else tiers.run_tier2
            run(args.model, Path(args.folder), out, args.repo or HF_REPOS[args.model])
            print(f"{out}: {args.command} written")
    except errors as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
