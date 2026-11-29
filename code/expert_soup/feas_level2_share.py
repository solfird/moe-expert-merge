"""Selection share on the probe: does a new router row, or a removed expert's soup, receive tokens? (A0.24)

`python -m expert_soup.feas_level2_share`. No model is loaded: the router weights of the vendor folder (256 rows per
layer) and the calibration run (probe hidden states, selection counts) are enough. For every MoE layer, with the 2,048
probe tokens of the calibration run (hidden states of the Full model):

- Stock format (S1, S4). The new router row of each group is built as the assembler builds it
  (`build.soup_router_row`: the mean of the members' rows weighted by selection counts, direction kept, norm set to the
  weighted mean norm). The layer then has the kept rows and the new rows; a token takes the 8 best of them, with gates
  from the softmax over those rows divided by their sum (A0.13). Per new row: the share of tokens whose top-8 holds it,
  the mean gate it gets (0 when not selected), its mean rank among the kept rows, and the largest margin of its logit
  over the k-th best kept logit. Next to it, for the members of its group in the Full model (256 rows, same rule):
  the share of tokens whose top-8 holds at least one member, the mean summed gate of the members, and the mean number
  of members in the top-8.
- Redirect format (B-soup1, B-soup4). The router keeps its 256 rows and a token's gates are those of the Full model.
  A soup receives the gates of the removed experts of its group, so per group: the share of tokens with at least one
  selected member, the mean summed gate, the mean number of selected members; and the same for all removed experts.

A group none of whose members any calibration token selected has no router row and stops the stock computation, as in
`build.py` (A0.13). The probe hidden states are those of the Full model, not of the built model: the Level 2 runs are
the check on the built model.

Output: one JSON (inputs by SHA-256, per-layer values, means over layers) and one text file. No time, no path.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from expert_soup.build import ZeroWeightError, soup_router_row

TOP_K = 8
KINDS = ("stock", "redirect")
Inputs = Callable[[int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]  # layer -> (router, probe, counts)


class ShareError(ValueError):
    """A plan or an input the selection share cannot use. The message names the file or the layer."""


def top_k_gates(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The k best rows of each token and their gates: softmax over all rows, the k values divided by their sum."""
    probs = torch.softmax(logits, dim=-1)
    values, index = probs.topk(k, dim=-1)
    return index, values / values.sum(dim=-1, keepdim=True)


def member_stats(index: torch.Tensor, gates: torch.Tensor, members: Sequence[int]) -> dict[str, float]:
    """Share of tokens with at least one member in the top-k, mean summed member gate, mean number of members."""
    hit = torch.isin(index, torch.tensor(list(members), dtype=index.dtype))
    return {
        "share": float(hit.any(dim=-1).float().mean()),
        "gate": float((gates * hit).sum(dim=-1).mean()),
        "slots": float(hit.sum(dim=-1).float().mean()),
    }


def stock_row_share(
    router: torch.Tensor,
    probe: torch.Tensor,
    counts: torch.Tensor,
    kept: Sequence[int],
    groups: Sequence[Sequence[int]],
    top_k: int = TOP_K,
) -> list[dict[str, float]]:
    """One record per new row of a stock-format layer (see the module text)."""
    members = [e for g in groups for e in g]
    if sorted([*kept, *members]) != list(range(router.shape[0])):
        raise ShareError(f"the kept experts and the groups must partition the {router.shape[0]} experts of the layer")
    new_rows = []
    for j, g in enumerate(groups):
        try:
            new_rows.append(soup_router_row(router[list(g)], counts[list(g)]))
        except ZeroWeightError as error:
            raise ShareError(f"group {j}: every member was never selected, the router row has no direction") from error
    rows = torch.cat([router[list(kept)], torch.stack(new_rows)])
    logits = probe @ rows.T
    index, gates = top_k_gates(logits, top_k)
    full_index, full_gates = top_k_gates(probe @ router.T, top_k)
    kept_logits = logits[:, : len(kept)]
    eighth = kept_logits.topk(top_k, dim=-1).values[:, -1]
    out = []
    for j, g in enumerate(groups):
        slot = len(kept) + j
        chosen = index == slot
        new_logit = logits[:, slot]
        full = member_stats(full_index, full_gates, g)
        out.append(
            {
                "members": len(g),
                "share_new": float(chosen.any(dim=-1).float().mean()),
                "gate_new": float((gates * chosen).sum(dim=-1).mean()),
                "mean_rank_among_kept": float(((kept_logits > new_logit[:, None]).sum(dim=-1) + 1).float().mean()),
                "max_margin_over_8th_kept": float((new_logit - eighth).max()),
                "share_members": full["share"],
                "gate_members": full["gate"],
                "slots_members": full["slots"],
            }
        )
    return out


def redirect_share(
    router: torch.Tensor,
    probe: torch.Tensor,
    removed: Sequence[int],
    groups: Sequence[Sequence[int]],
    top_k: int = TOP_K,
) -> dict[str, Any]:
    """Share and gate of the removed experts, per group and all together, with the gates of the Full model."""
    if sorted(e for g in groups for e in g) != sorted(removed):
        raise ShareError("the groups must be the removed experts, each in exactly one group")
    index, gates = top_k_gates(probe @ router.T, top_k)
    return {
        "groups": [{"members": len(g), **member_stats(index, gates, g)} for g in groups],
        "all_removed": {"members": len(removed), **member_stats(index, gates, removed)},
    }


# ---- the whole model ---------------------------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def compute_share(
    plans: Sequence[Mapping[str, Any]], inputs_of: Inputs, *, kind: str, top_k: int = TOP_K
) -> dict[str, Any]:
    """The per-layer records of every layer of `plans` and their means over the layers."""
    if kind not in KINDS:
        raise ShareError(f"kind must be one of {KINDS}, got {kind!r}")
    layers = []
    for plan in plans:
        router, probe, counts = inputs_of(plan["layer"])
        if kind == "stock":
            groups = stock_row_share(router, probe, counts, plan["kept"], plan["groups"], top_k)
            layers.append({"layer": plan["layer"], "groups": groups})
        else:
            layers.append(
                {"layer": plan["layer"], **redirect_share(router, probe, plan["removed"], plan["groups"], top_k)}
            )
    n_groups = len(layers[0]["groups"])
    mean_groups = []
    for j in range(n_groups):
        rows = [layer["groups"][j] for layer in layers]
        agg = {
            k: (max(r[k] for r in rows) if k == "max_margin_over_8th_kept" else _mean([r[k] for r in rows]))
            for k in rows[0]
        }
        lead = "share_new" if kind == "stock" else "share"
        agg[f"{lead}_min"] = min(r[lead] for r in rows)
        agg[f"{lead}_max"] = max(r[lead] for r in rows)
        mean_groups.append(agg)
    mean: dict[str, Any] = {"groups": mean_groups}
    if kind == "redirect":
        rows = [layer["all_removed"] for layer in layers]
        mean["all_removed"] = {k: _mean([r[k] for r in rows]) for k in rows[0]}
    return {"top_k": top_k, "layers": layers, "mean": mean}


def load_plan(path: Path) -> list[dict[str, Any]]:
    """The layers of a plan file (`make_plan` output): layer, kept, removed, groups."""
    if not Path(path).is_file():
        raise ShareError(f"{path} not found")
    layers = json.loads(Path(path).read_text()).get("layers")
    if not isinstance(layers, list) or not layers:
        raise ShareError(f"{path}: the plan file has no layers")
    return [{"layer": p["layer"], "kept": p["kept"], "removed": p["removed"], "groups": p["groups"]} for p in layers]


# ---- the text ------------------------------------------------------------------------------------------------------


def _pct(x: float) -> str:
    return f"{100 * x:.3f}%"


def render_text(doc: Mapping[str, Any]) -> str:
    out = [
        "Selection share on the probe (A0.24). Shares are shares of the 2,048 probe tokens of the calibration run.",
        "",
    ]
    for kind in KINDS:
        for name, result in doc.get(kind, {}).items():
            out += [f"## {kind} {name}", ""]
            for layer in result["layers"]:
                for j, g in enumerate(layer["groups"]):
                    if kind == "stock":
                        out.append(
                            f"layer {layer['layer']} group {j}: {g['members']:g} members; new row in the top-"
                            f"{result['top_k']} of {_pct(g['share_new'])} of tokens, gate {g['gate_new']:.5f}, "
                            f"rank {g['mean_rank_among_kept']:.1f} among the kept rows, "
                            f"margin {g['max_margin_over_8th_kept']:+.2f}; "
                            f"members in the Full model: share {_pct(g['share_members'])}, "
                            f"gate {g['gate_members']:.5f}, slots {g['slots_members']:.3f}"
                        )
                    else:
                        out.append(
                            f"layer {layer['layer']} group {j}: {g['members']:g} members; share {_pct(g['share'])}, "
                            f"gate {g['gate']:.5f}, slots {g['slots']:.3f}"
                        )
                if kind == "redirect":
                    a = layer["all_removed"]
                    out.append(
                        f"layer {layer['layer']} all removed: share {_pct(a['share'])}, gate {a['gate']:.5f}, "
                        f"slots {a['slots']:.3f}"
                    )
            out.append("")
            for j, g in enumerate(result["mean"]["groups"]):
                if kind == "stock":
                    out.append(
                        f"mean over layers, group {j}: new row share {_pct(g['share_new'])} "
                        f"(layers {_pct(g['share_new_min'])} to {_pct(g['share_new_max'])}), "
                        f"gate {g['gate_new']:.5f}; members in the Full model share "
                        f"{_pct(g['share_members'])}, gate {g['gate_members']:.5f}"
                    )
                else:
                    out.append(
                        f"mean over layers, group {j}: share {_pct(g['share'])} (layers {_pct(g['share_min'])} to "
                        f"{_pct(g['share_max'])}), gate {g['gate']:.5f}, slots {g['slots']:.3f}"
                    )
            if kind == "redirect":
                a = result["mean"]["all_removed"]
                out.append(f"mean over layers, all removed: share {_pct(a['share'])}, gate {a['gate']:.5f}")
            out.append("")
    return "\n".join(out)


# ---- command line --------------------------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m expert_soup.feas_level2_share", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("--vendor", required=True, help="vendor folder (router weights are read)")
    parser.add_argument("--calibration", required=True, help="calibration folder (probe and selection counts, draw 1)")
    parser.add_argument("--plans", required=True, help="folder of `<name>.D1.plan.json` files")
    parser.add_argument("--stock", nargs="*", default=[], help="plan names of stock-format arms, e.g. S4-avg.r50")
    parser.add_argument("--redirect", nargs="*", default=[], help="plan names of redirect arms, e.g. B-soup4.r75")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-txt", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from expert_soup.calibrate import CalibrationError, CalibrationFolder
    from expert_soup.feas_reader import FeasReaderError, VendorReader

    try:
        args = build_parser().parse_args(argv)
    except SystemExit as stop:
        return int(stop.code) if isinstance(stop.code, int) else 2
    try:
        vendor = VendorReader(args.vendor)
        calibration = CalibrationFolder(args.calibration, draw=1)

        @functools.cache
        def inputs_of(layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            router = vendor.read_float32(vendor.names(layer)["router"])
            return router, calibration.probe(layer).float(), calibration.layer_stats(layer).counts()

        doc: dict[str, Any] = {
            "calibration_meta_sha256": _sha256(calibration.meta_path),
            "stock": {},
            "redirect": {},
            "plans": {},
        }
        for kind, names in (("stock", args.stock), ("redirect", args.redirect)):
            for name in names:
                path = Path(args.plans) / f"{name}.D1.plan.json"
                plan = load_plan(path)
                doc["plans"][name] = _sha256(path)
                doc[kind][name] = compute_share(plan, inputs_of, kind=kind)
        text = render_text(doc)
    except (ShareError, CalibrationError, FeasReaderError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    Path(args.out_json).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    Path(args.out_txt).write_text(text)
    print(f"{args.out_json}, {args.out_txt}: {len(args.stock)} stock and {len(args.redirect)} redirect plans")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
