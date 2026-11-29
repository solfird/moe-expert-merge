"""Diagnostic after Level 2: does the new router row of S1-avg and S1-rep ever enter the top-8 of its layer?

S1-avg and S1-rep gave the same outputs on all 250 design items. The two arms differ only in the weights of the last
expert slot (a soup or the best removed expert) and share the new router row of A0.3 (the direction of the mean of the
removed experts' rows weighted by selection counts, with the weighted mean norm). If that row is never among the 8
best rows of a token, the slot is never used and the two models are the same model.

For each of the 40 layers this script builds the row with `build.soup_router_row` (the function of the assembler) from
the vendor router weights and the Level 1 statistics, scores the 2,048 probe hidden states of the calibration run
against the 127 kept rows and the new row, and reports: the share of probe tokens whose top-8 holds the new row, the
mean gate it gets, the largest margin of its logit over the 8th kept logit, and its mean rank among the 128 rows.
Router weights only (256 x 2048 per layer), no model is loaded. The probe is the hidden states of the Full model, not of
the S1 model: the 250 identical outputs are the check on the S1 model itself.

    python feasibility/level2/s1_new_row.py <vendor folder> <calibration folder> <S1-avg plan file>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from expert_soup.assemble import VendorFolder
from expert_soup.build import soup_router_row
from expert_soup.calibrate import CalibrationFolder

TOP_K = 8


def main(vendor_dir: Path, calibration_dir: Path, plan_file: Path) -> int:
    vendor = VendorFolder(vendor_dir)
    calibration = CalibrationFolder(calibration_dir, draw=1)
    plans = json.loads(plan_file.read_text())["layers"]
    shares: list[float] = []
    gates: list[float] = []
    margins: list[float] = []
    ranks: list[float] = []
    for plan in plans:
        layer = plan["layer"]
        name = vendor.names(layer)["router"]
        with safe_open(str(vendor._files[name]), framework="pt") as handle:
            router = handle.get_tensor(name).float()
        counts = calibration.layer_stats(layer).counts()
        kept, removed = torch.tensor(plan["kept"]), torch.tensor(plan["removed"])
        new_row = soup_router_row(router[removed], counts[removed])
        x = calibration.probe(layer).float()
        kept_logits, new_logit = x @ router[kept].T, x @ new_row
        probs = torch.softmax(torch.cat([kept_logits, new_logit[:, None]], dim=-1), dim=-1)
        top = probs.topk(TOP_K, dim=-1)
        is_new = top.indices == kept_logits.shape[1]
        gate = top.values / top.values.sum(dim=-1, keepdim=True)
        shares.append(is_new.any(dim=-1).float().mean().item())
        gates.append(torch.where(is_new, gate, torch.zeros_like(gate)).sum(dim=-1).mean().item())
        margins.append((new_logit - kept_logits.topk(TOP_K, dim=-1).values[:, -1]).max().item())
        ranks.append(((kept_logits > new_logit[:, None]).sum(dim=-1) + 1).float().mean().item())
        print(
            f"layer {layer:2d}: new row in the top-8 of {100 * shares[-1]:.3f}% of probe tokens, "
            f"mean gate {gates[-1]:.5f}, largest margin over the 8th kept logit {margins[-1]:+.2f}, "
            f"mean rank {ranks[-1]:.1f} of {kept_logits.shape[1] + 1}"
        )
    print(
        f"all {len(plans)} layers: share of probe tokens that select the new row, "
        f"mean {100 * sum(shares) / len(shares):.3f}% and largest {100 * max(shares):.3f}%; "
        f"largest margin of its logit over the 8th kept logit {max(margins):+.2f}; "
        f"mean rank {sum(ranks) / len(ranks):.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])))
