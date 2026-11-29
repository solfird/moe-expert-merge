"""The arms of amendment A0.32 on Gemma 4 26B A4B: what an arm is, how it is built, how it is written to a file.

Implementation without an assembler (A0.32). The model on disk is the Full model: 128 experts and 128 router rows per
layer. An arm is a small description of each layer, `LayerArm`, that the MLX modules of `expert_soup.mlx_gemma_arms`
put on the loaded model:

- stock format (P-REAP, S1-avg, S1-rep): the router ranks the rows that exist. A removed expert is excluded by setting
  its router score to minus infinity before the top-k, so selection, softmax and gates are those of a model without
  it. A soup is a new expert with its own router row and its own `per_expert_scale` (slot `E + k` of the router);
- redirect format (B-zero, B-soup1, B-soup4-align): the original router and top-k run over every row, with the gates
  the original router gives (the softmax over the selected scores times `per_expert_scale`). A selected removed expert
  is answered by nothing (B-zero) or by the soup of its group; the gates of the slots that point to the same soup are
  added and the soup runs once per token with the sum (A0.13, `reference.redirect_routed`).

The rules of the arms are those of A0.2, A0.3, A0.13 and A0.26 and are executed by the study's own builders
(`build.build_stock_layer`, `build.build_redirect_layer`, `recipes.apply_recipe`) on the dequantized 4-bit weights of
Gemma (A0.28: the full-precision files are not on disk). Gemma multiplies each selected expert's gate by
`per_expert_scale`; the scale of a new expert is the mean of its members' scales with the weights of the row, the
selection counts (S1-avg), or the scale of the representative member (S1-rep) (A0.32).

The file. `<name>.json` and `<name>.safetensors`: the JSON holds the arm, the rate, the draw, the mode, the hash of the
tensor file and, per layer, the removed experts and the groups; the tensors are `layer<L>.extra_gate_up` (K, 2I, H, the
gate first as in the vendor tensor), `layer<L>.extra_down` (K, H, I) and, for a stock soup, `layer<L>.new_rows` (K, H)
and `layer<L>.new_scale` (K,). Tensors are stored in bf16 (A0.3: sums in float32, storage bf16, then 4-bit at install).
A file that does not match its hash, an arm that does not match its rule or a layer that is not whole is refused.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from expert_soup.build import LayerInputs, build_redirect_layer, build_stock_layer
from expert_soup.models.base import LayerWeights, Routing, gelu_tanh, rms_norm
from expert_soup.plan import LayerPlan, spec_of
from expert_soup.recipes import ZeroWeightError, best_member
from expert_soup.weights import MoEWeights

FORMAT_VERSION = 1
KIND = "model-arm-spec"
MODEL = "gemma4"
STOCK, REDIRECT = "stock", "redirect"
# arm -> rates (percent removed) of A0.32: the stock soups at 50% only
ARM_RATES: dict[str, tuple[int, ...]] = {
    "P-REAP": (50, 75),
    "B-zero": (50, 75),
    "B-soup1": (50, 75),
    "B-soup4-align": (50, 75),
    "S1-avg": (50,),
    "S1-rep": (50,),
    "S1-zero": (50,),  # A0.33: the slot of S1-avg with an expert of zeros
}
REUSE_ARMS = ("B-soup1", "B-soup4-align", "S1-avg")  # A0.32: the arms the stop rule is about
STORAGE_DTYPE = torch.bfloat16
_TENSORS = ("extra_gate_up", "extra_down", "new_rows", "new_scale")


class ArmError(ValueError):
    """An arm, a spec file or an input that the Gemma arms cannot use as it is. The message names the item."""


def mode_of(arm: str) -> str:
    """ "stock" for the family A arms of A0.2, "redirect" for the family B arms."""
    if arm not in ARM_RATES:
        raise ArmError(f"arm {arm!r} is not an arm of A0.32; they are {sorted(ARM_RATES)}")
    return STOCK if spec_of(arm).family == "A" else REDIRECT


def check_cell(arm: str, rate: int) -> None:
    mode_of(arm)
    if rate not in ARM_RATES[arm]:
        raise ArmError(f"arm {arm} is run at {ARM_RATES[arm]} percent removed in A0.32, not at {rate}")


# ---- one layer ------------------------------------------------------------------------------------------------------


def _ids(name: str, ids: Sequence[int], experts: int) -> tuple[int, ...]:
    out = tuple(int(i) for i in ids)
    if list(out) != sorted(set(out)) or (out and (out[0] < 0 or out[-1] >= experts)):
        raise ArmError(f"{name}: ids must be sorted, distinct and in 0..{experts - 1}, got {list(out)}")
    return out


@dataclass(frozen=True, eq=False)
class LayerArm:
    """One layer of an arm. `removed` experts are not run as themselves. `groups` are the removed experts behind each
    extra expert (a redirect arm) or the members of each new expert (a stock soup). Tensors are float32 or bf16."""

    layer: int
    experts: int
    removed: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...] = ()
    extra_gate_up: torch.Tensor | None = None  # (K, 2I, H)
    extra_down: torch.Tensor | None = None  # (K, H, I)
    new_rows: torch.Tensor | None = None  # (K, H), a stock soup
    new_scale: torch.Tensor | None = None  # (K,), a stock soup

    def __post_init__(self) -> None:
        object.__setattr__(self, "removed", _ids(f"layer {self.layer} removed", self.removed, self.experts))
        groups = tuple(_ids(f"layer {self.layer} group", g, self.experts) for g in self.groups)
        object.__setattr__(self, "groups", groups)
        k = len(groups)
        members = [m for g in groups for m in g]
        if not set(members) <= set(self.removed):
            raise ArmError(f"layer {self.layer}: a group holds an expert that is not removed")
        if len(members) != len(set(members)):
            raise ArmError(f"layer {self.layer}: the groups must be disjoint")
        for name in ("extra_gate_up", "extra_down"):
            tensor = getattr(self, name)
            if (tensor is None) != (k == 0) or (tensor is not None and tensor.shape[0] != k):
                raise ArmError(f"layer {self.layer}: {name} must hold one expert per group ({k})")
        if (self.new_rows is None) != (self.new_scale is None):
            raise ArmError(f"layer {self.layer}: new_rows and new_scale go together")
        if self.new_rows is not None and (self.new_rows.shape[0] != k or self.new_scale.shape != (k,)):  # type: ignore[union-attr]
            raise ArmError(f"layer {self.layer}: a stock soup has one row and one scale per group ({k})")

    @property
    def extras(self) -> int:
        return len(self.groups)


def new_expert_scale(
    group: Sequence[int], counts: torch.Tensor, per_expert_scale: torch.Tensor, recipe: str, reap: torch.Tensor
) -> float:
    """The `per_expert_scale` of a new expert (A0.32): `avg`, the mean of the members' scales weighted by the
    selection counts of the members (the weights of the row); `rep`, the scale of the member with the best REAP score
    (the lowest id on a tie, as `recipes.best_member`); `zero` (A0.33) follows the gate rule of S1-avg, so the rule of
    `avg`."""
    members = list(group)
    if recipe in ("avg", "zero"):
        weights = counts[members].float()
        if float(weights.sum()) <= 0:
            raise ZeroWeightError("every member of the group was never selected: the scale has no weights")
        return float((weights * per_expert_scale[members].float()).sum() / weights.sum())
    if recipe == "rep":
        return float(per_expert_scale[members[best_member(reap[members])]])
    raise ArmError(f"recipe {recipe!r} has no rule for the scale of a new expert")


def build_layer_arm(plan: LayerPlan, w: MoEWeights, inputs: LayerInputs, per_expert_scale: torch.Tensor) -> LayerArm:
    """The layer of the arm `plan` names, built with the study's builders on the float32 weights `w`."""
    if per_expert_scale.shape != (w.num_experts,):
        raise ValueError(f"per_expert_scale holds {per_expert_scale.numel()} values for {w.num_experts} experts")
    mode = mode_of(plan.arm)
    if not plan.groups:
        return LayerArm(plan.layer, plan.num_experts, plan.removed)
    if mode == REDIRECT:
        built = build_redirect_layer(plan, w, inputs)
        return LayerArm(
            plan.layer, plan.num_experts, plan.removed, plan.groups, built.spec.extra_gate_up, built.spec.extra_down
        )
    if inputs.counts is None or inputs.reap is None:
        raise ValueError(f"layer {plan.layer}: arm {plan.arm} needs the selection counts and the REAP scores")
    built_stock = build_stock_layer(plan, w, inputs)
    n_kept = len(plan.kept)
    scales = torch.tensor(
        [new_expert_scale(g, inputs.counts, per_expert_scale, plan.recipe, inputs.reap) for g in plan.groups]
    )
    return LayerArm(
        plan.layer,
        plan.num_experts,
        plan.removed,
        plan.groups,
        built_stock.gate_up_proj[n_kept:],
        built_stock.down_proj[n_kept:],
        built_stock.router[n_kept:],
        scales,
    )


def gemma_weights(adapter: Any, lw: Any) -> MoEWeights:
    """The tensors of a Gemma layer in the layout of the study's builders: `gate_up_proj` (E, 2I, H) is the gate rows
    then the up rows (`gemma4.py`), the shared fields are empty (the dense branch is not an expert)."""
    ex = lw.experts
    hidden = lw.router.shape[1]
    return MoEWeights(
        router=lw.router,
        gate_up_proj=torch.cat([ex["gate_proj"], ex["up_proj"]], dim=1),
        down_proj=ex["down_proj"],
        shared_gate_proj=torch.zeros(0, hidden),
        shared_up_proj=torch.zeros(0, hidden),
        shared_down_proj=torch.zeros(hidden, 0),
        shared_expert_gate=torch.zeros(1, hidden),
        top_k=adapter.top_k,
        act="gelu_tanh",
    )


# ---- the whole arm and its file -------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ArmSpec:
    arm: str
    rate: int
    draw: int
    mode: str
    layers: Mapping[int, LayerArm]
    spec_sha256: str | None = None  # of the JSON file this was read from
    tensors_sha256: str | None = None


def _check_layer_rule(arm: str, layer: LayerArm) -> None:
    """The shape of an arm per layer: the groups and the new rows the arm of A0.2 has."""
    spec = spec_of(arm)
    where = f"layer {layer.layer}, arm {arm}"
    if not layer.removed:
        raise ArmError(f"{where}: no expert is removed")
    if spec.group_mode == "none":
        if layer.groups:
            raise ArmError(f"{where}: this arm has no group")
    else:
        if len(layer.groups) != spec.n_groups:
            raise ArmError(f"{where}: this arm has {spec.n_groups} group(s), the file has {len(layer.groups)}")
        if sorted(m for g in layer.groups for m in g) != list(layer.removed):
            raise ArmError(f"{where}: the groups must cover the removed experts exactly")
    stock_soup = mode_of(arm) == STOCK and bool(layer.groups)
    if stock_soup != (layer.new_rows is not None):
        raise ArmError(f"{where}: a stock soup has a router row and a scale, no other arm has")


def _canonical(obj: Mapping[str, Any]) -> str:
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def write_arm_spec(
    path: Path,
    arm: str,
    rate: int,
    draw: int,
    layers: Mapping[int, LayerArm],
    *,
    plan_sha256: str,
    provenance: Mapping[str, Any],
) -> None:
    """Write `path` (the JSON) and `<path stem>.safetensors` beside it. The files must not exist."""
    from safetensors.torch import save_file

    check_cell(arm, rate)
    if not layers:
        raise ArmError("the arm holds no layer")
    path = Path(path)
    tensor_path = path.with_suffix(".safetensors")
    for target in (path, tensor_path):
        if target.exists():
            raise FileExistsError(f"{target} exists: a spec file is never overwritten")
    tensors: dict[str, torch.Tensor] = {}
    body: dict[str, Any] = {}
    for number, layer in sorted(layers.items()):
        if number != layer.layer:
            raise ArmError(f"layer {number} holds the description of layer {layer.layer}")
        _check_layer_rule(arm, layer)
        body[str(number)] = {
            "experts": layer.experts,
            "removed": list(layer.removed),
            "groups": [list(g) for g in layer.groups],
        }
        for name in _TENSORS:
            value = getattr(layer, name)
            if value is not None:
                tensors[f"layer{number}.{name}"] = value.detach().to(STORAGE_DTYPE).contiguous()
    digest = None
    if tensors:
        save_file(tensors, str(tensor_path), metadata={"format": "pt"})
        digest = hashlib.sha256(tensor_path.read_bytes()).hexdigest()
    obj = {
        "kind": KIND,
        "version": FORMAT_VERSION,
        "model": MODEL,
        "arm": arm,
        "rate": rate,
        "draw": draw,
        "mode": mode_of(arm),
        "plan_sha256": plan_sha256,
        "tensors": tensor_path.name if tensors else None,
        "tensors_sha256": digest,
        "provenance": dict(provenance),
        "layers": body,
    }
    path.write_text(_canonical(obj))


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_arm_json(path: Path) -> dict[str, Any]:
    """The JSON of a spec file, checked for its kind, version and model."""
    path = Path(path)
    if not path.is_file():
        raise ArmError(f"{path} not found")
    try:
        obj = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ArmError(f"{path.name} is not valid JSON: {error}") from error
    if not isinstance(obj, dict) or obj.get("kind") != KIND:
        raise ArmError(f"{path.name} is not a model arm spec (kind {KIND!r})")
    if obj.get("version") != FORMAT_VERSION or obj.get("model") != MODEL:
        raise ArmError(f"{path.name}: version {obj.get('version')!r} and model {obj.get('model')!r} are not supported")
    return obj


def load_arm_spec(path: Path, layers: Iterable[int] | None = None) -> ArmSpec:
    """The arm of a spec file, for `layers` (every layer when None). The tensor file is checked against its hash."""
    from safetensors import safe_open

    path = Path(path)
    obj = read_arm_json(path)
    arm, rate = obj.get("arm"), obj.get("rate")
    if not isinstance(arm, str) or not isinstance(rate, int):
        raise ArmError(f"{path.name}: arm and rate are missing")
    check_cell(arm, rate)
    if obj.get("mode") != mode_of(arm):
        raise ArmError(f"{path.name}: mode {obj.get('mode')!r} does not belong to arm {arm}")
    tensor_path = None
    if obj.get("tensors") is not None:
        tensor_path = path.parent / str(obj["tensors"])
        if not tensor_path.is_file():
            raise ArmError(f"{path.name}: tensor file {tensor_path.name} not found")
        if sha256_of(tensor_path) != obj.get("tensors_sha256"):
            raise ArmError(f"{path.name}: the tensor file does not match its hash")
    wanted = sorted(int(k) for k in obj["layers"]) if layers is None else sorted(set(layers))
    missing = [n for n in wanted if str(n) not in obj["layers"]]
    if missing:
        raise ArmError(f"{path.name}: no description of layer(s) {missing}")
    built: dict[int, LayerArm] = {}
    handle = safe_open(str(tensor_path), framework="pt") if tensor_path is not None else None
    try:
        for n in wanted:
            body = obj["layers"][str(n)]
            tensors = {
                name: handle.get_tensor(f"layer{n}.{name}")
                for name in _TENSORS
                if handle is not None and f"layer{n}.{name}" in handle.keys()  # noqa: SIM118
            }
            layer = LayerArm(
                n, int(body["experts"]), tuple(body["removed"]), tuple(tuple(g) for g in body["groups"]), **tensors
            )
            _check_layer_rule(arm, layer)
            built[n] = layer
    finally:
        del handle
    return ArmSpec(arm, rate, int(obj["draw"]), obj["mode"], built, sha256_of(path), obj.get("tensors_sha256"))


# ---- the slow reference of an arm ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmReference:
    """What the slow reference of one layer of an arm gives for T tokens. `index` is in the index space of the router
    of the arm: the original expert ids, and for a stock soup `E + k` for the new expert k. `scores` (T, E') are the
    values the top-k ranks (minus infinity for a removed expert of a stock arm), for the tie rule of A0.31."""

    index: torch.Tensor
    gates: torch.Tensor
    scores: torch.Tensor
    routed: torch.Tensor
    shared: torch.Tensor
    output: torch.Tensor


def _check_mode(mode: str, la: LayerArm) -> None:
    if mode not in (STOCK, REDIRECT):
        raise ArmError(f"mode {mode!r} is not {STOCK!r} or {REDIRECT!r}")
    if mode == STOCK and la.groups and la.new_rows is None:
        raise ArmError(f"layer {la.layer}: a stock soup needs its router row and its scale")
    if mode == REDIRECT and la.new_rows is not None:
        raise ArmError(f"layer {la.layer}: a redirect arm has no router row, the original router serves every slot")


def stock_scores(adapter: Any, lw: LayerWeights, la: LayerArm, hidden: torch.Tensor) -> torch.Tensor:
    """The scores (T, E + K) a stock arm ranks: the rows of the model and the new rows, a removed expert at minus
    infinity before the top-k (A0.32)."""
    rows = lw.router.float() if la.new_rows is None else torch.cat([lw.router.float(), la.new_rows.float()])
    scores = adapter.scores_for_rows(hidden, lw, rows, None)
    scores[:, list(la.removed)] = float("-inf")
    return scores


def assembled_layer(lw: LayerWeights, la: LayerArm) -> tuple[LayerWeights, torch.Tensor]:
    """The layer of a stock arm as a layer of its own: the kept experts then the new experts, with their router rows
    and scales. `ids[s]` is the id of slot s in the index space of the arm."""
    gone = set(la.removed)
    kept = [e for e in range(la.experts) if e not in gone]
    ids = list(kept)
    gate, up, down = (lw.experts[n][kept].float() for n in ("gate_proj", "up_proj", "down_proj"))
    router, scale = lw.router[kept].float(), lw.extras["per_expert_scale"][kept].float()
    if la.extras:
        assert la.extra_gate_up is not None and la.extra_down is not None
        assert la.new_rows is not None and la.new_scale is not None
        width = la.extra_down.shape[2]
        gate = torch.cat([gate, la.extra_gate_up[:, :width].float()])
        up = torch.cat([up, la.extra_gate_up[:, width:].float()])
        down = torch.cat([down, la.extra_down.float()])
        router = torch.cat([router, la.new_rows.float()])
        scale = torch.cat([scale, la.new_scale.float()])
        ids += [la.experts + k for k in range(la.extras)]
    small = dataclasses.replace(
        lw,
        router=router,
        experts={"gate_proj": gate, "up_proj": up, "down_proj": down},
        extras={**lw.extras, "per_expert_scale": scale},
    )
    return small, torch.tensor(ids)


def arm_reference(adapter: Any, lw: LayerWeights, la: LayerArm, mode: str, hidden: torch.Tensor) -> ArmReference:
    """The slow reference of one layer of an arm, one token and one slot at a time, float32.

    A stock arm is the layer of the assembled model of its experts (kept originals, then the soups) run by the
    adapter's reference, which is written from the vendor code: A0.32 says the output of the arm equals that of an
    assembled model of the same experts. A redirect arm keeps the original routing and the dense branch of the
    adapter's reference and rebuilds the routed sum by the rule of A0.13: a selected removed expert gives nothing or
    its soup, the gates that point to the same target are added, and the target runs once."""
    _check_mode(mode, la)
    scores_in = hidden.float()
    if mode == STOCK:
        small, ids = assembled_layer(lw, la)
        ref = adapter.reference(scores_in, small)
        return ArmReference(
            ids[ref.index], ref.gates, stock_scores(adapter, lw, la, scores_in), ref.routed, ref.shared, ref.output
        )
    ref = adapter.reference(scores_in, lw)
    ex = lw.extras
    gate, up, down = (lw.experts[n].float() for n in ("gate_proj", "up_proj", "down_proj"))
    group_of = {m: k for k, g in enumerate(la.groups) for m in g}
    gone = set(la.removed)
    x2 = rms_norm(scores_in, ex["pre_ff2"], adapter.eps)
    routed = torch.zeros(scores_in.shape[0], adapter.hidden_size)
    for t in range(scores_in.shape[0]):
        by_target: dict[tuple[str, int], torch.Tensor] = {}
        for s in range(ref.index.shape[1]):
            e = int(ref.index[t, s])
            if e in gone:
                if e not in group_of:
                    continue  # B-zero: nothing for that slot, the other gates are not renormalized
                key = ("extra", group_of[e])
            else:
                key = ("own", e)
            by_target[key] = by_target.get(key, torch.zeros(())) + ref.gates[t, s]
        for (kind, i), g in by_target.items():
            if kind == "own":
                out = down[i] @ (gelu_tanh(gate[i] @ x2[t]) * (up[i] @ x2[t]))
            else:
                assert la.extra_gate_up is not None and la.extra_down is not None
                gu, dn = la.extra_gate_up[i].float(), la.extra_down[i].float()
                width = dn.shape[1]
                out = dn @ (gelu_tanh(gu[:width] @ x2[t]) * (gu[width:] @ x2[t]))
            routed[t] += g * out
    output = ref.shared + rms_norm(routed, ex["post_ff2"], adapter.eps)
    return ArmReference(ref.index, ref.gates, adapter.route(scores_in, lw).scores, routed, ref.shared, output)


def arm_route(adapter: Any, lw: LayerWeights, la: LayerArm, mode: str, hidden: torch.Tensor) -> Routing:
    """The routing of the arm, vectorized (the fast side of the parity check): a stock arm takes the top-k of the masked
    scores, the softmax over the k selected scores and the scale of the row that exists; a redirect arm routes as the
    model does."""
    _check_mode(mode, la)
    if mode == REDIRECT:
        return adapter.route(hidden.float(), lw)
    scores = stock_scores(adapter, lw, la, hidden.float())
    values, index = torch.topk(scores, adapter.top_k, dim=-1)
    scale = lw.extras["per_expert_scale"].float()
    if la.new_scale is not None:
        scale = torch.cat([scale, la.new_scale.float()])
    return Routing(index, torch.softmax(values, dim=-1) * scale[index], scores)
