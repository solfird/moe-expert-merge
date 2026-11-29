"""The arms of amendment A0.36 on Nemotron 3.5 Lightning 30B A3B: what an arm is, how it is built, how it is written to
a file, and the slow reference of an arm.

Implementation without an assembler (A0.36). The model on disk is the Full model: 128 experts and 128 router rows in
each of the 23 MoE layers. An arm is a small description of each layer, `LayerArm`, that the MLX modules of
`expert_soup.mlx_nemotron_arms` put on the loaded model:

- stock format (P-REAP): the router ranks `sigmoid(x W^T) + e_score_correction_bias`; a removed expert is excluded by
  setting its ranking value to minus infinity before the top 6, so the selection and the gates (the plain scores of the
  six selected experts divided by their sum plus 1e-20, times 2.5) are those of a model without it. The rows and the
  bias entries of the kept experts are unchanged;
- redirect format (B-zero, B-soup1, B-soup4-align): the original router and top 6 run over all 128 rows with the
  original gates, which are not renormalized after a removal (A0.13). A selected removed expert is answered by nothing
  (B-zero) or by the soup of its group; the gates of the slots that point to the same soup are added and the soup runs
  once per token with the sum. A redirect arm has no new router row, so no new bias entry either.

S1-avg and S1-rep are not built (A0.36): there is no stock soup here, and a spec file with one is refused.

The rules of the arms are those of A0.2, A0.3, A0.13 and A0.26 and are executed by the study's own builders
(`build.build_redirect_layer`, `recipes.apply_recipe`) on the dequantized 4-bit weights of the model (A0.28: the
full-precision files are not on disk). An expert of Nemotron has two matrices and no gate projection: the first matrix,
`fc1` (I, H), goes where the builders keep `gate_up_proj`, the second, `fc2` (H, I), where they keep `down_proj`, and
`MoEWeights.gated` is False, which makes the hidden units of an expert the I rows of `fc1` with the I columns of `fc2`.

The file. `<name>.json` and `<name>.safetensors`: the JSON holds the arm, the rate, the draw, the mode, the hash of the
tensor file and, per layer, the removed experts and the groups; the tensors are `layer<L>.extra_fc1` (K, I, H) and
`layer<L>.extra_fc2` (K, H, I), stored in bf16 (A0.3: sums in float32, storage bf16, then 4-bit at install). A file
that does not match its hash, an arm that does not match its rule or a layer that is not whole is refused.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from expert_soup.build import LayerInputs, build_redirect_layer
from expert_soup.gemma_arms import KIND, REDIRECT, STOCK, ArmError, ArmReference, _canonical, _ids, sha256_of
from expert_soup.models.base import LayerWeights, Routing, relu2
from expert_soup.plan import LayerPlan, spec_of
from expert_soup.weights import MoEWeights

FORMAT_VERSION = 1
MODEL = "nemotron"
# arm -> rates (percent removed) of A0.36: the four arms at both rates (Full is not an arm)
ARM_RATES: dict[str, tuple[int, ...]] = {
    "P-REAP": (50, 75),
    "B-zero": (50, 75),
    "B-soup1": (50, 75),
    "B-soup4-align": (50, 75),
}
REUSE_ARMS = ("B-soup1", "B-soup4-align")  # A0.36: the arms the stop rule is about
STOP_IDS = (2, 11)  # A0.36, facts sheet: generation stops before '</s>' (2) and '<|im_end|>' (11)
STORAGE_DTYPE = torch.bfloat16
_TENSORS = ("extra_fc1", "extra_fc2")


def mode_of(arm: str) -> str:
    """ "stock" for the family A arm of A0.2 (P-REAP), "redirect" for the family B arms."""
    if arm not in ARM_RATES:
        raise ArmError(f"arm {arm!r} is not an arm of A0.36; they are {sorted(ARM_RATES)}")
    return STOCK if spec_of(arm).family == "A" else REDIRECT


def check_cell(arm: str, rate: int) -> None:
    mode_of(arm)
    if rate not in ARM_RATES[arm]:
        raise ArmError(f"arm {arm} is run at {ARM_RATES[arm]} percent removed in A0.36, not at {rate}")


# ---- one layer ------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LayerArm:
    """One layer of an arm. `removed` experts are not run as themselves. `groups` are the removed experts behind each
    extra expert (a redirect soup). Tensors are float32 or bf16."""

    layer: int
    experts: int
    removed: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...] = ()
    extra_fc1: torch.Tensor | None = None  # (K, I, H)
    extra_fc2: torch.Tensor | None = None  # (K, H, I)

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
        for name in _TENSORS:
            tensor = getattr(self, name)
            if (tensor is None) != (k == 0) or (tensor is not None and tensor.shape[0] != k):
                raise ArmError(f"layer {self.layer}: {name} must hold one expert per group ({k})")

    @property
    def extras(self) -> int:
        return len(self.groups)


def nemotron_weights(adapter: Any, lw: LayerWeights) -> MoEWeights:
    """The tensors of a Nemotron layer in the layout of the study's builders: `gate_up_proj` (E, I, H) is `fc1` and
    `down_proj` (E, H, I) is `fc2` (`gated` is False: no gate projection, `relu2`); the shared fields are empty (the
    shared expert is not an expert of the routed set)."""
    hidden = lw.router.shape[1]
    return MoEWeights(
        router=lw.router,
        gate_up_proj=lw.experts["fc1"],
        down_proj=lw.experts["fc2"],
        shared_gate_proj=torch.zeros(0, hidden),
        shared_up_proj=torch.zeros(0, hidden),
        shared_down_proj=torch.zeros(hidden, 0),
        shared_expert_gate=torch.zeros(1, hidden),
        top_k=adapter.top_k,
        act="relu2",
        gated=False,
    )


def build_layer_arm(plan: LayerPlan, w: MoEWeights, inputs: LayerInputs) -> LayerArm:
    """The layer of the arm `plan` names, built with the study's builders on the float32 weights `w`."""
    mode_of(plan.arm)  # an arm that is not an arm of A0.36 is refused here (S1-avg and S1-rep are not built)
    if w.gated:
        raise ArmError(f"layer {plan.layer}: the weights of a Nemotron layer have no gate projection")
    if not plan.groups:
        if plan.num_experts != w.num_experts:
            raise ValueError(f"the plan is for {plan.num_experts} experts, the weights hold {w.num_experts}")
        return LayerArm(plan.layer, plan.num_experts, plan.removed)
    built = build_redirect_layer(plan, w, inputs)
    return LayerArm(
        plan.layer, plan.num_experts, plan.removed, plan.groups, built.spec.extra_gate_up, built.spec.extra_down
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
    """The shape of an arm per layer: the groups the arm of A0.2 has."""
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


# ---- the slow reference of an arm, from the vendor code -------------------------------------------------------------


def _check_mode(mode: str, la: LayerArm) -> None:
    if mode not in (STOCK, REDIRECT):
        raise ArmError(f"mode {mode!r} is not {STOCK!r} or {REDIRECT!r}")
    if mode == STOCK and la.groups:
        raise ArmError(f"layer {la.layer}: a stock arm has no soup; S1-avg and S1-rep are not built (A0.36)")


def arm_reference(adapter: Any, lw: LayerWeights, la: LayerArm, mode: str, hidden: torch.Tensor) -> ArmReference:
    """The slow reference of one layer of an arm, one token and one slot at a time, float32, written from the vendor
    code of `mlx_lm/models/nemotron_h.py` (mlx-lm 0.32.2, lines in `feasibility/models/nemotron/facts.md`) and from
    the rule of A0.36, not from the modules of the study.

    Per token: `original = sigmoid(W x)` (345), the ranking value `original + e_score_correction_bias` (346); a stock
    arm sets the ranking value of every removed expert to minus infinity (A0.36); the top 6 of the ranking value
    (357-359); the plain scores of the selected experts (360), divided by their sum plus 1e-20 (361-363), times
    `routed_scaling_factor` (364). Each selected expert is `fc2 relu2(fc1 x)` (`SwitchMLP`, 249-251); the routed sum
    adds the gate times that output (438); the shared expert `down relu2(up x)` (331) is added for every token (444).
    A redirect arm does not mask the ranking and does not renormalize: a selected removed expert gives nothing
    (B-zero) or its soup, the gates that point to the same soup are added and the soup runs once (A0.13, A0.36)."""
    _check_mode(mode, la)
    fc1, fc2 = lw.experts["fc1"].float(), lw.experts["fc2"].float()
    up, down = lw.extras["shared_up"].float(), lw.extras["shared_down"].float()
    router, bias = lw.router.float(), lw.bias.float()  # type: ignore[union-attr]
    group_of = {m: k for k, g in enumerate(la.groups) for m in g}
    gone = set(la.removed)
    tokens, k = hidden.shape[0], adapter.top_k
    index_out, gates_out = torch.zeros(tokens, k, dtype=torch.long), torch.zeros(tokens, k)
    scores_out = torch.zeros(tokens, lw.num_experts)
    routed, shared = torch.zeros(tokens, adapter.hidden_size), torch.zeros(tokens, adapter.hidden_size)
    for t in range(tokens):
        x = hidden[t].float()
        original = torch.sigmoid(router @ x)  # line 345
        ranking = original + bias  # line 346
        if mode == STOCK:
            ranking[list(la.removed)] = float("-inf")  # A0.36: the removed experts never reach the top 6
        index = torch.topk(ranking, k).indices  # lines 357-359
        weights = original[index]  # line 360
        if k > 1 and adapter.norm_topk_prob:
            weights = weights / (weights.sum() + 1e-20)  # lines 361-363
        weights = weights * adapter.routed_scaling_factor  # line 364
        by_target: dict[tuple[str, int], torch.Tensor] = {}
        for s in range(k):
            e = int(index[s])
            if e in gone:
                if e not in group_of:
                    continue  # B-zero: nothing for that slot, the other gates are not renormalized
                key = ("extra", group_of[e])
            else:
                key = ("own", e)
            by_target[key] = by_target.get(key, torch.zeros(())) + weights[s]
        for (kind, i), g in by_target.items():
            if kind == "own":
                out = fc2[i] @ relu2(fc1[i] @ x)
            else:
                assert la.extra_fc1 is not None and la.extra_fc2 is not None
                out = la.extra_fc2[i].float() @ relu2(la.extra_fc1[i].float() @ x)
            routed[t] += g * out
        shared[t] = down @ relu2(up @ x)  # lines 331, 444
        index_out[t], gates_out[t], scores_out[t] = index, weights, ranking
    return ArmReference(index_out, gates_out, scores_out, routed, shared, routed + shared)


def arm_route(adapter: Any, lw: LayerWeights, la: LayerArm, mode: str, hidden: torch.Tensor) -> Routing:
    """The routing of the arm, vectorized (the fast side of the parity check): the vendor rule on every token at once
    (lines 345-364). A stock arm masks the ranking value of the removed experts and so gates over the six it selects;
    a redirect arm does not mask and keeps the original selection and gates."""
    _check_mode(mode, la)
    original = torch.sigmoid(hidden.float() @ lw.router.float().T)
    ranking = original + lw.bias.float()  # type: ignore[union-attr]
    if mode == STOCK:
        ranking[:, list(la.removed)] = float("-inf")
    index = torch.topk(ranking, adapter.top_k, dim=-1).indices
    gates = torch.gather(original, 1, index)
    if adapter.top_k > 1 and adapter.norm_topk_prob:
        gates = gates / (gates.sum(dim=-1, keepdim=True) + 1e-20)
    return Routing(index, gates * adapter.routed_scaling_factor, ranking)
