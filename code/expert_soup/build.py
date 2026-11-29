"""Apply the plan of one layer to its tensors.

Family A (stock format) returns `StockLayer`: N experts and N router rows, loadable by the stock classes. Slot order is
fixed: kept originals in ascending id, then one new expert per group in group order. Kept experts and their router
rows are copied bit for bit (`index_select`); M-fold is the one arm that changes some kept experts, namely the anchors.
Family B (redirect format) returns `RedirectLayer`: the original router and experts stay, and a `RedirectSpec` says
what answers each removed expert (see `reference.py`).

New router row of a group (A0.3): direction of the mean of the members' rows weighted by selection count, norm set to
the weighted mean of the members' norms; a member never selected has weight zero. When every member has weight zero,
or when the weighted mean row is the zero vector, the direction does not exist and the build stops with an error: the
protocol does not say what to do and nothing is chosen here.

Computation is float32; results are cast back to the dtype of the layer's weights.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

import torch

from expert_soup.plan import LayerPlan
from expert_soup.recipes import ZeroWeightError, apply_recipe
from expert_soup.reference import RedirectSpec, Replacement, validate_redirect
from expert_soup.weights import MoEWeights


@dataclass(frozen=True, eq=False)
class LayerInputs:
    """Statistics of the layer that a build reads. A field a given arm does not use may be None."""

    counts: torch.Tensor | None  # (E,) selection count of each expert
    reap: torch.Tensor | None  # (E,) REAP score of each expert
    probe: torch.Tensor | None  # (P, H) shared probe hidden states (S4-align)
    constants: torch.Tensor | None  # (E, H) mean output of each expert (B-const)


@dataclass(frozen=True, eq=False)
class StockLayer:
    """Tensors of a stock-format layer. `origins[s]` lists the original experts behind slot s."""

    router: torch.Tensor  # (N, H)
    gate_up_proj: torch.Tensor  # (N, 2*I, H)
    down_proj: torch.Tensor  # (N, H, I)
    origins: tuple[tuple[int, ...], ...]

    def as_weights(self, template: MoEWeights) -> MoEWeights:
        """The block tensors with this router and these experts; shared expert and top-k from `template`."""
        return replace(template, router=self.router, gate_up_proj=self.gate_up_proj, down_proj=self.down_proj)


@dataclass(frozen=True, eq=False)
class RedirectLayer:
    """Redirect-format description: the original tensors stay; `spec` answers the removed experts."""

    kept: tuple[int, ...]
    removed: tuple[int, ...]
    spec: RedirectSpec
    extra_origins: tuple[tuple[int, ...], ...]  # original experts behind each extra expert


def soup_router_row(rows: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """New router row of a group, A0.3. `rows` (m, H), `counts` (m,). Float32 inside, dtype of `rows` out."""
    r, c = rows.float(), counts.float()
    total = c.sum()
    if total <= 0:
        raise ZeroWeightError("every member of the group was never selected: the router row has no direction")
    mean = (c.unsqueeze(1) * r).sum(dim=0) / total
    norm = mean.norm()
    if norm == 0:
        raise ValueError("the weighted mean router row is the zero vector, its direction is undefined")
    mean_norm = (c * r.norm(dim=1)).sum() / total
    return (mean / norm * mean_norm).to(rows.dtype)


def _check(plan: LayerPlan, w: MoEWeights, inputs: LayerInputs, family: str) -> None:
    if plan.family != family:
        raise ValueError(f"arm {plan.arm} is family {plan.family}, this builder takes family {family}")
    if plan.num_experts != w.num_experts:
        raise ValueError(f"the plan is for {plan.num_experts} experts, the weights hold {w.num_experts}")
    for name in ("counts", "reap"):
        value = getattr(inputs, name)
        if value is not None and value.shape != (w.num_experts,):
            raise ValueError(f"{name} must have shape ({w.num_experts},), got {tuple(value.shape)}")
    if family == "A" and plan.target_experts < w.top_k:
        raise ValueError(f"{plan.target_experts} experts per layer is below top_k={w.top_k}")


def _merge(
    plan: LayerPlan, w: MoEWeights, inputs: LayerInputs, ids: tuple[int, ...] | list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge the experts `ids` with the recipe of the plan and cast back to the storage dtype."""
    index = torch.tensor(list(ids), dtype=torch.long)
    reap = None if inputs.reap is None else inputs.reap[index]
    gate_up, down = apply_recipe(
        plan.recipe,
        w.gate_up_proj[index],
        w.down_proj[index],
        settings=plan.settings,
        reap=reap,
        probe=inputs.probe,
        act_fn=w.act_fn,
        gated=w.gated,
    )
    return gate_up.to(w.gate_up_proj.dtype), down.to(w.down_proj.dtype)


def build_stock_layer(plan: LayerPlan, w: MoEWeights, inputs: LayerInputs) -> StockLayer:
    """Stock-format tensors of one layer for an arm of family A."""
    _check(plan, w, inputs, "A")
    kept = torch.tensor(plan.kept, dtype=torch.long)
    gate_up = torch.index_select(w.gate_up_proj, 0, kept)
    down = torch.index_select(w.down_proj, 0, kept)
    router = torch.index_select(w.router, 0, kept)
    origins: list[tuple[int, ...]] = [(k,) for k in plan.kept]
    if plan.arm == "M-fold":
        for anchor, group in zip(plan.anchors, plan.groups, strict=True):
            slot = plan.kept.index(anchor)
            members = tuple(sorted((anchor, *group)))
            gate_up[slot], down[slot] = _merge(plan, w, inputs, members)
            origins[slot] = members
    elif plan.groups:
        if inputs.counts is None:
            raise ValueError(f"arm {plan.arm} needs `counts` for the new router rows")
        new_gate_up, new_down, new_rows = [], [], []
        for group in plan.groups:
            merged_gate_up, merged_down = _merge(plan, w, inputs, group)
            members = torch.tensor(group, dtype=torch.long)
            new_gate_up.append(merged_gate_up)
            new_down.append(merged_down)
            new_rows.append(soup_router_row(w.router[members], inputs.counts[members]))
            origins.append(group)
        gate_up = torch.cat([gate_up, torch.stack(new_gate_up)])
        down = torch.cat([down, torch.stack(new_down)])
        router = torch.cat([router, torch.stack(new_rows)])
    return StockLayer(router, gate_up, down, tuple(origins))


def build_redirect_layer(plan: LayerPlan, w: MoEWeights, inputs: LayerInputs) -> RedirectLayer:
    """Redirect-format description of one layer for an arm of family B."""
    _check(plan, w, inputs, "B")
    replacements: dict[int, Replacement] = {}
    constants = extra_gate_up = extra_down = None
    extra_origins: tuple[tuple[int, ...], ...] = ()
    if plan.arm == "B-zero":
        replacements = {e: Replacement("zero") for e in plan.removed}
    elif plan.arm == "B-const":
        if inputs.constants is None or inputs.constants.shape != (w.num_experts, w.router.shape[1]):
            raise ValueError("arm B-const needs `constants` of shape (E, H)")
        constants = torch.index_select(inputs.constants, 0, torch.tensor(plan.removed, dtype=torch.long))
        replacements = {e: Replacement("const", row) for row, e in enumerate(plan.removed)}
    else:
        merged = [_merge(plan, w, inputs, group) for group in plan.groups]
        extra_gate_up = torch.stack([g for g, _ in merged])
        extra_down = torch.stack([d for _, d in merged])
        extra_origins = tuple(plan.groups)
        replacements = {m: Replacement("extra", g) for g, group in enumerate(plan.groups) for m in group}
    spec = RedirectSpec(replacements, constants, extra_gate_up, extra_down)
    validate_redirect(spec, w)
    return RedirectLayer(plan.kept, plan.removed, spec, extra_origins)


def build_layer(plan: LayerPlan, w: MoEWeights, inputs: LayerInputs) -> StockLayer | RedirectLayer:
    """Build the layer of any arm: `StockLayer` for family A, `RedirectLayer` for family B."""
    if plan.family == "A":
        return build_stock_layer(plan, w, inputs)
    return build_redirect_layer(plan, w, inputs)


def _feed(h: hashlib._Hash, name: str, tensor: torch.Tensor | None) -> None:
    h.update(name.encode())
    if tensor is None:
        h.update(b"none")
        return
    t = tensor.detach().contiguous()
    h.update(f"{t.dtype}{tuple(t.shape)}".encode())
    h.update(t.flatten().view(torch.uint8).numpy().tobytes())


def digest(layer: StockLayer | RedirectLayer) -> str:
    """SHA-256 over the tensors, dtypes, shapes and structure of a built layer, for the build-twice check."""
    h = hashlib.sha256()
    if isinstance(layer, StockLayer):
        h.update(f"stock{layer.origins}".encode())
        for name in ("router", "gate_up_proj", "down_proj"):
            _feed(h, name, getattr(layer, name))
    else:
        rep = sorted((e, r.kind, r.index) for e, r in layer.spec.replacements.items())
        h.update(f"redirect{layer.kept}{layer.removed}{rep}{layer.extra_origins}".encode())
        _feed(h, "constants", layer.spec.constants)
        _feed(h, "extra_gate_up", layer.spec.extra_gate_up)
        _feed(h, "extra_down", layer.spec.extra_down)
    return h.hexdigest()
