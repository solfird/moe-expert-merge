"""`python -m soup_eval`: run, score, baseline, jury estimate|run|vote, verify-items.

Exit codes: 0 done; 1 the audit found a disagreement; 2 a usage or configuration error or a guard that refused (a value
that still says "unset", the freeze guard of A0.10, a bad cell, a changed item text); 3 a spend stop (HTTP 402 or the
cap); 4 the environment is not ready (Docker, the router key, another process holds the run folder).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from expert_soup.plan import DESIGN_ONLY_ARMS, FAMILY_B_ARMS
from soup_eval import (
    assertions,
    audit,
    baselines,
    compare,
    config,
    freeze,
    items,
    jury,
    meta,
    records,
    redirect_io,
    runner,
    sandbox,
    schema,
)
from soup_eval.generation import Generator

REPO_ROOT = Path(__file__).resolve().parents[2] / "measurements"  # the study root: items/, runs/, feasibility/


class UsageError(ValueError):
    """The command line asks for something the protocol does not allow."""


def _default_open_generator(model: Path, redirect: Path | None) -> AbstractContextManager[Generator]:
    from soup_eval import mlx_generator

    return mlx_generator.open_generator(model, redirect)


def _default_code_eval(code: str, setup: str, tests: Sequence[str]) -> sandbox.CodeVerdict:
    return sandbox.evaluate(code, setup, tests)


def _default_docker_ready() -> bool:
    return sandbox.docker_available() and sandbox.image_present()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class Deps:
    """Everything the commands reach outside the process for. The tests replace each one with a fake."""

    repo_root: Path = REPO_ROOT
    limits_path: Path = config.DEFAULT_LIMITS
    judges_path: Path = config.DEFAULT_JUDGES
    source: Callable[[Mapping[str, str]], Any] = items.pinned_source
    open_generator: Callable[[Path, Path | None], AbstractContextManager[Generator]] = _default_open_generator
    code_eval: Callable[[str, str, Sequence[str]], sandbox.CodeVerdict] = _default_code_eval
    docker_ready: Callable[[], bool] = _default_docker_ready
    http_post: jury.HttpPost = jury.urllib_post
    env: Mapping[str, str] = field(default_factory=lambda: os.environ)
    now: Callable[[], str] = _now


# ---- shared rules -------------------------------------------------------------------------------------------


def _paths(args: argparse.Namespace, deps: Deps) -> tuple[Path, Path]:
    runs = Path(args.runs_root) if args.runs_root else deps.repo_root / "runs"
    items_dir = Path(args.items) if args.items else deps.repo_root / "items"
    return runs, items_dir


def _require_committed(role: str, label: str, given: str | None, committed: Path) -> Path:
    """A validation or test run reads the committed file, not a copy: the freeze guard only watches the repository."""
    if given is None:
        return committed
    if role != "design" and Path(given).resolve() != committed.resolve():
        raise UsageError(f"a {role} run reads the committed {label} ({committed}) only; --{label} points elsewhere")
    return Path(given)


def _families(args: argparse.Namespace) -> tuple[str, ...]:
    chosen = tuple(args.families) if args.families else schema.FAMILIES
    return tuple(f for f in schema.FAMILIES if f in chosen)


def _guard(role: str, deps: Deps) -> None:
    freeze.require_scoring_allowed(role, deps.repo_root)


# ---- run ----------------------------------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace, deps: Deps) -> int:
    role, arm, rate, draw = args.role, args.arm, args.rate, args.draw
    schema.check_cell(role, arm, rate, draw)
    if arm == "No-model":
        raise UsageError("the No-model arm has its own command: soup_eval baseline")
    _guard(role, deps)
    runs, items_dir = _paths(args, deps)
    items_dir = _require_committed(role, "items", args.items, deps.repo_root / "items")
    limits_path = _require_committed(role, "limits", args.limits, deps.limits_path)
    limits = config.load_limits(limits_path)
    families = _families(args)
    if arm != "Full" and not args.plan:
        raise UsageError(f"--plan: arm {arm} needs the plan file of its build (its kept set, groups and settings)")
    in_redirect_format = arm in (*FAMILY_B_ARMS, *DESIGN_ONLY_ARMS)  # the design-only arms of A0.26 are family B
    if args.arm_spec:  # A0.32: the spec file of an arm of another model; it knows its own format, any arm takes it
        if args.redirect:
            raise UsageError("--arm-spec replaces --redirect: give one of the two, not both")
        if arm == "Full":
            raise UsageError("--arm-spec: the Full model runs unchanged and takes no arm spec")
    else:
        if in_redirect_format and not args.redirect:
            raise UsageError(f"--redirect: arm {arm} is in the redirect format and needs its spec file")
        if not in_redirect_format and args.redirect:
            raise UsageError(
                f"--redirect: arm {arm} is a stock-format arm; only the family B arms take a redirect spec"
            )
    if args.repeat < 0:
        raise UsageError("--repeat must be 0 (the run itself) or a repeat number from 1")
    if role != "design" and not args.model_revision:
        raise UsageError(f"--model-revision: a {role} run records the vendor revision of the model")
    if "code" in families and not deps.docker_ready():
        raise sandbox.SandboxUnavailable(
            f"the code family needs Docker and the pinned image {sandbox.SANDBOX_IMAGE}; `docker info` or "
            "`docker image inspect` failed"
        )
    model = Path(args.model)
    plan_path = Path(args.plan) if args.plan else None
    redirect_path = Path(args.arm_spec or args.redirect) if (args.arm_spec or args.redirect) else None
    revisions = items.pinned_revisions(items_dir, families, roles=(role,))
    source = deps.source(revisions)
    items_by_family = {f: items.load_items(items_dir, f, role, source, limit=args.limit) for f in families}
    static = meta.collect_meta(
        role=role, arm=arm, rate=rate, draw=draw, families=families, limits=limits, items_dir=items_dir,
        model_dir=model, model_revision=args.model_revision, plan_path=plan_path, redirect_path=redirect_path,
        repo_root=deps.repo_root, repeat=args.repeat,
    )  # fmt: skip
    plan = runner.RunPlan(runs, role, arm, rate, draw, families, limits, args.limit, args.repeat)

    def progress(family: str, number: int, total: int, item_id: int) -> None:
        if number == total or number % 10 == 0:
            print(f"{family}: {number}/{total} (item {item_id})", file=sys.stderr, flush=True)

    with deps.open_generator(model, redirect_path) as generator:
        summary = runner.run_arm(
            plan, items_by_family, generator, deps.code_eval, static_meta=static, repo_root=deps.repo_root,
            now=deps.now, progress=progress,
        )  # fmt: skip
    _print_summary(summary)
    return 0


def _print_summary(summary: runner.RunSummary) -> None:
    print(f"run folder: {summary.folder}")
    for family, n in summary.written.items():
        print(f"  {family}: {n} written, {summary.skipped[family]} already there")


# ---- baseline -----------------------------------------------------------------------------------------------


def cmd_baseline(args: argparse.Namespace, deps: Deps) -> int:
    role = args.role
    schema.check_cell(role, "No-model", 0, 0)
    _guard(role, deps)
    runs, _ = _paths(args, deps)
    items_dir = _require_committed(role, "items", args.items, deps.repo_root / "items")
    limits = config.load_limits(_require_committed(role, "limits", args.limits, deps.limits_path))
    families = _families(args)
    label = None
    wanted_roles = (role,)
    if "classification" in families:
        wanted_roles = (role, "validation")  # PROTOCOL section 3: the majority label of the validation labels
    revisions = items.pinned_revisions(items_dir, families, roles=wanted_roles)
    source = deps.source(revisions)
    items_by_family = {f: items.load_items(items_dir, f, role, source, limit=args.limit) for f in families}
    if "classification" in families:
        validation = items.load_items(items_dir, "classification", "validation", source)
        label = baselines.majority_label([int(i.fields["label"]) for i in validation])
    static = meta.collect_meta(
        role=role, arm=baselines.NO_MODEL, rate=0, draw=0, families=families, limits=limits, items_dir=items_dir,
        model_dir=None, model_revision=None, plan_path=None, redirect_path=None, repo_root=deps.repo_root,
    )  # fmt: skip
    plan = runner.RunPlan(runs, role, baselines.NO_MODEL, 0, 0, families, limits, args.limit)
    summary = runner.run_arm(
        plan, items_by_family, baselines.NoModelGenerator(label), deps.code_eval, static_meta=static,
        repo_root=deps.repo_root, now=deps.now,
    )  # fmt: skip
    if label is not None:
        print(f"majority label of the validation labels: {label}")
    _print_summary(summary)
    return 0


# ---- score --------------------------------------------------------------------------------------------------


def _items_by_id(items_dir: Path, role: str, families: Sequence[str], deps: Deps) -> dict[str, dict[int, items.Item]]:
    revisions = items.pinned_revisions(items_dir, families, roles=(role,))
    source = deps.source(revisions)
    return {f: {i.item_id: i for i in items.load_items(items_dir, f, role, source)} for f in families}


def cmd_score(args: argparse.Namespace, deps: Deps) -> int:
    role = args.role
    _guard(role, deps)
    runs, _ = _paths(args, deps)
    items_dir = _require_committed(role, "items", args.items, deps.repo_root / "items")
    limits = config.load_limits(_require_committed(role, "limits", args.limits, deps.limits_path))
    present = sorted({p.name.split(".")[1] for p in (runs / role).glob("*/r*/D*/records.*.jsonl")})
    if args.rescore_code and not deps.docker_ready():
        raise sandbox.SandboxUnavailable("--rescore-code needs Docker and the pinned image")
    by_family = _items_by_id(items_dir, role, present, deps) if present else {}
    report = audit.audit_role(
        runs, role, by_family, limits, deps.code_eval, fix=args.fix, rescore_code=args.rescore_code
    )
    print(
        f"{report.checked} records checked, {report.filled} summary scores filled from the verdicts, "
        f"{len(report.mismatches)} mismatches found, {report.fixed} fixed"
    )
    for (arm, rate, draw, family), (flagged, correct) in sorted(report.flagged.items()):
        print(
            f"cut or repeated answers, {arm} r{rate} D{draw} {family}: {flagged}, of which scored as correct: {correct}"
        )
    for line in report.mismatches:
        print(f"mismatch: {line}")
    return 1 if report.unresolved else 0


# ---- jury ---------------------------------------------------------------------------------------------------


def _summary_articles(items_dir: Path, role: str, deps: Deps) -> Callable[[int], str]:
    cache: dict[int, str] = {}

    def articles(item_id: int) -> str:
        if not cache:
            revisions = items.pinned_revisions(items_dir, ("summary",), roles=(role,))
            for item in items.load_items(items_dir, "summary", role, deps.source(revisions)):
                cache[item.item_id] = item.fields["article"]
        if item_id not in cache:
            raise items.ItemError(f"summary item {item_id} is not in the {role} item file")
        return cache[item_id]

    return articles


def _jury_common(args: argparse.Namespace, deps: Deps) -> tuple[Path, Path, config.JudgesConfig]:
    _guard(args.role, deps)
    runs, _ = _paths(args, deps)
    items_dir = _require_committed(args.role, "items", args.items, deps.repo_root / "items")
    cfg = config.load_judges(_require_committed(args.role, "judges", args.judges, deps.judges_path))
    return runs, items_dir, cfg


def cmd_jury_estimate(args: argparse.Namespace, deps: Deps) -> int:
    if args.role is not None:
        runs, items_dir, cfg = _jury_common(args, deps)
        work = jury.plan_work(runs, args.role, cfg, _summary_articles(items_dir, args.role, deps), seed=args.seed)
        est = jury.estimate_spend(
            cfg.judges, n_judgments=work.n_judgments, avg_input_tokens=work.avg_input_tokens,
            avg_output_tokens=cfg.expected_output_tokens, max_completion_tokens=cfg.max_completion_tokens,
        )  # fmt: skip
        print(f"{work.n_pending_summaries} summaries waiting for the jury in role {args.role}")
        print(jury.format_estimate(est))
        return 0
    judges, cfg = _planning_judges(args, deps)
    avg_in = _need(args.avg_input_tokens, "--avg-input-tokens")
    avg_out = (
        args.avg_output_tokens if args.avg_output_tokens is not None else (cfg.expected_output_tokens if cfg else None)
    )
    max_completion = (
        args.max_completion_tokens
        if args.max_completion_tokens is not None
        else (cfg.max_completion_tokens if cfg else None)
    )
    est = jury.estimate_spend(
        judges, n_judgments=_need(args.n_summaries, "--n-summaries"), avg_input_tokens=avg_in,
        avg_output_tokens=_need(avg_out, "--avg-output-tokens"),
        max_completion_tokens=int(_need(max_completion, "--max-completion-tokens")),
    )  # fmt: skip
    print(jury.format_estimate(est))
    return 0


def _need(value: Any, flag: str) -> Any:
    if value is None:
        raise UsageError(f"{flag} is needed for the planning form of `jury estimate`")
    return value


def _planning_judges(args: argparse.Namespace, deps: Deps) -> tuple[list[config.Judge], config.JudgesConfig | None]:
    if args.price:
        judges = []
        for spec in args.price:
            try:
                name, price_in, price_out = spec.split(":")
                judges.append(config.Judge(name, "", "", float(price_in) * 1e-6, float(price_out) * 1e-6))
            except ValueError as error:
                raise UsageError(f"--price {spec!r}: expected NAME:USD_PER_MTOK_IN:USD_PER_MTOK_OUT") from error
        return judges, None
    cfg = config.load_judges(Path(args.judges) if args.judges else deps.judges_path)
    return list(cfg.judges), cfg


def cmd_jury_run(args: argparse.Namespace, deps: Deps) -> int:
    runs, items_dir, cfg = _jury_common(args, deps)
    articles = _summary_articles(items_dir, args.role, deps)
    work = jury.plan_work(runs, args.role, cfg, articles, seed=args.seed)
    if not work.tasks:
        print(f"nothing to judge in role {args.role}: no summary is waiting")
        return 0
    est = jury.estimate_spend(
        cfg.judges, n_judgments=work.n_judgments, avg_input_tokens=work.avg_input_tokens,
        avg_output_tokens=cfg.expected_output_tokens, max_completion_tokens=cfg.max_completion_tokens,
    )  # fmt: skip
    print(f"{work.n_pending_summaries} summaries waiting; judgments left per judge: {work.n_judgments}")
    print(jury.format_estimate(est))
    print(
        f"spend cap {cfg.spend_cap_usd:.2f} USD; already spent in this role {jury.spent(runs, args.role, cfg):.4f} USD"
    )
    if not args.yes:
        raise UsageError("nothing was sent. Read the estimate above, then run the same command again with --yes")
    key = jury.api_key_from_env(cfg, deps.env)
    report = jury.run_jury(
        runs, role=args.role, cfg=cfg, articles=articles, post=deps.http_post, api_key=key, seed=args.seed,
        workers=args.workers, max_calls=args.max_calls,
    )  # fmt: skip
    print(
        f"{report.calls} calls; written {report.written}; unparseable {report.unparseable}; "
        f"transport failures {report.transport_failures}; spent in this role {report.spent:.4f} USD"
    )
    if report.stopped == "cap":
        print(
            f"error: the spend cap of {cfg.spend_cap_usd:.2f} USD stopped the run; raise it by amendment to go on",
            file=sys.stderr,
        )
        return 3
    return 0


def cmd_jury_vote(args: argparse.Namespace, deps: Deps) -> int:
    runs, _, cfg = _jury_common_no_items(args, deps)
    report = jury.vote(runs, args.role, cfg)
    print(
        f"verdicts: {report.accepted} accepted, {report.rejected} rejected, {report.pending} still waiting for a judge"
    )
    return 0


def _jury_common_no_items(args: argparse.Namespace, deps: Deps) -> tuple[Path, None, config.JudgesConfig]:
    _guard(args.role, deps)
    runs, _ = _paths(args, deps)
    cfg = config.load_judges(_require_committed(args.role, "judges", args.judges, deps.judges_path))
    return runs, None, cfg


# ---- same ---------------------------------------------------------------------------------------------------


def cmd_same(args: argparse.Namespace, deps: Deps) -> int:
    report = compare.compare_runs(Path(args.a), Path(args.b), args.families)
    for family, n in report.compared.items():
        print(f"{family}: {n} items on both sides")
    for label, found in (("differ", report.differing), ("only in a", report.only_a), ("only in b", report.only_b)):
        for family, ids in found.items():
            print(f"{label} {family}: {', '.join(str(i) for i in ids)}")
    if report.identical:
        print("identical: no output differs")
        return 0
    return 1


# ---- verify-items -------------------------------------------------------------------------------------------


def cmd_verify_items(args: argparse.Namespace, deps: Deps) -> int:
    _, items_dir = _paths(args, deps)
    roles = tuple(args.roles) if args.roles else schema.ROLES
    families = _families(args)
    failed = False
    for role in roles:
        for family in families:
            try:
                revisions = items.pinned_revisions(items_dir, [family], roles=(role,))
                loaded = items.load_items(items_dir, family, role, deps.source(revisions))
            except items.ItemError as error:
                print(f"{role:<11}{family:<15}FAIL {error}")
                failed = True
                continue
            unsupported = []
            if family == "code":
                for item in loaded:
                    try:
                        assertions.parse_tests(item.fields["test_list"])
                    except assertions.UnsupportedAssertion as error:
                        unsupported.append(f"task {item.item_id}: {error}")
            if unsupported:
                failed = True
                print(f"{role:<11}{family:<15}FAIL {len(unsupported)} item(s) with an unsupported assertion")
                for line in unsupported:
                    print(f"  unsupported: {line}")
            else:
                print(f"{role:<11}{family:<15}ok   {len(loaded)} items, every text matches its hash")
            if family == "code" and args.run_reference and not unsupported:
                _run_reference_solutions(loaded, role, deps)
    return 1 if failed else 0


def _run_reference_solutions(code_items: Sequence[items.Item], role: str, deps: Deps) -> None:
    """Run the dataset's own solution of each code item through the sandbox: a check of the whole code path.

    A reference that fails its own tests is a defect of the dataset, not of the harness. It is listed, not an error.
    """
    if not deps.docker_ready():
        raise sandbox.SandboxUnavailable("--run-reference needs Docker and the pinned image")
    failing = []
    for item in code_items:
        verdict = deps.code_eval(item.fields["code"], item.fields["test_setup_code"], item.fields["test_list"])
        if not verdict.passed:
            failing.append(f"task {item.item_id}: {verdict.status} {verdict.detail}".strip())
    print(
        f"{'':<11}{'':<15}reference solutions: {len(code_items) - len(failing)}/{len(code_items)} pass in the sandbox"
    )
    for line in failing:
        print(f"  reference fails: {line}")


# ---- the parser ---------------------------------------------------------------------------------------------


def _add_common(p: argparse.ArgumentParser, *, limits: bool = True) -> None:
    p.add_argument("--runs-root", default=None, help="folder of the runs (default: runs/ of the repository)")
    p.add_argument("--items", default=None, help="folder of the item files (default: items/ of the repository)")
    if limits:
        p.add_argument("--limits", default=None, help="token limits file (default: soup_eval/limits.json)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="soup_eval", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="generate and score one arm, one rate, one draw")
    r.add_argument("--role", required=True, choices=schema.ROLES)
    r.add_argument("--arm", required=True)
    r.add_argument("--rate", required=True, type=int)
    r.add_argument("--draw", required=True, type=int)
    r.add_argument("--model", required=True, help="the MLX folder of the model")
    r.add_argument("--redirect", default=None, help="redirect spec file of a family B arm")
    r.add_argument(
        "--arm-spec",
        default=None,
        help="spec file of an arm of Gemma 4 (A0.32), any arm; replaces --redirect and is recorded in its place",
    )
    r.add_argument("--plan", default=None, help="plan file of the build (recorded with its SHA-256)")
    r.add_argument(
        "--model-revision", default=None, help="vendor revision of the model (needed for validation and test)"
    )
    r.add_argument("--families", nargs="+", choices=schema.FAMILIES, default=None)
    r.add_argument("--limit", type=int, default=None, help="only the first N items of each family")
    r.add_argument(
        "--repeat", type=int, default=0, help="write a repeat of the run to <run folder>/repeat<N>/ (I2, noise pilot)"
    )
    _add_common(r)
    r.set_defaults(func=cmd_run)

    b = sub.add_parser("baseline", help="the No-model baselines of PROTOCOL section 3")
    b.add_argument("--role", required=True, choices=schema.ROLES)
    b.add_argument("--families", nargs="+", choices=schema.FAMILIES, default=None)
    b.add_argument("--limit", type=int, default=None)
    _add_common(b)
    b.set_defaults(func=cmd_baseline)

    s = sub.add_parser("score", help="check the records against their outputs and fill the summary scores")
    s.add_argument("--role", required=True, choices=schema.ROLES)
    s.add_argument("--fix", action="store_true", help="rewrite the records that disagree with their output")
    s.add_argument("--rescore-code", action="store_true", help="run the code answers again in the sandbox")
    _add_common(s)
    s.set_defaults(func=cmd_score)

    j = sub.add_parser("jury", help="the jury for the summaries")
    js = j.add_subparsers(dest="jury_command", required=True)
    je = js.add_parser("estimate", help="print the expected spend; sends nothing")
    je.add_argument("--role", choices=schema.ROLES, default=None, help="the summaries waiting in this role")
    je.add_argument("--n-summaries", type=int, default=None, help="planning form: a number of summaries")
    je.add_argument("--avg-input-tokens", type=float, default=None)
    je.add_argument("--avg-output-tokens", type=float, default=None)
    je.add_argument("--max-completion-tokens", type=int, default=None)
    je.add_argument(
        "--price", action="append", default=None, metavar="NAME:IN:OUT", help="USD per million tokens, once per judge"
    )
    je.add_argument("--judges", default=None)
    je.add_argument("--seed", type=int, default=0)
    _add_common(je, limits=False)
    je.set_defaults(func=cmd_jury_estimate)
    jr = js.add_parser("run", help="ask the three judges about every pending summary")
    jr.add_argument("--role", required=True, choices=schema.ROLES)
    jr.add_argument("--yes", action="store_true", help="spend: go ahead after reading the estimate")
    jr.add_argument("--seed", type=int, default=0, help="seed of the random order")
    jr.add_argument("--workers", type=int, default=4)
    jr.add_argument("--max-calls", type=int, default=None, help="stop after N requests (a trial run)")
    jr.add_argument("--judges", default=None)
    _add_common(jr, limits=False)
    jr.set_defaults(func=cmd_jury_run)
    jv = js.add_parser("vote", help="write verdicts.jsonl from the judgments")
    jv.add_argument("--role", required=True, choices=schema.ROLES)
    jv.add_argument("--judges", default=None)
    _add_common(jv, limits=False)
    jv.set_defaults(func=cmd_jury_vote)

    sm = sub.add_parser("same", help="compare two record sets item by item on the output (I1, I2)")
    sm.add_argument("--a", required=True, help="a run folder")
    sm.add_argument("--b", required=True, help="another run folder, or a repeat folder of the first")
    sm.add_argument("--families", nargs="+", choices=schema.FAMILIES, default=None)
    sm.set_defaults(func=cmd_same)

    v = sub.add_parser("verify-items", help="check every item text against its hash and every code assertion's shape")
    v.add_argument("--roles", nargs="+", choices=schema.ROLES, default=None)
    v.add_argument("--families", nargs="+", choices=schema.FAMILIES, default=None)
    v.add_argument("--run-reference", action="store_true", help="also run each code item's own solution in the sandbox")
    _add_common(v, limits=False)
    v.set_defaults(func=cmd_verify_items)
    return parser


def main(argv: Sequence[str] | None = None, deps: Deps | None = None) -> int:
    deps = Deps() if deps is None else deps
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:
        return int(stop.code) if isinstance(stop.code, int) else 2
    try:
        return int(args.func(args, deps))
    except jury.HardStop as error:
        print(f"error: {error}", file=sys.stderr)
        return 3
    except (sandbox.SandboxUnavailable, jury.MissingApiKey, records.RunLocked) as error:
        print(f"error: {error}", file=sys.stderr)
        return 4
    except (
        UsageError, config.ConfigError, freeze.FreezeError, schema.SchemaError, items.ItemError, meta.MetaError,
        records.RecordFileError, records.DuplicateRecord, redirect_io.RedirectSpecError, jury.JuryFileError,
        assertions.UnsupportedAssertion, compare.CompareError,
    ) as error:  # fmt: skip
        print(f"error: {error}", file=sys.stderr)
        return 2
