"""Typed operator command line for the trusted controller."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

import typer

from rsi.corpus_verifier import CorpusVerificationError, CorpusVerifier
from rsi.database import Database
from rsi.doctor import Doctor, DoctorStatus
from rsi.operator import (
    OperatorValidationError,
    build_report,
    inspection,
    preflight_audit,
    preflight_baseline,
    preflight_evolve,
    preflight_resume,
)
from rsi.paths import RuntimePaths
from rsi.reporting import StaticReportRenderer

app = typer.Typer(
    name="rsi",
    help="Local, auditable evolution of compact coding-agent organisms.",
    no_args_is_help=True,
)
corpus_app = typer.Typer(help="Verify and manage sealed task corpora.", no_args_is_help=True)
app.add_typer(corpus_app, name="corpus")

DataRootOption = Annotated[
    Path | None,
    typer.Option(
        "--data-root",
        file_okay=False,
        resolve_path=True,
        help="Override the platform-specific trusted runtime root.",
    ),
]
BudgetOption = Annotated[
    Decimal,
    typer.Option(
        "--max-usd",
        parser=lambda value: _parse_budget(value),
        help="Required hard experiment spending ceiling; there is no default.",
    ),
]
ExperimentOption = Annotated[
    int,
    typer.Option("--experiment", min=1, help="Persisted experiment identifier."),
]
CorpusProfileOption = Annotated[
    Literal["full", "smoke"],
    typer.Option(
        "--profile",
        help="Verify the full 8/4/4 corpus or the fast 2/1/0 smoke profile.",
    ),
]


def _parse_budget(value: str) -> Decimal:
    try:
        budget = Decimal(value)
    except ArithmeticError as error:
        raise typer.BadParameter("must be a decimal amount") from error
    if not budget.is_finite() or budget <= 0:
        raise typer.BadParameter("must be a positive finite decimal amount")
    return budget


def _paths(data_root: Path | None) -> RuntimePaths:
    paths = RuntimePaths.from_root(data_root) if data_root is not None else RuntimePaths.default()
    paths.initialize(project_root=Path.cwd())
    return paths


def _abort(message: str, *, code: int = 2) -> None:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code)


def _database(paths: RuntimePaths, *, require_existing: bool) -> Database:
    if require_existing and not paths.database.is_file():
        raise OperatorValidationError(f"experiment database does not exist: {paths.database}")
    database = Database(paths.database)
    database.migrate()
    return database


def _require_paid_system(paths: RuntimePaths) -> None:
    report = Doctor().run(paths.root)
    if report.status is DoctorStatus.BLOCKED:
        failures = "; ".join(
            f"{check.name}: {check.detail}" for check in report.checks if not check.ok
        )
        raise OperatorValidationError(f"paid-command preflight is blocked: {failures}")


def _runtime_not_composed(command: str, manifest_hash: str) -> None:
    _abort(
        f"{command} preflight passed for manifest {manifest_hash}, but execution was "
        "not started: the production Docker/gateway runtime is not composed",
        code=3,
    )


@app.command()
def doctor(data_root: DataRootOption = None) -> None:
    """Check Python, API credentials, Docker/OrbStack, architecture, and disk."""

    paths = _paths(data_root)
    report = Doctor().run(paths.root)
    for check in report.checks:
        marker = "ok" if check.ok else "blocked"
        typer.echo(f"[{marker}] {check.name}: {check.detail}")
    if report.status is DoctorStatus.BLOCKED:
        raise typer.Exit(1)


@corpus_app.command("verify")
def corpus_verify(
    profile: CorpusProfileOption = "full",
    data_root: DataRootOption = None,
) -> None:
    """Verify private corpus manifests, gold patches, and tamper negatives."""

    paths = _paths(data_root)
    try:
        result = CorpusVerifier().verify(
            paths.private_corpus / profile,
            project_root=Path.cwd(),
            profile=profile,
        )
    except CorpusVerificationError as error:
        _abort(str(error))
    typer.echo(result.to_json())


@app.command()
def baseline(
    spec: Annotated[
        Path,
        typer.Option("--spec", exists=True, dir_okay=False, resolve_path=True),
    ],
    max_usd: BudgetOption,
    data_root: DataRootOption = None,
) -> None:
    """Evaluate and persist the immutable baseline organism."""

    paths = _paths(data_root)
    try:
        context = preflight_baseline(
            spec_path=spec,
            max_usd=max_usd,
            paths=paths,
        )
        _require_paid_system(paths)
    except OperatorValidationError as error:
        _abort(str(error))
    _runtime_not_composed("baseline", context.manifest_hash)


@app.command()
def evolve(
    experiment: ExperimentOption,
    iterations: Annotated[
        int,
        typer.Option("--iterations", min=1, help="Number of serial child proposals."),
    ],
    max_usd: BudgetOption,
    data_root: DataRootOption = None,
) -> None:
    """Generate, validate, evaluate, archive, and consider serial children."""

    paths = _paths(data_root)
    try:
        database = _database(paths, require_existing=True)
        context = preflight_evolve(
            database=database,
            paths=paths,
            experiment_id=experiment,
            iterations=iterations,
            max_usd=max_usd,
        )
        _require_paid_system(paths)
    except OperatorValidationError as error:
        _abort(str(error))
    _runtime_not_composed("evolve", context.manifest_hash)


@app.command()
def resume(
    experiment: ExperimentOption,
    max_usd: BudgetOption,
    data_root: DataRootOption = None,
) -> None:
    """Resume an interrupted experiment idempotently."""

    paths = _paths(data_root)
    try:
        database = _database(paths, require_existing=True)
        context = preflight_resume(
            database=database,
            paths=paths,
            experiment_id=experiment,
            max_usd=max_usd,
        )
        _require_paid_system(paths)
    except OperatorValidationError as error:
        _abort(str(error))
    _runtime_not_composed("resume", context.manifest_hash)


@app.command()
def audit(
    experiment: ExperimentOption,
    candidate: Annotated[
        int,
        typer.Option("--candidate", min=1, help="Frozen promoted organism identifier."),
    ],
    max_usd: BudgetOption,
    data_root: DataRootOption = None,
) -> None:
    """Run the terminal audit without feeding its evidence back into evolution."""

    paths = _paths(data_root)
    try:
        database = _database(paths, require_existing=True)
        context = preflight_audit(
            database=database,
            paths=paths,
            experiment_id=experiment,
            candidate_id=candidate,
            max_usd=max_usd,
        )
        _require_paid_system(paths)
    except OperatorValidationError as error:
        _abort(str(error))
    _runtime_not_composed("audit", context.manifest_hash)


@app.command("inspect")
def inspect_command(
    experiment: Annotated[
        int | None,
        typer.Option("--experiment", min=1, help="Optional experiment identifier."),
    ] = None,
    data_root: DataRootOption = None,
) -> None:
    """Inspect persisted experiments and lifecycle state."""

    paths = _paths(data_root)
    try:
        database = _database(paths, require_existing=False)
        payload = inspection(database, experiment)
    except OperatorValidationError as error:
        _abort(str(error))
    typer.echo(json.dumps(payload, sort_keys=True, indent=2))


@app.command()
def report(
    experiment: ExperimentOption,
    data_root: DataRootOption = None,
) -> None:
    """Render self-contained JSON, Markdown, and HTML experiment reports."""

    paths = _paths(data_root)
    try:
        database = _database(paths, require_existing=True)
        data = build_report(
            database,
            experiment_id=experiment,
            data_root=paths.root,
        )
        rendered = StaticReportRenderer().render(data, paths.reports)
    except (OperatorValidationError, ValueError) as error:
        _abort(str(error))
    for path in rendered:
        typer.echo(path)


def main() -> None:
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
