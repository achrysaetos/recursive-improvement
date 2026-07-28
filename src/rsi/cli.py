"""Typed operator command line for the trusted controller."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, NoReturn, Protocol, cast

import typer

from rsi.application import ExperimentApplication
from rsi.corpus_verifier import CorpusVerificationError, CorpusVerifier
from rsi.database import Database
from rsi.doctor import Doctor, DoctorStatus
from rsi.operator import (
    ExperimentContext,
    OperatorValidationError,
    build_report,
    inspection,
    load_experiment_spec,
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


class ApplicationFactory(Protocol):
    def __call__(
        self,
        paths: RuntimePaths,
        context: ExperimentContext,
        api_key: str,
    ) -> ExperimentApplication: ...


@dataclass(frozen=True, slots=True)
class _CliDependencies:
    application_factory: ApplicationFactory
    api_key_reader: Callable[[], str]


@app.callback()
def _default_dependencies(context: typer.Context) -> None:
    context.obj = _CliDependencies(
        application_factory=production_application,
        api_key_reader=_read_api_key,
    )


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


def _abort(message: str, *, code: int = 2) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code)


def _database(paths: RuntimePaths, *, require_existing: bool) -> Database:
    if require_existing and not paths.database.is_file():
        raise OperatorValidationError(f"experiment database does not exist: {paths.database}")
    database = Database(paths.database)
    database.migrate()
    return database


def _require_paid_system(paths: RuntimePaths, context: ExperimentContext) -> None:
    report = Doctor().run(
        paths.root,
        image_digests=context.spec.image_digests,
    )
    if report.status is DoctorStatus.BLOCKED:
        failures = "; ".join(
            f"{check.name}: {check.detail}" for check in report.checks if not check.ok
        )
        raise OperatorValidationError(f"paid-command preflight is blocked: {failures}")


def _read_api_key() -> str:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key or any(character in api_key for character in "\x00\r\n"):
        raise OperatorValidationError("OPENAI_API_KEY is missing or invalid")
    return api_key


def _application(
    cli_context: typer.Context,
    paths: RuntimePaths,
    command_context: ExperimentContext,
    *,
    command: str,
) -> ExperimentApplication:
    dependencies = cast(_CliDependencies, cli_context.obj)
    api_key: str | None = None
    validation_message: str | None = None
    reader_failure_type: str | None = None
    try:
        api_key = dependencies.api_key_reader()
    except OperatorValidationError as error:
        validation_message = str(error)
    except Exception as error:
        reader_failure_type = type(error).__name__
    if validation_message is not None:
        _abort(validation_message)
    if reader_failure_type is not None:
        _runtime_abort_type(command, reader_failure_type)
    if api_key is None:  # pragma: no cover - guarded by the typed reader contract
        _runtime_abort_type(command, "TypeError")
    try:
        application = dependencies.application_factory(paths, command_context, api_key)
    except Exception as error:
        factory_failure_type = type(error).__name__
    else:
        return application
    del api_key
    _runtime_abort_type(command, factory_failure_type)


def _runtime_abort(command: str, error: Exception) -> NoReturn:
    _runtime_abort_type(command, type(error).__name__)


def _runtime_abort_type(command: str, error_type: str) -> NoReturn:
    _abort(f"{command} execution failed: {error_type}", code=3)


def _require_applied_statuses(command: str, statuses: tuple[str, ...]) -> None:
    failed = next((status for status in statuses if status != "applied"), None)
    if failed is not None:
        _abort(f"{command} stopped with persisted status {failed}", code=3)


@app.command()
def doctor(
    data_root: DataRootOption = None,
    spec: Annotated[
        Path | None,
        typer.Option("--spec", exists=True, dir_okay=False, resolve_path=True),
    ] = None,
) -> None:
    """Check Python, API credentials, Docker/OrbStack, architecture, and disk."""

    paths = _paths(data_root)
    try:
        experiment_spec = load_experiment_spec(spec) if spec is not None else None
    except OperatorValidationError as error:
        _abort(str(error))
    report = Doctor().run(
        paths.root,
        image_digests=(experiment_spec.image_digests if experiment_spec is not None else None),
    )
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
    cli_context: typer.Context,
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
        command_context = preflight_baseline(
            spec_path=spec,
            max_usd=max_usd,
            paths=paths,
        )
        _require_paid_system(paths, command_context)
    except OperatorValidationError as error:
        _abort(str(error))
    application = _application(
        cli_context,
        paths,
        command_context,
        command="baseline",
    )
    try:
        experiment_id = application.baseline(command_context)
    except Exception as error:
        _runtime_abort("baseline", error)
    try:
        status = Database(paths.database).experiment_status(experiment_id)
    except Exception as error:
        _runtime_abort("baseline", error)
    typer.echo(f"experiment={experiment_id} status={status} baseline=complete")


@app.command()
def evolve(
    cli_context: typer.Context,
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
        command_context = preflight_evolve(
            database=database,
            paths=paths,
            experiment_id=experiment,
            iterations=iterations,
            max_usd=max_usd,
        )
        _require_paid_system(paths, command_context)
    except OperatorValidationError as error:
        _abort(str(error))
    application = _application(
        cli_context,
        paths,
        command_context,
        command="evolve",
    )
    try:
        results = application.evolve(command_context, iterations=iterations)
    except Exception as error:
        _runtime_abort("evolve", error)
    for result in results:
        typer.echo(
            f"experiment={experiment} mutation={result.mutation_id} "
            f"status={result.status} organism={result.organism_id}"
        )
    _require_applied_statuses("evolve", tuple(result.status for result in results))


@app.command()
def resume(
    cli_context: typer.Context,
    experiment: ExperimentOption,
    max_usd: BudgetOption,
    data_root: DataRootOption = None,
) -> None:
    """Resume an interrupted experiment idempotently."""

    paths = _paths(data_root)
    try:
        database = _database(paths, require_existing=True)
        command_context = preflight_resume(
            database=database,
            paths=paths,
            experiment_id=experiment,
            max_usd=max_usd,
        )
        _require_paid_system(paths, command_context)
    except OperatorValidationError as error:
        _abort(str(error))
    application = _application(
        cli_context,
        paths,
        command_context,
        command="resume",
    )
    try:
        result = application.resume(command_context)
    except Exception as error:
        _runtime_abort("resume", error)
    typer.echo(
        f"experiment={experiment} mutation={result.mutation_id} "
        f"status={result.status} organism={result.organism_id}"
    )
    _require_applied_statuses("resume", (result.status,))


@app.command()
def audit(
    cli_context: typer.Context,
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
        command_context = preflight_audit(
            database=database,
            paths=paths,
            experiment_id=experiment,
            candidate_id=candidate,
            max_usd=max_usd,
        )
        _require_paid_system(paths, command_context)
    except OperatorValidationError as error:
        _abort(str(error))
    application = _application(
        cli_context,
        paths,
        command_context,
        command="audit",
    )
    try:
        application.audit(command_context, candidate_id=candidate)
    except Exception as error:
        _runtime_abort("audit", error)
    typer.echo(f"experiment={experiment} audit candidate={candidate} status=complete")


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


def production_application(
    paths: RuntimePaths,
    context: ExperimentContext,
    api_key: str,
) -> ExperimentApplication:
    """Compose the real trusted runtime while keeping credentials in memory."""

    from rsi.artifacts import FilesystemArtifactStore
    from rsi.codex_improver import CodexImprover, PythonCodexBackend
    from rsi.docker_executor import (
        DockerExecutorConfig,
        LocalDockerExecutor,
        SubprocessCommandRunner,
    )
    from rsi.evolution import EvolutionController
    from rsi.meta_improver import BudgetedImprover
    from rsi.production_runtime import ProductionEvolutionRuntime
    from rsi.source_repository import OrganismSourceRepository
    from rsi.sqlite_budget import SqliteBudgetLedger

    database = Database(paths.database)
    database.migrate()
    artifact_store = FilesystemArtifactStore(paths.artifacts)
    protected_paths = (
        paths.database,
        paths.artifacts,
        paths.private_corpus,
        paths.codex_homes,
        Path.cwd().resolve(),
    )
    executor = LocalDockerExecutor(
        runner=SubprocessCommandRunner(),
        config=DockerExecutorConfig(
            egress_network="rsi-egress",
            protected_roots=protected_paths,
        ),
    )
    source_repository = OrganismSourceRepository.for_docker(
        store=artifact_store,
        database=database,
        scratch_root=paths.workspaces / "sources",
        executor=executor,
        solve_image=context.spec.image_digests["solve"],
        limits=context.spec.resource_limits,
    )
    codex = CodexImprover(
        backend=PythonCodexBackend(),
        homes_root=paths.codex_homes,
    )
    evaluation_scratch = paths.workspaces / "evaluations"
    evaluation_scratch.mkdir(parents=True, exist_ok=True)
    protected_directories = (
        paths.private_corpus,
        paths.artifacts,
        paths.codex_homes,
        Path.cwd().resolve(),
    )

    def runtime_factory(
        runtime_context: ExperimentContext,
        experiment_id: int,
    ) -> ProductionEvolutionRuntime:
        ledger = SqliteBudgetLedger(
            database=database,
            experiment_id=experiment_id,
            phase="meta",
            provider="openai",
        )
        improver = BudgetedImprover(
            ledger=ledger,
            improver=codex,
            spec=runtime_context.spec,
            api_key=api_key,
        )
        return ProductionEvolutionRuntime(
            database=database,
            experiment_id=experiment_id,
            spec=runtime_context.spec,
            max_usd=runtime_context.max_usd,
            manifest_hash=runtime_context.manifest_hash,
            source_repository=source_repository,
            improver=improver,
            executor=executor,
            artifact_store=artifact_store,
            corpus_root=paths.private_corpus / "full",
            scratch_root=evaluation_scratch,
            protected_roots=protected_directories,
            openai_api_key=api_key,
        )

    return ExperimentApplication(
        database=database,
        controller=EvolutionController(database),
        source_repository=source_repository,
        runtime_factory=runtime_factory,
    )


def create_cli(
    *,
    application_factory: ApplicationFactory = production_application,
    api_key_reader: Callable[[], str] = _read_api_key,
) -> typer.Typer:
    """Build an isolated CLI instance with injectable no-spend application seams."""

    cli = typer.Typer(
        name="rsi",
        help="Local, auditable evolution of compact coding-agent organisms.",
        no_args_is_help=True,
    )
    corpus = typer.Typer(help="Verify and manage sealed task corpora.", no_args_is_help=True)
    cli.add_typer(corpus, name="corpus")

    @cli.callback()
    def dependencies(context: typer.Context) -> None:
        context.obj = _CliDependencies(
            application_factory=application_factory,
            api_key_reader=api_key_reader,
        )

    cli.command()(doctor)
    corpus.command("verify")(corpus_verify)
    cli.command()(baseline)
    cli.command()(evolve)
    cli.command()(resume)
    cli.command()(audit)
    cli.command("inspect")(inspect_command)
    cli.command()(report)
    return cli


def main() -> None:
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
