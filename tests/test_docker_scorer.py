from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from rsi.docker_executor import (
    DockerExecutionError,
    DockerExecutionResult,
    ScoreRunSpec,
)
from rsi.docker_scorer import (
    DockerScoreRunner,
    ScoreOutputLimitExceeded,
    UnsafeScoreInvocation,
)
from rsi.evaluator import (
    INJECTED_DRIVER_SOURCE,
    ProcessInvocation,
    ProcessOutput,
)
from rsi.models import ResourceLimits

SCORE_IMAGE = "example.invalid/rsi/score@sha256:" + "3" * 64


class FakeScoreExecutor:
    """Specific fake for the external Docker boundary."""

    def __init__(self, results: list[DockerExecutionResult]) -> None:
        self.results = results
        self.specs: list[ScoreRunSpec] = []

    def execute_score(self, spec: ScoreRunSpec) -> DockerExecutionResult:
        self.specs.append(spec)
        if not self.results:
            raise AssertionError("unexpected score execution")
        return self.results.pop(0)


def _limits() -> ResourceLimits:
    return ResourceLimits(
        cpus=1,
        memory_mib=256,
        disk_mib=128,
        pids=16,
        wall_seconds=7,
        output_bytes=4096,
        model_calls=1,
        model_output_tokens=1,
    )


def _checkout(root: Path) -> Path:
    checkout = root / "checkouts" / "task-1"
    package = checkout / "src" / "challenge"
    package.mkdir(parents=True)
    (checkout / "pyproject.toml").write_text("[project]\nname='fixture'\n")
    (package / "__init__.py").write_text("")
    (package / "solution.py").write_text("def solve(payload):\n    return payload\n")
    return checkout


def _driver(root: Path) -> Path:
    temporary = root / "drivers" / "rsi-injected-driver-case"
    temporary.mkdir(parents=True)
    driver = temporary / "driver.py"
    driver.write_text(INJECTED_DRIVER_SOURCE)
    driver.chmod(0o444)
    return driver


def _invocation(
    *,
    checkout: Path,
    driver: Path,
    argv: tuple[str, ...] | None = None,
    cwd: Path | None = None,
) -> ProcessInvocation:
    return ProcessInvocation(
        argv=argv
        or (
            sys.executable,
            "-I",
            str(driver),
            str(checkout / "src"),
        ),
        cwd=cwd or checkout,
        stdin='{"id":"case-1","input":{"value":4}}\n',
        env={
            "PATH": os.environ.get("PATH", os.defpath),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        },
        timeout_seconds=7.0,
    )


def _tokens(*values: str) -> Iterator[str]:
    yield from values


def _runner(
    root: Path,
    executor: FakeScoreExecutor,
    *,
    checkout: Path | None = None,
    run_tokens: Iterator[str] | None = None,
    nonce_tokens: Iterator[str] | None = None,
) -> DockerScoreRunner:
    clean_checkout = checkout or _checkout(root)
    run_values = run_tokens or _tokens("1" * 16)
    nonce_values = nonce_tokens or _tokens("a" * 32)
    return DockerScoreRunner(
        executor=executor,
        score_image=SCORE_IMAGE,
        clean_checkout=clean_checkout,
        driver_root=(root / "drivers").resolve(),
        limits=_limits(),
        run_token_factory=lambda: next(run_values),
        ownership_nonce_factory=lambda: next(nonce_values),
    )


def _result(
    *,
    status: str = "completed",
    returncode: int = 0,
    stdout: str = '{"id":"case-1","output":{"value":4}}\n',
    stderr: str = "",
    timed_out: bool = False,
    output_limited: bool = False,
    cleanup_errors: tuple[str, ...] = (),
) -> DockerExecutionResult:
    return DockerExecutionResult(
        status=status,  # type: ignore[arg-type]
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        wall_seconds=0.25,
        timed_out=timed_out,
        output_limited=output_limited,
        cleanup_errors=cleanup_errors,
    )


def test_maps_evaluator_invocation_to_one_offline_score_spec(tmp_path: Path) -> None:
    checkout = _checkout(tmp_path)
    driver = _driver(tmp_path)
    executor = FakeScoreExecutor([_result()])
    runner = _runner(tmp_path, executor, checkout=checkout)

    output = runner.run(_invocation(checkout=checkout, driver=driver))

    assert output == ProcessOutput(
        returncode=0,
        stdout='{"id":"case-1","output":{"value":4}}\n',
        stderr="",
    )
    assert executor.specs == [
        ScoreRunSpec(
            run_id="score-" + "1" * 16,
            score_image=SCORE_IMAGE,
            clean_checkout=checkout,
            limits=_limits(),
            case_input=b'{"id":"case-1","input":{"value":4}}\n',
            ownership_nonce="a" * 32,
        )
    ]


def test_rejects_cleanup_residue_before_returning_scorer_output(tmp_path: Path) -> None:
    checkout = _checkout(tmp_path)
    driver = _driver(tmp_path)
    executor = FakeScoreExecutor([_result(cleanup_errors=("score residue",))])
    runner = _runner(tmp_path, executor, checkout=checkout)

    with pytest.raises(UnsafeScoreInvocation, match="cleanup"):
        runner.run(_invocation(checkout=checkout, driver=driver))


def test_allocates_a_distinct_container_identity_for_every_case(tmp_path: Path) -> None:
    checkout = _checkout(tmp_path)
    driver = _driver(tmp_path)
    executor = FakeScoreExecutor([_result(), _result()])
    runner = _runner(
        tmp_path,
        executor,
        checkout=checkout,
        run_tokens=_tokens("1" * 16, "2" * 16),
        nonce_tokens=_tokens("a" * 32, "b" * 32),
    )
    invocation = _invocation(checkout=checkout, driver=driver)

    runner.run(invocation)
    runner.run(invocation)

    assert [spec.run_id for spec in executor.specs] == [
        "score-" + "1" * 16,
        "score-" + "2" * 16,
    ]
    assert [spec.ownership_nonce for spec in executor.specs] == [
        "a" * 32,
        "b" * 32,
    ]


def test_rejects_a_reused_container_identity_before_execution(tmp_path: Path) -> None:
    checkout = _checkout(tmp_path)
    driver = _driver(tmp_path)
    executor = FakeScoreExecutor([_result()])
    runner = _runner(
        tmp_path,
        executor,
        checkout=checkout,
        run_tokens=_tokens("1" * 16, "1" * 16),
        nonce_tokens=_tokens("a" * 32, "b" * 32),
    )
    invocation = _invocation(checkout=checkout, driver=driver)
    runner.run(invocation)

    with pytest.raises(UnsafeScoreInvocation, match="run identity was already used"):
        runner.run(invocation)

    assert len(executor.specs) == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("cwd", "working directory must be the configured clean checkout"),
        ("source", "task source must be the checkout src directory"),
        ("driver", "driver must be inside the trusted driver root"),
    ],
)
def test_rejects_checkout_source_or_driver_path_escape(
    tmp_path: Path,
    change: str,
    message: str,
) -> None:
    checkout = _checkout(tmp_path)
    driver = _driver(tmp_path)
    executor = FakeScoreExecutor([])
    runner = _runner(tmp_path, executor, checkout=checkout)
    sibling = tmp_path / "outside"
    sibling.mkdir()
    argv = (
        sys.executable,
        "-I",
        str(driver if change != "driver" else sibling / "driver.py"),
        str(checkout / "src" if change != "source" else sibling),
    )
    invocation = _invocation(
        checkout=checkout,
        driver=driver,
        argv=argv,
        cwd=sibling if change == "cwd" else checkout,
    )

    with pytest.raises(UnsafeScoreInvocation, match=message):
        runner.run(invocation)

    assert executor.specs == []


def test_rejects_symlinks_in_the_checkout_or_driver_path(tmp_path: Path) -> None:
    checkout = _checkout(tmp_path)
    driver = _driver(tmp_path)
    executor = FakeScoreExecutor([])
    runner = _runner(tmp_path, executor, checkout=checkout)
    (checkout / "src" / "escape.py").symlink_to(tmp_path / "outside.py")

    with pytest.raises(UnsafeScoreInvocation, match="checkout contains a symlink"):
        runner.run(_invocation(checkout=checkout, driver=driver))

    (checkout / "src" / "escape.py").unlink()
    linked_parent = tmp_path / "drivers" / "rsi-injected-driver-linked"
    linked_parent.mkdir()
    linked_driver = linked_parent / "driver.py"
    linked_driver.symlink_to(driver)
    invocation = _invocation(
        checkout=checkout,
        driver=linked_driver,
        argv=(
            sys.executable,
            "-I",
            str(linked_driver),
            str(checkout / "src"),
        ),
    )
    with pytest.raises(UnsafeScoreInvocation, match="driver must be a regular file"):
        runner.run(invocation)


def test_rejects_a_tampered_driver_before_docker_execution(tmp_path: Path) -> None:
    checkout = _checkout(tmp_path)
    driver = _driver(tmp_path)
    driver.chmod(0o644)
    driver.write_text("print('forged')\n")
    executor = FakeScoreExecutor([])
    runner = _runner(tmp_path, executor, checkout=checkout)

    with pytest.raises(UnsafeScoreInvocation, match="driver digest does not match"):
        runner.run(_invocation(checkout=checkout, driver=driver))

    assert executor.specs == []


def test_maps_docker_timeout_to_the_process_runner_timeout_contract(
    tmp_path: Path,
) -> None:
    checkout = _checkout(tmp_path)
    driver = _driver(tmp_path)
    executor = FakeScoreExecutor(
        [
            _result(
                status="timed_out",
                returncode=-9,
                timed_out=True,
            )
        ]
    )
    runner = _runner(tmp_path, executor, checkout=checkout)
    invocation = _invocation(checkout=checkout, driver=driver)

    with pytest.raises(subprocess.TimeoutExpired) as captured:
        runner.run(invocation)

    assert captured.value.timeout == 7.0


def test_rejects_output_limited_container_result_instead_of_parsing_it(
    tmp_path: Path,
) -> None:
    checkout = _checkout(tmp_path)
    driver = _driver(tmp_path)
    executor = FakeScoreExecutor(
        [
            _result(
                status="output_limited",
                returncode=-9,
                output_limited=True,
            )
        ]
    )
    runner = _runner(tmp_path, executor, checkout=checkout)

    with pytest.raises(ScoreOutputLimitExceeded):
        runner.run(_invocation(checkout=checkout, driver=driver))


def test_preserves_a_candidate_process_failure_for_evaluator_rejection(
    tmp_path: Path,
) -> None:
    checkout = _checkout(tmp_path)
    driver = _driver(tmp_path)
    executor = FakeScoreExecutor(
        [_result(status="failed", returncode=23, stdout="", stderr="candidate error")]
    )
    runner = _runner(tmp_path, executor, checkout=checkout)

    output = runner.run(_invocation(checkout=checkout, driver=driver))

    assert output == ProcessOutput(
        returncode=23,
        stdout="",
        stderr="candidate error",
    )


@pytest.mark.parametrize("change", ["argv", "environment", "timeout"])
def test_rejects_process_contract_drift_before_docker_execution(
    tmp_path: Path,
    change: str,
) -> None:
    checkout = _checkout(tmp_path)
    driver = _driver(tmp_path)
    executor = FakeScoreExecutor([])
    invocation = _invocation(checkout=checkout, driver=driver)
    if change == "argv":
        invocation = ProcessInvocation(
            argv=("python", str(driver), str(checkout / "src")),
            cwd=invocation.cwd,
            stdin=invocation.stdin,
            env=invocation.env,
            timeout_seconds=invocation.timeout_seconds,
        )
    elif change == "environment":
        invocation = ProcessInvocation(
            argv=invocation.argv,
            cwd=invocation.cwd,
            stdin=invocation.stdin,
            env={**invocation.env, "OPENAI_API_KEY": "must-not-cross"},
            timeout_seconds=invocation.timeout_seconds,
        )
    else:
        invocation = ProcessInvocation(
            argv=invocation.argv,
            cwd=invocation.cwd,
            stdin=invocation.stdin,
            env=invocation.env,
            timeout_seconds=8.0,
        )
    runner = _runner(tmp_path, executor, checkout=checkout)

    with pytest.raises(UnsafeScoreInvocation):
        runner.run(invocation)

    assert executor.specs == []


def test_rechecks_driver_integrity_after_container_execution(tmp_path: Path) -> None:
    checkout = _checkout(tmp_path)
    driver = _driver(tmp_path)

    class MutatingExecutor:
        def execute_score(self, spec: ScoreRunSpec) -> DockerExecutionResult:
            driver.chmod(0o644)
            driver.write_text("print('changed')\n")
            return _result()

    runner = DockerScoreRunner(
        executor=MutatingExecutor(),
        score_image=SCORE_IMAGE,
        clean_checkout=checkout,
        driver_root=(tmp_path / "drivers").resolve(),
        limits=_limits(),
        run_token_factory=lambda: "1" * 16,
        ownership_nonce_factory=lambda: "a" * 32,
    )

    with pytest.raises(
        UnsafeScoreInvocation,
        match="driver changed during score execution",
    ):
        runner.run(_invocation(checkout=checkout, driver=driver))


def test_accepts_the_canonical_target_of_a_trusted_temporary_directory_alias(
    tmp_path: Path,
) -> None:
    checkout = _checkout(tmp_path)
    driver_root = tmp_path / "real-drivers"
    driver_root.mkdir()
    aliased_root = tmp_path / "driver-root-alias"
    aliased_root.symlink_to(driver_root, target_is_directory=True)
    temporary = aliased_root / "rsi-injected-driver-case"
    temporary.mkdir()
    driver = temporary / "driver.py"
    driver.write_text(INJECTED_DRIVER_SOURCE)
    driver.chmod(0o444)
    executor = FakeScoreExecutor([_result()])
    runner = DockerScoreRunner(
        executor=executor,
        score_image=SCORE_IMAGE,
        clean_checkout=checkout,
        driver_root=driver_root.resolve(),
        limits=_limits(),
        run_token_factory=lambda: "1" * 16,
        ownership_nonce_factory=lambda: "a" * 32,
    )

    runner.run(_invocation(checkout=checkout, driver=driver))

    assert len(executor.specs) == 1


def test_propagates_fail_closed_docker_errors_without_host_execution(
    tmp_path: Path,
) -> None:
    checkout = _checkout(tmp_path)
    driver = _driver(tmp_path)

    class FailingExecutor:
        def execute_score(self, spec: ScoreRunSpec) -> DockerExecutionResult:
            raise DockerExecutionError("container inspection failed")

    runner = DockerScoreRunner(
        executor=FailingExecutor(),
        score_image=SCORE_IMAGE,
        clean_checkout=checkout,
        driver_root=(tmp_path / "drivers").resolve(),
        limits=_limits(),
        run_token_factory=lambda: "1" * 16,
        ownership_nonce_factory=lambda: "a" * 32,
    )

    with pytest.raises(DockerExecutionError, match="container inspection failed"):
        runner.run(_invocation(checkout=checkout, driver=driver))
