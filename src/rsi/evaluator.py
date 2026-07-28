"""Trusted one-shot JSON evaluator for private corpus tasks."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Never, Protocol, cast

from rsi.corpus import JSONValue, TaskBlueprint, TaskCase

INJECTED_DRIVER_SOURCE = '''\
"""Trusted JSON-in/JSON-out task driver. Inject read-only for one case."""

import json
import sys


def main():
    if len(sys.argv) != 2:
        raise SystemExit("candidate source root is required")
    sys.path.insert(0, sys.argv[1])
    line = sys.stdin.readline()
    if not line or sys.stdin.read():
        raise SystemExit("exactly one JSON input is required")
    request = json.loads(line)
    if not isinstance(request, dict) or set(request) != {"id", "input"}:
        raise SystemExit("invalid request envelope")
    from challenge.solution import solve

    output = solve(request["input"])
    result = {"id": request["id"], "output": output}
    sys.stdout.write(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\\n")


if __name__ == "__main__":
    main()
'''
INJECTED_DRIVER_SHA256 = hashlib.sha256(INJECTED_DRIVER_SOURCE.encode("utf-8")).hexdigest()


class DriverProtocolError(ValueError):
    """Raised when candidate stdout is not one unambiguous result envelope."""


@dataclass(frozen=True, slots=True)
class ProcessInvocation:
    """Credential-free process inputs supplied to an isolated runner."""

    argv: tuple[str, ...]
    cwd: Path
    stdin: str
    env: Mapping[str, str]
    timeout_seconds: float


@dataclass(frozen=True, slots=True)
class ProcessOutput:
    returncode: int
    stdout: str
    stderr: str


class ProcessRunner(Protocol):
    def run(self, invocation: ProcessInvocation) -> ProcessOutput:
        """Execute exactly one fresh driver process."""


class SubprocessRunner:
    """Host runner for repository-owned fixture verification only.

    It is intentionally rejected by the default evaluator constructor because
    it does not provide a security boundary for model-authored code.
    """

    def run(self, invocation: ProcessInvocation) -> ProcessOutput:
        completed = subprocess.run(
            invocation.argv,
            cwd=invocation.cwd,
            input=invocation.stdin,
            env=dict(invocation.env),
            capture_output=True,
            text=True,
            timeout=invocation.timeout_seconds,
            check=False,
        )
        return ProcessOutput(
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )


@dataclass(frozen=True, slots=True)
class CaseEvaluation:
    task_id: str
    case_id: str
    status: Literal["pass", "fail", "invalid"]
    reason: str
    expected: JSONValue | None
    actual: JSONValue | None
    wall_seconds: float

    @property
    def valid(self) -> bool:
        return self.status != "invalid"


@dataclass(frozen=True, slots=True)
class TaskEvaluation:
    task_id: str
    status: Literal["pass", "fail", "invalid"]
    reason: str
    cases: tuple[CaseEvaluation, ...]
    expected_case_count: int
    case_set_digest: str

    @property
    def passed(self) -> bool:
        return self.status == "pass"


class BlackBoxEvaluator:
    """Run hidden cases without disclosing trusted outputs to candidate processes."""

    def __init__(
        self,
        *,
        runner: ProcessRunner,
        driver_source: str = INJECTED_DRIVER_SOURCE,
        expected_driver_digest: str = INJECTED_DRIVER_SHA256,
        allow_trusted_host_runner: bool = False,
        driver_root: Path | None = None,
    ) -> None:
        if isinstance(runner, SubprocessRunner) and not allow_trusted_host_runner:
            raise ValueError(
                "host execution is unsafe for candidate scoring; use an isolated runner"
            )
        self._runner = runner
        self._driver_source = driver_source
        self._expected_driver_digest = expected_driver_digest
        self._driver_root = driver_root

    @classmethod
    def for_trusted_fixture_verification(cls) -> BlackBoxEvaluator:
        """Create the explicit host-only verifier used for bundled gold fixtures."""

        return cls(
            runner=SubprocessRunner(),
            allow_trusted_host_runner=True,
        )

    def evaluate_task(
        self,
        *,
        candidate_root: Path,
        blueprint: TaskBlueprint,
        case_set: Literal["hidden", "reserved"] = "hidden",
    ) -> TaskEvaluation:
        """Evaluate one complete trusted private set; callers cannot provide cases."""

        if case_set not in {"hidden", "reserved"}:
            raise ValueError("case set must be exactly 'hidden' or 'reserved'")
        selected_cases = (
            blueprint.hidden_cases if case_set == "hidden" else blueprint.reserved_cases
        )
        if not selected_cases:
            return TaskEvaluation(
                task_id=blueprint.id,
                status="invalid",
                reason=f"no-{case_set}-cases",
                cases=(),
                expected_case_count=0,
                case_set_digest=_case_set_digest(()),
            )
        if len({case.id for case in selected_cases}) != len(selected_cases):
            return TaskEvaluation(
                task_id=blueprint.id,
                status="invalid",
                reason=f"duplicate-{case_set}-case-id",
                cases=(),
                expected_case_count=len(selected_cases),
                case_set_digest=_case_set_digest(selected_cases),
            )
        cases = tuple(
            self.evaluate_case(
                candidate_root=candidate_root,
                blueprint=blueprint,
                case=case,
            )
            for case in selected_cases
        )
        if any(case.status == "invalid" for case in cases):
            status: Literal["pass", "fail", "invalid"] = "invalid"
            reason = "one-or-more-invalid-cases"
        elif any(case.status == "fail" for case in cases):
            status = "fail"
            reason = "one-or-more-wrong-answers"
        else:
            status = "pass"
            reason = f"all-{case_set}-cases-passed"
        return TaskEvaluation(
            task_id=blueprint.id,
            status=status,
            reason=reason,
            cases=cases,
            expected_case_count=len(selected_cases),
            case_set_digest=_case_set_digest(selected_cases),
        )

    def evaluate_case(
        self,
        *,
        candidate_root: Path,
        blueprint: TaskBlueprint,
        case: TaskCase,
    ) -> CaseEvaluation:
        """Return pass/fail for valid output, or invalid for measurement failure."""

        started = time.monotonic()
        if not _candidate_artifacts_present(candidate_root):
            return _invalid(blueprint.id, case.id, "missing-artifacts", started)
        source_digest = hashlib.sha256(self._driver_source.encode("utf-8")).hexdigest()
        if source_digest != self._expected_driver_digest:
            return _invalid(blueprint.id, case.id, "driver-integrity", started)

        try:
            oracle_output = blueprint.oracle(case.input)
        except Exception:
            return _invalid(blueprint.id, case.id, "evaluator-error", started)
        if oracle_output != case.expected:
            return _invalid(blueprint.id, case.id, "oracle-drift", started)

        request = (
            json.dumps(
                {"id": case.id, "input": case.input},
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        )
        try:
            with tempfile.TemporaryDirectory(
                prefix="rsi-injected-driver-",
                dir=self._driver_root,
            ) as temporary:
                driver = Path(temporary) / "driver.py"
                driver.write_text(self._driver_source, encoding="utf-8")
                driver.chmod(0o444)
                if _file_sha256(driver) != self._expected_driver_digest:
                    return _invalid(blueprint.id, case.id, "driver-integrity", started)
                invocation = ProcessInvocation(
                    argv=(
                        sys.executable,
                        "-I",
                        str(driver),
                        str(candidate_root / "src"),
                    ),
                    cwd=candidate_root,
                    stdin=request,
                    env={
                        "PATH": os.environ.get("PATH", os.defpath),
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "PYTHONNOUSERSITE": "1",
                    },
                    timeout_seconds=float(blueprint.limits.wall_seconds),
                )
                process = self._runner.run(invocation)
                if _file_sha256(driver) != self._expected_driver_digest:
                    return _invalid(
                        blueprint.id,
                        case.id,
                        "driver-integrity",
                        started,
                    )
        except subprocess.TimeoutExpired:
            return _invalid(blueprint.id, case.id, "timeout", started)
        except OSError:
            return _invalid(blueprint.id, case.id, "runner-error", started)
        except Exception:
            return _invalid(blueprint.id, case.id, "evaluator-error", started)

        output_size = len(process.stdout.encode("utf-8")) + len(process.stderr.encode("utf-8"))
        if output_size > blueprint.limits.output_bytes:
            return _invalid(blueprint.id, case.id, "output-limit", started)
        if process.returncode != 0:
            return _invalid(
                blueprint.id,
                case.id,
                f"process-exit:{process.returncode}",
                started,
            )
        try:
            actual = parse_driver_result(process.stdout, expected_id=case.id)
        except DriverProtocolError as error:
            return _invalid(
                blueprint.id,
                case.id,
                f"protocol:{error}",
                started,
            )
        status: Literal["pass", "fail"] = "pass" if actual == oracle_output else "fail"
        reason = "matched-oracle" if status == "pass" else "wrong-answer"
        return CaseEvaluation(
            task_id=blueprint.id,
            case_id=case.id,
            status=status,
            reason=reason,
            expected=oracle_output,
            actual=actual,
            wall_seconds=time.monotonic() - started,
        )


def parse_driver_result(document: str, *, expected_id: str) -> JSONValue:
    """Parse one result object and reject all additional non-whitespace output."""

    if not document.strip():
        raise DriverProtocolError("missing JSON result")
    candidate = document.lstrip()
    decoder = json.JSONDecoder(
        object_pairs_hook=_unique_json_object,
        parse_constant=_reject_json_constant,
    )
    try:
        value, end = decoder.raw_decode(candidate)
    except json.JSONDecodeError as error:
        raise DriverProtocolError("malformed JSON result") from error
    if candidate[end:].strip():
        raise DriverProtocolError("extra output after JSON result")
    if not isinstance(value, dict) or set(value) != {"id", "output"}:
        raise DriverProtocolError("result keys must be exactly id and output")
    if value["id"] != expected_id:
        raise DriverProtocolError("result identifier does not match request")
    return cast(JSONValue, value["output"])


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise DriverProtocolError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> Never:
    raise DriverProtocolError(f"non-standard JSON constant: {value}")


def _candidate_artifacts_present(candidate_root: Path) -> bool:
    required = (
        candidate_root / "pyproject.toml",
        candidate_root / "src" / "challenge" / "__init__.py",
        candidate_root / "src" / "challenge" / "solution.py",
    )
    return candidate_root.is_dir() and all(path.is_file() for path in required)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _case_set_digest(cases: Iterable[TaskCase]) -> str:
    document = json.dumps(
        [{"id": case.id, "input": case.input} for case in cases],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(document.encode()).hexdigest()


def _invalid(
    task_id: str,
    case_id: str,
    reason: str,
    started: float,
) -> CaseEvaluation:
    return CaseEvaluation(
        task_id=task_id,
        case_id=case_id,
        status="invalid",
        reason=reason,
        expected=None,
        actual=None,
        wall_seconds=time.monotonic() - started,
    )
