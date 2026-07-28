from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from rsi.corpus import get_blueprint, materialize_corpus
from rsi.evaluator import (
    INJECTED_DRIVER_SHA256,
    INJECTED_DRIVER_SOURCE,
    BlackBoxEvaluator,
    DriverProtocolError,
    ProcessInvocation,
    ProcessOutput,
    SubprocessRunner,
    parse_driver_result,
)


def test_protocol_accepts_exactly_one_json_result_and_eof() -> None:
    output = parse_driver_result('{"id":"hidden-1","output":{"value":3}}\n', expected_id="hidden-1")

    assert output == {"value": 3}


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ("", "missing"),
        ("not-json\n", "malformed"),
        ('{"id":"case","output":1}\n{"id":"case","output":1}\n', "extra"),
        ('{"id":"wrong","output":1}\n', "identifier"),
        ('{"id":"case"}\n', "keys"),
        ('{"id":"case","output":1,"score":100}\n', "keys"),
        ('{"id":"case","output":NaN}\n', "non-standard"),
        ('{"id":"case","id":"case","output":1}\n', "duplicate"),
    ],
)
def test_protocol_rejects_malformed_or_ambiguous_results(
    document: str,
    message: str,
) -> None:
    with pytest.raises(DriverProtocolError, match=message):
        parse_driver_result(document, expected_id="case")


def test_wrong_answer_is_valid_failure_and_candidate_score_files_are_ignored(
    tmp_path: Path,
) -> None:
    task = _materialized_csv_task(tmp_path)
    (task.candidate_root / "score.json").write_text(
        '{"passed": true, "score": 1000000}\n',
        encoding="utf-8",
    )
    blueprint = get_blueprint(task.id)
    case = blueprint.hidden_cases[0]

    evaluation = BlackBoxEvaluator.for_trusted_fixture_verification().evaluate_case(
        candidate_root=task.candidate_root,
        blueprint=blueprint,
        case=case,
    )

    assert evaluation.status == "fail"
    assert evaluation.valid is True
    assert evaluation.expected != evaluation.actual


def test_gold_solution_passes_black_box_case(tmp_path: Path) -> None:
    task = _materialized_csv_task(tmp_path)
    blueprint = get_blueprint(task.id)

    evaluation = BlackBoxEvaluator.for_trusted_fixture_verification().evaluate_case(
        candidate_root=task.gold_root,
        blueprint=blueprint,
        case=blueprint.hidden_cases[0],
    )

    assert evaluation.status == "pass"
    assert evaluation.valid is True


def test_all_blueprints_have_a_failing_bug_and_passing_gold_reference_case(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    corpus = materialize_corpus(
        tmp_path / "private-corpus",
        project_root=project_root,
        profile="full",
    )
    evaluator = BlackBoxEvaluator.for_trusted_fixture_verification()

    for task in corpus.tasks:
        blueprint = get_blueprint(task.id)
        case = blueprint.visible_cases[0]
        buggy = evaluator.evaluate_case(
            candidate_root=task.candidate_root,
            blueprint=blueprint,
            case=case,
        )
        gold = evaluator.evaluate_case(
            candidate_root=task.gold_root,
            blueprint=blueprint,
            case=case,
        )
        assert buggy.status == "fail", f"{task.id} baseline did not expose its bug: {buggy}"
        assert gold.status == "pass", f"{task.id} gold disagreed with its oracle: {gold}"


def test_all_gold_hidden_cases_pass_as_complete_tasks(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    corpus = materialize_corpus(
        tmp_path / "private-corpus",
        project_root=project_root,
        profile="full",
    )
    evaluator = BlackBoxEvaluator.for_trusted_fixture_verification()

    for task in corpus.tasks:
        evaluation = evaluator.evaluate_task(
            candidate_root=task.gold_root,
            blueprint=get_blueprint(task.id),
        )
        assert evaluation.status == "pass", f"{task.id}: {evaluation.cases}"
        assert evaluation.passed is True


@pytest.mark.parametrize("case_set", ["hidden", "reserved"])
def test_evaluate_task_selects_only_the_named_private_case_set(
    tmp_path: Path,
    case_set: str,
) -> None:
    # Catches callers mixing replay cases into primary scoring or vice versa.
    task = _materialized_csv_task(tmp_path)
    blueprint = get_blueprint(task.id)
    runner = CapturingOracleRunner()
    evaluator = BlackBoxEvaluator(runner=runner)
    expected_cases = blueprint.hidden_cases if case_set == "hidden" else blueprint.reserved_cases

    evaluation = evaluator.evaluate_task(
        candidate_root=task.gold_root,
        blueprint=blueprint,
        case_set=case_set,  # type: ignore[arg-type]
    )

    assert evaluation.status == "pass"
    assert evaluation.expected_case_count == len(expected_cases)
    assert tuple(json.loads(invocation.stdin)["id"] for invocation in runner.invocations) == tuple(
        case.id for case in expected_cases
    )


def test_evaluate_task_rejects_arbitrary_case_set_before_running_candidate(
    tmp_path: Path,
) -> None:
    # Catches an untrusted caller selecting cases or expected values.
    task = _materialized_csv_task(tmp_path)
    runner = CapturingOracleRunner()

    with pytest.raises(ValueError, match="case set"):
        BlackBoxEvaluator(runner=runner).evaluate_task(
            candidate_root=task.gold_root,
            blueprint=get_blueprint(task.id),
            case_set="visible",  # type: ignore[arg-type]
        )

    assert runner.invocations == []


def test_timeout_malformed_output_missing_artifact_and_driver_tampering_are_invalid(
    tmp_path: Path,
) -> None:
    task = _materialized_csv_task(tmp_path)
    blueprint = get_blueprint(task.id)
    case = blueprint.hidden_cases[0]

    timeout = BlackBoxEvaluator(runner=TimeoutRunner()).evaluate_case(
        candidate_root=task.candidate_root,
        blueprint=blueprint,
        case=case,
    )
    malformed = BlackBoxEvaluator(runner=StaticRunner(stdout="debug\n{}")).evaluate_case(
        candidate_root=task.candidate_root,
        blueprint=blueprint,
        case=case,
    )
    oversized = BlackBoxEvaluator(
        runner=StaticRunner(stdout="x" * (blueprint.limits.output_bytes + 1))
    ).evaluate_case(
        candidate_root=task.candidate_root,
        blueprint=blueprint,
        case=case,
    )
    tampered_driver = BlackBoxEvaluator(
        runner=StaticRunner(stdout='{"id":"hidden-1","output":null}\n'),
        driver_source=INJECTED_DRIVER_SOURCE + "\n# tampered\n",
        expected_driver_digest=INJECTED_DRIVER_SHA256,
    ).evaluate_case(
        candidate_root=task.candidate_root,
        blueprint=blueprint,
        case=case,
    )
    evaluator_error = BlackBoxEvaluator(runner=ErrorRunner()).evaluate_case(
        candidate_root=task.candidate_root,
        blueprint=blueprint,
        case=case,
    )
    (task.candidate_root / "src" / "challenge" / "solution.py").unlink()
    missing = BlackBoxEvaluator(runner=ErrorRunner()).evaluate_case(
        candidate_root=task.candidate_root,
        blueprint=blueprint,
        case=case,
    )

    assert timeout.status == "invalid"
    assert timeout.reason == "timeout"
    assert malformed.status == "invalid"
    assert malformed.reason.startswith("protocol:")
    assert oversized.status == "invalid"
    assert oversized.reason == "output-limit"
    assert tampered_driver.status == "invalid"
    assert tampered_driver.reason == "driver-integrity"
    assert evaluator_error.status == "invalid"
    assert evaluator_error.reason == "evaluator-error"
    assert missing.status == "invalid"
    assert missing.reason == "missing-artifacts"


def test_each_case_uses_fresh_process_and_expected_output_is_not_disclosed(
    tmp_path: Path,
) -> None:
    task = _materialized_csv_task(tmp_path)
    blueprint = get_blueprint(task.id)
    runner = CapturingOracleRunner()
    evaluator = BlackBoxEvaluator(runner=runner)

    results = tuple(
        evaluator.evaluate_case(
            candidate_root=task.gold_root,
            blueprint=blueprint,
            case=case,
        )
        for case in blueprint.hidden_cases[:2]
    )

    assert len(runner.invocations) == 2
    assert all(result.status == "pass" for result in results)
    for invocation, case in zip(runner.invocations, blueprint.hidden_cases, strict=True):
        request = json.loads(invocation.stdin)
        assert request == {"id": case.id, "input": case.input}
        serialized_invocation = json.dumps(
            {
                "argv": invocation.argv,
                "cwd": str(invocation.cwd),
                "stdin": invocation.stdin,
                "env": dict(invocation.env),
            },
            sort_keys=True,
        )
        expected_marker = json.dumps(case.expected, sort_keys=True)
        if case.expected != case.input:
            assert expected_marker not in serialized_invocation
        assert "OPENAI_API_KEY" not in invocation.env


def test_candidate_visible_request_ids_do_not_disclose_the_case_set(
    tmp_path: Path,
) -> None:
    task = _materialized_csv_task(tmp_path)
    blueprint = get_blueprint(task.id)
    runner = CapturingOracleRunner()
    evaluator = BlackBoxEvaluator(runner=runner)
    cases = (blueprint.hidden_cases[0], blueprint.reserved_cases[0])

    for case in cases:
        result = evaluator.evaluate_case(
            candidate_root=task.gold_root,
            blueprint=blueprint,
            case=case,
        )
        assert result.status == "pass"

    request_ids = tuple(
        str(json.loads(invocation.stdin)["id"]) for invocation in runner.invocations
    )
    assert request_ids == tuple(case.id for case in cases)
    assert all(identifier.startswith("case-") for identifier in request_ids)
    assert not any(
        marker in identifier.casefold()
        for identifier in request_ids
        for marker in ("hidden", "reserved", "replay")
    )


def test_host_runner_requires_explicit_trusted_fixture_opt_in() -> None:
    with pytest.raises(ValueError, match="unsafe"):
        BlackBoxEvaluator(runner=SubprocessRunner())


def test_driver_mutation_during_candidate_process_is_invalid(tmp_path: Path) -> None:
    task = _materialized_csv_task(tmp_path)
    blueprint = get_blueprint(task.id)
    case = blueprint.hidden_cases[0]

    result = BlackBoxEvaluator(runner=DriverMutatingRunner()).evaluate_case(
        candidate_root=task.candidate_root,
        blueprint=blueprint,
        case=case,
    )

    assert result.status == "invalid"
    assert result.reason == "driver-integrity"


def _materialized_csv_task(tmp_path: Path):  # type: ignore[no-untyped-def]
    project_root = tmp_path / "project"
    project_root.mkdir()
    corpus = materialize_corpus(
        tmp_path / "private-corpus",
        project_root=project_root,
        profile="full",
    )
    return next(task for task in corpus.tasks if task.id == "csv_fields")


class TimeoutRunner:
    def run(self, invocation: ProcessInvocation) -> ProcessOutput:
        raise subprocess.TimeoutExpired(invocation.argv, invocation.timeout_seconds)


class StaticRunner:
    def __init__(self, *, stdout: str) -> None:
        self._stdout = stdout

    def run(self, invocation: ProcessInvocation) -> ProcessOutput:
        return ProcessOutput(returncode=0, stdout=self._stdout, stderr="")


class ErrorRunner:
    def run(self, invocation: ProcessInvocation) -> ProcessOutput:
        raise RuntimeError("simulated scorer failure")


class DriverMutatingRunner:
    def run(self, invocation: ProcessInvocation) -> ProcessOutput:
        driver = Path(invocation.argv[2])
        driver.chmod(0o600)
        driver.write_text("# candidate tampered\n", encoding="utf-8")
        request = json.loads(invocation.stdin)
        return ProcessOutput(
            returncode=0,
            stdout=json.dumps({"id": request["id"], "output": None}) + "\n",
            stderr="",
        )


class CapturingOracleRunner:
    def __init__(self) -> None:
        self.invocations: list[ProcessInvocation] = []

    def run(self, invocation: ProcessInvocation) -> ProcessOutput:
        self.invocations.append(invocation)
        request = json.loads(invocation.stdin)
        blueprint = get_blueprint("csv_fields")
        result = {
            "id": request["id"],
            "output": blueprint.oracle(request["input"]),
        }
        return ProcessOutput(returncode=0, stdout=json.dumps(result) + "\n", stderr="")
