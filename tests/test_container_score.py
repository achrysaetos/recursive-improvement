from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

from rsi.container_score import run_score_case
from rsi.evaluator import INJECTED_DRIVER_SHA256

DRIVER = Path(__file__).parents[1] / "docker" / "injected_driver.py"


def _repository(root: Path, source: str) -> Path:
    package = root / "src" / "challenge"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "solution.py").write_text(source, encoding="utf-8")
    return root


def test_baked_driver_matches_the_trusted_evaluator_contract() -> None:
    assert hashlib.sha256(DRIVER.read_bytes()).hexdigest() == INJECTED_DRIVER_SHA256


def test_score_case_runs_standalone_driver_and_emits_one_json_result(
    tmp_path: Path,
) -> None:
    candidate = _repository(
        tmp_path / "input",
        "def solve(payload):\n    return payload['value'] * 2\n",
    )
    stdout = io.StringIO()
    stderr = io.StringIO()

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    workspace_inode = workspace.stat().st_ino
    exit_code = run_score_case(
        input_root=candidate,
        workspace=workspace,
        driver=DRIVER,
        stdin=io.StringIO('{"id":"case-1","input":{"value":4}}\n'),
        stdout=stdout,
        stderr=stderr,
    )

    assert exit_code == 0
    assert stdout.getvalue() == '{"id":"case-1","output":8}\n'
    assert stderr.getvalue() == ""
    assert workspace.stat().st_ino == workspace_inode


def test_score_case_rejects_a_second_request_without_running_candidate(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "ran"
    candidate = _repository(
        tmp_path / "input",
        (
            "from pathlib import Path\n"
            f"Path({json.dumps(str(marker))}).write_text('ran')\n"
            "def solve(payload):\n"
            "    return payload\n"
        ),
    )
    stdout = io.StringIO()
    stderr = io.StringIO()

    exit_code = run_score_case(
        input_root=candidate,
        workspace=tmp_path / "workspace",
        driver=DRIVER,
        stdin=io.StringIO('{"id":"case-1","input":1}\n{"id":"case-2","input":2}\n'),
        stdout=stdout,
        stderr=stderr,
    )

    assert exit_code == 2
    assert stdout.getvalue() == ""
    assert "exactly one JSON request" in stderr.getvalue()
    assert not marker.exists()


def test_score_case_preserves_candidate_protocol_noise_for_trusted_rejection(
    tmp_path: Path,
) -> None:
    candidate = _repository(
        tmp_path / "input",
        "def solve(payload):\n    print('forged')\n    return payload\n",
    )
    stdout = io.StringIO()

    exit_code = run_score_case(
        input_root=candidate,
        workspace=tmp_path / "workspace",
        driver=DRIVER,
        stdin=io.StringIO('{"id":"case-1","input":1}\n'),
        stdout=stdout,
        stderr=io.StringIO(),
    )

    assert exit_code == 0
    assert stdout.getvalue() == 'forged\n{"id":"case-1","output":1}\n'
