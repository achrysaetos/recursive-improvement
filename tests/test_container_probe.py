from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import cast

from rsi.container_probe import run_activation_probe


def _organism_fixture(tmp_path: Path) -> Path:
    source = Path(__file__).parents[1] / "src" / "rsi" / "organism"
    organism = tmp_path / "organism"
    organism.mkdir()
    for path in source.glob("*.py"):
        shutil.copy2(path, organism / path.name)
    (organism / "agent.py").write_text(
        "from .runtime import OrganismAgent\n",
        encoding="utf-8",
    )
    return organism


def test_scripted_probe_imports_renders_acts_retries_and_terminates(
    tmp_path: Path,
) -> None:
    organism = _organism_fixture(tmp_path)
    stdout = io.StringIO()
    stderr = io.StringIO()

    returncode = run_activation_probe(
        organism_path=organism / "agent.py",
        prompt_paths=("runtime.py",),
        stdout=stdout,
        stderr=stderr,
    )

    assert returncode == 0
    assert stderr.getvalue() == ""
    assert stdout.getvalue().count("\n") == 1
    report = cast(dict[str, object], json.loads(stdout.getvalue()))
    assert set(report) == {
        "covered_lines",
        "executable_lines",
        "imports_ok",
        "rendered_prompt_paths",
        "schema",
        "scripted_probe_ok",
    }
    assert report["imports_ok"] is True
    assert report["scripted_probe_ok"] is True
    assert report["rendered_prompt_paths"] == ["runtime.py"]
    executable = cast(dict[str, list[int]], report["executable_lines"])
    covered = cast(dict[str, list[int]], report["covered_lines"])
    assert {"actions.py", "agent.py", "runtime.py"} <= set(executable)
    assert set(covered["actions.py"]) <= set(executable["actions.py"])
    assert set(covered["runtime.py"]) <= set(executable["runtime.py"])
    assert all(not lines for lines in covered.values())


def test_scripted_probe_verifies_exact_output_truncation_semantics(
    tmp_path: Path,
) -> None:
    organism = _organism_fixture(tmp_path)
    runtime = organism / "runtime.py"
    source = runtime.read_text(encoding="utf-8")
    runtime.write_text(
        source.replace(
            "tail_chars = config.max_output_chars - head_chars",
            "tail_chars = config.max_output_chars - head_chars - 1",
            1,
        ),
        encoding="utf-8",
    )
    stdout = io.StringIO()

    returncode = run_activation_probe(
        organism_path=organism / "agent.py",
        prompt_paths=(),
        stdout=stdout,
        stderr=io.StringIO(),
    )

    assert returncode == 0
    report = json.loads(stdout.getvalue())
    assert report["imports_ok"] is True
    assert report["scripted_probe_ok"] is False


def test_scripted_probe_verifies_output_below_the_selected_limit(
    tmp_path: Path,
) -> None:
    organism = _organism_fixture(tmp_path)
    runtime = organism / "runtime.py"
    source = runtime.read_text(encoding="utf-8")
    runtime.write_text(
        source.replace(
            "output = result.output",
            (
                'output = result.output + ("x" if len(result.output) == '
                'config.max_output_chars - 1 else "")'
            ),
            1,
        ),
        encoding="utf-8",
    )
    stdout = io.StringIO()

    returncode = run_activation_probe(
        organism_path=organism / "agent.py",
        prompt_paths=(),
        stdout=stdout,
        stderr=io.StringIO(),
    )

    assert returncode == 0
    report = json.loads(stdout.getvalue())
    assert report["imports_ok"] is True
    assert report["scripted_probe_ok"] is False


def test_renderable_observation_template_edit_remains_prompt_only(
    tmp_path: Path,
) -> None:
    organism = _organism_fixture(tmp_path)
    runtime = organism / "runtime.py"
    source = runtime.read_text(encoding="utf-8")
    runtime.write_text(
        source.replace(
            "<output>{{ output }}</output>",
            "<observation>{{ output }}</observation>",
            1,
        ),
        encoding="utf-8",
    )
    stdout = io.StringIO()

    returncode = run_activation_probe(
        organism_path=organism / "agent.py",
        prompt_paths=("runtime.py",),
        stdout=stdout,
        stderr=io.StringIO(),
    )

    assert returncode == 0
    report = json.loads(stdout.getvalue())
    assert report["imports_ok"] is True
    assert report["scripted_probe_ok"] is True
    assert report["rendered_prompt_paths"] == ["runtime.py"]


def test_candidate_stdout_is_discarded_so_probe_emits_one_json_line(
    tmp_path: Path,
) -> None:
    organism = _organism_fixture(tmp_path)
    (organism / "agent.py").write_text(
        "print('candidate noise')\nfrom .runtime import OrganismAgent\n",
        encoding="utf-8",
    )
    stdout = io.StringIO()

    returncode = run_activation_probe(
        organism_path=organism / "agent.py",
        prompt_paths=(),
        stdout=stdout,
        stderr=io.StringIO(),
    )

    assert returncode == 0
    assert "candidate noise" not in stdout.getvalue()
    assert stdout.getvalue().count("\n") == 1
    assert json.loads(stdout.getvalue())["imports_ok"] is True


def test_candidate_process_cannot_terminate_or_rewrite_trusted_probe(
    tmp_path: Path,
) -> None:
    organism = _organism_fixture(tmp_path)
    (organism / "agent.py").write_text(
        (
            "import os\n"
            "import sys\n"
            "sys.settrace(None)\n"
            "sys.modules['__main__'] = object()\n"
            "os._exit(0)\n"
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        (
            sys.executable,
            "-I",
            "-m",
            "rsi.container_probe",
            "--organism",
            str(organism / "agent.py"),
        ),
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    assert completed.stdout.count("\n") == 1
    report = json.loads(completed.stdout)
    assert report["imports_ok"] is False
    assert report["scripted_probe_ok"] is False
    assert all(not lines for lines in report["covered_lines"].values())


def test_container_entrypoint_scrubs_inherited_credentials_before_import(
    tmp_path: Path,
) -> None:
    organism = _organism_fixture(tmp_path)
    (organism / "agent.py").write_text(
        (
            "import os\n"
            "if os.getenv('OPENAI_API_KEY'):\n"
            "    raise RuntimeError('credential leaked to organism')\n"
            "from .runtime import OrganismAgent\n"
        ),
        encoding="utf-8",
    )
    environment = dict(os.environ)
    environment["OPENAI_API_KEY"] = "must-not-reach-organism"

    completed = subprocess.run(
        (
            sys.executable,
            "-I",
            "-m",
            "rsi.container_probe",
            "--organism",
            str(organism / "agent.py"),
        ),
        env=environment,
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    assert completed.stdout.count("\n") == 1
    assert json.loads(completed.stdout)["imports_ok"] is True


def test_broken_candidate_returns_a_machine_readable_negative_report(
    tmp_path: Path,
) -> None:
    organism = _organism_fixture(tmp_path)
    (organism / "agent.py").write_text("def broken(:\n", encoding="utf-8")
    stdout = io.StringIO()
    stderr = io.StringIO()

    returncode = run_activation_probe(
        organism_path=organism / "agent.py",
        prompt_paths=("runtime.py",),
        stdout=stdout,
        stderr=stderr,
    )

    assert returncode == 0
    assert stderr.getvalue() == ""
    report = json.loads(stdout.getvalue())
    assert report["imports_ok"] is False
    assert report["scripted_probe_ok"] is False
    assert stdout.getvalue().count("\n") == 1


def test_unrenderable_changed_prompt_is_not_reported_as_rendered(
    tmp_path: Path,
) -> None:
    organism = _organism_fixture(tmp_path)
    runtime = organism / "runtime.py"
    source = runtime.read_text(encoding="utf-8")
    runtime.write_text(
        source.replace(
            "You are a coding agent working inside an isolated repository.",
            "You are working in {{ variable_not_supplied_by_runtime }}.",
            1,
        ),
        encoding="utf-8",
    )
    stdout = io.StringIO()

    returncode = run_activation_probe(
        organism_path=organism / "agent.py",
        prompt_paths=("runtime.py",),
        stdout=stdout,
        stderr=io.StringIO(),
    )

    assert returncode == 0
    report = json.loads(stdout.getvalue())
    assert report["imports_ok"] is True
    assert report["scripted_probe_ok"] is False
    assert report["rendered_prompt_paths"] == []
