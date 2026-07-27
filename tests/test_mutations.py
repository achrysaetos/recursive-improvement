from pathlib import Path

import pytest

from rsi.models import MutationProposal
from rsi.mutations import (
    ActivationReport,
    MutationPolicy,
    MutationRejected,
    MutationValidator,
)


def proposal(diff: str, *, parent_id: int = 7) -> MutationProposal:
    return MutationProposal(
        parent_id=parent_id,
        hypothesis="Shorter observations reduce distraction.",
        expected_behavior="The agent reaches a fix with fewer tokens.",
        risks=("Important error context could be truncated.",),
        unified_diff=diff,
    )


def policy() -> MutationPolicy:
    return MutationPolicy(
        editable_paths=frozenset({"agent.py", "prompt.j2"}),
        prompt_paths=frozenset({"prompt.j2"}),
    )


VALID_DIFF = """\
diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/agent.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
"""


@pytest.mark.parametrize(
    ("diff", "code"),
    [
        (
            """\
diff --git a/agent.py b/../../controller.py
--- a/agent.py
+++ b/../../controller.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
""",
            "unsafe_path",
        ),
        (
            """\
diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/contracts.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
""",
            "header_mismatch",
        ),
        (
            """\
diff --git a/pyproject.toml b/pyproject.toml
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -1 +1 @@
-dependencies = []
+dependencies = ["evil"]
""",
            "dependency_edit",
        ),
        (
            """\
diff --git a/agent.py b/agent.py
GIT binary patch
literal 1
AcmZQz
""",
            "binary_patch",
        ),
        (
            """\
diff --git a/agent.py b/agent.py
new file mode 120000
--- /dev/null
+++ b/agent.py
@@ -0,0 +1 @@
+/etc/passwd
""",
            "symlink_patch",
        ),
    ],
)
def test_mutation_inspection_rejects_unsafe_patch_shapes(diff: str, code: str) -> None:
    with pytest.raises(MutationRejected) as caught:
        MutationValidator(policy()).inspect(proposal(diff), expected_parent_id=7)

    assert caught.value.code == code


def test_mutation_requires_the_selected_parent() -> None:
    with pytest.raises(MutationRejected) as caught:
        MutationValidator(policy()).inspect(proposal(VALID_DIFF), expected_parent_id=8)

    assert caught.value.code == "parent_mismatch"


def test_validated_patch_applies_only_to_disposable_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "child"
    workspace.mkdir()
    source = workspace / "agent.py"
    source.write_text("VALUE = 1\n")
    validator = MutationValidator(policy())

    validated = validator.inspect(proposal(VALID_DIFF), expected_parent_id=7)
    validator.apply(validated, workspace)

    assert source.read_text() == "VALUE = 2\n"
    assert validated.changed_paths == ("agent.py",)
    assert len(validated.diff_sha256) == 64


def test_activation_requires_rendered_prompts_and_covered_executable_lines() -> None:
    combined = """\
diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/agent.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
diff --git a/prompt.j2 b/prompt.j2
--- a/prompt.j2
+++ b/prompt.j2
@@ -1 +1 @@
-Old {{ task }}
+New {{ task }}
"""
    validator = MutationValidator(policy())
    validated = validator.inspect(proposal(combined), expected_parent_id=7)
    incomplete = ActivationReport(
        imports_ok=True,
        scripted_probe_ok=True,
        executable_lines={"agent.py": frozenset({1})},
        covered_lines={"agent.py": frozenset()},
        rendered_prompt_paths=frozenset(),
    )

    with pytest.raises(MutationRejected) as caught:
        validator.require_activation(validated, incomplete)

    assert caught.value.code == "uncovered_change"

    complete = incomplete.model_copy(
        update={
            "covered_lines": {"agent.py": frozenset({1})},
            "rendered_prompt_paths": frozenset({"prompt.j2"}),
        }
    )
    validator.require_activation(validated, complete)


def test_patch_file_limit_counts_unique_paths() -> None:
    editable = frozenset(f"file_{index}.py" for index in range(6))
    sections = []
    for path in sorted(editable):
        sections.append(
            f"""\
diff --git a/{path} b/{path}
--- a/{path}
+++ b/{path}
@@ -1 +1 @@
-OLD = 1
+NEW = 1
"""
        )
    validator = MutationValidator(MutationPolicy(editable_paths=editable, max_files=5))

    with pytest.raises(MutationRejected) as caught:
        validator.inspect(proposal("".join(sections)), expected_parent_id=7)

    assert caught.value.code == "too_many_files"
