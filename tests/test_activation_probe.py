from __future__ import annotations

import json

import pytest

from rsi.activation_probe import ActivationOutputError, build_activation_report
from rsi.models import MutationProposal
from rsi.mutations import MutationPolicy, MutationValidator


def _build_report(
    mutation,
    raw_output: str,
    *,
    parent_executable_lines: dict[str, frozenset[int]] | None = None,
):
    return build_activation_report(
        mutation,
        raw_output,
        parent_executable_lines=parent_executable_lines or {},
    )


def _validated(diff: str):
    proposal = MutationProposal(
        parent_id=7,
        hypothesis="Exercise a different planning branch.",
        expected_behavior="The scripted action still reaches termination.",
        risks=("The new branch may not be reached.",),
        unified_diff=diff,
    )
    paths = frozenset({"agent.py", "prompts.py"})
    return MutationValidator(
        MutationPolicy(editable_paths=paths, prompt_paths=frozenset({"prompts.py"}))
    ).inspect(proposal, expected_parent_id=7)


def _probe_document(**updates: object) -> str:
    document: dict[str, object] = {
        "schema": 1,
        "imports_ok": True,
        "scripted_probe_ok": True,
        "executable_lines": {
            "agent.py": [1, 2, 4, 9],
            "prompts.py": [1, 2],
        },
        "covered_lines": {
            "agent.py": [],
            "prompts.py": [],
        },
        "rendered_prompt_paths": ["prompts.py"],
    }
    document.update(updates)
    return json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n"


def test_builder_classifies_added_executable_lines_as_uncovered_in_v1() -> None:
    mutation = _validated(
        """\
diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/agent.py
@@ -1,3 +1,4 @@
 VALUE = 1
-result = old_path()
+result = new_path()
+# This changed line is deliberately non-executable.
 keep = True
"""
    )

    report = _build_report(
        mutation,
        _probe_document(
            executable_lines={"agent.py": [2, 4, 9], "prompts.py": [1, 2]},
            covered_lines={"agent.py": [], "prompts.py": []},
        ),
    )

    assert report.executable_lines == {"agent.py": frozenset({2})}
    assert report.covered_lines == {"agent.py": frozenset()}
    assert report.rendered_prompt_paths == frozenset({"prompts.py"})


def test_builder_rejects_candidate_produced_coverage_claims() -> None:
    mutation = _validated(
        """\
diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/agent.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
"""
    )

    with pytest.raises(ActivationOutputError, match="coverage"):
        _build_report(
            mutation,
            _probe_document(
                executable_lines={"agent.py": [1], "prompts.py": [1, 2]},
                covered_lines={"agent.py": [1], "prompts.py": []},
            ),
        )


def test_builder_uses_only_trusted_host_approved_executable_lines() -> None:
    mutation = _validated(
        """\
diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/agent.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
"""
    )

    report = build_activation_report(
        mutation,
        _probe_document(
            executable_lines={"agent.py": [1], "prompts.py": [1, 2]},
            covered_lines={"agent.py": [], "prompts.py": []},
        ),
        parent_executable_lines={"agent.py": frozenset({1})},
        trusted_covered_lines={"agent.py": frozenset({1})},
    )

    assert report.executable_lines == {"agent.py": frozenset({1})}
    assert report.covered_lines == {"agent.py": frozenset({1})}


def test_builder_keeps_changed_python_path_with_no_executable_additions() -> None:
    mutation = _validated(
        """\
diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/agent.py
@@ -1 +1 @@
-# old explanation
+# clearer explanation
"""
    )

    report = _build_report(
        mutation,
        _probe_document(
            executable_lines={"agent.py": [2, 4, 9], "prompts.py": [1, 2]},
            covered_lines={"agent.py": [], "prompts.py": []},
        ),
    )

    assert report.executable_lines == {"agent.py": frozenset()}
    assert report.covered_lines == {"agent.py": frozenset()}


def test_builder_classifies_deleted_parent_executable_line_as_uncovered() -> None:
    mutation = _validated(
        """\
diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/agent.py
@@ -1,2 +1 @@
 VALUE = 1
-result = old_path()
"""
    )

    report = _build_report(
        mutation,
        _probe_document(
            executable_lines={"agent.py": [1], "prompts.py": [1, 2]},
            covered_lines={"agent.py": [], "prompts.py": []},
        ),
        parent_executable_lines={
            "agent.py": frozenset({1, 2}),
            "prompts.py": frozenset({1, 2}),
        },
    )

    assert report.executable_lines == {"agent.py": frozenset({2})}
    assert report.covered_lines == {"agent.py": frozenset()}


def test_builder_classifies_executable_to_comment_replacement_as_uncovered() -> None:
    mutation = _validated(
        """\
diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/agent.py
@@ -1 +1 @@
-result = old_path()
+# result intentionally disabled
"""
    )

    report = _build_report(
        mutation,
        _probe_document(
            executable_lines={"agent.py": [], "prompts.py": [1, 2]},
            covered_lines={"agent.py": [], "prompts.py": []},
        ),
        parent_executable_lines={
            "agent.py": frozenset({1}),
            "prompts.py": frozenset({1, 2}),
        },
    )

    assert report.executable_lines == {"agent.py": frozenset({1})}
    assert report.covered_lines == {"agent.py": frozenset()}


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "{}\n",
        _probe_document() + "{}\n",
        _probe_document(extra=True),
        (
            '{"schema":1,"schema":1,"imports_ok":true,"scripted_probe_ok":true,'
            '"executable_lines":{},"covered_lines":{},'
            '"rendered_prompt_paths":[]}\n'
        ),
    ],
)
def test_builder_rejects_noncanonical_or_ambiguous_probe_output(raw: str) -> None:
    mutation = _validated(
        """\
diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/agent.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
"""
    )

    with pytest.raises(ActivationOutputError):
        _build_report(mutation, raw)


def test_builder_rejects_coverage_not_classified_as_executable() -> None:
    mutation = _validated(
        """\
diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/agent.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
"""
    )
    raw = _probe_document(
        executable_lines={"agent.py": [1]},
        covered_lines={"agent.py": [1, 2]},
    )

    with pytest.raises(ActivationOutputError, match="subset"):
        _build_report(mutation, raw)


def test_builder_rejects_unsafe_source_paths_from_container() -> None:
    mutation = _validated(
        """\
diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/agent.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
"""
    )
    raw = _probe_document(
        executable_lines={"../agent.py": [1]},
        covered_lines={"../agent.py": [1]},
    )

    with pytest.raises(ActivationOutputError, match="path"):
        _build_report(mutation, raw)


@pytest.mark.parametrize(
    "alias",
    [
        "./agent.py",
        "package//agent.py",
        "package/./agent.py",
        "agent.py/",
    ],
)
def test_builder_rejects_noncanonical_source_path_aliases(alias: str) -> None:
    mutation = _validated(
        """\
diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/agent.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
"""
    )

    with pytest.raises(ActivationOutputError, match="canonical"):
        _build_report(
            mutation,
            _probe_document(
                executable_lines={alias: [1]},
                covered_lines={alias: []},
            ),
        )


def test_builder_rejects_duplicate_normalized_source_path_keys() -> None:
    mutation = _validated(
        """\
diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/agent.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
"""
    )
    raw = _probe_document(
        executable_lines={"agent.py": [1], "./agent.py": [1]},
        covered_lines={"agent.py": [], "./agent.py": []},
    )

    with pytest.raises(ActivationOutputError, match="canonical|duplicate"):
        _build_report(mutation, raw)
