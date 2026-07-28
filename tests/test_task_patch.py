from __future__ import annotations

from pathlib import Path

import pytest

from rsi.task_patch import TaskPatchError, apply_task_patch


def _baseline(tmp_path: Path) -> Path:
    baseline = tmp_path / "baseline"
    (baseline / "src").mkdir(parents=True)
    (baseline / "src" / "answer.py").write_text("VALUE = 1\n", encoding="utf-8")
    (baseline / "README.md").write_text("baseline\n", encoding="utf-8")
    return baseline


def test_applies_text_patch_to_fresh_copy_without_changing_source(tmp_path: Path) -> None:
    baseline = _baseline(tmp_path)
    destination = tmp_path / "patched"
    patch = (
        "diff --git a/src/answer.py b/src/answer.py\n"
        "--- a/src/answer.py\n"
        "+++ b/src/answer.py\n"
        "@@ -1 +1 @@\n"
        "-VALUE = 1\n"
        "+VALUE = 2\n"
    )

    apply_task_patch(baseline, patch, destination)

    assert (destination / "src" / "answer.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (baseline / "src" / "answer.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert not (destination / ".git").exists()


def test_applies_add_and_delete_edits(tmp_path: Path) -> None:
    baseline = _baseline(tmp_path)
    destination = tmp_path / "patched"
    patch = (
        "diff --git a/README.md b/README.md\n"
        "deleted file mode 100644\n"
        "--- a/README.md\n"
        "+++ /dev/null\n"
        "@@ -1 +0,0 @@\n"
        "-baseline\n"
        "diff --git a/new.txt b/new.txt\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/new.txt\n"
        "@@ -0,0 +1 @@\n"
        "+new\n"
    )

    apply_task_patch(baseline, patch, destination)

    assert not (destination / "README.md").exists()
    assert (destination / "new.txt").read_text(encoding="utf-8") == "new\n"
    assert (baseline / "README.md").read_text(encoding="utf-8") == "baseline\n"


def test_empty_patch_still_produces_independent_fresh_copy(tmp_path: Path) -> None:
    baseline = _baseline(tmp_path)
    destination = tmp_path / "patched"

    apply_task_patch(baseline, "", destination)
    (destination / "README.md").write_text("changed\n", encoding="utf-8")

    assert (baseline / "README.md").read_text(encoding="utf-8") == "baseline\n"


@pytest.mark.parametrize(
    "patch",
    [
        (
            "diff --git a/README.md b/../../escape.txt\n"
            "--- a/README.md\n"
            "+++ b/../../escape.txt\n"
            "@@ -1 +1 @@\n"
            "-baseline\n"
            "+escaped\n"
        ),
        (
            "diff --git a/README.md b//tmp/escape.txt\n"
            "--- a/README.md\n"
            "+++ b//tmp/escape.txt\n"
            "@@ -1 +1 @@\n"
            "-baseline\n"
            "+escaped\n"
        ),
    ],
)
def test_rejects_path_escape_without_creating_destination(
    tmp_path: Path,
    patch: str,
) -> None:
    baseline = _baseline(tmp_path)
    destination = tmp_path / "patched"

    with pytest.raises(TaskPatchError, match="path"):
        apply_task_patch(baseline, patch, destination)

    assert not destination.exists()
    assert not (tmp_path / "escape.txt").exists()


def test_rejects_symlink_in_source_tree(tmp_path: Path) -> None:
    baseline = _baseline(tmp_path)
    (baseline / "link").symlink_to(baseline / "README.md")

    with pytest.raises(TaskPatchError, match="symlink"):
        apply_task_patch(baseline, "", tmp_path / "patched")

    assert not (tmp_path / "patched").exists()


def test_rejects_destination_below_symlinked_parent(tmp_path: Path) -> None:
    baseline = _baseline(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    linked_parent = tmp_path / "linked-parent"
    linked_parent.symlink_to(outside, target_is_directory=True)

    with pytest.raises(TaskPatchError, match="destination parent"):
        apply_task_patch(baseline, "", linked_parent / "patched")

    assert list(outside.iterdir()) == []


@pytest.mark.parametrize(
    "metadata",
    [
        "GIT binary patch\n",
        "Binary files a/README.md and b/README.md differ\n",
        "old mode 100644\nnew mode 100755\n",
        "similarity index 100%\nrename from README.md\nrename to renamed.md\n",
        "dissimilarity index 100%\ncopy from README.md\ncopy to copied.md\n",
    ],
)
def test_rejects_binary_mode_rename_and_copy_metadata(
    tmp_path: Path,
    metadata: str,
) -> None:
    baseline = _baseline(tmp_path)
    patch = f"diff --git a/README.md b/README.md\n{metadata}"

    with pytest.raises(TaskPatchError, match="unsupported"):
        apply_task_patch(baseline, patch, tmp_path / "patched")

    assert not (tmp_path / "patched").exists()


def test_rejects_patch_larger_than_32_kib(tmp_path: Path) -> None:
    baseline = _baseline(tmp_path)

    with pytest.raises(TaskPatchError, match="32 KiB"):
        apply_task_patch(baseline, "+" * (32 * 1024 + 1), tmp_path / "patched")

    assert not (tmp_path / "patched").exists()


def test_failed_git_apply_is_atomic(tmp_path: Path) -> None:
    baseline = _baseline(tmp_path)
    destination = tmp_path / "patched"
    patch = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "-not-the-baseline\n"
        "+changed\n"
    )

    with pytest.raises(TaskPatchError, match="does not apply"):
        apply_task_patch(baseline, patch, destination)

    assert not destination.exists()
    assert (baseline / "README.md").read_text(encoding="utf-8") == "baseline\n"


@pytest.mark.parametrize(
    "patch",
    [
        (
            "protocol chatter\n"
            "diff --git a/README.md b/README.md\n"
            "--- a/README.md\n"
            "+++ b/README.md\n"
            "@@ -1 +1 @@\n"
            "-baseline\n"
            "+changed\n"
        ),
        (
            "diff --git a/README.md b/README.md\n"
            "--- a/README.md\n"
            "+++ b/README.md\n"
            "@@ -1 +1 @@\n"
            "-baseline\n"
            "+changed\n"
            "trailer ignored by git apply\n"
        ),
        (
            "diff --git a/README.md b/README.md\n"
            "unexpected metadata\n"
            "--- a/README.md\n"
            "+++ b/README.md\n"
            "@@ -1 +1 @@\n"
            "-baseline\n"
            "+changed\n"
        ),
        ("diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\nnot a hunk\n"),
        (
            "diff --git a/README.md b/README.md\n"
            "--- a/README.md\n"
            "+++ b/README.md\n"
            "@@ -1,2 +1 @@\n"
            "-baseline\n"
            "+changed\n"
        ),
        (
            "diff --git a/README.md b/README.md\n"
            "--- a/README.md\n"
            "+++ b/README.md\n"
            "@@ -1 +1 @@\n"
            "baseline\n"
        ),
        (
            "diff --git a/README.md b/README.md\n"
            "--- a/README.md\n"
            "+++ b/README.md\n"
            "@@ -1 +1 @@\n"
            "\\ No newline at end of file\n"
        ),
        (
            "diff --git a/README.md b/README.md\n"
            "--- a/README.md\n"
            "+++ b/README.md\n"
            "@@ -1 +1 @@\n"
            "-baseline\n"
            "+changed"
        ),
    ],
)
def test_rejects_every_unrecognized_or_incomplete_diff_line_atomically(
    tmp_path: Path,
    patch: str,
) -> None:
    baseline = _baseline(tmp_path)
    destination = tmp_path / "patched"

    with pytest.raises(TaskPatchError, match="patch"):
        apply_task_patch(baseline, patch, destination)

    assert not destination.exists()
    assert (baseline / "README.md").read_text(encoding="utf-8") == "baseline\n"


def test_accepts_exporter_no_newline_markers(tmp_path: Path) -> None:
    baseline = _baseline(tmp_path)
    (baseline / "README.md").write_text("baseline", encoding="utf-8")
    destination = tmp_path / "patched"
    patch = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "-baseline\n"
        "\\ No newline at end of file\n"
        "+changed\n"
        "\\ No newline at end of file\n"
    )

    apply_task_patch(baseline, patch, destination)

    assert (destination / "README.md").read_text(encoding="utf-8") == "changed"
