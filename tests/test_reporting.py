import json
from decimal import Decimal
from pathlib import Path

from rsi.reporting import (
    CausalReplaySummary,
    EvaluationSummary,
    FailureSummary,
    LineageNode,
    ReportData,
    StaticReportRenderer,
)


def sample_report() -> ReportData:
    return ReportData(
        experiment_id=3,
        manifest_hash="a" * 64,
        manifest={"seed": 7, "candidate_model": "candidate-exact"},
        lineage=(
            LineageNode(
                organism_id=1,
                parent_id=None,
                source_hash="b" * 64,
                state="archived",
                mutation_hypothesis="Original baseline",
            ),
            LineageNode(
                organism_id=2,
                parent_id=1,
                source_hash="c" * 64,
                state="promoted",
                mutation_hypothesis="Reduce repeated output.",
            ),
        ),
        evaluations=(
            EvaluationSummary(
                organism_id=2,
                split="promotion",
                task_passes={"task-a": True, "task-b": False},
                regressions=("task-b",),
                usd_cost=Decimal("1.25"),
                wall_seconds=12.5,
                invalid_runs=0,
            ),
        ),
        promotion_reasons=("gained task-a with none lost",),
        failures=(
            FailureSummary(
                phase="validation",
                code="forbidden_path",
                detail="attempted evaluator edit",
            ),
        ),
        causal_replays=(
            CausalReplaySummary(
                child_id=2,
                task_id="task-a",
                reproduced=True,
            ),
        ),
        reproducibility_commands=(
            "rsi inspect --experiment 3",
            "rsi report --experiment 3",
        ),
    )


def test_static_report_renders_deterministic_json_markdown_and_html(
    tmp_path: Path,
) -> None:
    renderer = StaticReportRenderer()

    first = renderer.render(sample_report(), tmp_path)
    second = renderer.render(sample_report(), tmp_path)

    assert first == second
    assert {path.suffix for path in first} == {".json", ".md", ".html"}
    payload = json.loads((tmp_path / "experiment-3.json").read_text())
    assert payload["manifest_hash"] == "a" * 64
    assert payload["lineage"][1]["parent_id"] == 1


def test_reports_contain_required_evidence_and_no_external_assets(tmp_path: Path) -> None:
    StaticReportRenderer().render(sample_report(), tmp_path)

    markdown = (tmp_path / "experiment-3.md").read_text()
    html = (tmp_path / "experiment-3.html").read_text()

    for evidence in (
        "Frozen manifest",
        "Lineage",
        "Regressions",
        "Costs",
        "Failures",
        "Promotion",
        "Causal replay",
        "Reproducibility",
        "Reduce repeated output",
    ):
        assert evidence in markdown
        assert evidence in html
    assert "<script src=" not in html
    assert "<link " not in html
