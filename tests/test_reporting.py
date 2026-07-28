import json
from decimal import Decimal
from pathlib import Path

from rsi.reporting import (
    CausalReplaySummary,
    EvaluationEvidence,
    EvaluationSummary,
    FailureSummary,
    LineageNode,
    ModelCallEvidence,
    MutationEvidence,
    ReportData,
    StaticReportRenderer,
    TransitionEvidence,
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
        mutations=(
            MutationEvidence(
                mutation_id=1,
                proposal={"parent_id": 1, "hypothesis": "Reduce repeated output."},
                selection={"organism_id": 1, "draw_index": 0},
                validation={"policy_version": "dgm-v1-constrained-knob-v1"},
            ),
        ),
        evaluation_evidence=(
            EvaluationEvidence(
                evaluation_id=1,
                organism_id=2,
                task_id="task-a",
                split="promotion",
                repetition=0,
                purpose="promotion",
                case_set="hidden",
                status="valid",
                artifact_digest="d" * 64,
                artifact_kind="evaluation-result",
                artifact_size_bytes=42,
                artifact_relative_path="evaluations/result.json",
            ),
        ),
        model_calls=(
            ModelCallEvidence(
                call_id=1,
                organism_id=2,
                phase="candidate",
                provider="openai",
                model="candidate-exact",
                input_tokens=100,
                cached_input_tokens=25,
                output_tokens=50,
                reserved_usd=Decimal("0.10"),
                actual_usd=Decimal("0.05"),
                status="settled",
                idempotency_key="evaluation:1:candidate",
                response_artifact_digest="e" * 64,
            ),
        ),
        transitions=(
            TransitionEvidence(
                category="evaluation",
                subject_id=1,
                from_value="running",
                to_value="valid",
                detail="evaluation completed",
            ),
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
    assert payload["mutations"][0]["proposal"]["parent_id"] == 1
    assert payload["evaluation_evidence"][0]["purpose"] == "promotion"
    assert payload["model_calls"][0]["input_tokens"] == 100
    assert payload["transitions"][0]["to_value"] == "valid"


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
        "model-call",
        "transition evidence",
        "dgm-v1-constrained-knob-v1",
        "evaluations/result.json",
        "evaluation:1:candidate",
        "running → valid",
        "Reproducibility",
        "Reduce repeated output",
    ):
        assert evidence in markdown
        assert evidence in html
    assert "<script src=" not in html
    assert "<link " not in html
