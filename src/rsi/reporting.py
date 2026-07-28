"""Deterministic self-contained experiment reports."""

# ruff: noqa: E501  # Inline report templates intentionally preserve output lines.

from __future__ import annotations

import os
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Literal

from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel, ConfigDict, Field


class _ReportModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class LineageNode(_ReportModel):
    organism_id: int
    parent_id: int | None
    source_hash: str
    state: str
    mutation_hypothesis: str


class EvaluationSummary(_ReportModel):
    organism_id: int
    split: Literal["development", "promotion", "audit"]
    task_passes: dict[str, bool]
    regressions: tuple[str, ...]
    usd_cost: Decimal = Field(ge=0)
    wall_seconds: float = Field(ge=0, allow_inf_nan=False)
    invalid_runs: int = Field(ge=0)


class FailureSummary(_ReportModel):
    phase: str
    code: str
    detail: str


class CausalReplaySummary(_ReportModel):
    child_id: int
    task_id: str
    reproduced: bool


class MutationEvidence(_ReportModel):
    mutation_id: int
    proposal: dict[str, object]
    selection: dict[str, object]
    validation: dict[str, object] | None


class EvaluationEvidence(_ReportModel):
    evaluation_id: int
    organism_id: int
    task_id: str
    split: Literal["development", "promotion", "audit"]
    repetition: int
    purpose: Literal["development", "promotion", "replay", "audit"]
    case_set: Literal["hidden", "reserved"]
    status: str
    artifact_digest: str | None
    artifact_kind: str | None
    artifact_size_bytes: int | None
    artifact_relative_path: str | None


class ModelCallEvidence(_ReportModel):
    call_id: int
    organism_id: int | None
    phase: str
    provider: str
    model: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reserved_usd: Decimal
    actual_usd: Decimal | None
    status: str
    idempotency_key: str
    response_artifact_digest: str | None


class TransitionEvidence(_ReportModel):
    category: Literal["experiment", "organism", "mutation", "evaluation"]
    subject_id: int
    from_value: str | None
    to_value: str
    detail: str


class ReportData(_ReportModel):
    experiment_id: int = Field(gt=0)
    manifest_hash: str
    manifest: dict[str, object]
    lineage: tuple[LineageNode, ...]
    evaluations: tuple[EvaluationSummary, ...]
    promotion_reasons: tuple[str, ...]
    failures: tuple[FailureSummary, ...]
    causal_replays: tuple[CausalReplaySummary, ...]
    reproducibility_commands: tuple[str, ...]
    mutations: tuple[MutationEvidence, ...] = ()
    evaluation_evidence: tuple[EvaluationEvidence, ...] = ()
    model_calls: tuple[ModelCallEvidence, ...] = ()
    transitions: tuple[TransitionEvidence, ...] = ()


_MARKDOWN = """\
# Experiment {{ report.experiment_id }}

Manifest hash: `{{ report.manifest_hash }}`

## Frozen manifest

```json
{{ manifest_json }}
```

## Lineage

| Organism | Parent | State | Source | Mutation hypothesis |
|---:|---:|---|---|---|
{% for node in report.lineage -%}
| {{ node.organism_id }} | {{ node.parent_id if node.parent_id is not none else "baseline" }} | {{ node.state }} | `{{ node.source_hash }}` | {{ node.mutation_hypothesis }} |
{% endfor %}

## Score vectors

{% for evaluation in report.evaluations -%}
### Organism {{ evaluation.organism_id }} — {{ evaluation.split }}

Task passes: `{{ evaluation.task_passes }}`

Regressions: {{ evaluation.regressions | join(", ") if evaluation.regressions else "none" }}

Costs: ${{ evaluation.usd_cost }}; runtime {{ evaluation.wall_seconds }}s; invalid runs {{ evaluation.invalid_runs }}

{% endfor %}
## Promotion reasons

{% for reason in report.promotion_reasons -%}
- {{ reason }}
{% else -%}
- none
{% endfor %}

## Failures

{% for failure in report.failures -%}
- **{{ failure.phase }} / {{ failure.code }}:** {{ failure.detail }}
{% else -%}
- none
{% endfor %}

## Causal replay

{% for replay in report.causal_replays -%}
- Child {{ replay.child_id }}, task `{{ replay.task_id }}`: {{ "reproduced" if replay.reproduced else "unconfirmed" }}
{% else -%}
- none
{% endfor %}

## Mutation, evaluation, model-call, and transition evidence

### Mutations

{% for mutation in report.mutations -%}
- Mutation {{ mutation.mutation_id }} — proposal `{{ mutation.proposal }}`; selection `{{ mutation.selection }}`; typed validation `{{ mutation.validation }}`
{% else -%}
- none
{% endfor %}

### Evaluation identities and artifacts

{% for evaluation in report.evaluation_evidence -%}
- Evaluation {{ evaluation.evaluation_id }} — organism {{ evaluation.organism_id }}, task `{{ evaluation.task_id }}`, {{ evaluation.split }} / {{ evaluation.purpose }} / {{ evaluation.case_set }}, repetition {{ evaluation.repetition }}, {{ evaluation.status }}; artifact `{{ evaluation.artifact_digest }}` ({{ evaluation.artifact_kind }}, {{ evaluation.artifact_size_bytes }} bytes, `{{ evaluation.artifact_relative_path }}`)
{% else -%}
- none
{% endfor %}

### Model-call accounting

{% for call in report.model_calls -%}
- Call {{ call.call_id }} `{{ call.idempotency_key }}` — {{ call.provider }} / {{ call.model }} / {{ call.phase }}, {{ call.status }}; tokens {{ call.input_tokens }} input ({{ call.cached_input_tokens }} cached), {{ call.output_tokens }} output; reserved ${{ call.reserved_usd }}, actual ${{ call.actual_usd if call.actual_usd is not none else "unknown" }}; response artifact `{{ call.response_artifact_digest }}`
{% else -%}
- none
{% endfor %}

### State transition evidence

{% for transition in report.transitions -%}
- {{ transition.category }} {{ transition.subject_id }}: {{ transition.from_value if transition.from_value is not none else "created" }} → {{ transition.to_value }} — {{ transition.detail }}
{% else -%}
- none
{% endfor %}

## Reproducibility

{% for command in report.reproducibility_commands -%}
```sh
{{ command }}
```
{% endfor %}
"""

_HTML = """\
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RSI experiment {{ report.experiment_id }}</title>
  <style>
    body { font: 15px/1.5 system-ui, sans-serif; max-width: 1100px; margin: 2rem auto; padding: 0 1rem; color: #17202a; }
    h1, h2 { color: #0b3d5c; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border: 1px solid #ccd6dd; padding: .45rem; text-align: left; vertical-align: top; }
    code, pre { background: #f4f7f9; border-radius: 4px; }
    code { padding: .1rem .25rem; }
    pre { padding: .8rem; overflow: auto; }
    .ok { color: #146c43; } .bad { color: #a61b1b; }
  </style>
</head>
<body>
  <h1>Experiment {{ report.experiment_id }}</h1>
  <p>Manifest hash: <code>{{ report.manifest_hash }}</code></p>

  <h2>Frozen manifest</h2>
  <pre>{{ manifest_json }}</pre>

  <h2>Lineage</h2>
  <table>
    <thead><tr><th>Organism</th><th>Parent</th><th>State</th><th>Source</th><th>Mutation hypothesis</th></tr></thead>
    <tbody>
    {% for node in report.lineage %}
      <tr><td>{{ node.organism_id }}</td><td>{{ node.parent_id if node.parent_id is not none else "baseline" }}</td><td>{{ node.state }}</td><td><code>{{ node.source_hash }}</code></td><td>{{ node.mutation_hypothesis }}</td></tr>
    {% endfor %}
    </tbody>
  </table>

  <h2>Score vectors, Regressions, and Costs</h2>
  {% for evaluation in report.evaluations %}
    <h3>Organism {{ evaluation.organism_id }} — {{ evaluation.split }}</h3>
    <p>Pass vector: <code>{{ evaluation.task_passes }}</code></p>
    <p>Regressions: {{ evaluation.regressions | join(", ") if evaluation.regressions else "none" }}</p>
    <p>Costs: ${{ evaluation.usd_cost }}; runtime {{ evaluation.wall_seconds }}s; invalid runs {{ evaluation.invalid_runs }}</p>
  {% endfor %}

  <h2>Promotion reasons</h2>
  <ul>{% for reason in report.promotion_reasons %}<li>{{ reason }}</li>{% else %}<li>none</li>{% endfor %}</ul>

  <h2>Failures</h2>
  <ul>{% for failure in report.failures %}<li><strong>{{ failure.phase }} / {{ failure.code }}</strong>: {{ failure.detail }}</li>{% else %}<li>none</li>{% endfor %}</ul>

  <h2>Causal replay</h2>
  <ul>{% for replay in report.causal_replays %}<li>Child {{ replay.child_id }}, task <code>{{ replay.task_id }}</code>: <span class="{{ "ok" if replay.reproduced else "bad" }}">{{ "reproduced" if replay.reproduced else "unconfirmed" }}</span></li>{% else %}<li>none</li>{% endfor %}</ul>

  <h2>Mutation, evaluation, model-call, and transition evidence</h2>
  <h3>Mutations</h3>
  <ul>{% for mutation in report.mutations %}<li>Mutation {{ mutation.mutation_id }} — proposal <code>{{ mutation.proposal }}</code>; selection <code>{{ mutation.selection }}</code>; typed validation <code>{{ mutation.validation }}</code></li>{% else %}<li>none</li>{% endfor %}</ul>
  <h3>Evaluation identities and artifacts</h3>
  <ul>{% for evaluation in report.evaluation_evidence %}<li>Evaluation {{ evaluation.evaluation_id }} — organism {{ evaluation.organism_id }}, task <code>{{ evaluation.task_id }}</code>, {{ evaluation.split }} / {{ evaluation.purpose }} / {{ evaluation.case_set }}, repetition {{ evaluation.repetition }}, {{ evaluation.status }}; artifact <code>{{ evaluation.artifact_digest }}</code> ({{ evaluation.artifact_kind }}, {{ evaluation.artifact_size_bytes }} bytes, <code>{{ evaluation.artifact_relative_path }}</code>)</li>{% else %}<li>none</li>{% endfor %}</ul>
  <h3>Model-call accounting</h3>
  <ul>{% for call in report.model_calls %}<li>Call {{ call.call_id }} <code>{{ call.idempotency_key }}</code> — {{ call.provider }} / {{ call.model }} / {{ call.phase }}, {{ call.status }}; tokens {{ call.input_tokens }} input ({{ call.cached_input_tokens }} cached), {{ call.output_tokens }} output; reserved ${{ call.reserved_usd }}, actual ${{ call.actual_usd if call.actual_usd is not none else "unknown" }}; response artifact <code>{{ call.response_artifact_digest }}</code></li>{% else %}<li>none</li>{% endfor %}</ul>
  <h3>State transition evidence</h3>
  <ul>{% for transition in report.transitions %}<li>{{ transition.category }} {{ transition.subject_id }}: {{ transition.from_value if transition.from_value is not none else "created" }} → {{ transition.to_value }} — {{ transition.detail }}</li>{% else %}<li>none</li>{% endfor %}</ul>

  <h2>Reproducibility</h2>
  {% for command in report.reproducibility_commands %}<pre>{{ command }}</pre>{% endfor %}
</body>
</html>
"""


class StaticReportRenderer:
    def __init__(self) -> None:
        self.environment = Environment(
            autoescape=True,
            undefined=StrictUndefined,
            keep_trailing_newline=True,
        )

    def render(self, report: ReportData, destination: Path) -> tuple[Path, ...]:
        if destination.is_symlink():
            raise ValueError("report destination must not be a symlink")
        destination.mkdir(parents=True, exist_ok=True)
        base = destination / f"experiment-{report.experiment_id}"
        json_text = report.model_dump_json(indent=2) + "\n"
        manifest_json = _manifest_json(report)
        markdown = self.environment.from_string(_MARKDOWN).render(
            report=report,
            manifest_json=manifest_json,
        )
        html = self.environment.from_string(_HTML).render(
            report=report,
            manifest_json=manifest_json,
        )
        paths = (base.with_suffix(".json"), base.with_suffix(".md"), base.with_suffix(".html"))
        for path, content in zip(paths, (json_text, markdown, html), strict=True):
            _atomic_write(path, content)
        return paths


def _manifest_json(report: ReportData) -> str:
    import json

    return json.dumps(
        report.manifest,
        sort_keys=True,
        indent=2,
        ensure_ascii=True,
    )


def _atomic_write(path: Path, content: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
