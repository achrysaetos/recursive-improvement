# Task 4 Report: Complete Operator Lifecycle

## Status

Complete on `codex/dgm-v1`. No API calls or live Docker operations were made.

## RED / GREEN

### Application lifecycle

RED:

- `tests/test_application.py` initially failed collection with
  `ModuleNotFoundError: No module named 'rsi.application'`.
- After the minimal application/database/controller implementation, lifecycle
  fixtures exposed invalid fake mutation evidence; the fixture was corrected
  to the existing frozen mutation schema.
- Reporting assertions then failed because inspection had no structured
  `proposal` field and audit regressions incorrectly used the candidate's
  development-lineage parent.

GREEN:

- The real temporary SQLite database, `EvolutionController`, deterministic
  source repository, and deterministic runtime prove baseline, evolve, resume,
  automatic close, audit idempotency, and evidence isolation.
- Focused application/controller/database run: 52 passed during the lifecycle
  cycle.

### CLI execution

RED:

- `tests/test_cli.py` failed collection because `create_cli` did not exist.

GREEN:

- Injected application factories execute all four paid commands without
  constructing Docker or Codex.
- Tests prove doctor-before-key ordering, environment-only key retrieval,
  required budgets, exact frozen budgets through existing preflights,
  secret-free output, lifecycle status output, and exit code 3 for sanitized
  execution failures.

### Static evidence

RED:

- Human-readable report tests failed because Markdown/HTML only counted the new
  evidence records.

GREEN:

- JSON, Markdown, and HTML now render structured mutation, typed validation,
  evaluation artifact, model-call accounting, and transition evidence.

## Durable identities and invariants

- Baseline creates or reuses the frozen experiment first.
- A baseline organism is persisted in `proposed` state with
  `archive_member=0`, `parent_eligible=0`, and no development aggregate.
- All eight development evaluation identities are created before the first
  runtime evaluation call.
- Only a complete eight-task aggregate atomically moves the baseline through
  its recorded validation/screen/archive transitions and enables it.
- Existing valid evaluations are reused. Pending/interrupted/budget-exhausted
  identities resume safely. Ambiguous `running` identities retain the existing
  fail-closed invalidation and are never executed twice.
- Evolve begins at the next contiguous frozen iteration and runs serially.
  Nonterminal interruption stops the requested range.
- Resume addresses exactly the single outstanding iteration and preserves the
  original mutation/proposal identity.
- The experiment closes only when the exact contiguous frozen range exists and
  every mutation is terminal. `Database.close_experiment` makes the close
  transition idempotent.
- Audit requires the persisted closed experiment, the sole parentless original
  baseline, and a promoted candidate in that experiment.
- Audit precreates exactly eight identities: baseline first and candidate
  second, four tasks each, one repetition, `audit/audit/hidden`.
- Audit writes only evaluation/artifact/transition evidence and changes no
  organism state, archive membership, parent eligibility, mutation, selection,
  promotion, or replay data.
- Production development prompts continue to read only
  `development/development/hidden` records and development aggregates.

## CLI flows

- `baseline`: spec/corpus preflight, doctor, credential read, lazy production
  composition, durable baseline execution, experiment status output.
- `evolve`: database/frozen-budget/corpus/outstanding-range preflight, doctor,
  credential read, serial application execution, one status line per returned
  mutation.
- `resume`: exact frozen budget and sole-outstanding preflight, doctor,
  credential read, idempotent continuation, mutation status output.
- `audit`: closed experiment/promoted candidate/exact frozen budget preflight,
  doctor, credential read, isolated audit execution and completion output.
- Runtime exception text is not emitted; output contains only command and
  exception type, preventing a secret-bearing upstream message from leaking.
- Persisted non-`applied` evolution results are printed for diagnosis and then
  return exit code 3 rather than falsely signaling command success.
- `production_application` composes `Database`,
  `FilesystemArtifactStore`, `LocalDockerExecutor`,
  `OrganismSourceRepository`, `CodexImprover`/`BudgetedImprover`, and
  `ProductionEvolutionRuntime` from `RuntimePaths` and the frozen context.

## Inspection and report semantics

- Inspection mutation rows now decode canonical proposal, selection, and typed
  validation JSON.
- Evaluation inspection joins artifact digest to kind, size, and relative path,
  and includes split, purpose, and case set.
- Model-call rows and all experiment/organism/mutation/evaluation transitions
  remain credential-free and are included in reports.
- Report score summaries aggregate complete evaluation identity groups by
  `(organism, split, purpose, case_set)`.
- Development compares with the same development peer, promotion and reserved
  replay compare with the same lineage peer and exact purpose/case set, and
  terminal audit compares the candidate to the sole original baseline.
- Development task IDs are never used to infer promotion or audit regressions.

## Files

Created:

- `src/rsi/application.py`
- `tests/test_application.py`
- `tests/test_operator.py`

Modified:

- `src/rsi/database.py`
- `src/rsi/evolution.py`
- `src/rsi/cli.py`
- `src/rsi/operator.py`
- `src/rsi/reporting.py`
- `tests/test_cli.py`
- `tests/test_reporting.py`

No schema migration was added.

## Verification

- Exact Task 4 suite after review fixes: 73 passed.
- Full repository collection before the final review regressions: 516 passed
  across five bounded groups
  (98 + 56 + 168 + 94 + 100).
- The two added review regressions and all affected Task 4 suites passed after
  the fixes.
- Ruff lint: passed.
- Ruff format check: passed.
- Strict mypy: 44 source files passed.
- `git diff --check`: passed.

The existing Unix-domain socket gateway tests require unsandboxed binding under
`/private/tmp`; their bounded group passed 56/56 with that permission.

## Design decisions

- Kept selection and promotion exclusively in `EvolutionController`.
- Added only three database lifecycle helpers for the original baseline rather
  than a migration or parallel state machine.
- Reused the controller's existing evaluation plan/execution code for baseline
  and audit, preserving identity and ambiguous-call behavior.
- Closed experiments reject baseline replay, while completed eight-row audits
  bypass the remaining-budget gate because they perform no new paid work.
- Kept CLI production imports lazy so no-spend injected tests cannot
  accidentally initialize paid or container execution.
- Preserved `ProposalRequest` as durable identity only; credentials never enter
  requests, contexts, persisted rows, artifacts, reports, or command output.

## Concerns

- Production execution still depends on operator-provisioned pinned images, the
  dedicated `rsi-egress` network, OrbStack, verified full corpus, and the pinned
  Codex SDK. This task intentionally did not exercise those live dependencies.
- Human-readable reports can be large for long experiments because they now
  include complete evidence rows. V1 is serial and bounded, so no pagination or
  report compaction was added.
