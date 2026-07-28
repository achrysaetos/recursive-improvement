# Clean DGM v1 MVP Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the existing Clean DGM v1 pipeline execute its complete baseline, evolution, resume, audit, and report lifecycle with hard pre-call spend reservations and no-spend deterministic acceptance coverage.

**Architecture:** Keep `EvolutionController` as the policy/state machine. Add narrow adapters for budgeted Codex proposals, disposable solve/score evaluation, and command-level lifecycle composition. Reuse the existing Docker, gateway, corpus, snapshot, evaluator, SQLite, selector, promotion, and report implementations.

**Tech Stack:** Python 3.12, Pydantic, sqlite3, openai-codex 0.144.4, OpenAI Python SDK, Docker/OrbStack, pytest, Ruff, mypy.

## Global Constraints

- V1 remains local, serial, arm64-native, and single-user.
- Do not make a real OpenAI call during implementation or automated verification.
- `OPENAI_API_KEY` is read only by the trusted process and is never persisted.
- Every model call is conservatively reserved in SQLite before it can begin.
- The project root, runtime root, `.git`, Docker socket, private corpus oracles, database, and artifact archive are never mounted into candidate containers.
- Hidden/audit evidence never enters mutation prompts, parent selection, or promotion.
- Preserve exact model IDs, reasoning settings, image digests, pricing, corpus digests, and `--max-usd` from the frozen manifest.
- Candidate code never executes on the host.
- Use one candidate at a time and one coherent mutation per iteration.
- Treat missing usage, malformed output, timeout, cleanup failure, and ambiguous interruption as fail-closed.
- Follow strict TDD: observe each new test fail for the intended missing behavior before implementing it.

---

### Task 1: Hard-budget the Codex meta-improver

**Files:**
- Create: `src/rsi/meta_improver.py`
- Create: `tests/test_meta_improver.py`
- Modify: `src/rsi/codex_improver.py`
- Modify: `src/rsi/sqlite_budget.py`
- Modify: `src/rsi/models.py`
- Modify: `tests/test_codex_improver.py`
- Modify: `tests/test_sqlite_budget.py`
- Modify: `tests/test_models.py`

**Interfaces:**
- Consumes: `SqliteBudgetLedger`, `CodexImprover`, `ExperimentSpec`, `TokenUsage`.
- Produces: `BudgetedImprover.propose(call_id: str, parent_id: int, parent_export: Path, development_results: dict[str, object], lineage_summary: list[dict[str, object]]) -> MutationProposal`.
- Produces: `CodexRunRequest.rollout_token_limit: int`.
- Produces: `ExperimentSpec.meta_rollout_tokens: PositiveInt`.

- [ ] **Step 1: Write failing Codex configuration tests**

Add tests proving that a positive frozen `meta_rollout_tokens` and
`CodexRunRequest.rollout_token_limit` are required, that highest-precedence SDK
overrides enable `features.rollout_budget` with the exact limit and weights
`1.0`, and that the SDK request carries no persisted API-key configuration.
Add an offline acceptance probe for the exact pinned Codex binary/config
combination. A failed or unavailable probe keeps paid composition disabled.

- [ ] **Step 2: Run the focused tests and observe RED**

Run:

```sh
.venv/bin/pytest tests/test_codex_improver.py -q
```

Expected: failure because `CodexRunRequest` and `render_codex_config` do not yet
support a rollout limit.

- [ ] **Step 3: Implement the minimal Codex rollout limit**

Add `rollout_token_limit` to `CodexRunRequest` and `CodexImprover.propose`.
Pass highest-precedence overrides equivalent to:

```toml
features.rollout_budget.enabled=true
features.rollout_budget.limit_tokens=<exact positive integer>
features.rollout_budget.prefill_token_weight=1.0
features.rollout_budget.sampling_token_weight=1.0
```

Keep the pinned SDK, ephemeral home, deny-all approvals, credential scrubbing,
and structured-output validation unchanged.

- [ ] **Step 4: Write failing budget lifecycle tests**

Test these real state transitions against a temporary `Database` and
`SqliteBudgetLedger`:

- reservation occurs before the backend is called;
- the reservation uses the frozen meta model and the rollout limit for both
  maximum input and output tokens;
- terminal usage settles the call;
- two callers cannot claim the same reserved call;
- backend error or missing usage marks the call uncertain;
- an uncertain call ID is never invoked again; and
- a reservation that would exceed `max_usd` raises `SpendLimitReached` without
  invoking the backend.

- [ ] **Step 5: Implement `BudgetedImprover` and verify GREEN**

Use a stable caller-supplied call ID. Recover stale inflight rows on
construction, reserve, atomically claim inflight, invoke Codex, settle exact
usage directly from inflight, and
mark uncertain on every ambiguous exception. Translate `BudgetExhausted` to
`SpendLimitReached`.

Run:

```sh
.venv/bin/pytest tests/test_codex_improver.py tests/test_meta_improver.py tests/test_sqlite_budget.py tests/test_models.py -q
```

- [ ] **Step 6: Commit**

```sh
git add src/rsi/codex_improver.py src/rsi/meta_improver.py src/rsi/sqlite_budget.py src/rsi/models.py tests/test_codex_improver.py tests/test_meta_improver.py tests/test_sqlite_budget.py tests/test_models.py
git commit -m "feat: hard-budget meta improvement turns"
```

### Task 2: Permit one constrained executable organism knob

**Files:**
- Create: `src/rsi/knob_mutation.py`
- Create: `tests/test_knob_mutation.py`
- Modify: `src/rsi/container_probe.py`
- Modify: `src/rsi/activation_probe.py`
- Modify: `src/rsi/source_repository.py`
- Modify: `src/rsi/evolution.py`
- Modify: `src/rsi/database.py`
- Modify: `tests/test_container_probe.py`
- Modify: `tests/test_activation_probe.py`
- Modify: `tests/test_source_repository.py`
- Modify: `docs/threat-model.md`

**Interfaces:**
- Consumes: the existing one-line activation probe schema and `ValidatedMutation`.
- Produces: trusted AST evidence for the sole editable
  `runtime.py::OrganismConfig.max_output_chars` default.
- Produces: persisted `validation_json` for every prepared child.
- Preserves: rejection of all other changed executable lines.

- [ ] **Step 1: Write failing constrained-knob tests**

Test the accepted integer transitions among `{2000, 5000, 10000, 20000}`.
Reject booleans, values outside the set, another default, any second AST
change, another file, imports/control flow, and a malformed source tree. Test
the fixed semantic probe below/above the chosen limit.

- [ ] **Step 2: Run focused tests and observe RED**

Run:

```sh
.venv/bin/pytest tests/test_container_probe.py tests/test_activation_probe.py tests/test_source_repository.py -q
```

Expected: failure because all executable changes are currently rejected.

- [ ] **Step 3: Implement the trusted structural exception**

Parse parent and child on the trusted host without importing them. Require AST
identity after normalizing exactly the integer default at
`OrganismConfig.max_output_chars`; accept only the discrete values. Feed only
the corresponding trusted changed line into activation. Keep all
candidate-reported `covered_lines` empty and rejected if non-empty.

- [ ] **Step 4: Add semantic and durable validation evidence**

Have the immutable child verify exact truncation/head/tail/elision behavior for
short and long output. Persist canonical `validation_json` with policy version,
changed paths, diff SHA-256, optional old/new knob value, semantic result, and
solve-image digest before development evaluation. Preserve the existing
import/script/render checks and document the deliberately narrow surface.

- [ ] **Step 5: Verify GREEN and commit**

```sh
.venv/bin/pytest tests/test_knob_mutation.py tests/test_container_probe.py tests/test_activation_probe.py tests/test_source_repository.py tests/test_evolution.py tests/test_database.py -q
git add src/rsi/knob_mutation.py src/rsi/container_probe.py src/rsi/activation_probe.py src/rsi/source_repository.py src/rsi/evolution.py src/rsi/database.py tests/test_knob_mutation.py tests/test_container_probe.py tests/test_activation_probe.py tests/test_source_repository.py tests/test_evolution.py tests/test_database.py docs/threat-model.md
git commit -m "feat: permit one constrained organism knob"
```

### Task 3: Compose solve, patch, score, and artifacts

**Files:**
- Create: `src/rsi/task_patch.py`
- Create: `src/rsi/production_runtime.py`
- Create: `tests/test_task_patch.py`
- Create: `tests/test_production_runtime.py`
- Modify: `src/rsi/evaluator.py`
- Modify: `tests/test_evaluator.py`
- Modify: `src/rsi/artifacts.py`
- Modify: `tests/test_artifacts.py`

**Interfaces:**
- Consumes: `EvolutionRuntime`, `OrganismSourceRepository`,
  `LocalDockerExecutor`, `DockerScoreRunner`, `BlackBoxEvaluator`,
  `CandidateUsageAccounting`, and corpus blueprints.
- Produces: `ProductionEvolutionRuntime.propose`, `.prepare`, and `.evaluate`.
- Produces: `apply_task_patch(baseline: Path, patch: str, destination: Path) -> None`.
- Produces: `FilesystemArtifactStore.put_bytes(data: bytes, *, suffix: str) -> StoredArtifact`.

- [ ] **Step 1: Write failing task-patch tests**

Test a normal text patch, add/delete edits, empty patch, path escape, symlink,
binary/mode/rename metadata, more than 32 KiB, and failure atomicity. Expected
output is always a fresh copy; the source tree remains unchanged.

- [ ] **Step 2: Observe RED, implement the minimal atomic patch applier, and verify GREEN**

Use argv-only `git apply --check` and `git apply` in a disposable destination,
after strict diff/path/tree validation. Never initialize or mount Git metadata.

```sh
.venv/bin/pytest tests/test_task_patch.py -q
```

- [ ] **Step 3: Write failing evaluator case-set and byte-artifact tests**

Prove that `hidden` selects only `blueprint.hidden_cases`, `reserved` selects
only `blueprint.reserved_cases`, arbitrary case sets are rejected, and byte
artifacts are deterministic, content-addressed, and collision-checked.

- [ ] **Step 4: Implement the narrow evaluator and artifact extensions**

Keep oracle selection inside `BlackBoxEvaluator`. Add no caller-provided cases
or expected values.

- [ ] **Step 5: Write failing production-runtime tests**

With specific deterministic fakes at Docker/OpenAI boundaries, prove:

- `propose` exports only the parent organism and development/lineage summaries;
- `prepare` delegates to mutation validation/activation and returns artifact
  provenance;
- `evaluate` materializes disposable public task and organism trees;
- solve receives the exact frozen candidate model, reasoning, images, limits,
  manifest, and budget;
- non-completed solve, malformed/unsafe patch, cleanup error, invalid score, or
  usage failure raises `IntegrityFailure`;
- score uses a separate clean checkout and selected hidden/reserved set;
- one normalized evaluation JSON artifact is stored; and
- all temporary exports disappear after completion or failure.

- [ ] **Step 6: Implement `ProductionEvolutionRuntime` and verify GREEN**

Use stable run IDs derived from evaluation IDs, random 64-hex run tokens and
32-hex ownership nonces, deterministic private subnets, an expiring lease, and
`CandidateUsageAccounting(SqliteBudgetLedger(...))`. Convert trusted boundary
failures to the controller's existing `SpendLimitReached`,
`EvolutionInterrupted`, or `IntegrityFailure` categories.

```sh
.venv/bin/pytest tests/test_task_patch.py tests/test_evaluator.py tests/test_artifacts.py tests/test_production_runtime.py -q
```

- [ ] **Step 7: Commit**

```sh
git add src/rsi/task_patch.py src/rsi/production_runtime.py src/rsi/evaluator.py src/rsi/artifacts.py tests/test_task_patch.py tests/test_production_runtime.py tests/test_evaluator.py tests/test_artifacts.py
git commit -m "feat: compose isolated production evaluation runtime"
```

### Task 4: Execute baseline, evolution, resume, and audit from the CLI

**Files:**
- Create: `src/rsi/application.py`
- Create: `tests/test_application.py`
- Modify: `src/rsi/evolution.py`
- Modify: `tests/test_evolution.py`
- Modify: `src/rsi/cli.py`
- Modify: `tests/test_cli.py`
- Modify: `src/rsi/operator.py`
- Modify: `src/rsi/reporting.py`
- Modify: `tests/test_database.py`
- Modify: `tests/test_operator.py`
- Modify: `tests/test_reporting.py`

**Interfaces:**
- Produces: `ExperimentApplication.baseline(context) -> int`.
- Produces: `ExperimentApplication.evolve(context, *, iterations: int) -> tuple[IterationResult, ...]`.
- Produces: `ExperimentApplication.resume(context) -> IterationResult`.
- Produces: `ExperimentApplication.audit(context, *, candidate_id: int) -> None`.
- Produces: a dependency-injected CLI application factory for no-spend tests.

- [ ] **Step 1: Write failing application lifecycle tests**

Use a real temporary database/controller plus deterministic runtime to prove:

- baseline evaluates all eight development tasks once, persists their rows and
  artifacts, then registers exactly one eligible archived baseline;
- evolve runs the requested serial iteration range;
- resume advances only the single outstanding iteration;
- all frozen terminal iterations close the experiment exactly once;
- audit evaluates the original baseline and promoted candidate on all four
  audit tasks through exactly eight frozen evaluation identities, is
  idempotent, and changes no organism flags or promotion rows;
  and
- audit evidence cannot appear in development summaries or lineage prompts.

- [ ] **Step 2: Observe RED and implement the application service**

Keep all selection/promotion decisions in `EvolutionController`. Add only the
minimal controller/database helpers needed to persist precomputed baseline and
audit outcomes through the same evaluation identity rules.

- [ ] **Step 3: Write failing CLI execution tests**

Replace the old “runtime not composed” expectations with injected-application
tests. Prove required `--max-usd`, exact frozen budget on resume/audit, doctor
preflight, environment-only API key retrieval, secret-free output, printed
experiment/iteration status, and nonzero exit on fail-closed runtime errors.

- [ ] **Step 4: Wire the production application**

Construct `Database`, `FilesystemArtifactStore`, `OrganismSourceRepository`,
`LocalDockerExecutor`, `CodexImprover`, and `ProductionEvolutionRuntime` from
`RuntimePaths` and the frozen manifest. Read `OPENAI_API_KEY` once after doctor
passes and never include it in errors or returned objects.

- [ ] **Step 5: Verify GREEN and commit**

Before GREEN, extend inspection and static reports with proposal, selection,
validation, evaluation artifact/purpose/case-set, model-call, and transition
evidence. Aggregate promotion/audit comparisons only within their own split
and organism pair; never compare their task IDs to development vectors.

```sh
.venv/bin/pytest tests/test_application.py tests/test_evolution.py tests/test_cli.py tests/test_database.py tests/test_operator.py tests/test_reporting.py -q
git add src/rsi/application.py src/rsi/evolution.py src/rsi/cli.py src/rsi/operator.py src/rsi/reporting.py tests/test_application.py tests/test_evolution.py tests/test_cli.py tests/test_database.py tests/test_operator.py tests/test_reporting.py
git commit -m "feat: execute the complete operator lifecycle"
```

### Task 5: Acceptance coverage and operator handoff

**Files:**
- Create: `tests/test_mvp_acceptance.py`
- Create: `tests/live/test_live_containment.py`
- Modify: `pyproject.toml`
- Modify: `src/rsi/doctor.py`
- Modify: `tests/test_doctor.py`
- Modify: `README.md`
- Modify: `docs/operator-guide.md`
- Modify: `docs/threat-model.md`
- Modify: `docker/README.md`

**Interfaces:**
- Produces: default no-spend MVP acceptance test.
- Produces: opt-in `live_docker` pytest marker that skips unless
  `RSI_RUN_LIVE_DOCKER=1`.
- Produces: exact manual commands for final machine acceptance.

- [ ] **Step 1: Write the no-spend end-to-end acceptance test**

Run the command/application boundary with deterministic meta, candidate,
Docker, gateway usage, and scorer adapters. The test must create a baseline,
archive and decide one child, resume without duplicate calls, close, audit,
and render JSON/Markdown/HTML. Add table-driven cases for valid, forbidden,
broken, duplicate, interrupted, tampering, and budget-exhausted mutations.

- [ ] **Step 2: Add opt-in live containment tests**

Skip by default. With operator-supplied pinned image digests, prove the solve
and score containers cannot read a sentinel credential, project `.git`,
database, archive, corpus trusted files, oracle output, Docker socket, or
general internet; prove PID/output/time limits and owned cleanup. Do not make
an OpenAI request in this suite.

Make paid command preflight call the existing strong Docker capability probe
for all frozen images (API level, local Unix endpoint, cgroup v2, seccomp,
memory/PID limits, architecture, and digest identity). `doctor` reports the
same strong result when a spec is supplied.

- [ ] **Step 3: Update operator documentation**

Replace every “preflight only” statement. Document the exact egress network
creation, image inspection, environment variables for live tests, tiny first
budget, interruption recovery, audit closure, and cleanup inspection commands.
State the remaining arbitrary-executable-mutation and shared-VM limitations.

- [ ] **Step 4: Run focused and full verification**

```sh
.venv/bin/pytest tests/test_mvp_acceptance.py -q
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/mypy src
.venv/bin/python -m build
.venv/bin/rsi corpus verify --profile full --data-root /private/tmp/rsi-mvp-verify
```

The live suite is documented but not part of default verification:

```sh
RSI_RUN_LIVE_DOCKER=1 .venv/bin/pytest -m live_docker tests/live -q
```

- [ ] **Step 5: Commit**

```sh
git add tests/test_mvp_acceptance.py tests/live/test_live_containment.py pyproject.toml README.md docs/operator-guide.md docs/threat-model.md docker/README.md
git commit -m "test: define DGM v1 MVP acceptance"
```
