# Task 4 Fix Round 1 Report

## Status

Complete on `codex/dgm-v1`. No API calls or live Docker operations were made.

## Review findings resolved

### One durable terminal-audit pair

- The first audit now freezes the complete baseline/candidate plan in one
  `BEGIN IMMEDIATE` SQLite transaction.
- The transaction validates the experiment-wide audit identity set and creates
  all eight pending rows and their transitions atomically.
- Same-candidate replay reuses the exact eight identities.
- A different candidate is rejected before any evaluation runtime call and
  cannot create a twelfth row.
- Partial runtime interruption resumes the same eight precreated identities.
- Concurrent different-candidate audits leave one exact eight-row pair.
- Concurrent same-candidate audits use an atomic evaluation claim; the loser
  fails closed without executing, and each runtime evaluation ID is called once.

### Exact-only scientific reports

- Complete identity sets are derived from the frozen manifest for development,
  promotion, and audit groups.
- Reserved replay expectations are derived from each persisted promotion
  decision and remain scoped to that exact parent/child pair.
- Complete `unconfirmed` replay evidence remains reportable.
- Partial promotion, replay, and audit groups remain raw evidence and explicit
  `incomplete` failures; they produce no aggregate or comparison.
- Comparisons are calculated only when the relevant peer group is also exact
  and complete, preventing fabricated regressions.

### Credential access and sanitization

- Doctor checks API-key presence by enumerating environment variable names; it
  does not retrieve the value.
- The paid path retrieves `OPENAI_API_KEY` once, after doctor passes.
- Instrumented present, empty, and missing environments prove the access count
  and that credential text never reaches output.
- Application-factory failures, including `OperatorValidationError`, are
  reduced to the exception type. Secret-bearing exception context and the
  `api_key` traceback local are not retained.

### CLI lifecycle edges

- Frozen-budget drift is covered for `evolve`, `resume`, and `audit` with
  command-specific database state. Doctor, key retrieval, and application
  construction are not reached on mismatch.
- Every durable non-applied mutation status covered by the schema
  (`forbidden`, `broken`, `duplicate`, `interrupted`, `budget_exhausted`, and
  `tampered`) is printed and then returns exit code 3 for both evolve and resume.
- An identical closed experiment rejects baseline replay.
- Baseline output reloads the persisted experiment status instead of printing a
  hardcoded value.
- A complete valid eight-row audit replay succeeds at exactly zero remaining
  budget, while an unfinished audit at the same budget state is rejected.

## TDD evidence

- Concurrent different-candidate audit regression was red because both calls
  succeeded; it is green after the atomic plan freeze.
- Concurrent same-candidate audit regression was red because neither call
  completed cleanly and duplicate ownership was ambiguous; it is green after
  atomic claims, with eight unique runtime IDs.
- Multi-promotion replay regression was red with a fabricated regression from
  an organism-wide union; it is green with pair-scoped replay summaries.
- Complete unconfirmed replay evidence was red because it was omitted; it is
  green after including non-rejected gained-task decisions.
- Factory `OperatorValidationError` regression was red with exit code 2 and
  verbatim text; it is green with type-only exit code 3 and a secret-free
  retained exception/traceback chain.
- Baseline persisted-status regression was red because output always said
  `open`; it is green after the database reload.

## Verification

- Integrated lifecycle/database/report/CLI/doctor suite: **101 passed**.
- Complete default repository suite, run in bounded partitions:
  - group 1: **121 passed**
  - group 2: **56 passed**
  - group 3: **168 passed**
  - group 4: **97 passed**
  - group 5: **100 passed**
  - total: **542 passed**
- `uv run ruff format --check .`: passed; 93 files formatted.
- `uv run ruff check .`: passed.
- `uv run mypy --strict`: passed; 42 source files checked.
- `git diff --check`: passed.
- Final read-only reviewer assessment: **Ready**, with no Critical, Important,
  or Minor findings.

## Files changed

- `src/rsi/application.py`
- `src/rsi/cli.py`
- `src/rsi/database.py`
- `src/rsi/doctor.py`
- `src/rsi/evolution.py`
- `src/rsi/operator.py`
- `tests/test_application.py`
- `tests/test_cli.py`
- `tests/test_operator.py`

No schema migration was added.

## Concerns

- Live production execution still depends on operator-provisioned pinned
  images, OrbStack, the sealed corpus, and configured OpenAI access. Those
  dependencies were intentionally not exercised in this no-spend fix cycle.
- Audit plan freezing and evaluation claims serialize only short SQLite
  identity transitions; paid work remains outside database transactions.
