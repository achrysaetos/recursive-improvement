# Task 4 Fix Round 2 Report

## Status

Complete on `codex/dgm-v1`. No API calls or live Docker operations were made.

## Review finding resolved

### Live terminal-audit ownership

- The exact eight-row audit plan is still frozen atomically before runtime work.
- Terminal-audit execution for an experiment is now guarded by a nonblocking
  cross-process `flock` on a deterministic database sidecar.
- A delayed same-pair competitor fails with `OperationInProgress` before it can
  inspect, invalidate, claim, or execute any evaluation identity.
- The live owner completes all eight unique evaluation identities, and all
  eight finish `valid`.
- No SQLite transaction spans runtime or paid work.

### Crash and restart behavior

- Lock ownership is held by the kernel and is released when the owning process
  exits, including `SIGKILL`.
- A subprocess regression acquires the audit lock, claims an evaluation, and is
  then killed. A subsequent audit reacquires the lock, treats the orphaned
  `running` identity as ambiguous, invalidates it, and performs zero runtime
  calls.
- Stale or orphaned `running` identities therefore remain fail-closed and are
  never re-executed.

## TDD evidence

- Before the lock, the delayed-starter regression was red: the competitor
  changed the owner's live `running` identity to `invalid`, then both calls
  failed and the frozen plan became non-resumable.
- After the lock, the same interleaving is green: the competitor fails without
  mutation, the owner completes, exactly eight distinct runtime IDs execute,
  and the exact eight persisted rows are valid.
- The crash regression uses an independently opened database in a child
  process, proves cross-process exclusion while the owner is live, kills the
  owner, and proves kernel release plus fail-closed orphan handling.

## Verification

- Focused delayed-owner and process-crash regressions: **2 passed**.
- Affected application/evolution/database suite: **56 passed**.
- Complete default repository suite, run in bounded sequential partitions:
  - group 1: **122 passed**
  - group 2: **163 passed**
  - group 3: **118 passed**
  - group 4: **66 passed**
  - group 5: **74 passed**
  - total: **543 passed**
- `uv run ruff format --check .`: passed; 93 files formatted.
- `uv run ruff check .`: passed.
- `uv run mypy --strict`: passed; 42 source files checked.
- `git diff --check`: passed.
- Final narrow reviewer assessment: **Ready**, prior lifecycle evidence gap
  closed, no concrete blockers.

## Files changed

- `src/rsi/database.py`
- `src/rsi/evolution.py`
- `tests/test_application.py`

No schema migration or public API change was added.

## Concerns

- `fcntl.flock` is POSIX-specific, matching the supported macOS/Linux local
  execution environment. A future Windows port will need an equivalent
  cross-process file-lock implementation.
- Lock sidecars intentionally persist as inert filesystem entries. Ownership is
  kernel-managed, so correctness does not depend on deleting a sidecar after
  success or process death.
