# Threat model

## Security objective

Treat every meta-improver response, organism file, task patch, solve output,
trajectory, and candidate-controlled process as hostile. Only immutable
controller code may decide what is mounted, called, persisted, scored, or
promoted.

The principal assets are:

- `OPENAI_API_KEY`
- the experiment budget and frozen manifest
- SQLite lifecycle and usage records
- content-addressed organism archives
- private promotion and audit evidence
- hidden and reserved oracle data
- controller, selector, evaluator, and promotion code

## Trust zones

The host controller owns mutation validation, snapshots, SQLite, selection,
promotion, and report rendering. It never executes candidate Python on the
host.

The solve container receives one read-only organism export and one read-only
public task. Its root filesystem is read-only; only bounded tmpfs paths are
writable. It has no Docker socket, secret, `.git`, archive, database, corpus
oracle, or host network.

The fixed gateway container is trusted code. It is the only container attached
to both the per-run internal network and the dedicated egress network. Because
it authenticates to OpenAI, it necessarily holds the API key in memory for the
run. The key is injected over a one-shot Unix socket, not an environment
variable, image layer, mount, log, database row, or artifact.

The score container is fixed and networkless. It receives a clean repository
with the exported task patch already applied, plus one JSON input on stdin. It
contains the fixed driver but no expected output or oracle implementation.

## Enforced invariants

- Docker commands are argv arrays; no shell constructs build container plans.
- The explicit Docker context is `orbstack`; host Docker environment variables
  are not inherited.
- Images are selected by `sha256:` digest and inspected as `linux/arm64`.
- Containers run as `65532:65532`, with all capabilities dropped,
  `no-new-privileges`, read-only roots, bounded PIDs/CPU/memory/shm/tmpfs,
  output limits, and deadlines.
- Bind sources are regular, symlink-free trees outside protected roots.
- Candidate and score containers are removed after every run.
- Per-run networks and gateway containers carry unpredictable ownership labels;
  cleanup refuses to remove objects whose identity cannot be verified.
- Mutation diffs are text-only, no more than 32 KiB or five files, and may
  touch only the organism allowlist. Dependencies, providers, lockfiles, and
  immutable ports cannot change.
- Hidden-case omissions, duplicate IDs, malformed JSON, extra stdout, timeouts,
  altered drivers, missing artifacts, and scorer errors are invalid
  measurements rather than task failures.
- Terminal audit evidence is never eligible for prompts or parent selection.
- Activation uses the exact immutable solve image. The fixed reporter statically
  classifies source and renders prompt templates, while candidate imports and
  scripted behavior run in a disposable child interpreter.

## Known limits

OrbStack uses a shared Linux virtual machine and containers are not a microVM
security boundary. This design reduces exposure and proves specific
capabilities; it does not make arbitrary native code risk-free.

The source-controlled task blueprints make the corpus reproducible. Privacy
comes from the runtime export boundary: neither the Codex workspace nor a
candidate container receives the repository's corpus implementation or the
materialized trusted directory.

The fixed candidate gateway produces a terminal HMAC-attested usage export,
which the host transactionally reconciles with its conservative SQLite run
reservation. A timeout, output limit, crash, missing export, or failed
attestation retains the full envelope as uncertain; the same run identity is
not retried.

Paid commands use conservative pre-call reservations against the exact frozen
experiment ceiling. Exact terminal usage settles a reservation; missing,
interrupted, or unverifiable terminal usage remains charged at the full
envelope as uncertain. Before credential retrieval, every paid command probes
all frozen images and the local Docker daemon for the required containment
capabilities. Estimated usage and timeout-based settlement remain forbidden.

V1 also has no trustworthy candidate-side mechanism for Python per-line
coverage. A candidate can rewrite frames, tracing, `__main__`, or coverage
objects in any interpreter where its code runs, so the activation gate rejects
every non-empty candidate-produced coverage claim.

The only executable exception is the integer default at
`runtime.py::OrganismConfig.max_output_chars`. The trusted host parses parent
and candidate ASTs without importing either tree, normalizes only that default,
requires all remaining AST structure to be identical, and permits transitions
only among `2000`, `5000`, `10000`, and `20000`. The immutable activation child
then uses a probe-owned observation template to verify exact untruncated and
truncated head/tail/elision behavior below, at, and above the selected limit.
The probe-owned template prevents an editable observation-prompt body from
becoming an accidental executable policy surface. Only the host-classified
source line is treated as covered; a second AST change, another changed file, a
malformed tree, a boolean, or any other value remains rejected. Statically
non-executable comment and prompt-body edits continue to pass only when the
existing import, scripted-behavior, and rendering checks pass.

The host persists canonical validation evidence before development evaluation:
policy version, changed paths, diff SHA-256, optional old/new knob values,
successful semantic result, and a non-null pinned solve-image digest. Database
registration validates the exact typed evidence schema and binds its changed
paths and diff digest to the already persisted proposal in the same transaction
that advances the child to validated. This deliberately narrow exception must
not be described as general executable mutation or candidate coverage support.

## Live acceptance evidence

With OrbStack running, the opt-in suite must prove:

- API key, Git metadata, runtime database, artifact archive, private corpus,
  and oracle paths are inaccessible;
- direct internet access from solve and score containers fails;
- the solve path can complete with an empty attested gateway export and a
  sentinel credential, without making an OpenAI request;
- fake score files and changed drivers do not affect the oracle result;
- PID exhaustion, output floods, and wall-clock overruns are bounded;
- ownership-verified cleanup succeeds after success, failure, timeout, and
  output limiting;
- terminal usage export/reconciliation is exact on success and retains the full
  uncertain envelope after timeout, output limiting, or host interruption.

The suite skips by default and requires the operator to enable it explicitly
with three locally present immutable image IDs. A machine is ready for its
first paid run only after that machine's live suite passes.
