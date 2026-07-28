# Clean DGM v1 MVP Completion Design

## Status and scope

This document closes the remaining gaps in the already approved Clean Darwin
Gödel Machine v1 design. The existing offline controller, archive, evaluator,
gateway, corpus, database, reports, and Docker command contracts remain the
foundation. This completion phase does not add training, parallel candidates,
remote workers, or scientific recursive-improvement claims.

The result is code-complete when `baseline`, `evolve`, `resume`, and `audit`
execute the real composed runtime instead of stopping after preflight; every
model call is conservatively reserved before it can begin; executable organism
changes are limited to one structurally verified runtime knob; and the full
lifecycle is covered by no-spend tests. Starting OrbStack, building the pinned images,
providing `OPENAI_API_KEY` in a short-lived shell, and running the first capped
acceptance experiment remain explicit operator actions.

## Architecture

The controller continues to depend only on `EvolutionRuntime`. A production
adapter will implement that protocol by composing existing trusted pieces:

1. Export a parent organism into a disposable directory.
2. Reserve a conservative meta-improver envelope in SQLite.
3. Run the pinned Python Codex SDK with its rollout token budget enabled.
4. Settle exact reported usage or retain the full envelope as uncertain.
5. Validate, activate, and archive the proposed organism snapshot.
6. Export only public task files and the selected organism to disposable
   directories.
7. Solve through the internal gateway and isolated Docker container.
8. Apply the exported patch to a fresh clean task checkout.
9. Score one hidden or reserved case at a time in networkless score
   containers.
10. Store a normalized evaluation artifact and return one `ScoreVector`.

A small application service will own command-level sequencing: baseline
evaluation and registration, serial evolution/resume, automatic close after
all frozen iterations are terminal, and terminal baseline/candidate audit.
The application service does not decide selection or promotion.

## Hard spend boundary

Candidate calls already use a gateway-enforced call/output limit plus a durable
host reservation. The meta-improver will use the same fail-closed pattern:

- derive its rollout token limit from the frozen
  `meta_rollout_tokens` manifest field;
- reserve that limit as both maximum input and maximum output tokens before
  launch, which deliberately over-reserves under the frozen price snapshot;
- mark the reservation inflight before authenticating the Codex SDK;
- enable Codex `features.rollout_budget` with prefill and sampling weights of
  `1.0`;
- prove that the exact overrides are accepted by the pinned Codex binary before
  enabling any paid command;
- settle only from the SDK's terminal usage report;
- mark the full reservation uncertain after any ambiguous exception or missing
  usage; and
- never retry an inflight/uncertain call identity.

The conservative double-sided reservation is intentionally simple. It may
reject an affordable call, but it cannot approve one whose declared envelope
would exceed `--max-usd`.

## Executable mutation screen

General candidate-interpreter coverage is not trusted in v1. Arbitrary changed
executable lines remain rejected. One narrow exception permits changing only
the integer default of `runtime.py::OrganismConfig.max_output_chars` to a value
in `{2000, 5000, 10000, 20000}`.

The trusted host parses parent and child source without importing either tree.
It requires the ASTs to be identical after normalizing that one integer
literal, and rejects any additional executable, annotation, decorator, import,
file, or control-flow change. The immutable activation child then runs a fixed
semantic probe below and above the selected limit and reports the observed
head, tail, and elision behavior. Prompt-only edits retain the existing import,
render, and scripted-agent probes.

Validation evidence records the policy version, changed paths, diff digest,
accepted old/new knob value when applicable, semantic-probe result, and solve
image digest. This creates one meaningful cost/behavior mutation surface
without pretending arbitrary self-edits are securely covered.

## Evaluation and audit

The trusted evaluator will accept an explicit `hidden` or `reserved` case set.
The caller cannot supply arbitrary cases, expected outputs, or oracle logic.
Every solve starts from the installed task's public candidate tree, and every
score starts from another clean copy with the exported patch applied.

Baseline development results are persisted as ordinary evaluation rows before
the baseline becomes parent-eligible. Evolution continues to use the existing
durable stage machine. Once every frozen iteration is terminal, the experiment
closes automatically.

`audit` runs the original baseline and the requested frozen promoted candidate
on the four audit tasks, persists only `purpose="audit"` rows, and is
idempotent. It precreates exactly eight evaluation identities (two organisms,
four tasks, one repetition). It never changes organism state, archive membership, parent
eligibility, mutation prompts, selection, or promotion decisions.

## Error handling and recovery

- Budget exhaustion is a persisted, resumable boundary.
- An ambiguous meta or candidate call retains its complete reservation.
- Invalid Docker output, patch application, evaluator protocol, artifact
  provenance, or cleanup becomes an invalid/tampered result, not a failed task.
- Stable evaluation identities are never executed twice after an ambiguous
  crash.
- `resume` continues the sole incomplete mutation without re-proposing or
  repeating terminal evaluations.
- API keys remain process arguments/in-memory values only and are never
  serialized.

## Verification and manual handoff

Automated acceptance uses deterministic Codex, gateway, Docker, and scoring
adapters. It must cover baseline, valid knob/prompt mutation, promotion,
forbidden/broken/duplicate
mutation, interruption/resume, tampering, budget exhaustion, terminal audit,
report rendering, and zero duplicate paid-call identities.

The final operator checklist contains only:

1. Start OrbStack and select the `orbstack` Docker context.
2. Verify/install the full private corpus.
3. Build the three pinned `linux/arm64` images and create the dedicated egress
   network.
4. Export `OPENAI_API_KEY` in a short-lived shell.
5. Run `rsi doctor`.
6. Run the opt-in live containment suite.
7. Run a deliberately tiny `--max-usd` one-iteration experiment, then inspect
   and report it.
