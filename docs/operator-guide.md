# Operator guide

## 1. Prepare the machine

Start OrbStack, select its context, and keep the API key only in the current
shell:

```sh
docker context use orbstack
export OPENAI_API_KEY='...'
uv run rsi doctor
```

Do not use an `.env` file. Shell history settings are the operator's
responsibility; prefer a secure credential helper that exports into one
short-lived shell.

## 2. Install and verify the corpus

```sh
uv run rsi corpus verify --profile full
```

The JSON result contains the exact development, promotion, and audit split
digests needed by `ExperimentSpec`. Re-running the command performs a
byte-for-byte comparison and fails if the installed bundle changed.

## 3. Build and pin images

Follow `docker/README.md`. Record the three image IDs, not tags. Confirm each
image reports `linux/arm64`.

## 4. Create a canonical spec

The JSON passed to `rsi baseline --spec` contains every `ExperimentSpec` field
except `max_usd`; the CLI adds and hashes the explicit budget. Required values
include:

- exact meta and candidate model IDs;
- reasoning effort for each;
- positive iteration count;
- resource ceilings;
- a dated, sourced price snapshot for each exact model;
- the three corpus split digests;
- the exact 8 development, 4 promotion, and 4 audit task IDs;
- solve, gateway, and score image digests.

The fixed v1 policy values are:

```json
{
  "development_repetitions": 1,
  "promotion_repetitions": 3,
  "pareto_parent_probability": "0.75",
  "minimum_cost_reduction": "0.15",
  "maximum_runtime_ratio": "1.10"
}
```

## 5. Run and resume

Paid commands are currently preflight-only as documented in the project
README. Candidate-gateway reconciliation exists, but hard meta-improver spend
control and live acceptance remain gated. The intended workflow after those
gates are accepted is:

```sh
uv run rsi baseline --spec experiment.json --max-usd 25
uv run rsi evolve --experiment 1 --iterations 5 --max-usd 25
uv run rsi resume --experiment 1 --max-usd 25
```

`resume` continues the persisted lifecycle stage and must not repeat a settled
model call. An uncertain upstream outcome retains its full reservation and is
never retried under the same call identity.

V1 activation is intentionally limited to statically non-executable changes,
such as comments and prompt-template body lines. The fixed reporter runs in the
immutable solve image and never accepts coverage asserted by candidate code.
Any changed executable Python line is therefore rejected as uncovered before
development evaluation or archive progression. Operators must not treat v1 as
supporting executable organism mutation.

## 6. Inspect and report

```sh
uv run rsi inspect --experiment 1
uv run rsi report --experiment 1
```

Reports include the canonical manifest, lineage DAG data, score vectors,
regressions, model cost, invalid runs, mutation hypotheses, promotion reasons,
causal replay, and reproduction commands.

## 7. Close and audit

Terminal audit is allowed only for the original baseline and a frozen promoted
candidate after the experiment is closed. Audit results must not change archive
eligibility, selection, prompts, or promotion history. Once an audit bundle is
consulted during development, retire and replace it before making scientific
claims.
