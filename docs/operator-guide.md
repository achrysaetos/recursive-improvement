# Operator guide

## 1. Prepare the machine

Start OrbStack from its macOS application, then select and inspect its context:

```sh
docker --context orbstack context inspect orbstack
docker context use orbstack
OPENAI_API_KEY=diagnostic-presence-only uv run rsi doctor
```

Create the dedicated non-internal gateway egress network once:

```sh
docker --context orbstack network create \
  --driver bridge \
  --label rsi.managed=true \
  --label rsi.role=egress \
  rsi-egress
docker --context orbstack network inspect rsi-egress
```

If creation reports that the network already exists, do not replace it. Inspect
it and require `Driver=bridge`, `Internal=false`, and no unexpected attached
containers before proceeding.

## 2. Install and verify the corpus

```sh
uv run rsi corpus verify --profile full --data-root /absolute/trusted/rsi-data
```

The JSON result contains the exact development, promotion, and audit split
digests needed by `ExperimentSpec`. Re-running the command performs a
byte-for-byte comparison and fails if the installed bundle changed.

## 3. Build and pin images

Follow `docker/README.md`. Record the three image IDs, not tags. Confirm each
image reports `linux/arm64`.

```sh
export RSI_LIVE_SOLVE_IMAGE='sha256:<64 lowercase hex digits>'
export RSI_LIVE_GATEWAY_IMAGE='sha256:<64 lowercase hex digits>'
export RSI_LIVE_SCORE_IMAGE='sha256:<64 lowercase hex digits>'
docker --context orbstack image inspect \
  "${RSI_LIVE_SOLVE_IMAGE}" \
  "${RSI_LIVE_GATEWAY_IMAGE}" \
  "${RSI_LIVE_SCORE_IMAGE}"
```

## 4. Create a canonical spec

The JSON passed to `rsi baseline --spec` contains every `ExperimentSpec` field
except `max_usd`; the CLI adds and hashes the explicit budget. Required values
include:

- exact meta and candidate model IDs;
- reasoning effort for each;
- a positive frozen `meta_rollout_tokens` cap for each meta rollout, used for
  its conservative token reservation;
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

Before paid operation, run the strong spec-aware diagnostics and the no-API
live containment suite:

```sh
OPENAI_API_KEY=diagnostic-presence-only uv run rsi doctor \
  --spec /absolute/path/experiment.json \
  --data-root /absolute/trusted/rsi-data
RSI_RUN_LIVE_DOCKER=1 \
  uv run pytest -m live_docker tests/live -q
```

The live suite uses a sentinel credential and a no-model organism. It exercises
the real solve/gateway/score Docker plans but makes no OpenAI request. It skips
unless `RSI_RUN_LIVE_DOCKER=1` and all three `RSI_LIVE_*_IMAGE` variables are
operator-supplied immutable IDs.

## 5. Run and resume

Export the real key only after machine, corpus, images, and live containment
have passed. Do not use an `.env` file. Prefer a secure credential helper that
exports into one short-lived shell:

```sh
export OPENAI_API_KEY='...'
```

For the first run, create a one-iteration spec whose worst-case frozen
meta-plus-candidate reservations fit within exactly `1.00` USD, then use the
same ceiling on every lifecycle command:

```sh
uv run rsi baseline \
  --spec /absolute/path/experiment.json \
  --max-usd 1.00 \
  --data-root /absolute/trusted/rsi-data
export EXPERIMENT_ID='<experiment ID printed by baseline>'
uv run rsi evolve \
  --experiment "${EXPERIMENT_ID}" \
  --iterations 1 \
  --max-usd 1.00 \
  --data-root /absolute/trusted/rsi-data
```

`resume` continues the persisted lifecycle stage and must not repeat a settled
model call. An uncertain upstream outcome retains its full reservation and is
never retried under the same call identity.

After a signal, terminal loss, timeout, or other interruption, inspect before
resuming:

```sh
uv run rsi inspect \
  --experiment "${EXPERIMENT_ID}" \
  --data-root /absolute/trusted/rsi-data
uv run rsi resume \
  --experiment "${EXPERIMENT_ID}" \
  --max-usd 1.00 \
  --data-root /absolute/trusted/rsi-data
```

V1 never trusts coverage asserted by candidate code, and arbitrary executable
Python changes remain rejected before development evaluation or archive
progression. The sole executable exception is an approved integer transition
of `OrganismConfig.max_output_chars`, which must be classified by the trusted
host and pass the host-controlled activation probe described in the threat
model. Non-executable changes such as comments and prompt-template body lines
remain supported.

## 6. Inspect and report

```sh
uv run rsi inspect \
  --experiment "${EXPERIMENT_ID}" \
  --data-root /absolute/trusted/rsi-data
uv run rsi report \
  --experiment "${EXPERIMENT_ID}" \
  --data-root /absolute/trusted/rsi-data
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

Confirm `inspect` reports `status=closed`, then run the exact promoted candidate
ID shown by inspection. Capture that ID explicitly; do not assume database IDs
start at one or that the promoted child is the next integer:

```sh
export CANDIDATE_ID='<promoted organism ID printed by inspect>'
uv run rsi audit \
  --experiment "${EXPERIMENT_ID}" \
  --candidate "${CANDIDATE_ID}" \
  --max-usd 1.00 \
  --data-root /absolute/trusted/rsi-data
uv run rsi report \
  --experiment "${EXPERIMENT_ID}" \
  --data-root /absolute/trusted/rsi-data
```

Inspect owned cleanup without deleting unrelated Docker objects:

```sh
docker --context orbstack ps -a --filter label=rsi.managed=true
docker --context orbstack network ls --filter label=rsi.managed=true
docker --context orbstack network inspect rsi-egress
```

Only the persistent `rsi-egress` network should remain after all runs. A
per-run container or `rsi-solve-*` network is a failed acceptance check; retain
its inspection output for diagnosis instead of removing an object whose
ownership labels have not been verified.

## 8. Remaining limits

V1 does not support arbitrary executable organism mutation. It accepts
non-executable prompt/comment changes and the single host-classified
`OrganismConfig.max_output_chars` integer transition described in the threat
model. OrbStack containers also share one Linux VM; they are not a microVM
boundary and do not make arbitrary native candidate code safe.
