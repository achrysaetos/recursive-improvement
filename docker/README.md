# Reproducible arm64 runtime images

Start OrbStack manually and create the dedicated gateway egress network before
building or running containers:

```sh
docker context use orbstack
docker --context orbstack network create \
  --driver bridge \
  --label rsi.managed=true \
  --label rsi.role=egress \
  rsi-egress
docker --context orbstack network inspect rsi-egress
```

If `rsi-egress` already exists, inspect it instead of replacing it. It must be a
non-internal bridge with no unexpected attached containers.

These three build contexts intentionally have no base-image default. Supply a
Python 3.12 Linux/arm64 reference with an immutable registry digest:

```sh
export RSI_PYTHON_BASE='python:3.12.10-slim-bookworm@sha256:<64 lowercase hex digits>'

docker buildx build --platform linux/arm64 --pull=false \
  --build-arg "PYTHON_BASE=${RSI_PYTHON_BASE}" \
  --file docker/solve.Dockerfile --tag local/rsi-solve:v1 --load .

docker buildx build --platform linux/arm64 --pull=false \
  --build-arg "PYTHON_BASE=${RSI_PYTHON_BASE}" \
  --file docker/gateway.Dockerfile --tag local/rsi-gateway:v1 --load .

docker buildx build --platform linux/arm64 --pull=false \
  --build-arg "PYTHON_BASE=${RSI_PYTHON_BASE}" \
  --file docker/score.Dockerfile --tag local/rsi-score:v1 --load .
```

Resolve and freeze each built image before writing an experiment spec:

```sh
docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' \
  local/rsi-solve:v1 local/rsi-gateway:v1 local/rsi-score:v1
```

The reported ID must be `sha256:<64 hex>` and the platform must be
`linux/arm64`. Put the immutable IDs into the exact `ExperimentSpec` mapping;
never put a mutable tag into a manifest:

```json
{
  "image_digests": {
    "solve": "sha256:<solve image ID>",
    "gateway": "sha256:<gateway image ID>",
    "score": "sha256:<score image ID>"
  }
}
```

The solve image receives only the selected organism runtime, public task mount,
and internal gateway client. The gateway image receives the API key, explicit
experiment budget, and frozen pricing as one strict JSON object over its
one-shot Unix socket:

```json
{"api_key":"...","max_usd":"1.00","pricing":{"model":"...","effective_date":"...","source_url":"https://...","input_usd_per_million":"...","cached_input_usd_per_million":"...","output_usd_per_million":"..."}}
```

The score image is intentionally built without the `rsi` package. It reads one
JSON request from standard input and contains only the fixed driver needed to
invoke `challenge.solution.solve`; expected outputs and oracle code remain in
the trusted evaluator process.

Run the strong image/daemon probe through the canonical experiment spec:

```sh
OPENAI_API_KEY=diagnostic-presence-only uv run rsi doctor \
  --spec /absolute/path/experiment.json \
  --data-root /absolute/trusted/rsi-data
```

Then run the real no-API containment plans with the exact IDs reported above:

```sh
export RSI_LIVE_SOLVE_IMAGE='sha256:<64 lowercase hex digits>'
export RSI_LIVE_GATEWAY_IMAGE='sha256:<64 lowercase hex digits>'
export RSI_LIVE_SCORE_IMAGE='sha256:<64 lowercase hex digits>'
export RSI_LIVE_EGRESS_NETWORK='rsi-egress'
RSI_RUN_LIVE_DOCKER=1 \
  uv run pytest -m live_docker tests/live -q
```

The suite deliberately supplies a sentinel credential and a custom organism
that never queries its model port. It exercises the real solve/gateway and
offline score plans, including exact inspections and ownership-verified
cleanup, without making an OpenAI request. It verifies secret, `.git`, SQLite,
archive, private-corpus, oracle, Docker-socket, and internet denial; PID,
output, and wall limits; fixed-driver resistance to checkout tampering; empty
structured usage export; uncertain usage after limits; and absence of owned
containers and per-run networks after completion.

Inspect cleanup without deleting objects:

```sh
docker --context orbstack ps -a --filter label=rsi.managed=true
docker --context orbstack network ls --filter label=rsi.managed=true
docker --context orbstack network inspect rsi-egress
```
