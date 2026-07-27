# Reproducible arm64 runtime images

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
`linux/arm64`. Use that immutable ID in `solve_image_digest`,
`gateway_image_digest`, or `score_image_digest`; never put a mutable tag into a
manifest.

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
