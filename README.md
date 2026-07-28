# Clean Darwin Gödel Machine v1

`rsi` is a local, serial research harness for evolving a compact coding-agent
organism while keeping mutation, execution, scoring, accounting, and promotion
at explicit trust boundaries.

V1 is a measurement and containment system. It does **not** claim recursive
self-improvement.

```text
Codex meta-improver -> validated source mutation -> archived organism
                                                        |
                                           fixed model gateway
                                                        |
                                            isolated task solve
                                                        |
                                      clean checkout + offline score
                                                        |
                                     promotion record + static report
```

## Current acceptance boundary

The deterministic core, corpus, mutation contract, persistence, fake-model
end-to-end workflow, container plans, gateway, evaluator, and reporting are
implemented and tested without paid calls.

The fixed candidate gateway now produces a terminal HMAC-attested usage export,
and the host transactionally reconciles it with conservative SQLite
reservations. Missing, premature, or unverifiable exports retain the full
reservation as uncertain.

The API-bearing `baseline`, `evolve`, `resume`, and `audit` commands execute the
complete persisted lifecycle. Before any credential value is read, each command
runs the strong Docker capability probe against all three frozen image IDs. The
probe requires the local `orbstack` Unix endpoint, Docker API 1.41 or newer,
Linux/arm64, cgroup v2, builtin seccomp, memory and PID limits, and an exact
digest match for solve, gateway, and score images.

Paid operation remains explicitly opt-in: the operator supplies a canonical
spec, an exact positive `--max-usd`, the three locally present image IDs, the
private corpus, and an environment-only API key. There is no implicit spend
default.

## Requirements

- Apple Silicon Mac
- Python 3.12
- [`uv`](https://docs.astral.sh/uv/)
- OrbStack with the `orbstack` Docker context
- At least 20 GiB free disk
- `OPENAI_API_KEY` exported only in the launching shell for paid commands

Never put the API key in `.env`, the repository, SQLite, an image, or an
artifact. The fixed gateway receives it over a one-shot Unix socket
and keeps it only in trusted process memory.

## Install

```sh
uv sync --extra dev --extra codex
uv run rsi --help
uv run rsi doctor
uv run rsi doctor --spec experiment.json
```

`doctor` checks only whether the key variable is present; it never reads the
credential value or makes an API request. For diagnostics before exporting the
real key, prefix the command with
`OPENAI_API_KEY=diagnostic-presence-only`.

The Codex adapter is pinned to `openai-codex==0.144.4`. Its ephemeral home and
permission profile disable approvals, command network access, apps, MCP,
memories, web search, and inherited credentials. See the
[Python SDK reference](https://raw.githubusercontent.com/openai/codex/main/sdk/python/docs/api-reference.md)
and [Codex permissions guide](https://learn.chatgpt.com/docs/permissions).

## Private corpus

Materialize runtime data outside the Git repository:

```sh
uv run rsi corpus verify --profile smoke
uv run rsi corpus verify --profile full
```

The full corpus contains 16 Python micro-repositories:

- 4 parsing and validation tasks
- 4 data-transformation tasks
- 4 algorithmic fixes
- 4 multi-file API-behavior tasks

The split is 8 development, 4 promotion, and 4 terminal-audit tasks. The smoke
profile is 2/1/0. Candidate exports contain only the buggy repository, statement,
and visible tests. Gold patches, hidden inputs, reserved cases, and oracle
outputs remain under the mode-`0700` trusted runtime root.

## Runtime images

Build the solve, gateway, and score images from an immutable Python 3.12
`linux/arm64` base, then freeze the resulting image IDs in the experiment
manifest:

```sh
docker buildx build --platform linux/arm64 --pull=false \
  --build-arg 'PYTHON_BASE=python:3.12.10-slim-bookworm@sha256:<digest>' \
  --file docker/solve.Dockerfile --tag local/rsi-solve:v1 --load .
```

Repeat with `docker/gateway.Dockerfile` and `docker/score.Dockerfile`. Full
commands and image-boundary details are in [docker/README.md](docker/README.md).

The score image intentionally contains neither `rsi.corpus` nor oracle code.
Every hidden case runs as exactly one JSON request in a fresh, networkless
container.

## Operator commands

```text
rsi doctor
rsi corpus verify
rsi baseline --spec SPEC.json --max-usd USD
rsi evolve --experiment ID --iterations N --max-usd USD
rsi resume --experiment ID --max-usd USD
rsi audit --experiment ID --candidate ORGANISM_ID --max-usd USD
rsi inspect [--experiment ID]
rsi report --experiment ID
```

Every API-bearing command requires `--max-usd`; there is no default. Resume and
evolve must repeat the exact budget frozen into the original canonical
manifest. Model IDs, reasoning settings, prices, task-bundle digests, image
digests, the exact 8/4/4 task identities, selection policy, and promotion
thresholds are also frozen.

Static JSON, Markdown, and self-contained HTML reports are written under the
platform-specific application data directory. Use `--data-root` to select a
different trusted location outside the repository.

## Verification

The default suite never calls an API or requires Docker:

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict
```

Live containment tests are opt-in and must run only after OrbStack is started.
They prove that solve containers cannot read the API key, `.git`, database,
archive, private corpus, oracle outputs, or the general internet, and that
fork bombs, output floods, and timeouts are contained.

```sh
export RSI_LIVE_SOLVE_IMAGE='sha256:<64 lowercase hex digits>'
export RSI_LIVE_GATEWAY_IMAGE='sha256:<64 lowercase hex digits>'
export RSI_LIVE_SCORE_IMAGE='sha256:<64 lowercase hex digits>'
RSI_RUN_LIVE_DOCKER=1 uv run pytest -m live_docker tests/live -q
```

The live suite uses a sentinel credential and an organism that never queries
the gateway; it cannot make an OpenAI request.

See [docs/threat-model.md](docs/threat-model.md) and
[docs/operator-guide.md](docs/operator-guide.md) before enabling any paid run.

## Attribution

The organism is a compact, typed adaptation of mini-swe-agent v2 at commit
`a83fcae82d2a08f0ee0c688f9d137b3566c097f8`. The upstream MIT license is
preserved in [LICENSES/mini-swe-agent-MIT.txt](LICENSES/mini-swe-agent-MIT.txt)
and exported with every baseline snapshot.
