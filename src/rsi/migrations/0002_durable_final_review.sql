INSERT INTO artifacts(digest, kind, size_bytes, relative_path, created_at)
SELECT DISTINCT
    response_artifact_digest,
    'legacy-model-response',
    0,
    'legacy/model-responses/' || response_artifact_digest || '.json',
    created_at
FROM model_calls
WHERE response_artifact_digest IS NOT NULL
ON CONFLICT(digest) DO NOTHING;

INSERT INTO artifacts(digest, kind, size_bytes, relative_path, created_at)
SELECT DISTINCT
    artifact_digest,
    'legacy-evaluation-result',
    0,
    'legacy/evaluations/' || artifact_digest || '.json',
    created_at
FROM evaluations
WHERE artifact_digest IS NOT NULL
ON CONFLICT(digest) DO NOTHING;

ALTER TABLE organisms
    ADD COLUMN source_artifact_digest TEXT REFERENCES artifacts(digest);

ALTER TABLE mutations ADD COLUMN iteration INTEGER;

UPDATE mutations
SET iteration = CAST(
    substr(
        idempotency_key,
        instr(idempotency_key, ':iteration:') + length(':iteration:')
    ) AS INTEGER
)
WHERE instr(idempotency_key, ':iteration:') > 0;

CREATE UNIQUE INDEX mutations_by_experiment_iteration
    ON mutations (experiment_id, iteration);

CREATE TRIGGER mutations_require_iteration_insert
BEFORE INSERT ON mutations
WHEN NEW.iteration IS NULL OR typeof(NEW.iteration) != 'integer' OR NEW.iteration < 0
BEGIN
    SELECT RAISE(ABORT, 'mutation iteration must be a non-negative integer');
END;

CREATE TRIGGER mutations_require_iteration_update
BEFORE UPDATE OF iteration ON mutations
WHEN NEW.iteration IS NULL OR typeof(NEW.iteration) != 'integer' OR NEW.iteration < 0
BEGIN
    SELECT RAISE(ABORT, 'mutation iteration must be a non-negative integer');
END;

ALTER TABLE evaluation_transitions RENAME TO evaluation_transitions_v1;
ALTER TABLE evaluations RENAME TO evaluations_v1;

CREATE TABLE evaluations (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    organism_id INTEGER NOT NULL REFERENCES organisms(id),
    task_id TEXT NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('development', 'promotion', 'audit')),
    repetition INTEGER NOT NULL CHECK (repetition >= 0),
    purpose TEXT NOT NULL CHECK (
        purpose IN ('development', 'promotion', 'replay', 'audit')
    ),
    case_set TEXT NOT NULL CHECK (case_set IN ('hidden', 'reserved')),
    status TEXT NOT NULL CHECK (
        status IN (
            'pending', 'running', 'valid', 'invalid',
            'interrupted', 'budget_exhausted'
        )
    ),
    score_json TEXT,
    artifact_digest TEXT REFERENCES artifacts(digest),
    detail TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CHECK (
        (split = 'development' AND purpose = 'development' AND case_set = 'hidden')
        OR (split = 'promotion' AND purpose = 'promotion' AND case_set = 'hidden')
        OR (split = 'promotion' AND purpose = 'replay' AND case_set = 'reserved')
        OR (split = 'audit' AND purpose = 'audit' AND case_set = 'hidden')
    ),
    UNIQUE (
        experiment_id, organism_id, task_id, split, repetition,
        purpose, case_set
    ),
    FOREIGN KEY (organism_id, experiment_id)
        REFERENCES organisms(id, experiment_id)
) STRICT;

INSERT INTO evaluations(
    id, experiment_id, organism_id, task_id, split, repetition,
    purpose, case_set, status, score_json, artifact_digest, detail,
    created_at, updated_at
)
SELECT
    id, experiment_id, organism_id, task_id, split, repetition,
    split, 'hidden', status, score_json, artifact_digest, detail,
    created_at, updated_at
FROM evaluations_v1;

CREATE TABLE evaluation_transitions (
    id INTEGER PRIMARY KEY,
    evaluation_id INTEGER NOT NULL REFERENCES evaluations(id),
    from_status TEXT,
    to_status TEXT NOT NULL,
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL
) STRICT;

INSERT INTO evaluation_transitions(
    id, evaluation_id, from_status, to_status, detail, created_at
)
SELECT id, evaluation_id, from_status, to_status, detail, created_at
FROM evaluation_transitions_v1;

DROP TABLE evaluation_transitions_v1;
DROP TABLE evaluations_v1;

CREATE INDEX evaluations_by_organism
    ON evaluations (organism_id, split, purpose, task_id, repetition);

CREATE TABLE causal_replays (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    mutation_id INTEGER NOT NULL REFERENCES mutations(id),
    parent_id INTEGER NOT NULL,
    child_id INTEGER NOT NULL,
    task_id TEXT NOT NULL,
    reproduced INTEGER NOT NULL CHECK (reproduced IN (0, 1)),
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (mutation_id, task_id),
    FOREIGN KEY (parent_id, experiment_id)
        REFERENCES organisms(id, experiment_id),
    FOREIGN KEY (child_id, experiment_id)
        REFERENCES organisms(id, experiment_id)
) STRICT;

CREATE INDEX causal_replays_by_experiment
    ON causal_replays (experiment_id, mutation_id, task_id);

ALTER TABLE model_calls RENAME TO model_calls_v1;

CREATE TABLE model_calls (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    organism_id INTEGER REFERENCES organisms(id),
    phase TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    max_input_tokens INTEGER NOT NULL CHECK (max_input_tokens >= 0),
    max_output_tokens INTEGER NOT NULL CHECK (max_output_tokens >= 0),
    input_tokens INTEGER NOT NULL CHECK (input_tokens >= 0),
    cached_input_tokens INTEGER NOT NULL CHECK (cached_input_tokens >= 0),
    output_tokens INTEGER NOT NULL CHECK (output_tokens >= 0),
    reserved_usd TEXT NOT NULL,
    actual_usd TEXT,
    status TEXT NOT NULL CHECK (
        status IN ('reserved', 'inflight', 'settled', 'uncertain', 'rejected')
    ),
    idempotency_key TEXT NOT NULL UNIQUE,
    response_artifact_digest TEXT REFERENCES artifacts(digest),
    created_at TEXT NOT NULL,
    FOREIGN KEY (organism_id, experiment_id)
        REFERENCES organisms(id, experiment_id)
) STRICT;

INSERT INTO model_calls(
    id, experiment_id, organism_id, phase, provider, model,
    max_input_tokens, max_output_tokens,
    input_tokens, cached_input_tokens, output_tokens,
    reserved_usd, actual_usd, status, idempotency_key,
    response_artifact_digest, created_at
)
SELECT
    id, experiment_id, organism_id, phase, provider, model,
    max_input_tokens, max_output_tokens,
    input_tokens, cached_input_tokens, output_tokens,
    reserved_usd, actual_usd, status, idempotency_key,
    response_artifact_digest, created_at
FROM model_calls_v1;

DROP TABLE model_calls_v1;

CREATE INDEX model_calls_by_experiment_status
    ON model_calls (experiment_id, status, id);
