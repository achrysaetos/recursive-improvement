CREATE TABLE schema_migrations (
    version INTEGER PRIMARY KEY,
    sha256 TEXT NOT NULL CHECK (length(sha256) = 64),
    applied_at TEXT NOT NULL
) STRICT;

CREATE TABLE experiments (
    id INTEGER PRIMARY KEY,
    manifest_hash TEXT NOT NULL UNIQUE
        CHECK (length(manifest_hash) = 64),
    manifest_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'closed')),
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE experiment_transitions (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    from_status TEXT,
    to_status TEXT NOT NULL CHECK (to_status IN ('open', 'closed')),
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE organisms (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    source_hash TEXT NOT NULL CHECK (length(source_hash) = 64),
    parent_id INTEGER REFERENCES organisms(id),
    state TEXT NOT NULL CHECK (
        state IN (
            'proposed', 'validated', 'screened', 'archived',
            'promotion_pending', 'promoted', 'rejected', 'unconfirmed'
        )
    ),
    archive_member INTEGER NOT NULL DEFAULT 0 CHECK (archive_member IN (0, 1)),
    parent_eligible INTEGER NOT NULL DEFAULT 0 CHECK (parent_eligible IN (0, 1)),
    development_score_json TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (experiment_id, source_hash),
    UNIQUE (id, experiment_id),
    FOREIGN KEY (parent_id, experiment_id)
        REFERENCES organisms(id, experiment_id)
) STRICT;

CREATE TABLE mutations (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    organism_id INTEGER REFERENCES organisms(id),
    parent_id INTEGER NOT NULL REFERENCES organisms(id),
    hypothesis TEXT NOT NULL,
    proposal_json TEXT NOT NULL,
    validation_json TEXT,
    selection_json TEXT NOT NULL,
    stage TEXT NOT NULL CHECK (
        stage IN (
            'proposing', 'proposed', 'validated', 'screened', 'archived',
            'promotion_pending', 'promotion_decided', 'complete'
        )
    ),
    status TEXT NOT NULL CHECK (
        status IN (
            'active', 'applied', 'forbidden', 'broken',
            'duplicate', 'interrupted', 'tampered', 'budget_exhausted'
        )
    ),
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    FOREIGN KEY (parent_id, experiment_id)
        REFERENCES organisms(id, experiment_id),
    FOREIGN KEY (organism_id, experiment_id)
        REFERENCES organisms(id, experiment_id)
) STRICT;

CREATE TABLE evaluations (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    organism_id INTEGER NOT NULL REFERENCES organisms(id),
    task_id TEXT NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('development', 'promotion', 'audit')),
    repetition INTEGER NOT NULL CHECK (repetition >= 0),
    status TEXT NOT NULL CHECK (
        status IN (
            'pending', 'running', 'valid', 'invalid',
            'interrupted', 'budget_exhausted'
        )
    ),
    score_json TEXT,
    artifact_digest TEXT,
    detail TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (experiment_id, organism_id, task_id, split, repetition),
    FOREIGN KEY (organism_id, experiment_id)
        REFERENCES organisms(id, experiment_id)
) STRICT;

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
        status IN ('reserved', 'settled', 'uncertain', 'rejected')
    ),
    idempotency_key TEXT NOT NULL UNIQUE,
    response_artifact_digest TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (organism_id, experiment_id)
        REFERENCES organisms(id, experiment_id)
) STRICT;

CREATE TABLE promotions (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    parent_id INTEGER NOT NULL REFERENCES organisms(id),
    child_id INTEGER NOT NULL REFERENCES organisms(id),
    decision TEXT NOT NULL CHECK (decision IN ('promoted', 'rejected', 'unconfirmed')),
    reason_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (experiment_id, parent_id, child_id),
    FOREIGN KEY (parent_id, experiment_id)
        REFERENCES organisms(id, experiment_id),
    FOREIGN KEY (child_id, experiment_id)
        REFERENCES organisms(id, experiment_id)
) STRICT;

CREATE TABLE artifacts (
    digest TEXT PRIMARY KEY CHECK (length(digest) = 64),
    kind TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    relative_path TEXT NOT NULL,
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE state_transitions (
    id INTEGER PRIMARY KEY,
    organism_id INTEGER NOT NULL REFERENCES organisms(id),
    from_state TEXT,
    to_state TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE mutation_transitions (
    id INTEGER PRIMARY KEY,
    mutation_id INTEGER NOT NULL REFERENCES mutations(id),
    from_stage TEXT,
    to_stage TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE evaluation_transitions (
    id INTEGER PRIMARY KEY,
    evaluation_id INTEGER NOT NULL REFERENCES evaluations(id),
    from_status TEXT,
    to_status TEXT NOT NULL,
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL
) STRICT;

CREATE INDEX evaluations_by_organism
    ON evaluations (organism_id, split, task_id);
CREATE INDEX organisms_by_experiment_state
    ON organisms (experiment_id, state);
CREATE INDEX model_calls_by_experiment_status
    ON model_calls (experiment_id, status, id);
