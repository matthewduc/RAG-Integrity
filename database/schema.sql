CREATE TABLE IF NOT EXISTS trusted_documents (
    document_id VARCHAR(100) NOT NULL,
    version VARCHAR(50) NOT NULL,
    status VARCHAR(30) NOT NULL,
    sha256 CHAR(64) NOT NULL,
    filename VARCHAR(255) NOT NULL,
    source_path TEXT NOT NULL,
    effective_date DATE,
    registered_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    PRIMARY KEY (document_id, version),

    CONSTRAINT valid_document_status
        CHECK (status IN ('approved', 'pending', 'revoked'))
);