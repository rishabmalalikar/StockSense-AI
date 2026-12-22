-- Point-in-time index constituent intervals, sourced from a documented reconstruction.
CREATE TABLE IF NOT EXISTS index_membership_history (
    index_name TEXT NOT NULL,
    symbol TEXT NOT NULL,
    valid_from DATE NOT NULL,
    valid_to DATE,
    source TEXT NOT NULL,
    source_url TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (index_name, symbol, valid_from),
    CHECK (valid_to IS NULL OR valid_to > valid_from)
);

CREATE INDEX IF NOT EXISTS idx_index_membership_date
    ON index_membership_history (index_name, valid_from, valid_to);
