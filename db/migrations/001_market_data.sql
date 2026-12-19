CREATE TABLE IF NOT EXISTS instruments (
    symbol TEXT PRIMARY KEY,
    company_name TEXT NOT NULL,
    sector TEXT NOT NULL,
    provider_ticker TEXT NOT NULL UNIQUE,
    instrument_type TEXT NOT NULL CHECK (instrument_type IN ('STOCK', 'INDEX')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('RUNNING', 'COMPLETED')),
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    symbols_requested INTEGER NOT NULL DEFAULT 0,
    source_rows_written BIGINT NOT NULL DEFAULT 0,
    clean_rows_written BIGINT NOT NULL DEFAULT 0
);

-- These are the adjusted OHLCV values returned by yfinance (not exchange raw ticks).
CREATE TABLE IF NOT EXISTS source_prices (
    symbol TEXT NOT NULL REFERENCES instruments(symbol),
    trade_date DATE NOT NULL,
    open NUMERIC(18, 6),
    high NUMERIC(18, 6),
    low NUMERIC(18, 6),
    close NUMERIC(18, 6),
    volume BIGINT CHECK (volume IS NULL OR volume >= 0),
    ingestion_run_id BIGINT NOT NULL REFERENCES ingestion_runs(run_id),
    PRIMARY KEY (symbol, trade_date)
);

CREATE TABLE IF NOT EXISTS clean_prices (
    symbol TEXT NOT NULL REFERENCES instruments(symbol),
    trade_date DATE NOT NULL,
    open NUMERIC(18, 6),
    high NUMERIC(18, 6),
    low NUMERIC(18, 6),
    close NUMERIC(18, 6),
    volume BIGINT CHECK (volume IS NULL OR volume >= 0),
    price_was_filled BOOLEAN NOT NULL DEFAULT FALSE,
    ingestion_run_id BIGINT NOT NULL REFERENCES ingestion_runs(run_id),
    PRIMARY KEY (symbol, trade_date)
);

CREATE TABLE IF NOT EXISTS quality_report (
    run_id BIGINT NOT NULL REFERENCES ingestion_runs(run_id),
    symbol TEXT NOT NULL REFERENCES instruments(symbol),
    status TEXT NOT NULL CHECK (status IN ('pass', 'warn', 'fail')),
    rows INTEGER NOT NULL,
    history_days INTEGER NOT NULL,
    duplicate_dates INTEGER NOT NULL,
    missing_trading_days INTEGER NOT NULL,
    missing_pct NUMERIC(9, 6) NOT NULL,
    nan_open INTEGER NOT NULL,
    nan_high INTEGER NOT NULL,
    nan_low INTEGER NOT NULL,
    nan_close INTEGER NOT NULL,
    nan_volume INTEGER NOT NULL,
    nonpositive_price_rows INTEGER NOT NULL,
    high_below_low_rows INTEGER NOT NULL,
    moves_over_40pct INTEGER NOT NULL,
    max_zero_volume_streak INTEGER NOT NULL,
    long_horizon_eligible BOOLEAN NOT NULL,
    dropped_for_missing_data BOOLEAN NOT NULL,
    excluded_from_clean BOOLEAN NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, symbol)
);

CREATE INDEX IF NOT EXISTS idx_clean_prices_trade_date ON clean_prices (trade_date, symbol);
CREATE INDEX IF NOT EXISTS idx_source_prices_trade_date ON source_prices (trade_date, symbol);

