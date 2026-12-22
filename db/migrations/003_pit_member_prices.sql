-- Historical point-in-time constituent prices kept separate from the current clean snapshot.
CREATE TABLE IF NOT EXISTS pit_member_prices (
    symbol TEXT NOT NULL,
    trade_date DATE NOT NULL,
    open NUMERIC(18, 6),
    high NUMERIC(18, 6),
    low NUMERIC(18, 6),
    close NUMERIC(18, 6),
    volume BIGINT CHECK (volume IS NULL OR volume >= 0),
    price_was_filled BOOLEAN NOT NULL DEFAULT FALSE,
    source_name TEXT NOT NULL DEFAULT 'Yahoo Finance adjusted daily prices',
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (symbol, trade_date),
    CHECK (close IS NULL OR close > 0)
);

CREATE INDEX IF NOT EXISTS idx_pit_member_prices_trade_date
    ON pit_member_prices (trade_date, symbol);

CREATE TABLE IF NOT EXISTS pit_member_price_quality (
    symbol TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('pass', 'warn', 'fail')),
    rows INTEGER NOT NULL,
    history_days INTEGER NOT NULL,
    missing_trading_days INTEGER NOT NULL,
    missing_pct NUMERIC(9, 6) NOT NULL,
    moves_over_40pct INTEGER NOT NULL,
    excluded_from_clean BOOLEAN NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    audited_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
