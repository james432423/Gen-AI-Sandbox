-- DuckDB Schema for PolyQuant Research Layer
-- Compatible with DuckDB 0.10+

-- ─── Markets ──────────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS markets (
    id                  VARCHAR PRIMARY KEY,
    question            TEXT NOT NULL,
    category            VARCHAR(100),
    description         TEXT,
    outcomes            TEXT,               -- JSON array
    resolution_source   TEXT,
    start_time          TIMESTAMPTZ,
    end_time            TIMESTAMPTZ,
    resolution_time     TIMESTAMPTZ,
    resolved            BOOLEAN DEFAULT FALSE,
    resolution_value    DOUBLE,
    active              BOOLEAN DEFAULT TRUE,
    volume_usd          DOUBLE DEFAULT 0.0,
    liquidity_usd       DOUBLE DEFAULT 0.0,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    updated_at          TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS tokens (
    id              VARCHAR PRIMARY KEY,
    market_id       VARCHAR REFERENCES markets(id),
    outcome         VARCHAR(50) NOT NULL,
    outcome_index   INTEGER DEFAULT 0,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- ─── Price & Volume Time Series ───────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS market_snapshots (
    id                  BIGINT PRIMARY KEY,
    market_id           VARCHAR NOT NULL,
    token_id            VARCHAR NOT NULL,
    timestamp           TIMESTAMPTZ NOT NULL,
    price               DOUBLE NOT NULL,
    best_bid            DOUBLE,
    best_ask            DOUBLE,
    spread              DOUBLE,
    price_open          DOUBLE,
    price_high          DOUBLE,
    price_low           DOUBLE,
    price_close         DOUBLE,
    volume_usd          DOUBLE DEFAULT 0.0,
    num_trades          INTEGER DEFAULT 0,
    liquidity_usd       DOUBLE,
    implied_probability DOUBLE,
    log_odds            DOUBLE
);

CREATE SEQUENCE IF NOT EXISTS market_snapshots_id_seq;

CREATE TABLE IF NOT EXISTS trades (
    id              VARCHAR PRIMARY KEY,
    market_id       VARCHAR NOT NULL,
    token_id        VARCHAR NOT NULL,
    timestamp       TIMESTAMPTZ NOT NULL,
    price           DOUBLE NOT NULL,
    size            DOUBLE NOT NULL,
    side            VARCHAR(10),
    usd_volume      DOUBLE,
    aggressor_side  VARCHAR(10),
    tx_hash         VARCHAR(100),
    maker_address   VARCHAR(100),
    taker_address   VARCHAR(100)
);

CREATE TABLE IF NOT EXISTS orderbook_snapshots (
    id                      BIGINT,
    market_id               VARCHAR NOT NULL,
    token_id                VARCHAR NOT NULL,
    timestamp               TIMESTAMPTZ NOT NULL,
    bids                    TEXT,           -- JSON
    asks                    TEXT,           -- JSON
    levels                  INTEGER DEFAULT 10,
    mid_price               DOUBLE,
    spread                  DOUBLE,
    order_book_imbalance    DOUBLE,
    bid_depth_usd           DOUBLE,
    ask_depth_usd           DOUBLE,
    weighted_mid            DOUBLE
);

-- ─── External Data ────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS news_articles (
    id                  VARCHAR PRIMARY KEY,
    source              VARCHAR(100),
    published_at        TIMESTAMPTZ NOT NULL,
    title               TEXT,
    description         TEXT,
    url                 TEXT,
    author              VARCHAR(200),
    sentiment_score     DOUBLE,
    sentiment_magnitude DOUBLE,
    entities            TEXT,           -- JSON
    keywords            TEXT,           -- JSON
    topic_cluster       INTEGER,
    related_market_ids  TEXT,           -- JSON
    relevance_score     DOUBLE,
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS social_mentions (
    id                  VARCHAR PRIMARY KEY,
    platform            VARCHAR(50),
    posted_at           TIMESTAMPTZ NOT NULL,
    text                TEXT,
    author              VARCHAR(200),
    author_followers    INTEGER,
    likes               INTEGER DEFAULT 0,
    reposts             INTEGER DEFAULT 0,
    replies             INTEGER DEFAULT 0,
    engagement_score    DOUBLE,
    sentiment_score     DOUBLE,
    keywords            TEXT,           -- JSON
    related_market_ids  TEXT,           -- JSON
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS google_trends (
    id          BIGINT,
    keyword     VARCHAR(200) NOT NULL,
    market_id   VARCHAR(100),
    timestamp   TIMESTAMPTZ NOT NULL,
    interest    INTEGER,
    UNIQUE (keyword, timestamp)
);

-- ─── Wallet / Flow Data ───────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS wallets (
    address             VARCHAR PRIMARY KEY,
    first_seen          TIMESTAMPTZ,
    last_seen           TIMESTAMPTZ,
    total_trades        INTEGER DEFAULT 0,
    total_volume_usd    DOUBLE DEFAULT 0.0,
    markets_traded      INTEGER DEFAULT 0,
    win_rate            DOUBLE,
    pnl_usd             DOUBLE,
    sharpness_score     DOUBLE,
    predictive_accuracy DOUBLE,
    early_mover_score   DOUBLE,
    cluster_id          INTEGER,
    updated_at          TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS wallet_trades (
    id              BIGINT,
    wallet_address  VARCHAR NOT NULL,
    trade_id        VARCHAR,
    market_id       VARCHAR NOT NULL,
    token_id        VARCHAR,
    timestamp       TIMESTAMPTZ NOT NULL,
    side            VARCHAR(10),
    price           DOUBLE,
    size            DOUBLE,
    usd_value       DOUBLE,
    price_1h_later  DOUBLE,
    price_4h_later  DOUBLE,
    price_24h_later DOUBLE,
    resolution_price DOUBLE,
    trade_pnl_usd   DOUBLE
);

-- ─── Signals & Alpha ──────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS signals (
    id                  BIGINT,
    market_id           VARCHAR NOT NULL,
    token_id            VARCHAR,
    timestamp           TIMESTAMPTZ NOT NULL,
    module              VARCHAR(100),
    signal_type         VARCHAR(100),
    direction           VARCHAR(10),
    strength            DOUBLE,
    expected_edge_bps   DOUBLE,
    horizon_hours       DOUBLE,
    features            TEXT,           -- JSON
    notes               TEXT,
    realized_pnl_bps    DOUBLE,
    was_correct         BOOLEAN,
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS backtest_results (
    id                  BIGINT,
    run_id              VARCHAR NOT NULL,
    module              VARCHAR(100),
    signal_type         VARCHAR(100),
    run_at              TIMESTAMPTZ DEFAULT NOW(),
    params              TEXT,           -- JSON
    total_trades        INTEGER,
    win_rate            DOUBLE,
    sharpe_ratio        DOUBLE,
    calmar_ratio        DOUBLE,
    max_drawdown        DOUBLE,
    annualized_return   DOUBLE,
    total_return        DOUBLE,
    turnover_daily      DOUBLE,
    gross_sharpe        DOUBLE,
    net_sharpe          DOUBLE,
    net_return          DOUBLE,
    oos_sharpe          DOUBLE,
    is_oos_correlation  DOUBLE,
    notes               TEXT
);

-- ─── Indexes ──────────────────────────────────────────────────────────────────

CREATE INDEX IF NOT EXISTS idx_snapshots_market_time ON market_snapshots (market_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_snapshots_token_time ON market_snapshots (token_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_trades_market_time ON trades (market_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_trades_maker ON trades (maker_address);
CREATE INDEX IF NOT EXISTS idx_ob_market_time ON orderbook_snapshots (market_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_signals_market_time ON signals (market_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_wallets_sharpness ON wallets (sharpness_score);
CREATE INDEX IF NOT EXISTS idx_wt_wallet_time ON wallet_trades (wallet_address, timestamp);
