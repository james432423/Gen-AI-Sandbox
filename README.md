# PolyQuant — Institutional-Grade Prediction Market Research System

> A modular, production-ready quantitative research framework for discovering persistent statistical edges in prediction markets using only publicly available data.

---

## Overview

PolyQuant is a research-first system designed to systematically discover:

- **Structural inefficiencies** between logically related markets
- **Behavioral biases** (overreaction, favorite-longshot, anchoring)
- **Liquidity distortions** in low-depth prediction markets
- **Cross-market mispricings** via constraint satisfaction
- **Information lead/lag** from public news, sentiment, and social data
- **Regime-based volatility patterns** for timing and sizing

Primary venue: **Polymarket** (CLOB-based prediction market on Polygon)

---

## Architecture

```
polyquant/
├── config/                    # YAML configuration files
├── data/
│   ├── ingest/                # Data collectors (Polymarket, news, sentiment)
│   ├── storage/               # Database models, migrations, ORM
│   └── pipeline/              # ETL orchestration
├── modules/
│   ├── information_lead_lag/  # Granger, transfer entropy, cross-correlation
│   ├── behavioral_bias/       # Overreaction, anchoring, favorite-longshot
│   ├── microstructure/        # Order book, flow toxicity, spread analysis
│   ├── cross_market_arb/      # Constraint solver, mispricing scanner
│   ├── flow_analysis/         # Wallet clustering, sharp detection
│   └── volatility_regime/     # HMM, vol clustering, event compression
├── alpha_eval/                # Backtesting, walk-forward, Kelly sizing
├── signal_engine/             # Signal blending, ensemble, regime weighting
├── dashboard/                 # Streamlit monitoring dashboard
├── notebooks/                 # Research Jupyter notebooks
├── tests/                     # Unit + integration tests
└── scripts/                   # CLI entry points
```

---

## Quick Start

```bash
# 1. Clone and install
git clone <repo>
cd polyquant
pip install -e ".[dev]"

# 2. Configure
cp config/settings.example.yaml config/settings.yaml
# Edit settings.yaml with your API keys and DB credentials

# 3. Initialize database
python scripts/init_db.py

# 4. Run data ingestion
python scripts/ingest.py --markets all --lookback 90d

# 5. Run edge discovery
python scripts/run_modules.py --all

# 6. Launch dashboard
streamlit run dashboard/app.py

# OR: Docker (recommended for production)
docker-compose up -d
```

---

## Edge Discovery Modules

| Module | Research Question | Key Methods |
|--------|------------------|-------------|
| **Information Lead/Lag** | Does public data lead market prices? | Granger causality, transfer entropy |
| **Behavioral Bias** | Do markets overreact/underreact? | Mean reversion tests, bias regressions |
| **Microstructure** | Can order book state predict returns? | OBI, volume imbalance, flow toxicity |
| **Cross-Market Arb** | Are related markets internally consistent? | Constraint solver, probability arithmetic |
| **Flow Analysis** | Do "sharp" wallets predict moves? | Wallet clustering, early mover detection |
| **Volatility & Regime** | Are market regimes predictable? | HMM, GARCH, event-time compression |

---

## Alpha Evaluation Framework

Every signal is evaluated via:

1. **Out-of-sample testing** — train/test splits with strict time separation
2. **Walk-forward validation** — rolling window backtests
3. **Transaction cost sensitivity** — slippage-adjusted returns
4. **Kelly sizing simulation** — optimal position sizing
5. **Signal decay analysis** — half-life and stability metrics
6. **Capacity constraints** — maximum position given market depth

Signals are **rejected** if they:
- Collapse after realistic transaction costs
- Disappear out-of-sample
- Show signs of data snooping / overfitting

---

## Data Sources

| Source | Type | Method |
|--------|------|--------|
| Polymarket CLOB API | Price, volume, order book | REST + WebSocket |
| Polymarket Subgraph | Historical trades, resolution | GraphQL |
| Polygon blockchain | Wallet-level flows | RPC / The Graph |
| NewsAPI / GDELT | News timestamps | REST |
| Twitter/X API | Social sentiment | REST |
| Google Trends | Search interest | Pytrends |
| Kalshi / Metaculus | Cross-venue prices | REST |

---

## Database

- **DuckDB** — analytical research layer (fast columnar queries)
- **PostgreSQL + TimescaleDB** — production time-series store
- Both support the same schema via SQLAlchemy + abstraction layer

---

## Requirements

- Python 3.11+
- PostgreSQL 15+ with TimescaleDB (optional for production)
- Docker + Docker Compose (for full deployment)

---

## Disclaimer

This system uses only **publicly available data**. It does not use non-public information, insider knowledge, or unauthorized API access. All research is conducted for statistical discovery purposes only. Use in accordance with applicable laws and platform terms of service.

---

## License

MIT
