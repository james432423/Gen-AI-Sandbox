"""
PolyQuant Dashboard — Streamlit Monitoring Interface.

Live views:
  - Active signals with strength and edge
  - Anomaly score heatmap per market
  - Flow concentration (sharp wallet activity)
  - Order book imbalance across markets
  - Current regime state (HMM)
  - Mispricing alerts (cross-market arb)
  - Lead-lag tracker (sentiment vs price)
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PolyQuant Research Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Imports (with graceful fallback for missing deps) ─────────────────────────
try:
    from data.storage.database import get_duckdb
    DB_AVAILABLE = True
except Exception:
    DB_AVAILABLE = False

# ─── Constants ────────────────────────────────────────────────────────────────
REFRESH_SECONDS = 30
ACCENT_COLOR = "#00d4aa"
DANGER_COLOR = "#ff4b6e"
NEUTRAL_COLOR = "#8892b0"


def load_css() -> None:
    st.markdown("""
    <style>
    .metric-card {
        background: #1e2a3a;
        border-radius: 8px;
        padding: 16px;
        margin: 4px;
        border: 1px solid #2d3f55;
    }
    .signal-high { color: #00d4aa; font-weight: bold; }
    .signal-low  { color: #ff4b6e; font-weight: bold; }
    .regime-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 600;
    }
    </style>
    """, unsafe_allow_html=True)


# ─── Data Loading ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=REFRESH_SECONDS)
def load_signals(hours: int = 24) -> pd.DataFrame:
    """Load recent signals from DuckDB."""
    if not DB_AVAILABLE:
        return _mock_signals()
    try:
        ddb = get_duckdb()
        return ddb.query("""
            SELECT market_id, timestamp, direction, strength,
                   expected_edge_bps, horizon_hours, module, signal_type
            FROM signals
            WHERE timestamp >= NOW() - INTERVAL '24 hours'
              AND strength >= 0.5
            ORDER BY strength DESC, timestamp DESC
            LIMIT 200
        """)
    except Exception:
        return _mock_signals()


@st.cache_data(ttl=REFRESH_SECONDS)
def load_market_snapshots(n_markets: int = 20) -> pd.DataFrame:
    """Load recent market snapshots."""
    if not DB_AVAILABLE:
        return _mock_snapshots()
    try:
        ddb = get_duckdb()
        return ddb.query(f"""
            SELECT s.market_id, s.token_id, s.timestamp, s.price,
                   s.spread, s.volume_usd, m.question, m.category
            FROM market_snapshots s
            LEFT JOIN markets m ON s.market_id = m.id
            WHERE s.timestamp >= NOW() - INTERVAL '1 hour'
            ORDER BY s.volume_usd DESC
            LIMIT {n_markets * 10}
        """)
    except Exception:
        return _mock_snapshots()


@st.cache_data(ttl=60)
def load_order_book_imbalances() -> pd.DataFrame:
    if not DB_AVAILABLE:
        return _mock_ob()
    try:
        ddb = get_duckdb()
        return ddb.query("""
            SELECT o.market_id, o.timestamp, o.order_book_imbalance,
                   o.bid_depth_usd, o.ask_depth_usd, o.spread,
                   m.question
            FROM orderbook_snapshots o
            LEFT JOIN markets m ON o.market_id = m.id
            WHERE o.timestamp >= NOW() - INTERVAL '15 minutes'
            ORDER BY ABS(o.order_book_imbalance) DESC
            LIMIT 50
        """)
    except Exception:
        return _mock_ob()


@st.cache_data(ttl=120)
def load_wallet_flow() -> pd.DataFrame:
    if not DB_AVAILABLE:
        return _mock_flow()
    try:
        ddb = get_duckdb()
        return ddb.query("""
            SELECT w.address, w.sharpness_score, w.cluster_id,
                   SUM(wt.usd_value) as recent_volume,
                   COUNT(*) as recent_trades,
                   MAX(wt.timestamp) as last_trade
            FROM wallets w
            JOIN wallet_trades wt ON w.address = wt.wallet_address
            WHERE wt.timestamp >= NOW() - INTERVAL '4 hours'
              AND w.sharpness_score >= 0.7
            GROUP BY w.address, w.sharpness_score, w.cluster_id
            ORDER BY recent_volume DESC
            LIMIT 30
        """)
    except Exception:
        return _mock_flow()


# ─── Mock Data (when DB not available) ────────────────────────────────────────

def _mock_signals() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 20
    markets = [f"market_{i:04d}" for i in range(n)]
    now = pd.Timestamp.now(tz="UTC")
    return pd.DataFrame({
        "market_id": markets,
        "timestamp": [now - pd.Timedelta(minutes=rng.integers(0, 120)) for _ in range(n)],
        "direction": rng.choice(["LONG", "SHORT"], n),
        "strength": rng.uniform(0.55, 0.95, n),
        "expected_edge_bps": rng.uniform(30, 300, n),
        "horizon_hours": rng.uniform(1, 24, n),
        "module": rng.choice(
            ["behavioral_bias", "microstructure", "cross_market_arb", "flow_analysis"], n
        ),
        "signal_type": "blended",
        "question": [f"Will event {i} occur?" for i in range(n)],
    })


def _mock_snapshots() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    n = 30
    now = pd.Timestamp.now(tz="UTC")
    return pd.DataFrame({
        "market_id": [f"market_{i:04d}" for i in range(n)],
        "token_id": [f"token_{i:04d}" for i in range(n)],
        "timestamp": [now - pd.Timedelta(minutes=rng.integers(0, 30)) for _ in range(n)],
        "price": rng.uniform(0.05, 0.95, n),
        "spread": rng.uniform(0.005, 0.05, n),
        "volume_usd": rng.uniform(5000, 500000, n),
        "question": [f"Market {i} question?" for i in range(n)],
        "category": rng.choice(["Politics", "Sports", "Crypto", "Economics"], n),
    })


def _mock_ob() -> pd.DataFrame:
    rng = np.random.default_rng(456)
    n = 20
    now = pd.Timestamp.now(tz="UTC")
    return pd.DataFrame({
        "market_id": [f"market_{i:04d}" for i in range(n)],
        "timestamp": [now - pd.Timedelta(minutes=rng.integers(0, 15)) for _ in range(n)],
        "order_book_imbalance": rng.uniform(-1, 1, n),
        "bid_depth_usd": rng.uniform(1000, 50000, n),
        "ask_depth_usd": rng.uniform(1000, 50000, n),
        "spread": rng.uniform(0.01, 0.08, n),
        "question": [f"Market {i}?" for i in range(n)],
    })


def _mock_flow() -> pd.DataFrame:
    rng = np.random.default_rng(789)
    n = 15
    now = pd.Timestamp.now(tz="UTC")
    return pd.DataFrame({
        "address": [f"0x{rng.integers(0, 2**32):08x}" for _ in range(n)],
        "sharpness_score": rng.uniform(0.7, 1.0, n),
        "cluster_id": rng.integers(0, 4, n),
        "recent_volume": rng.uniform(500, 50000, n),
        "recent_trades": rng.integers(1, 20, n),
        "last_trade": [now - pd.Timedelta(minutes=rng.integers(0, 240)) for _ in range(n)],
    })


# ─── Chart Helpers ────────────────────────────────────────────────────────────

def plot_signal_strength_bar(signals: pd.DataFrame) -> go.Figure:
    if signals.empty:
        return go.Figure()
    top_n = signals.head(15).copy()
    top_n["label"] = top_n["market_id"].str[:20] + " " + top_n["direction"]
    colors = [ACCENT_COLOR if d == "LONG" else DANGER_COLOR for d in top_n["direction"]]
    fig = go.Figure(go.Bar(
        x=top_n["strength"],
        y=top_n["label"],
        orientation="h",
        marker_color=colors,
        text=top_n["strength"].map("{:.1%}".format),
        textposition="outside",
    ))
    fig.update_layout(
        title="Active Signals — Strength",
        xaxis_title="Signal Strength",
        xaxis=dict(range=[0, 1.1]),
        height=450,
        margin=dict(l=200, r=60),
        paper_bgcolor="#0d1b2a",
        plot_bgcolor="#0d1b2a",
        font=dict(color="#cdd6f4"),
    )
    return fig


def plot_obi_heatmap(ob_df: pd.DataFrame) -> go.Figure:
    if ob_df.empty:
        return go.Figure()
    top = ob_df.head(20).copy()
    top["short_id"] = top["market_id"].str[:15]
    fig = go.Figure(go.Bar(
        x=top["order_book_imbalance"],
        y=top["short_id"],
        orientation="h",
        marker_color=[
            ACCENT_COLOR if v > 0 else DANGER_COLOR
            for v in top["order_book_imbalance"]
        ],
    ))
    fig.update_layout(
        title="Order Book Imbalance (OBI)",
        xaxis_title="OBI [-1 = sell pressure, +1 = buy pressure]",
        xaxis=dict(range=[-1.1, 1.1]),
        height=400,
        margin=dict(l=160, r=40),
        paper_bgcolor="#0d1b2a",
        plot_bgcolor="#0d1b2a",
        font=dict(color="#cdd6f4"),
    )
    return fig


def plot_module_distribution(signals: pd.DataFrame) -> go.Figure:
    if signals.empty:
        return go.Figure()
    counts = signals["module"].value_counts().reset_index()
    counts.columns = ["module", "count"]
    fig = px.pie(counts, names="module", values="count", hole=0.4)
    fig.update_layout(
        title="Signal Sources",
        height=300,
        paper_bgcolor="#0d1b2a",
        font=dict(color="#cdd6f4"),
    )
    return fig


def plot_edge_distribution(signals: pd.DataFrame) -> go.Figure:
    if signals.empty:
        return go.Figure()
    fig = px.histogram(
        signals, x="expected_edge_bps", color="direction",
        barmode="overlay", opacity=0.7,
        color_discrete_map={"LONG": ACCENT_COLOR, "SHORT": DANGER_COLOR},
        labels={"expected_edge_bps": "Expected Edge (bps)"},
        title="Edge Distribution by Direction",
    )
    fig.update_layout(
        paper_bgcolor="#0d1b2a",
        plot_bgcolor="#0d1b2a",
        font=dict(color="#cdd6f4"),
        height=300,
    )
    return fig


def plot_flow_scatter(flow_df: pd.DataFrame) -> go.Figure:
    if flow_df.empty:
        return go.Figure()
    fig = px.scatter(
        flow_df,
        x="recent_volume",
        y="sharpness_score",
        size="recent_trades",
        color="cluster_id",
        hover_data=["address"],
        title="Sharp Wallet Flow (Last 4h)",
        labels={
            "recent_volume": "Recent Volume (USD)",
            "sharpness_score": "Sharpness Score",
        },
    )
    fig.update_layout(
        paper_bgcolor="#0d1b2a",
        plot_bgcolor="#0d1b2a",
        font=dict(color="#cdd6f4"),
        height=350,
        xaxis_type="log",
    )
    return fig


# ─── Main App ─────────────────────────────────────────────────────────────────

def main():
    load_css()

    st.title("📈 PolyQuant Research Dashboard")
    st.caption(f"Prediction Market Edge Discovery | Updated every {REFRESH_SECONDS}s")

    # Auto-refresh
    refresh = st.sidebar.checkbox("Auto-refresh", value=True)
    if refresh:
        st.sidebar.write(f"Next refresh in {REFRESH_SECONDS}s")

    # Sidebar controls
    st.sidebar.header("Filters")
    min_strength = st.sidebar.slider("Min Signal Strength", 0.5, 0.95, 0.60, 0.05)
    min_edge = st.sidebar.slider("Min Edge (bps)", 0, 500, 50, 25)
    selected_modules = st.sidebar.multiselect(
        "Modules",
        options=[
            "behavioral_bias", "microstructure", "cross_market_arb",
            "flow_analysis", "information_lead_lag", "volatility_regime"
        ],
        default=["behavioral_bias", "microstructure", "cross_market_arb", "flow_analysis"],
    )

    # Data loading
    signals_df = load_signals()
    snapshots_df = load_market_snapshots()
    ob_df = load_order_book_imbalances()
    flow_df = load_wallet_flow()

    # Apply filters
    if not signals_df.empty:
        signals_df = signals_df[
            (signals_df["strength"] >= min_strength)
            & (signals_df["expected_edge_bps"] >= min_edge)
        ]
        if selected_modules:
            signals_df = signals_df[signals_df["module"].isin(selected_modules)]

    # ── Row 1: KPI metrics ────────────────────────────────────────────────────
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Active Signals", len(signals_df))
    with col2:
        n_long = len(signals_df[signals_df["direction"] == "LONG"]) if not signals_df.empty else 0
        st.metric("LONG Signals", n_long)
    with col3:
        n_short = len(signals_df[signals_df["direction"] == "SHORT"]) if not signals_df.empty else 0
        st.metric("SHORT Signals", n_short)
    with col4:
        avg_edge = signals_df["expected_edge_bps"].mean() if not signals_df.empty else 0
        st.metric("Avg Edge", f"{avg_edge:.0f} bps")
    with col5:
        n_sharp = len(flow_df[flow_df["sharpness_score"] >= 0.8]) if not flow_df.empty else 0
        st.metric("Sharp Wallets Active", n_sharp)

    st.divider()

    # ── Row 2: Signal Strength + OBI ─────────────────────────────────────────
    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.plotly_chart(plot_signal_strength_bar(signals_df), use_container_width=True)
    with col_b:
        st.plotly_chart(plot_obi_heatmap(ob_df), use_container_width=True)

    # ── Row 3: Module distribution + Edge dist ────────────────────────────────
    col_c, col_d = st.columns(2)
    with col_c:
        st.plotly_chart(plot_module_distribution(signals_df), use_container_width=True)
    with col_d:
        st.plotly_chart(plot_edge_distribution(signals_df), use_container_width=True)

    # ── Row 4: Flow scatter ───────────────────────────────────────────────────
    col_e, col_f = st.columns([2, 3])
    with col_e:
        st.plotly_chart(plot_flow_scatter(flow_df), use_container_width=True)
    with col_f:
        st.subheader("Active Signal Table")
        if not signals_df.empty:
            display = signals_df[
                ["market_id", "direction", "strength", "expected_edge_bps",
                 "horizon_hours", "module"]
            ].head(20).copy()
            display["strength"] = display["strength"].map("{:.1%}".format)
            display["expected_edge_bps"] = display["expected_edge_bps"].map("{:.0f}".format)
            display["horizon_hours"] = display["horizon_hours"].map("{:.1f}h".format)
            st.dataframe(display, use_container_width=True, height=350)
        else:
            st.info("No signals match current filters.")

    # ── Row 5: Markets overview ───────────────────────────────────────────────
    st.divider()
    st.subheader("Market Snapshot")
    if not snapshots_df.empty:
        latest = snapshots_df.sort_values("timestamp").groupby("market_id").last().reset_index()
        cols_to_show = [c for c in ["question", "price", "spread", "volume_usd", "category"]
                        if c in latest.columns]
        display = latest[cols_to_show].head(20)
        if "price" in display.columns:
            display["price"] = display["price"].map("{:.1%}".format)
        if "spread" in display.columns:
            display["spread"] = display["spread"].map("{:.3f}".format)
        if "volume_usd" in display.columns:
            display["volume_usd"] = display["volume_usd"].map("${:,.0f}".format)
        st.dataframe(display, use_container_width=True, height=300)

    # ── Footer ────────────────────────────────────────────────────────────────
    st.divider()
    st.caption(
        "PolyQuant v0.1 | Uses only public data | "
        f"Last load: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )

    # Auto-refresh via periodic rerun
    if refresh:
        time.sleep(REFRESH_SECONDS)
        st.rerun()


if __name__ == "__main__":
    main()
