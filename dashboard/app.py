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
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
CLOB_BASE = "https://clob.polymarket.com"
GAMMA_BASE = "https://gamma-api.polymarket.com"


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


# ─── Live Polymarket API Data ─────────────────────────────────────────────────

@st.cache_data(ttl=60)
def fetch_live_markets(max_markets: int = 30, min_volume: float = 10_000) -> pd.DataFrame:
    """Fetch live markets from Polymarket Gamma API."""
    try:
        resp = httpx.get(
            f"{GAMMA_BASE}/markets",
            params={"active": True, "closed": False, "limit": max_markets * 2},
            timeout=15.0,
        )
        raw = resp.json() if isinstance(resp.json(), list) else resp.json().get("data", [])
        rows = []
        for m in raw:
            vol = float(m.get("volume", 0) or 0)
            if vol < min_volume:
                continue
            raw_tids = m.get("clobTokenIds", "[]")
            tids = json.loads(raw_tids) if isinstance(raw_tids, str) else (raw_tids or [])
            price = m.get("lastTradePrice") or m.get("bestAsk")
            rows.append({
                "market_id": (m.get("conditionId") or m.get("id", ""))[:42],
                "question": m.get("question", "")[:80],
                "category": m.get("category", "Other"),
                "price": float(price) if price else None,
                "volume_usd": vol,
                "liquidity_usd": float(m.get("liquidity", 0) or 0),
                "token_id": tids[0] if tids else None,
                "token_id_no": tids[1] if len(tids) > 1 else None,
                "end_date": m.get("endDate", m.get("endDateIso", "")),
            })
        df = pd.DataFrame(rows[:max_markets])
        return df if not df.empty else pd.DataFrame()
    except Exception as e:
        return pd.DataFrame()


@st.cache_data(ttl=60)
def fetch_live_order_books(token_ids: list[str], max_tokens: int = 15) -> pd.DataFrame:
    """Fetch live order book imbalances from CLOB API."""
    from modules.microstructure.order_book import compute_order_book_features, parse_order_book_levels

    rows = []
    for token_id in token_ids[:max_tokens]:
        if not token_id:
            continue
        try:
            resp = httpx.get(
                f"{CLOB_BASE}/book",
                params={"token_id": token_id},
                timeout=10.0,
            )
            if resp.status_code != 200:
                continue
            ob = resp.json()
            bids_raw = ob.get("bids", [])
            asks_raw = ob.get("asks", [])
            bids, asks = parse_order_book_levels(bids_raw, asks_raw, levels=10)
            if not bids and not asks:
                continue
            f = compute_order_book_features(bids, asks, token_id=token_id)
            rows.append({
                "token_id": token_id[:20] + "...",
                "order_book_imbalance": round(f.order_book_imbalance, 3),
                "spread_bps": round(f.spread_bps, 1),
                "bid_depth_usd": round(f.bid_depth_l5, 0),
                "ask_depth_usd": round(f.ask_depth_l5, 0),
                "depth_ratio": round(f.depth_ratio, 2),
                "has_cliff": f.liquidity_cliff_bid or f.liquidity_cliff_ask,
                "mid_price": round(f.weighted_mid if f.weighted_mid > 0 else
                                   (f.microprice if f.microprice > 0 else 0), 4),
            })
            time.sleep(0.25)
        except Exception:
            continue
    return pd.DataFrame(rows)


@st.cache_data(ttl=120)
def fetch_live_arb_opportunities(markets_df: pd.DataFrame) -> pd.DataFrame:
    """Detect cross-market arb opportunities from live market data."""
    from modules.cross_market_arb.constraint_solver import MarketNode, MispricingScanner

    if markets_df.empty:
        return pd.DataFrame()

    scanner = MispricingScanner(min_edge_bps=30, min_liquidity_usd=1_000)
    nodes = []
    for _, row in markets_df.iterrows():
        p = row.get("price")
        if p is None or not (0.01 <= float(p) <= 0.99):
            continue
        nodes.append(MarketNode(
            market_id=str(row["market_id"]),
            description=str(row["question"]),
            probability=float(p),
            liquidity_usd=float(row.get("liquidity_usd", 0)),
            volume_usd=float(row.get("volume_usd", 0)),
        ))
    if not nodes:
        return pd.DataFrame()

    opps = scanner.scan(nodes)
    rows = []
    for o in opps:
        rows.append({
            "opportunity_id": o.opportunity_id,
            "type": o.constraint.constraint_type,
            "edge_bps": round(o.edge_bps, 0),
            "capacity_usd": round(o.max_capacity_usd, 0),
            "action": o.trades[0]["action"] if o.trades else "N/A",
            "market": o.trades[0]["market_id"][:30] + "..." if o.trades else "N/A",
            "current_price": o.trades[0].get("current_price", None) if o.trades else None,
        })
    return pd.DataFrame(rows)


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
    st.caption(f"Prediction Market Edge Discovery | Live Polymarket Data | {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")

    # Sidebar controls
    st.sidebar.header("Filters")
    min_strength = st.sidebar.slider("Min Signal Strength", 0.5, 0.95, 0.60, 0.05)
    min_edge = st.sidebar.slider("Min Edge (bps)", 0, 500, 50, 25)
    max_live_markets = st.sidebar.slider("Live Markets to Fetch", 10, 50, 25, 5)
    min_vol = st.sidebar.selectbox("Min Market Volume", [5_000, 10_000, 50_000, 100_000], index=0)
    refresh = st.sidebar.button("Refresh Live Data")
    if refresh:
        st.cache_data.clear()

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab_live, tab_arb, tab_micro, tab_signals = st.tabs([
        "🌐 Live Markets", "⚖️ Arb Opportunities", "📊 Microstructure", "🔔 Signals (DB)"
    ])

    # ── Tab 1: Live Markets ───────────────────────────────────────────────────
    with tab_live:
        st.subheader("Live Polymarket Markets")
        with st.spinner("Fetching from Polymarket Gamma API..."):
            live_markets = fetch_live_markets(max_markets=max_live_markets, min_volume=min_vol)

        if live_markets.empty:
            st.warning("Could not fetch live market data. Check your internet connection.")
        else:
            # KPI row
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Markets Fetched", len(live_markets))
            total_vol = live_markets["volume_usd"].sum()
            c2.metric("Total Volume", f"${total_vol:,.0f}")
            total_liq = live_markets["liquidity_usd"].sum()
            c3.metric("Total Liquidity", f"${total_liq:,.0f}")
            priced = live_markets["price"].notna().sum()
            c4.metric("Priced Markets", priced)

            st.divider()

            # Price distribution
            priced_df = live_markets.dropna(subset=["price"]).copy()
            if not priced_df.empty:
                col_chart, col_table = st.columns([2, 3])
                with col_chart:
                    fig = px.histogram(
                        priced_df, x="price", nbins=20,
                        title="Implied Probability Distribution",
                        labels={"price": "YES Token Price (Implied Prob)"},
                        color_discrete_sequence=[ACCENT_COLOR],
                    )
                    fig.update_layout(
                        paper_bgcolor="#0d1b2a", plot_bgcolor="#0d1b2a",
                        font=dict(color="#cdd6f4"), height=300,
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col_table:
                    st.markdown("**Top Markets by Volume**")
                    display = live_markets.sort_values("volume_usd", ascending=False).copy()
                    display["volume_usd"] = display["volume_usd"].map("${:,.0f}".format)
                    display["liquidity_usd"] = display["liquidity_usd"].map("${:,.0f}".format)
                    display["price"] = display["price"].map(
                        lambda x: f"{float(x):.1%}" if pd.notna(x) else "N/A"
                    )
                    st.dataframe(
                        display[["question", "price", "volume_usd", "liquidity_usd", "category"]],
                        use_container_width=True, height=300,
                    )

            # Volume by category bar chart
            if "category" in live_markets.columns:
                cat_vol = live_markets.groupby("category")["volume_usd"].sum().reset_index()
                fig_cat = px.bar(
                    cat_vol.sort_values("volume_usd", ascending=True),
                    x="volume_usd", y="category", orientation="h",
                    title="Volume by Category",
                    color_discrete_sequence=[ACCENT_COLOR],
                )
                fig_cat.update_layout(
                    paper_bgcolor="#0d1b2a", plot_bgcolor="#0d1b2a",
                    font=dict(color="#cdd6f4"), height=300,
                    xaxis_title="Total Volume (USD)", yaxis_title="",
                )
                st.plotly_chart(fig_cat, use_container_width=True)

    # ── Tab 2: Arb Opportunities ──────────────────────────────────────────────
    with tab_arb:
        st.subheader("Cross-Market Arbitrage Opportunities")
        st.caption("Detects probability constraint violations across related markets using real Polymarket prices")

        with st.spinner("Fetching markets and scanning for mispricings..."):
            if "live_markets" not in dir() or live_markets is None or live_markets.empty:
                live_markets = fetch_live_markets(max_markets=max_live_markets, min_volume=min_vol)
            arb_df = fetch_live_arb_opportunities(live_markets)

        if arb_df.empty:
            st.info("No arb opportunities detected above threshold with current markets. Try lowering volume filter.")
        else:
            # KPI row
            a1, a2, a3 = st.columns(3)
            a1.metric("Opportunities Found", len(arb_df))
            a2.metric("Max Edge", f"{arb_df['edge_bps'].max():.0f} bps")
            a3.metric("Total Capacity", f"${arb_df['capacity_usd'].sum():,.0f}")

            st.divider()

            # Edge bar chart
            fig_edge = px.bar(
                arb_df.sort_values("edge_bps", ascending=True),
                x="edge_bps", y="opportunity_id",
                orientation="h",
                color="edge_bps",
                color_continuous_scale=["#2d3f55", ACCENT_COLOR],
                title="Detected Mispricings — Edge in Basis Points",
                labels={"edge_bps": "Edge (bps)", "opportunity_id": "Opportunity"},
            )
            fig_edge.update_layout(
                paper_bgcolor="#0d1b2a", plot_bgcolor="#0d1b2a",
                font=dict(color="#cdd6f4"), height=max(300, len(arb_df) * 35),
                showlegend=False,
            )
            st.plotly_chart(fig_edge, use_container_width=True)

            # Opportunity table
            st.markdown("**Detailed Opportunities**")
            display_arb = arb_df.copy()
            display_arb["edge_bps"] = display_arb["edge_bps"].map("{:.0f} bps".format)
            display_arb["capacity_usd"] = display_arb["capacity_usd"].map("${:,.0f}".format)
            if "current_price" in display_arb.columns:
                display_arb["current_price"] = display_arb["current_price"].map(
                    lambda x: f"{float(x):.1%}" if pd.notna(x) else "N/A"
                )
            st.dataframe(display_arb, use_container_width=True)

            st.info(
                "**How to read this:** SUBSET violations mean a more specific outcome is priced "
                "higher than a more general one — which is mathematically impossible. SHORT the "
                "overpriced token; the market must converge at resolution."
            )

    # ── Tab 3: Microstructure ─────────────────────────────────────────────────
    with tab_micro:
        st.subheader("Live Order Book Microstructure")
        st.caption("Real-time order book imbalance, spread, and depth from Polymarket CLOB API")

        if "live_markets" not in dir() or live_markets is None or live_markets.empty:
            live_markets = fetch_live_markets(max_markets=max_live_markets, min_volume=min_vol)

        top_tokens = live_markets["token_id"].dropna().tolist()

        with st.spinner(f"Fetching {min(len(top_tokens), 15)} order books from CLOB API..."):
            ob_live_df = fetch_live_order_books(top_tokens, max_tokens=15)

        if ob_live_df.empty:
            st.warning("Could not fetch order book data.")
        else:
            # KPI row
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Books Analyzed", len(ob_live_df))
            m2.metric("Mean OBI", f"{ob_live_df['order_book_imbalance'].mean():.3f}")
            m3.metric("Mean Spread", f"{ob_live_df['spread_bps'].mean():.0f} bps")
            m4.metric("Books w/ Cliffs", f"{ob_live_df['has_cliff'].sum()} / {len(ob_live_df)}")

            st.divider()

            # OBI bar chart
            fig_obi = go.Figure(go.Bar(
                x=ob_live_df["order_book_imbalance"],
                y=ob_live_df["token_id"],
                orientation="h",
                marker_color=[
                    ACCENT_COLOR if v > 0 else DANGER_COLOR
                    for v in ob_live_df["order_book_imbalance"]
                ],
                text=ob_live_df["order_book_imbalance"].map("{:.3f}".format),
                textposition="outside",
            ))
            fig_obi.update_layout(
                title="Order Book Imbalance (OBI) — Positive = Buy Pressure",
                xaxis_title="OBI [-1=sell, +1=buy]",
                xaxis=dict(range=[-1.2, 1.2]),
                paper_bgcolor="#0d1b2a", plot_bgcolor="#0d1b2a",
                font=dict(color="#cdd6f4"), height=max(350, len(ob_live_df) * 30),
                margin=dict(l=200, r=60),
            )
            st.plotly_chart(fig_obi, use_container_width=True)

            # Spread vs Depth scatter
            fig_scatter = px.scatter(
                ob_live_df,
                x="spread_bps", y="bid_depth_usd",
                size="ask_depth_usd",
                color="order_book_imbalance",
                hover_data=["token_id"],
                color_continuous_scale="RdYlGn",
                title="Spread vs Bid Depth (size = ask depth)",
                labels={"spread_bps": "Spread (bps)", "bid_depth_usd": "Bid Depth (USD)"},
            )
            fig_scatter.update_layout(
                paper_bgcolor="#0d1b2a", plot_bgcolor="#0d1b2a",
                font=dict(color="#cdd6f4"), height=350,
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

            # Raw table
            st.markdown("**Raw Order Book Data**")
            st.dataframe(ob_live_df, use_container_width=True)

    # ── Tab 4: Signals (DB) ───────────────────────────────────────────────────
    with tab_signals:
        st.subheader("Signal Engine Output (Database)")
        st.caption("Requires running data pipeline with PostgreSQL/DuckDB")

        selected_modules = st.multiselect(
            "Filter by Module",
            options=[
                "behavioral_bias", "microstructure", "cross_market_arb",
                "flow_analysis", "information_lead_lag", "volatility_regime"
            ],
            default=["behavioral_bias", "microstructure", "cross_market_arb", "flow_analysis"],
        )

        signals_df = load_signals()
        snapshots_df = load_market_snapshots()
        flow_df = load_wallet_flow()

        if not signals_df.empty:
            signals_df = signals_df[signals_df["expected_edge_bps"] >= min_edge]
            signals_df = signals_df[signals_df["strength"] >= min_strength]
            if selected_modules:
                signals_df = signals_df[signals_df["module"].isin(selected_modules)]

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Active Signals", len(signals_df))
        n_long = len(signals_df[signals_df["direction"] == "LONG"]) if not signals_df.empty else 0
        col2.metric("LONG", n_long)
        n_short = len(signals_df[signals_df["direction"] == "SHORT"]) if not signals_df.empty else 0
        col3.metric("SHORT", n_short)
        avg_edge = signals_df["expected_edge_bps"].mean() if not signals_df.empty else 0
        col4.metric("Avg Edge", f"{avg_edge:.0f} bps")
        n_sharp = len(flow_df[flow_df["sharpness_score"] >= 0.8]) if not flow_df.empty else 0
        col5.metric("Sharp Wallets", n_sharp)

        st.divider()
        col_a, col_b = st.columns([3, 2])
        with col_a:
            st.plotly_chart(plot_signal_strength_bar(signals_df), use_container_width=True)
        with col_b:
            st.plotly_chart(plot_module_distribution(signals_df), use_container_width=True)

        col_c, col_d = st.columns([2, 3])
        with col_c:
            st.plotly_chart(plot_flow_scatter(flow_df), use_container_width=True)
        with col_d:
            st.subheader("Signal Table")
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
                st.info("No signals in DB. Run the data pipeline first, or see the Live tabs above.")

    # ── Footer ────────────────────────────────────────────────────────────────
    st.divider()
    st.caption(
        "PolyQuant v0.1 | Uses only public data from Polymarket | "
        f"Last load: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )


if __name__ == "__main__":
    main()
