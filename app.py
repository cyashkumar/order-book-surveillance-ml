import streamlit as st
import json
import websocket
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 1. Page Configuration
st.set_page_config(
    page_title="L2 Market Surveillance & Microstructure Analytics",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. Modern Fintech Terminal CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"], .stMarkdown, .stButton, div, span, h1, h2, h3, h4 {
        font-family: 'Outfit', sans-serif !important;
    }

    code, .metric-value {
        font-family: 'JetBrains Mono', monospace !important;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        background: radial-gradient(circle at 50% 0%, #1e1b4b 0%, #0f172a 60%, #020617 100%);
    }

    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #60a5fa, #38bdf8, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.1rem;
        letter-spacing: -0.5px;
    }
    
    .sub-header {
        font-size: 0.95rem;
        color: #94a3b8;
        margin-bottom: 1.5rem;
        font-weight: 400;
        letter-spacing: 0.2px;
    }

    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(56, 189, 248, 0.15);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        border-color: rgba(56, 189, 248, 0.4);
        box-shadow: 0 8px 32px 0 rgba(56, 189, 248, 0.1);
        transform: translateY(-2px);
    }
    
    .metric-label {
        font-size: 0.75rem;
        font-weight: 600;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 0.4rem;
    }

    .status-badge {
        display: inline-flex;
        align-items: center;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.1);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    
    .status-dot {
        height: 6px;
        width: 6px;
        background-color: #34d399;
        border-radius: 50%;
        display: inline-block;
        margin-right: 6px;
        box-shadow: 0 0 8px #34d399;
        animation: pulse 2s infinite;
    }

    @keyframes pulse {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.7); }
        70% { transform: scale(1); box-shadow: 0 0 0 6px rgba(52, 211, 153, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }
    }

    .stButton>button {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        color: #ffffff;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 600;
        border-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 0.6rem 2rem;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.4);
        transition: all 0.2s ease;
    }

    .stButton>button:hover {
        background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%);
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.6);
        border-color: rgba(255, 255, 255, 0.2);
    }
    </style>
""", unsafe_allow_html=True)

# 3. Header Section
st.markdown('<div class="main-header">L2 Market Surveillance & Analytics</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Institutional Binance BTC/USDT Microstructure & Order Book Imbalance Engine</div>', unsafe_allow_html=True)

# 4. Load ML Model
@st.cache_resource
def load_model():
    return joblib.load("lob_model.pkl")

model = load_model()

# 5. Session State Initialization
if "streaming" not in st.session_state:
    st.session_state.streaming = False
if "times" not in st.session_state:
    st.session_state.times = [pd.Timestamp.now() - pd.Timedelta(seconds=i) for i in range(10, 0, -1)]
if "mid_prices" not in st.session_state:
    st.session_state.mid_prices = [86400.0] * 10
if "obis" not in st.session_state:
    st.session_state.obis = [0.0] * 10
if "heatmap_matrix" not in st.session_state:
    st.session_state.heatmap_matrix = [list(np.zeros(20)) for _ in range(10)]

# Control Toolbar & Interactive Toggles
c_btn, c_stat, c_toggle = st.columns([2, 3, 2])
with c_btn:
    btn_label = "⏹ Stop Feed" if st.session_state.streaming else "▶ Initialize Live Feed"
    if st.button(btn_label):
        st.session_state.streaming = not st.session_state.streaming
        st.rerun()

with c_stat:
    if st.session_state.streaming:
        st.markdown('<div style="padding-top: 8px;"><span class="status-badge"><span class="status-dot"></span>LIVE WEBSOCKET STREAM ACTIVE</span></div>', unsafe_allow_html=True)
    else:
        st.markdown('<div style="padding-top: 10px; color: #64748b; font-size: 0.85rem; font-weight: 500;">● SYSTEM IDLE / STANDBY</div>', unsafe_allow_html=True)

with c_toggle:
    show_heatmap = st.toggle("Show Bookmap Depth Heatmap", value=True)

st.divider()

col1, col2, col3, col4 = st.columns(4)
metric_price = col1.empty()
metric_spread = col2.empty()
metric_obi = col3.empty()
metric_signal = col4.empty()

st.divider()

chart_placeholder = st.empty()
heatmap_placeholder = st.empty()

URL = "wss://stream.binance.com:9443/ws/btcusdt@depth20@100ms"
heatmap_y_labels = [f"Ask L{i}" for i in range(10, 0, -1)] + [f"Bid L{i}" for i in range(1, 11)]

# 6. Smooth Real-Time Fragment Loop (Optimized to 1.0s interval for stability)
@st.fragment(run_every=1.0)
def live_dashboard():
    if not st.session_state.streaming:
        metric_price.markdown('<div class="metric-card"><div class="metric-label">Mid Price</div><div class="metric-value" style="color: #64748b;">PAUSED</div></div>', unsafe_allow_html=True)
        metric_spread.markdown('<div class="metric-card"><div class="metric-label">Bid-Ask Spread</div><div class="metric-value" style="color: #64748b;">-</div></div>', unsafe_allow_html=True)
        metric_obi.markdown('<div class="metric-card"><div class="metric-label">Order Book Imbalance</div><div class="metric-value" style="color: #64748b;">-</div></div>', unsafe_allow_html=True)
        metric_signal.markdown('<div class="metric-card"><div class="metric-label">ML Prediction Signal</div><div class="metric-value" style="color:#64748b;">STANDBY</div></div>', unsafe_allow_html=True)
        return

    try:
        ws = websocket.create_connection(URL, timeout=2)
        raw_data = ws.recv()
        ws.close()
        
        data = json.loads(raw_data)
        bids, asks = data['bids'], data['asks']
        best_bid, best_ask = float(bids[0][0]), float(asks[0][0])
        total_bid_vol = sum(float(b[1]) for b in bids[:10])
        total_ask_vol = sum(float(a[1]) for a in asks[:10])
        
        spread = best_ask - best_bid
        mid_price = (best_ask + best_bid) / 2.0
        obi = (total_bid_vol - total_ask_vol) / (total_bid_vol + total_ask_vol + 1e-5)
        vol_ratio = total_bid_vol / (total_ask_vol + 1e-5)
        
        relative_spread = spread / (mid_price + 1e-5)
        
        if "prev_bid_vol" not in st.session_state:
            st.session_state.prev_bid_vol = total_bid_vol
            st.session_state.prev_ask_vol = total_ask_vol
            st.session_state.recent_obis = []
            
        bid_volume_delta = total_bid_vol - st.session_state.prev_bid_vol
        ask_volume_delta = total_ask_vol - st.session_state.prev_ask_vol
        
        st.session_state.prev_bid_vol = total_bid_vol
        st.session_state.prev_ask_vol = total_ask_vol
        
        st.session_state.recent_obis.append(obi)
        if len(st.session_state.recent_obis) > 5:
            st.session_state.recent_obis.pop(0)
            
        rolling_obi_mean = sum(st.session_state.recent_obis) / len(st.session_state.recent_obis)
        rolling_obi_std = pd.Series(st.session_state.recent_obis).std() if len(st.session_state.recent_obis) > 1 else 0.0

        ask_vols = [float(a[1]) for a in asks[:10]][::-1]
        bid_vols = [float(b[1]) for b in bids[:10]]
        snapshot_depth = ask_vols + bid_vols
        
        # Update Rolling History
        current_time = pd.Timestamp.now()
        st.session_state.times.append(current_time)
        st.session_state.mid_prices.append(mid_price)
        st.session_state.obis.append(obi)
        st.session_state.heatmap_matrix.append(snapshot_depth)
        
        max_history = 100
        if len(st.session_state.times) > max_history:
            st.session_state.times.pop(0)
            st.session_state.mid_prices.pop(0)
            st.session_state.obis.pop(0)
            st.session_state.heatmap_matrix.pop(0)
            
        # ML Inference
        input_df = pd.DataFrame([[
            spread, mid_price, obi, vol_ratio, 
            relative_spread, bid_volume_delta, ask_volume_delta, 
            rolling_obi_mean, rolling_obi_std
        ]], columns=[
            "spread", "mid_price", "order_book_imbalance", "volume_ratio",
            "relative_spread", "bid_volume_delta", "ask_volume_delta",
            "rolling_obi_mean", "rolling_obi_std"
        ])
        
        probs = model.predict_proba(input_df)[0]
        pred = model.predict(input_df)[0]
        confidence = max(probs)
        
        # Render Metrics
        metric_price.markdown(f'<div class="metric-card"><div class="metric-label">Mid Price</div><div class="metric-value">${mid_price:,.2f}</div></div>', unsafe_allow_html=True)
        metric_spread.markdown(f'<div class="metric-card"><div class="metric-label">Bid-Ask Spread</div><div class="metric-value">${spread:.2f}</div></div>', unsafe_allow_html=True)
        metric_obi.markdown(f'<div class="metric-card"><div class="metric-label">Order Book Imbalance</div><div class="metric-value">{obi:.4f}</div></div>', unsafe_allow_html=True)
        
        confidence_threshold = 0.60
        if confidence < confidence_threshold:
            signal_text = "UNCERTAIN"
            signal_color = "#94a3b8"
        else:
            signal_text = f"BULLISH ({confidence*100:.1f}%)" if pred == 1 else f"BEARISH ({confidence*100:.1f}%)"
            signal_color = "#34d399" if pred == 1 else "#fbbf24"
            
        metric_signal.markdown(f'<div class="metric-card"><div class="metric-label">ML Prediction Signal</div><div class="metric-value" style="color:{signal_color}; font-size:1.35rem;">{signal_text}</div></div>', unsafe_allow_html=True)
        
        # Build Smooth Main Chart with Fixed Ranges to Eliminate Jitter
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=st.session_state.times, y=st.session_state.mid_prices, name="Mid Price ($)", line=dict(color='#38bdf8', width=2.5), mode='lines'), secondary_y=False)
        fig.add_trace(go.Scatter(x=st.session_state.times, y=st.session_state.obis, name="Order Book Imbalance", line=dict(color='#34d399', width=1.5, dash='dot'), mode='lines'), secondary_y=True)

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.4)",
            height=380,
            font=dict(family="Outfit, sans-serif", color="#94a3b8"),
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#f8fafc")),
            xaxis=dict(showgrid=False, zeroline=False),
            hovermode="x unified",
            transition=dict(duration=200, easing='cubic-in-out') # Smooth SVG transition animation
        )
        fig.update_yaxes(title_text="Mid Price ($)", secondary_y=False, showgrid=True, gridcolor='rgba(51, 65, 85, 0.3)', zeroline=False)
        fig.update_yaxes(title_text="OBI Signal Level", secondary_y=True, showgrid=False, zeroline=False, range=[-1.1, 1.1])
        
        chart_placeholder.plotly_chart(fig, use_container_width=True, key="main_chart")
        
        # Build Smooth Heatmap
        if show_heatmap:
            z_data = np.array(st.session_state.heatmap_matrix).T.tolist()
            fig_heatmap = go.Figure()
            fig_heatmap.add_trace(go.Heatmap(
                z=z_data,
                x=st.session_state.times,
                y=heatmap_y_labels,
                colorscale='Viridis',
                showscale=False
            ))
            fig_heatmap.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15, 23, 42, 0.4)",
                height=240,
                title=dict(text="L2 Depth Liquidity Heatmap (Bookmap View)", font=dict(size=13, color="#94a3b8")),
                font=dict(family="Outfit, sans-serif", color="#94a3b8"),
                margin=dict(l=20, r=20, t=30, b=20),
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=False),
                transition=dict(duration=200, easing='cubic-in-out')
            )
            heatmap_placeholder.plotly_chart(fig_heatmap, use_container_width=True, key="heatmap_chart")
        else:
            heatmap_placeholder.empty()

    except Exception as e:
        st.toast(f"Stream connection note: {e}", icon="⚠️")

live_dashboard()