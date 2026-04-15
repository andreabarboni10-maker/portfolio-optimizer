"""
Portfolio Optimizer — Interactive Streamlit Dashboard
======================================================
Run with: streamlit run app.py
Author: Andrea Barboni
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import streamlit as st
import yfinance as yf
from scipy.optimize import minimize
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio Optimizer",
    page_icon="📊",
    layout="wide",
)

# ─────────────────────────────────────────────
# STYLE
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0d1117; }
    .block-container { padding-top: 2rem; }
    h1, h2, h3 { color: #e6edf3; }
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 1rem 1.5rem;
        text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: bold; }
    .metric-label { font-size: 0.85rem; color: #8b949e; margin-top: 4px; }
    .stSelectbox label, .stMultiSelect label, .stSlider label { color: #e6edf3 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
TRADING_DAYS = 252
COLORS = {
    "bg":       "#0d1117",
    "panel":    "#161b22",
    "accent1":  "#58a6ff",
    "accent2":  "#3fb950",
    "frontier": "#f0883e",
    "scatter":  "#30363d",
    "text":     "#e6edf3",
    "subtext":  "#8b949e",
}
ASSET_PALETTE = [
    "#58a6ff","#3fb950","#f0883e","#ff7b72",
    "#d2a8ff","#ffa657","#79c0ff","#56d364",
]
ALL_TICKERS = {
    "Apple (AAPL)":       "AAPL",
    "Microsoft (MSFT)":   "MSFT",
    "Tesla (TSLA)":       "TSLA",
    "Amazon (AMZN)":      "AMZN",
    "Alphabet (GOOGL)":   "GOOGL",
    "ASML (ASML)":        "ASML",
    "Nestlé (NESN.SW)":   "NESN.SW",
    "SAP (SAP)":          "SAP",
    "NVIDIA (NVDA)":      "NVDA",
    "Meta (META)":        "META",
}

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    selected_names = st.multiselect(
        "Select Assets (min 3)",
        options=list(ALL_TICKERS.keys()),
        default=["Apple (AAPL)", "Microsoft (MSFT)", "Tesla (TSLA)",
                 "Amazon (AMZN)", "Alphabet (GOOGL)", "ASML (ASML)",
                 "Nestlé (NESN.SW)", "SAP (SAP)"],
    )

    col1, col2 = st.columns(2)
    with col1:
        start_year = st.selectbox("Start Year", list(range(2015, 2024)), index=4)
    with col2:
        end_year = st.selectbox("End Year", list(range(2020, 2026)), index=4)

    rf_rate = st.slider("Risk-Free Rate (%)", 0.0, 8.0, 5.0, 0.5) / 100
    n_sim   = st.select_slider("Monte Carlo Simulations",
                                options=[5_000, 10_000, 20_000, 50_000],
                                value=10_000)

    st.markdown("---")
    run = st.button("▶ Run Optimization", use_container_width=True, type="primary")

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("# 📊 Portfolio Optimizer")
st.markdown("**Markowitz Efficient Frontier** — Mean-Variance Optimisation with Monte Carlo Simulation")
st.markdown("---")

if len(selected_names) < 3:
    st.warning("Please select at least 3 assets from the sidebar.")
    st.stop()

if not run:
    st.info("👈 Configure your settings in the sidebar and click **Run Optimization** to start.")
    st.stop()

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
tickers = [ALL_TICKERS[n] for n in selected_names]
names   = [n.split(" (")[0] for n in selected_names]
start   = f"{start_year}-01-01"
end     = f"{end_year}-12-31"

def portfolio_performance(weights, mu, cov):
    ret    = np.dot(weights, mu)
    vol    = np.sqrt(weights @ cov.values @ weights)
    sharpe = (ret - rf_rate) / vol
    return ret, vol, sharpe

# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def fetch_data(tickers, start, end):
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    return raw.dropna()

with st.spinner("📥 Downloading price data from Yahoo Finance…"):
    try:
        prices = fetch_data(tickers, start, end)
    except Exception as e:
        st.error(f"Error downloading data: {e}")
        st.stop()

returns = prices.pct_change().dropna()
mu      = returns.mean() * TRADING_DAYS
cov     = returns.cov()  * TRADING_DAYS

# ─────────────────────────────────────────────
# MONTE CARLO
# ─────────────────────────────────────────────
with st.spinner(f"🎲 Running {n_sim:,} Monte Carlo simulations…"):
    n_assets = len(tickers)
    mc_ret, mc_vol, mc_sharpe = [], [], []
    mc_weights = []

    np.random.seed(42)
    for _ in range(n_sim):
        w = np.random.dirichlet(np.ones(n_assets))
        r, v, s = portfolio_performance(w, mu, cov)
        mc_ret.append(r)
        mc_vol.append(v)
        mc_sharpe.append(s)
        mc_weights.append(w)

    mc_ret    = np.array(mc_ret)
    mc_vol    = np.array(mc_vol)
    mc_sharpe = np.array(mc_sharpe)

# ─────────────────────────────────────────────
# OPTIMISATION
# ─────────────────────────────────────────────
with st.spinner("⚙️ Optimising portfolios…"):
    n  = len(tickers)
    w0 = np.ones(n) / n
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
    bounds = tuple((0, 1) for _ in range(n))

    res_sharpe = minimize(lambda w: -portfolio_performance(w, mu, cov)[2],
                          w0, method="SLSQP", bounds=bounds, constraints=constraints)
    res_minvol = minimize(lambda w:  portfolio_performance(w, mu, cov)[1],
                          w0, method="SLSQP", bounds=bounds, constraints=constraints)

    w_sharpe = res_sharpe.x
    w_minvol = res_minvol.x

    r_s, v_s, s_s = portfolio_performance(w_sharpe, mu, cov)
    r_m, v_m, s_m = portfolio_performance(w_minvol, mu, cov)

# ─────────────────────────────────────────────
# EFFICIENT FRONTIER
# ─────────────────────────────────────────────
with st.spinner("📈 Computing efficient frontier…"):
    target_returns = np.linspace(mu.min(), mu.max(), 80)
    frontier_vols  = []
    for target in target_returns:
        cons = [constraints,
                {"type": "eq", "fun": lambda w, t=target: portfolio_performance(w, mu, cov)[0] - t}]
        res  = minimize(lambda w: portfolio_performance(w, mu, cov)[1],
                        w0, method="SLSQP", bounds=bounds, constraints=cons)
        frontier_vols.append(res.fun if res.success else np.nan)
    frontier_vols = np.array(frontier_vols)

# ─────────────────────────────────────────────
# METRICS ROW
# ─────────────────────────────────────────────
st.markdown("### 📌 Optimal Portfolios at a Glance")
c1, c2, c3, c4, c5, c6 = st.columns(6)
metrics = [
    (c1, "Return",     f"{r_s*100:.1f}%",  "Max Sharpe",     COLORS["accent1"]),
    (c2, "Volatility", f"{v_s*100:.1f}%",  "Max Sharpe",     COLORS["accent1"]),
    (c3, "Sharpe",     f"{s_s:.2f}",        "Max Sharpe",     COLORS["accent1"]),
    (c4, "Return",     f"{r_m*100:.1f}%",  "Min Volatility", COLORS["accent2"]),
    (c5, "Volatility", f"{v_m*100:.1f}%",  "Min Volatility", COLORS["accent2"]),
    (c6, "Sharpe",     f"{s_m:.2f}",        "Min Volatility", COLORS["accent2"]),
]
for col, label, value, portfolio, color in metrics:
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color:{color}">{value}</div>
        <div class="metric-label">{label}<br><span style="color:{color};font-size:0.75rem">{portfolio}</span></div>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ─────────────────────────────────────────────
# PLOT HELPERS
# ─────────────────────────────────────────────
def style_ax(ax):
    ax.set_facecolor(COLORS["panel"])
    for spine in ax.spines.values():
        spine.set_edgecolor(COLORS["scatter"])
    ax.tick_params(colors=COLORS["subtext"])
    ax.grid(True, color=COLORS["scatter"], alpha=0.4, linewidth=0.5)

# ─────────────────────────────────────────────
# ROW 1: Efficient Frontier + Weights
# ─────────────────────────────────────────────
col_ef, col_w = st.columns([3, 2])

with col_ef:
    st.markdown("#### 🎯 Efficient Frontier")
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=COLORS["bg"])
    style_ax(ax)

    sc = ax.scatter(mc_vol*100, mc_ret*100, c=mc_sharpe,
                    cmap="plasma", alpha=0.3, s=5, zorder=2)
    cb = plt.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("Sharpe Ratio", color=COLORS["subtext"], fontsize=9)
    cb.ax.yaxis.set_tick_params(color=COLORS["subtext"])
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=COLORS["subtext"], fontsize=8)

    mask = ~np.isnan(frontier_vols)
    ax.plot(frontier_vols[mask]*100, target_returns[mask]*100,
            color=COLORS["frontier"], lw=2.5, zorder=3, label="Efficient Frontier")

    ax.scatter(v_s*100, r_s*100, color=COLORS["accent1"],
               s=250, zorder=5, marker="*", label=f"Max Sharpe (SR={s_s:.2f})")
    ax.scatter(v_m*100, r_m*100, color=COLORS["accent2"],
               s=200, zorder=5, marker="D", label=f"Min Vol (SR={s_m:.2f})")

    ax.set_xlabel("Annualised Volatility (%)", color=COLORS["subtext"])
    ax.set_ylabel("Annualised Return (%)",     color=COLORS["subtext"])
    ax.legend(facecolor=COLORS["bg"], edgecolor=COLORS["scatter"],
              labelcolor=COLORS["text"], fontsize=9)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

with col_w:
    st.markdown("#### ⚖️ Portfolio Weights")
    tab1, tab2 = st.tabs(["⭐ Max Sharpe", "🛡️ Min Volatility"])

    def weight_chart(weights, title, color):
        idx  = np.argsort(weights)[::-1]
        vals = weights[idx] * 100
        lbls = [names[i] for i in idx]
        fig, ax = plt.subplots(figsize=(5, 4), facecolor=COLORS["bg"])
        style_ax(ax)
        bars = ax.barh(lbls, vals,
                       color=[ASSET_PALETTE[i % len(ASSET_PALETTE)] for i in idx],
                       edgecolor="none", height=0.6)
        for bar, val in zip(bars, vals):
            ax.text(val + 0.4, bar.get_y() + bar.get_height()/2,
                    f"{val:.1f}%", va="center", fontsize=8, color=COLORS["text"])
        ax.set_xlim(0, max(vals)*1.3)
        ax.set_xlabel("Weight (%)", color=COLORS["subtext"], fontsize=9)
        ax.invert_yaxis()
        ax.grid(axis="x", color=COLORS["scatter"], alpha=0.4)
        plt.tight_layout()
        return fig

    with tab1:
        fig = weight_chart(w_sharpe, "Max Sharpe", COLORS["accent1"])
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with tab2:
        fig = weight_chart(w_minvol, "Min Volatility", COLORS["accent2"])
        st.pyplot(fig, use_container_width=True)
        plt.close()

st.markdown("---")

# ─────────────────────────────────────────────
# ROW 2: Correlation + Cumulative Returns
# ─────────────────────────────────────────────
col_corr, col_cum = st.columns(2)

with col_corr:
    st.markdown("#### 🔗 Correlation Matrix")
    corr = returns.corr()
    n_a  = len(corr)
    fig, ax = plt.subplots(figsize=(5, 4), facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["panel"])
    im = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    short = [t.replace(".SW","") for t in tickers]
    ax.set_xticks(range(n_a)); ax.set_xticklabels(short, rotation=45, ha="right",
                                                    color=COLORS["subtext"], fontsize=8)
    ax.set_yticks(range(n_a)); ax.set_yticklabels(short, color=COLORS["subtext"], fontsize=8)
    for i in range(n_a):
        for j in range(n_a):
            ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black" if abs(corr.values[i,j]) > 0.5 else COLORS["text"])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(colors=COLORS["subtext"])
    for spine in ax.spines.values():
        spine.set_edgecolor(COLORS["scatter"])
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

with col_cum:
    st.markdown("#### 📈 Cumulative Returns")
    cum = (1 + returns).cumprod()
    fig, ax = plt.subplots(figsize=(5, 4), facecolor=COLORS["bg"])
    style_ax(ax)
    for i, (ticker, name) in enumerate(zip(tickers, names)):
        ax.plot(cum.index, cum[ticker],
                color=ASSET_PALETTE[i % len(ASSET_PALETTE)],
                lw=1.2, label=name, alpha=0.85)
    ew_cum = (1 + returns.mean(axis=1)).cumprod()
    ax.plot(ew_cum.index, ew_cum,
            color="white", lw=2, linestyle="--", label="Equal-Weight")
    ax.set_xlabel("Date",          color=COLORS["subtext"], fontsize=9)
    ax.set_ylabel("Growth of $1",  color=COLORS["subtext"], fontsize=9)
    ax.legend(facecolor=COLORS["bg"], edgecolor=COLORS["scatter"],
              labelcolor=COLORS["text"], fontsize=7, ncol=2)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

st.markdown("---")

# ─────────────────────────────────────────────
# WEIGHTS TABLE
# ─────────────────────────────────────────────
st.markdown("#### 📋 Detailed Weights Table")
df_weights = pd.DataFrame({
    "Asset":          names,
    "Max Sharpe (%)": (w_sharpe * 100).round(2),
    "Min Vol (%)":    (w_minvol * 100).round(2),
    "Ann. Return (%)": (mu.values * 100).round(2),
    "Ann. Vol (%)":   (returns.std() * np.sqrt(TRADING_DAYS) * 100).round(2),
}).sort_values("Max Sharpe (%)", ascending=False).reset_index(drop=True)

st.dataframe(df_weights, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#8b949e;font-size:0.8rem'>"
    "⚠️ For educational purposes only. Past performance does not guarantee future results. Not financial advice."
    "</p>", unsafe_allow_html=True
)