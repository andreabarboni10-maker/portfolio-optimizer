"""
Portfolio Optimizer — Markowitz Efficient Frontier
====================================================
Assets: AAPL, MSFT, TSLA, AMZN, GOOGL, ASML, NESN.SW, SAP
Author: Andrea Barboni
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import yfinance as yf
from scipy.optimize import minimize
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
TICKERS = ["AAPL", "MSFT", "TSLA", "AMZN", "GOOGL", "ASML", "NESN.SW", "SAP"]
NAMES   = ["Apple", "Microsoft", "Tesla", "Amazon", "Alphabet", "ASML", "Nestlé", "SAP"]
START   = "2019-01-01"
END     = "2024-12-31"
RF      = 0.05          # Risk-free rate (annualised)
N_PORTFOLIOS = 20_000   # Monte Carlo simulations
TRADING_DAYS = 252

# ─────────────────────────────────────────────
# 1. DATA
# ─────────────────────────────────────────────
def fetch_data(tickers, start, end):
    print("📥  Downloading price data …")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    raw = raw.dropna()
    print(f"    ✓ {len(raw)} trading days loaded ({start} → {end})\n")
    return raw

# ─────────────────────────────────────────────
# 2. STATISTICS
# ─────────────────────────────────────────────
def compute_stats(prices):
    returns = prices.pct_change().dropna()
    mu      = returns.mean() * TRADING_DAYS          # annualised expected return
    cov     = returns.cov()  * TRADING_DAYS          # annualised covariance matrix
    return returns, mu, cov

def portfolio_performance(weights, mu, cov):
    ret  = np.dot(weights, mu)
    vol  = np.sqrt(weights @ cov.values @ weights)
    sharpe = (ret - RF) / vol
    return ret, vol, sharpe

# ─────────────────────────────────────────────
# 3. MONTE CARLO SIMULATION
# ─────────────────────────────────────────────
def monte_carlo(mu, cov, n=N_PORTFOLIOS):
    print(f"🎲  Running {n:,} Monte Carlo simulations …")
    n_assets = len(mu)
    results  = np.zeros((3, n))
    weights_store = []

    for i in range(n):
        w = np.random.dirichlet(np.ones(n_assets))
        r, v, s = portfolio_performance(w, mu, cov)
        results[0, i] = v
        results[1, i] = r
        results[2, i] = s
        weights_store.append(w)

    print("    ✓ Simulation complete\n")
    return results, weights_store

# ─────────────────────────────────────────────
# 4. OPTIMISATION
# ─────────────────────────────────────────────
def optimise(mu, cov):
    n = len(mu)
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
    bounds = tuple((0, 1) for _ in range(n))
    w0 = np.ones(n) / n

    # Max Sharpe
    def neg_sharpe(w):
        _, _, s = portfolio_performance(w, mu, cov)
        return -s

    res_sharpe = minimize(neg_sharpe, w0, method="SLSQP",
                          bounds=bounds, constraints=constraints)

    # Min Volatility
    def port_vol(w):
        return portfolio_performance(w, mu, cov)[1]

    res_minvol = minimize(port_vol, w0, method="SLSQP",
                          bounds=bounds, constraints=constraints)

    return res_sharpe.x, res_minvol.x

# ─────────────────────────────────────────────
# 5. EFFICIENT FRONTIER (analytical)
# ─────────────────────────────────────────────
def efficient_frontier(mu, cov, n_points=200):
    n = len(mu)
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = tuple((0, 1) for _ in range(n))
    w0 = np.ones(n) / n

    target_returns = np.linspace(mu.min(), mu.max(), n_points)
    frontier_vols  = []

    for target in target_returns:
        cons = constraints + [{"type": "eq", "fun": lambda w, t=target: portfolio_performance(w, mu, cov)[0] - t}]
        res  = minimize(lambda w: portfolio_performance(w, mu, cov)[1],
                        w0, method="SLSQP", bounds=bounds, constraints=cons)
        frontier_vols.append(res.fun if res.success else np.nan)

    return target_returns, np.array(frontier_vols)

# ─────────────────────────────────────────────
# 6. PLOTTING
# ─────────────────────────────────────────────
COLORS = {
    "bg":        "#0d1117",
    "panel":     "#161b22",
    "accent1":   "#58a6ff",   # blue  — Max Sharpe
    "accent2":   "#3fb950",   # green — Min Vol
    "frontier":  "#f0883e",   # orange frontier
    "scatter":   "#30363d",
    "text":      "#e6edf3",
    "subtext":   "#8b949e",
}

ASSET_PALETTE = [
    "#58a6ff","#3fb950","#f0883e","#ff7b72",
    "#d2a8ff","#ffa657","#79c0ff","#56d364",
]

def build_dashboard(prices, returns, mu, cov,
                    mc_results, mc_weights,
                    w_sharpe, w_minvol,
                    frontier_ret, frontier_vol):

    r_sharpe, v_sharpe, s_sharpe = portfolio_performance(w_sharpe, mu, cov)
    r_minvol, v_minvol, s_minvol = portfolio_performance(w_minvol, mu, cov)

    fig = plt.figure(figsize=(20, 14), facecolor=COLORS["bg"])
    gs  = GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.32,
                   left=0.06, right=0.97, top=0.87, bottom=0.07)

    ax_ef   = fig.add_subplot(gs[0, :2])   # Efficient Frontier (wide)
    ax_w1   = fig.add_subplot(gs[0, 2])    # Weights — Max Sharpe
    ax_corr = fig.add_subplot(gs[1, 0])    # Correlation heatmap
    ax_w2   = fig.add_subplot(gs[1, 1])    # Weights — Min Vol
    ax_cum  = fig.add_subplot(gs[1, 2])    # Cumulative returns

    for ax in [ax_ef, ax_w1, ax_corr, ax_w2, ax_cum]:
        ax.set_facecolor(COLORS["panel"])
        for spine in ax.spines.values():
            spine.set_edgecolor(COLORS["scatter"])

    # ── Title ────────────────────────────────
    fig.text(0.5, 0.980, "Portfolio Optimiser — Markowitz Efficient Frontier",
             ha="center", va="top", fontsize=18, fontweight="bold",
             color=COLORS["text"], fontfamily="monospace")
    fig.text(0.5, 0.957, f"USA + Europe · {START[:4]}–{END[:4]} · {N_PORTFOLIOS:,} Monte Carlo simulations",
             ha="center", va="top", fontsize=10, color=COLORS["subtext"], fontfamily="monospace")

    # ── 6a. Efficient Frontier ────────────────
    sc = ax_ef.scatter(mc_results[0]*100, mc_results[1]*100,
                       c=mc_results[2], cmap="plasma",
                       alpha=0.35, s=4, zorder=2)
    cb = plt.colorbar(sc, ax=ax_ef, pad=0.01)
    cb.set_label("Sharpe Ratio", color=COLORS["subtext"], fontsize=9)
    cb.ax.yaxis.set_tick_params(color=COLORS["subtext"])
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=COLORS["subtext"], fontsize=8)

    mask = ~np.isnan(frontier_vol)
    ax_ef.plot(frontier_vol[mask]*100, frontier_ret[mask]*100,
               color=COLORS["frontier"], lw=2.5, zorder=3, label="Efficient Frontier")

    ax_ef.scatter(v_sharpe*100, r_sharpe*100,
                  color=COLORS["accent1"], s=220, zorder=5, marker="*",
                  label=f"Max Sharpe  (SR={s_sharpe:.2f})")
    ax_ef.scatter(v_minvol*100, r_minvol*100,
                  color=COLORS["accent2"], s=180, zorder=5, marker="D",
                  label=f"Min Volatility  (SR={s_minvol:.2f})")

    ax_ef.set_xlabel("Annualised Volatility (%)", color=COLORS["subtext"], fontsize=10)
    ax_ef.set_ylabel("Annualised Return (%)",     color=COLORS["subtext"], fontsize=10)
    ax_ef.set_title("Efficient Frontier", color=COLORS["text"], fontsize=12, pad=8)
    ax_ef.tick_params(colors=COLORS["subtext"])
    ax_ef.legend(facecolor=COLORS["bg"], edgecolor=COLORS["scatter"],
                 labelcolor=COLORS["text"], fontsize=9)
    ax_ef.grid(True, color=COLORS["scatter"], alpha=0.4, linewidth=0.5)

    # ── 6b. Weights — Max Sharpe ──────────────
    def weight_bar(ax, weights, title, color):
        idx   = np.argsort(weights)[::-1]
        vals  = weights[idx] * 100
        lbls  = [NAMES[i] for i in idx]
        bars  = ax.barh(lbls, vals,
                        color=[ASSET_PALETTE[i % len(ASSET_PALETTE)] for i in idx],
                        edgecolor="none", height=0.6)
        for bar, val in zip(bars, vals):
            ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                    f"{val:.1f}%", va="center", fontsize=8,
                    color=COLORS["text"])
        ax.set_xlim(0, max(vals)*1.25)
        ax.set_title(title, color=color, fontsize=11, pad=6)
        ax.tick_params(colors=COLORS["subtext"], labelsize=8)
        ax.set_xlabel("Weight (%)", color=COLORS["subtext"], fontsize=9)
        ax.grid(axis="x", color=COLORS["scatter"], alpha=0.4, linewidth=0.5)
        ax.invert_yaxis()

    weight_bar(ax_w1, w_sharpe, "Max Sharpe Weights", COLORS["accent1"])
    weight_bar(ax_w2, w_minvol, "Min Volatility Weights", COLORS["accent2"])

    # ── 6c. Correlation Heatmap ───────────────
    corr = returns.corr()
    n    = len(corr)
    im   = ax_corr.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax_corr.set_xticks(range(n))
    ax_corr.set_yticks(range(n))
    short = [t.replace(".SW","") for t in TICKERS]
    ax_corr.set_xticklabels(short, rotation=45, ha="right",
                             color=COLORS["subtext"], fontsize=8)
    ax_corr.set_yticklabels(short, color=COLORS["subtext"], fontsize=8)
    for i in range(n):
        for j in range(n):
            ax_corr.text(j, i, f"{corr.values[i,j]:.2f}",
                         ha="center", va="center", fontsize=6.5,
                         color="black" if abs(corr.values[i,j]) > 0.5 else COLORS["text"])
    ax_corr.set_title("Asset Correlation Matrix", color=COLORS["text"], fontsize=11, pad=6)
    plt.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04).ax.tick_params(colors=COLORS["subtext"])

    # ── 6d. Cumulative Returns ────────────────
    cum = (1 + returns).cumprod()
    for i, (ticker, name) in enumerate(zip(TICKERS, NAMES)):
        ax_cum.plot(cum.index, cum[ticker],
                    color=ASSET_PALETTE[i % len(ASSET_PALETTE)],
                    lw=1.2, label=name, alpha=0.85)

    # Equal-weight portfolio
    ew_ret = returns.mean(axis=1)
    ew_cum = (1 + ew_ret).cumprod()
    ax_cum.plot(ew_cum.index, ew_cum,
                color="white", lw=2, linestyle="--", label="Equal-Weight", alpha=0.9)

    ax_cum.set_title("Cumulative Returns", color=COLORS["text"], fontsize=11, pad=6)
    ax_cum.set_xlabel("Date",   color=COLORS["subtext"], fontsize=9)
    ax_cum.set_ylabel("Growth of $1", color=COLORS["subtext"], fontsize=9)
    ax_cum.tick_params(colors=COLORS["subtext"], labelsize=7)
    ax_cum.legend(facecolor=COLORS["bg"], edgecolor=COLORS["scatter"],
                  labelcolor=COLORS["text"], fontsize=7, ncol=2)
    ax_cum.grid(True, color=COLORS["scatter"], alpha=0.4, linewidth=0.5)

    plt.savefig("portfolio_optimizer_dashboard.png", dpi=180,
                bbox_inches="tight", facecolor=COLORS["bg"])
    print("💾  Dashboard saved → portfolio_optimizer_dashboard.png")
    plt.show()

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    prices                      = fetch_data(TICKERS, START, END)
    returns, mu, cov            = compute_stats(prices)
    mc_results, mc_weights      = monte_carlo(mu, cov)
    w_sharpe, w_minvol          = optimise(mu, cov)
    frontier_ret, frontier_vol  = efficient_frontier(mu, cov)

    print("─" * 50)
    r_s, v_s, s_s = portfolio_performance(w_sharpe, mu, cov)
    r_m, v_m, s_m = portfolio_performance(w_minvol, mu, cov)
    print(f"📈  Max Sharpe Portfolio   → Return: {r_s*100:.1f}%  Vol: {v_s*100:.1f}%  Sharpe: {s_s:.2f}")
    print(f"🛡️   Min Vol Portfolio      → Return: {r_m*100:.1f}%  Vol: {v_m*100:.1f}%  Sharpe: {s_m:.2f}")
    print("─" * 50)

    build_dashboard(prices, returns, mu, cov,
                    mc_results, mc_weights,
                    w_sharpe, w_minvol,
                    frontier_ret, frontier_vol)