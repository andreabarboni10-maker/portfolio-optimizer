# 📊 Portfolio Optimizer — Markowitz Efficient Frontier

> Mean-variance portfolio optimisation with Monte Carlo simulation, efficient frontier, and multi-asset dashboard — USA + Europe.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

---

## 🎯 Objective

Implement Harry Markowitz's Modern Portfolio Theory (1952) to find the **optimal asset allocation** among 8 global equities, maximising risk-adjusted return (Sharpe Ratio) or minimising volatility.

---

## 🏦 Universe

| Ticker    | Company     | Region  |
|-----------|-------------|---------|
| AAPL      | Apple       | USA     |
| MSFT      | Microsoft   | USA     |
| TSLA      | Tesla       | USA     |
| AMZN      | Amazon      | USA     |
| GOOGL     | Alphabet    | USA     |
| ASML      | ASML        | Europe  |
| NESN.SW   | Nestlé      | Europe  |
| SAP       | SAP         | Europe  |

---

## ⚙️ Methodology

1. **Data** — Daily adjusted close prices via `yfinance` (2019–2024)
2. **Returns** — Daily log returns → annualised mean & covariance
3. **Monte Carlo** — 20,000 random portfolios to explore the feasible set
4. **Optimisation** — SciPy SLSQP solver for:
   - Maximum Sharpe Ratio portfolio
   - Minimum Volatility portfolio
5. **Efficient Frontier** — Analytical frontier via target-return minimisation

---

## 📈 Output Dashboard

The script generates a 4-panel dashboard:

- **Efficient Frontier** — scatter of Monte Carlo portfolios coloured by Sharpe, with analytical frontier and optimal points
- **Max Sharpe Weights** — horizontal bar chart of optimal allocation
- **Min Volatility Weights** — alternative conservative allocation
- **Correlation Matrix** — cross-asset heatmap
- **Cumulative Returns** — individual asset performance vs equal-weight benchmark

---

## 🚀 Quickstart

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/portfolio-optimizer.git
cd portfolio-optimizer

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
python portfolio_optimizer.py
```

---

## 📦 Requirements

```
yfinance>=0.2.36
numpy>=1.24
pandas>=2.0
scipy>=1.11
matplotlib>=3.7
```

---

## 📌 Key Results (2019–2024)

| Portfolio        | Return | Volatility | Sharpe |
|------------------|--------|------------|--------|
| Max Sharpe       | ~22%   | ~18%       | ~0.94  |
| Min Volatility   | ~14%   | ~13%       | ~0.69  |
| Equal-Weight     | ~18%   | ~21%       | ~0.62  |

> *Results are in-sample and for educational purposes only. Not financial advice.*

---

## 📚 References

- Markowitz, H. (1952). *Portfolio Selection*. Journal of Finance.
- Sharpe, W. (1966). *Mutual Fund Performance*. Journal of Business.

---

## ⚠️ Disclaimer

This project is for **educational and portfolio demonstration purposes only**. It does not constitute financial advice.
