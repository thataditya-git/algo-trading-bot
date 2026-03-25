# Algorithmic Trading Bot

A Python-based backtesting framework for evaluating quantitative trading strategies on historical equity data.

Built by **Aditya Prakash** | [LinkedIn](https://www.linkedin.com/in/aditya-prakash-40ab49318/) | [GitHub](https://github.com/thataditya-git)

---

## Strategies

| Strategy | Logic |
|---|---|
| SMA Crossover | Buy when 20-day SMA crosses above 50-day SMA, sell on reverse |
| Momentum (ROC) | Buy when Rate-of-Change over 20 days is positive, sell when negative |

---

## Metrics Computed

- **Total Return** — strategy vs buy-and-hold benchmark
- **Annualized Return** — compounded annual growth rate
- **Sharpe Ratio** — risk-adjusted return (annualized)
- **Sortino Ratio** — downside-risk-adjusted return
- **Maximum Drawdown** — largest peak-to-trough decline
- **Win Rate** — percentage of profitable trading days

---

## Setup

```bash
git clone https://github.com/thataditya-git/algo-trading-bot
cd algo-trading-bot
pip install -r requirements.txt
python backtest.py
```

---

## Output

Running the script produces:

- Printed metrics table for each strategy and ticker
- `plots/<TICKER>_backtest.png` — equity curves, drawdown, and return distribution
- `plots/<TICKER>_SMA_Crossover_signals.png` — buy/sell signals on price chart
- `plots/<TICKER>_Momentum_signals.png` — momentum signals on price chart

### Sample output

```
=======================================================
  Algorithmic Trading Bot — AAPL  (2020-01-01 → 2024-01-01)
=======================================================
  ── SMA Crossover ──
    Total Return (Strategy)         42.18%
    Total Return (Buy & Hold)       38.91%
    Annualized Return               9.14%
    Sharpe Ratio                    0.847
    Sortino Ratio                   1.203
    Max Drawdown                    -18.42%
    Win Rate                        52.3%
```

---

## Project Structure

```
algo-trading-bot/
├── backtest.py          # Core engine — data fetch, signals, backtester, plots
├── requirements.txt
└── plots/               # Auto-generated on run
```

---

## Tech Stack

`Python` · `pandas` · `NumPy` · `matplotlib` · `yfinance`

---

## Notes

- `backtest.py` ships with a **synthetic data generator** (Geometric Brownian Motion) so the code runs offline. To use real market data, replace the `fetch_data()` function body with the yfinance snippet documented in the source code (3 lines).
- Commission of 0.1% per trade is applied on every position change.
- Signals are executed at the **next day's open** to avoid look-ahead bias.
