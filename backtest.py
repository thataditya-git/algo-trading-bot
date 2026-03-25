"""
Algorithmic Trading Bot — Backtesting Framework
Author: Aditya Prakash
GitHub: https://github.com/thataditya-git

Strategies implemented:
  1. SMA Crossover  (SMA 20 vs SMA 50)
  2. Momentum       (Rate of Change over N days)

Metrics computed:
  - Total Return, Annualized Return
  - Sharpe Ratio, Sortino Ratio
  - Maximum Drawdown
  - Win Rate
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timedelta
import os

# ── Synthetic data generator (swap this out for yfinance on your machine) ──────
def fetch_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    On your local machine replace this entire function body with:

        import yfinance as yf
        df = yf.download(ticker, start=start, end=end, auto_adjust=True)
        df = df[["Open","High","Low","Close","Volume"]]
        df.index = pd.to_datetime(df.index)
        return df

    The rest of the code stays exactly the same.
    """
    np.random.seed(42)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)

    # Geometric Brownian Motion
    mu, sigma = 0.0003, 0.015
    returns = np.random.normal(mu, sigma, n)
    price = 150.0 * np.exp(np.cumsum(returns))

    high  = price * (1 + np.abs(np.random.normal(0, 0.005, n)))
    low   = price * (1 - np.abs(np.random.normal(0, 0.005, n)))
    open_ = np.roll(price, 1); open_[0] = price[0]
    volume = np.random.randint(5_000_000, 20_000_000, n).astype(float)

    return pd.DataFrame({
        "Open": open_, "High": high,
        "Low": low, "Close": price, "Volume": volume
    }, index=dates)


# ── Signal generators ───────────────────────────────────────────────────────────
def sma_crossover_signals(df: pd.DataFrame, short: int = 20, long: int = 50) -> pd.Series:
    """Buy when short SMA crosses above long SMA, sell on reverse."""
    sma_s = df["Close"].rolling(short).mean()
    sma_l = df["Close"].rolling(long).mean()
    signal = pd.Series(0, index=df.index)
    signal[sma_s > sma_l] = 1
    signal[sma_s < sma_l] = -1
    return signal


def momentum_signals(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Buy when Rate-of-Change is positive, sell when negative."""
    roc = df["Close"].pct_change(window)
    signal = pd.Series(0, index=df.index)
    signal[roc > 0] = 1
    signal[roc < 0] = -1
    return signal


# ── Backtesting engine ──────────────────────────────────────────────────────────
class Backtester:
    def __init__(self, df: pd.DataFrame, signals: pd.Series,
                 initial_capital: float = 100_000.0,
                 commission: float = 0.001):
        self.df = df.copy()
        self.signals = signals
        self.initial_capital = initial_capital
        self.commission = commission  # 0.1% per trade

    def run(self) -> pd.DataFrame:
        df = self.df.copy()
        df["Signal"]   = self.signals
        df["Position"] = df["Signal"].shift(1).fillna(0)  # trade next day open
        df["Return"]   = df["Close"].pct_change()
        df["Strategy_Return"] = df["Position"] * df["Return"]

        # Apply commission on position changes
        trades = df["Position"].diff().abs()
        df["Strategy_Return"] -= trades * self.commission

        df["Equity"]    = self.initial_capital * (1 + df["Strategy_Return"]).cumprod()
        df["BH_Equity"] = self.initial_capital * (1 + df["Return"]).cumprod()

        self.result = df
        return df

    # ── Metrics ────────────────────────────────────────────────────────────────
    def metrics(self) -> dict:
        r = self.result
        strat_ret = r["Strategy_Return"].dropna()
        bh_ret    = r["Return"].dropna()

        def annualized_return(daily_rets):
            total = (1 + daily_rets).prod()
            n_years = len(daily_rets) / 252
            return total ** (1 / n_years) - 1 if n_years > 0 else 0

        def sharpe(daily_rets, rf=0.0):
            excess = daily_rets - rf / 252
            return (excess.mean() / excess.std()) * np.sqrt(252) if excess.std() != 0 else 0

        def sortino(daily_rets, rf=0.0):
            excess = daily_rets - rf / 252
            downside = excess[excess < 0].std()
            return (excess.mean() / downside) * np.sqrt(252) if downside != 0 else 0

        def max_drawdown(equity_curve):
            roll_max = equity_curve.cummax()
            drawdown = (equity_curve - roll_max) / roll_max
            return drawdown.min()

        def win_rate(daily_rets):
            trades = daily_rets[daily_rets != 0]
            return (trades > 0).sum() / len(trades) if len(trades) > 0 else 0

        return {
            "Total Return (Strategy)":    f"{((r['Equity'].iloc[-1] / self.initial_capital) - 1) * 100:.2f}%",
            "Total Return (Buy & Hold)":  f"{((r['BH_Equity'].iloc[-1] / self.initial_capital) - 1) * 100:.2f}%",
            "Annualized Return":          f"{annualized_return(strat_ret) * 100:.2f}%",
            "Sharpe Ratio":               f"{sharpe(strat_ret):.3f}",
            "Sortino Ratio":              f"{sortino(strat_ret):.3f}",
            "Max Drawdown":               f"{max_drawdown(r['Equity']) * 100:.2f}%",
            "Win Rate":                   f"{win_rate(strat_ret) * 100:.1f}%",
        }


# ── Plotting ────────────────────────────────────────────────────────────────────
def plot_results(results: dict, ticker: str, save_dir: str = "plots"):
    os.makedirs(save_dir, exist_ok=True)
    fig = plt.figure(figsize=(14, 10))
    gs  = gridspec.GridSpec(3, 1, height_ratios=[2, 1, 1], hspace=0.4)

    colors = {"SMA Crossover": "#2563EB", "Momentum": "#16A34A", "Buy & Hold": "#6B7280"}

    # ── Equity curves
    ax1 = fig.add_subplot(gs[0])
    for name, bt in results.items():
        r = bt.result
        ax1.plot(r.index, r["Equity"], label=name, color=colors[name], linewidth=1.8)
    bh = list(results.values())[0].result
    ax1.plot(bh.index, bh["BH_Equity"], label="Buy & Hold", color=colors["Buy & Hold"],
             linewidth=1.4, linestyle="--", alpha=0.7)
    ax1.set_title(f"{ticker} — Equity Curves", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    # ── Drawdown
    ax2 = fig.add_subplot(gs[1])
    for name, bt in results.items():
        eq = bt.result["Equity"]
        dd = (eq - eq.cummax()) / eq.cummax() * 100
        ax2.fill_between(dd.index, dd, 0, alpha=0.35, color=colors[name], label=name)
    ax2.set_title("Drawdown (%)", fontsize=11)
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    # ── Daily returns histogram
    ax3 = fig.add_subplot(gs[2])
    for name, bt in results.items():
        daily = bt.result["Strategy_Return"].dropna() * 100
        ax3.hist(daily, bins=60, alpha=0.5, color=colors[name], label=name)
    ax3.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax3.set_title("Distribution of Daily Returns (%)", fontsize=11)
    ax3.set_xlabel("Daily Return (%)")
    ax3.legend(fontsize=9)
    ax3.grid(alpha=0.3)

    path = os.path.join(save_dir, f"{ticker}_backtest.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Chart saved → {path}")
    return path


def plot_signals(df: pd.DataFrame, signals: pd.Series,
                 ticker: str, strategy: str, save_dir: str = "plots"):
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(df.index, df["Close"], color="#374151", linewidth=1.2, label="Close Price")

    if "SMA" in strategy:
        ax.plot(df.index, df["Close"].rolling(20).mean(),
                color="#2563EB", linewidth=1, linestyle="--", label="SMA 20", alpha=0.8)
        ax.plot(df.index, df["Close"].rolling(50).mean(),
                color="#DC2626", linewidth=1, linestyle="--", label="SMA 50", alpha=0.8)

    buys  = df[signals == 1]
    sells = df[signals == -1]
    ax.scatter(buys.index,  buys["Close"],  marker="^", color="#16A34A", s=40, zorder=5, label="Buy")
    ax.scatter(sells.index, sells["Close"], marker="v", color="#DC2626",  s=40, zorder=5, label="Sell")

    ax.set_title(f"{ticker} — {strategy} Signals", fontsize=13, fontweight="bold")
    ax.set_ylabel("Price ($)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    path = os.path.join(save_dir, f"{ticker}_{strategy.replace(' ','_')}_signals.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Chart saved → {path}")
    return path


# ── Main ────────────────────────────────────────────────────────────────────────
def run(ticker: str = "AAPL",
        start:  str = "2020-01-01",
        end:    str = "2024-01-01"):

    print(f"\n{'='*55}")
    print(f"  Algorithmic Trading Bot — {ticker}  ({start} → {end})")
    print(f"{'='*55}")

    df = fetch_data(ticker, start, end)
    print(f"  Loaded {len(df)} trading days\n")

    strategies = {
        "SMA Crossover": sma_crossover_signals(df),
        "Momentum":       momentum_signals(df),
    }

    results = {}
    for name, sig in strategies.items():
        bt = Backtester(df, sig)
        bt.run()
        results[name] = bt

        print(f"  ── {name} ──")
        for k, v in bt.metrics().items():
            print(f"    {k:<35} {v}")
        print()

        plot_signals(df, sig, ticker, name)

    plot_results(results, ticker)
    print("Done.\n")
    return results


if __name__ == "__main__":
    run("AAPL", "2020-01-01", "2024-01-01")
    run("MSFT", "2020-01-01", "2024-01-01")
