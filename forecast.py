"""
Demand Forecasting for Home Textiles
------------------------------------
Compares five forecasting methods on 3 years of weekly sales for
three product families (bedsheets, curtains, cushions) and picks the
best one per product using a 26-week hold-out test.

Methods (all written from scratch with NumPy, so each step is visible):
  1. Naive               – next week = this week
  2. Seasonal naive      – next week = same week last year
  3. Moving average (8)  – mean of the last 8 weeks
  4. Simple exponential smoothing (alpha tuned)
  5. Holt-Winters additive (level + trend + 52-week seasonality, tuned)

Run:  python forecast.py
"""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
DATA.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)

SEASON = 52
TEST = 26
rng = np.random.default_rng(7)

# ------------------------------------------------------------------
# 1. Synthetic but realistic weekly sales (156 weeks)
#    - upward trend (business growing)
#    - Diwali peak (~week 44) and wedding-season bump (~weeks 5-10)
#    - random noise
# ------------------------------------------------------------------
t = np.arange(156)
wk = t % SEASON
dates = pd.date_range("2023-01-02", periods=156, freq="W-MON")

def make(base, growth, diwali, wedding, noise):
    season = (diwali * np.exp(-((wk - 44) ** 2) / 10)
              + wedding * np.exp(-((wk - 7) ** 2) / 8))
    y = base + growth * t + season + rng.normal(0, noise, len(t))
    return np.clip(np.round(y), 0, None)

sales = pd.DataFrame({
    "bedsheets": make(220, 0.9, 160, 90, 22),
    "curtains":  make(120, 0.4, 110, 30, 18),
    "cushions":  make(300, 1.2, 140, 60, 40),
}, index=pd.Index(dates, name="week_start"))
sales.to_csv(DATA / "weekly_sales.csv")

# ------------------------------------------------------------------
# 2. Forecasting methods (one-step-ahead over the test window)
# ------------------------------------------------------------------
def naive(y, h):
    return np.array([y[len(y) - h + i - 1] for i in range(h)])

def seasonal_naive(y, h):
    return np.array([y[len(y) - h + i - SEASON] for i in range(h)])

def moving_avg(y, h, n=8):
    return np.array([y[len(y) - h + i - n: len(y) - h + i].mean() for i in range(h)])

def ses_fit(y, alpha):
    level, fitted = y[0], [y[0]]
    for v in y[1:]:
        fitted.append(level)
        level = alpha * v + (1 - alpha) * level
    return np.array(fitted), level

def holt_winters(y, alpha, beta, gamma, m=SEASON):
    """Additive Holt-Winters. Returns one-step-ahead fitted values."""
    level = y[:m].mean()
    trend = (y[m:2 * m].mean() - y[:m].mean()) / m
    season = list(y[:m] - level)
    fitted = list(y[:m])                      # warm-up year
    for i in range(m, len(y)):
        s = season[i - m]
        fitted.append(level + trend + s)
        new_level = alpha * (y[i] - s) + (1 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1 - beta) * trend
        season.append(gamma * (y[i] - new_level) + (1 - gamma) * s)
        level = new_level
    return np.array(fitted)

def mape(a, f):
    return float(np.mean(np.abs((a - f) / a)) * 100)

def mae(a, f):
    return float(np.mean(np.abs(a - f)))

def tune(fn, grid, y_train):
    """Pick parameters with the lowest MAE on the last 26 weeks of training data."""
    best, best_err = None, np.inf
    for params in grid:
        f = fn(y_train, *params)[-TEST:]
        err = mae(y_train[-TEST:], f)
        if err < best_err:
            best, best_err = params, err
    return best

# ------------------------------------------------------------------
# 3. Evaluate every method on the 26-week hold-out
# ------------------------------------------------------------------
results, forecasts = [], {}
alphas = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
hw_grid = list(product([0.1, 0.2, 0.3, 0.5], [0.01, 0.05, 0.1], [0.1, 0.3, 0.5]))

for col in sales:
    y = sales[col].to_numpy(dtype=float)
    actual = y[-TEST:]
    train = y[:-TEST]

    a = tune(lambda s, al: ses_fit(s, al)[0], [(x,) for x in alphas], train)[0]
    hw = tune(holt_winters, hw_grid, train)

    preds = {
        "Naive": naive(y, TEST),
        "Seasonal naive": seasonal_naive(y, TEST),
        "Moving avg (8w)": moving_avg(y, TEST),
        f"Exp. smoothing (a={a})": ses_fit(y, a)[0][-TEST:],
        f"Holt-Winters {hw}": holt_winters(y, *hw)[-TEST:],
    }
    forecasts[col] = preds
    for name, f in preds.items():
        results.append({"product": col, "method": name,
                        "MAPE_%": round(mape(actual, f), 1),
                        "MAE_units": round(mae(actual, f), 1),
                        "bias_units": round(float(np.mean(f - actual)), 1)})

res = pd.DataFrame(results)
res.to_csv(RESULTS / "method_comparison.csv", index=False)
best = res.loc[res.groupby("product")["MAPE_%"].idxmin()]
best.to_csv(RESULTS / "best_method_per_product.csv", index=False)

# ------------------------------------------------------------------
# 4. Charts
# ------------------------------------------------------------------
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})

fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
for ax, col in zip(axes, sales):
    ax.plot(sales.index, sales[col], color="#9a9a9a", lw=1, label="Actual sales")
    b = best.loc[best["product"] == col, "method"].iloc[0]
    ax.plot(sales.index[-TEST:], forecasts[col][b], color="#1f5f8b", lw=2,
            label=f"Best: {b.split(' (')[0].split(' ')[0] if 'Holt' in b else b}")
    ax.plot(sales.index[-TEST:], forecasts[col]["Moving avg (8w)"], color="#e07a1f",
            lw=1.2, ls="--", label="Moving avg (8w)")
    ax.axvspan(sales.index[-TEST], sales.index[-1], color="#eef4f8")
    ax.set_title(col.capitalize(), loc="left", fontweight="bold")
    ax.set_ylabel("Units / week")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
axes[-1].set_xlabel("Shaded area = 26-week test period")
fig.suptitle("Weekly demand and forecasts", fontsize=13)
fig.tight_layout(); fig.savefig(RESULTS / "forecasts.png"); plt.close(fig)

pivot = res.pivot(index="method", columns="product", values="MAPE_%")
pivot.index = [m.split(" (")[0] if m.startswith("Holt") is False else "Holt-Winters" for m in pivot.index]
pivot = pivot.groupby(level=0).min().sort_values("bedsheets")
fig, ax = plt.subplots(figsize=(8, 4.2))
pivot.plot.barh(ax=ax, color=["#1f5f8b", "#4aa3c7", "#e07a1f"], width=0.75)
ax.set_xlabel("MAPE on test period (%) – lower is better")
ax.set_ylabel("")
ax.set_title("Forecast error by method")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(RESULTS / "error_by_method.png"); plt.close(fig)

print(res.to_string(index=False))
print("\nBest per product:\n", best.to_string(index=False))
