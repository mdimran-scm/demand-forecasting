# 📈 Demand Forecasting – Home Textiles

Which forecasting method should a home-textile retailer trust? This project compares five methods on three years of weekly sales for **bedsheets, curtains and cushions**. Each method is written from scratch in NumPy, so every step is visible, and each one is tested on a 26-week hold-out period.

## Methods compared

1. **Naive**: next week = this week
2. **Seasonal naive**: next week = same week last year
3. **Moving average (8 weeks)**
4. **Simple exponential smoothing**, with α tuned on training data
5. **Holt-Winters (additive)**: level + trend + 52-week seasonality, with parameters tuned by grid search

The sales data is simulated with an upward trend, a **Diwali peak**, a **wedding-season bump** and random noise.

## Results (26-week test period)

| Product | Best method | MAPE | Moving average MAPE |
|---|---|---|---|
| Bedsheets | Holt-Winters | **5.7%** | 10.9% |
| Curtains | Naive | **9.3%** | 14.9% |
| Cushions | Holt-Winters | **6.8%** | 8.4% |

![Forecasts](results/forecasts.png)
![Error by method](results/error_by_method.png)

### What I learned

- **Holt-Winters roughly halves the error** for products with a strong, repeating festive peak. The moving average reacts too late: it peaks *after* Diwali, which means stock-outs during the peak and excess stock after it.
- **The simplest method can win.** For curtains, the naive forecast beat Holt-Winters on this test window. It's always worth testing against a simple baseline.
- Holt-Winters shows a small **positive bias** (over-forecasting). In practice that means slightly more safety stock, which is acceptable for the peak season but worth monitoring.

Full comparison: [`results/method_comparison.csv`](results/method_comparison.csv)

## Run it

```bash
pip install -r requirements.txt
python forecast.py
```

## Next steps

- Use these forecasts as input to the [inventory optimization](https://github.com/mdimran-scm/inventory-optimization) model.
- Add external drivers (festival dates move each year, promotions, price).
- Try rolling-origin cross-validation instead of a single test window.

**Tools:** Python · NumPy · pandas · Matplotlib
