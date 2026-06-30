# Market Making Submission

End-to-end solution covering adverse selection analysis, spread recommendation, an adversity prediction model, an externalization strategy, and a dynamic quoting engine for a market-making LP across 6 clients over a 2-month trade dataset.

## Repo Structure

```
final_task1.py + task1_results.csv + task1_writeup.pdf   # Adversity profiles
final_task2.py + task2_results.csv + task2_writeup.pdf   # Client profitability & spread
final_task3.py + task3_results.csv + task3_writeup.pdf   # Adversity prediction model
final_task4.py + task4_results.csv + task4_writeup.pdf   # Externalization threshold
final_task5.py            + task5_writeup.pdf            # Dynamic quoting strategy
Question3.pdf                                             # Original problem statement
```

## Task 1 — Adversity Profile
Computed the % of trades adverse to the LP at horizons τ ∈ {5,10,15,20,25,30}s for each client. Adversity rises monotonically with τ for every client, but the slope differs sharply: Client A barely moves (39.7% → 41.7%), while Client F climbs steeply (47.0% → 61.9%), indicating a clear least-to-most-informed ordering A < B < C < D < E < F.

## Task 2 — Client Profitability & Spread Recommendation
Computed expected PnL per trade per horizon and an aggregate PnL metric (uniform average across horizons). Clients A–D are net profitable to the LP (D only marginally, +0.30), while E and F are net costly (−0.40, −1.44). Derived a closed-form minimum half-spread δ* required to make aggregate PnL ≥ 0 per client — δ* = 0 for A/B/C, rising to 0.033 for Client F, directly tracking the steepness of each client's adversity curve from Task 1.

## Task 3 — Adversity Prediction Model
LightGBM binary classifier (one per horizon, 15 engineered features: spread/volume normalisations, trade-price deviation from mid, rolling volatility, time-of-day, per-client rolling behavior). Chronological 60/20/20 train/val/test split to avoid leakage. Test accuracy ~55.9%, modestly above the 50% random baseline — expected, since short-horizon mid-price moves are close to efficient-market noise. The value is in probability ranking (used to drive Task 4), not raw accuracy.

## Task 4 — Optimal Externalization Threshold
For each client and horizon, swept θ ∈ [0,1] on validation data to find the threshold that maximizes PnL under the rule "externalize if P(adverse) > θ", then evaluated on held-out test data. Optimal thresholds are client- and horizon-specific (e.g., θ* ≈ 0.50 for low-adversity clients A–C vs. θ* down to 0.00 for high-adversity clients E/F at long horizons), and a single global threshold would clearly underperform — it would either over-protect against benign clients or under-protect against informed ones.

## Task 5 — Dynamic Quoting Under Inventory Pressure
Avellaneda–Stoikov-style quoting function combining four additive components: a volatility-scaled base spread, an adversity premium (driven by the Task 3 model output), a normalised inventory skew, and a quadratic end-of-day unwind term. Validated on a 42-day held-out window with a deterministic expected-PnL fill model: total net PnL ≈ 22,199, Sharpe-like score ≈ 26.8, profitable on 81% of days, with effective intraday inventory control (avg |end-of-day inventory| ≈ 1,625 units). Adapts to regime shifts implicitly through (I, σ, α, η) without explicit regime detection.

## How to Run
Each `final_taskN.py` expects `trade_data.csv` in the working directory and is runnable standalone (`python final_taskN.py`), regenerating the corresponding `taskN_results.csv`. Tasks 3–5 additionally require `lightgbm`, `scikit-learn`, and `matplotlib`.
