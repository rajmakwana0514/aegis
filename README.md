# AEGIS

Transaction anomaly detection with an **Isolation Forest** (scikit-learn) and **tiered risk scoring** — every transaction gets a 0–100 risk score, a tier, and a suggested action, instead of a bare yes/no flag.

## How it works

1. **Features** per transaction: log amount, hour of day, account velocity (transactions in the last hour), merchant risk, device age, and distance from the account's usual location.
2. **Model:** `IsolationForest` (300 trees) on standardised features — anomalies isolate in fewer splits, so they score as high-risk.
3. **Risk tiers** from the rescaled anomaly score:

   | Risk score | Tier | Suggested action |
   | --- | --- | --- |
   | 85–100 | Critical | Block and review |
   | 65–84 | High | Step-up verification |
   | 40–64 | Medium | Monitor |
   | 0–39 | Low | Allow |

## Demo results (synthetic data)

The bundled demo generates **2,040 synthetic records** — 2,000 normal transactions plus 40 injected fraud-like anomalies (large overnight amounts, rapid-fire velocity, new device, far from home) — with a fixed seed (verified run, seed 42):

- **40/40 injected anomalies caught** (100% recall)
- **0 false positives** among the 2,000 normal transactions

These numbers are from clearly-labelled synthetic data with strongly separated anomalies; they demonstrate the pipeline, not production performance.

## Run it

```bash
pip install -r requirements.txt
python aegis.py            # reproducible demo, seed 42
python aegis.py --seed 7
```

To use real data, replace `generate_synthetic_transactions` in `aegis.py` with your own transaction features using the same columns.

## Tech stack

Python · scikit-learn · pandas · NumPy

## Author

Raj Kamesh Makwana — final-year B.Sc. Computer Science, SPPU.
[GitHub](https://github.com/rajmakwana0514) · [LinkedIn](https://www.linkedin.com/in/raj-makwana-48ab0a314)
