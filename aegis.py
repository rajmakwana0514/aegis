"""
AEGIS - transaction anomaly detection with tiered risk scoring.

An Isolation Forest (scikit-learn) scores each transaction; the raw
anomaly score is converted into a 0-100 risk score and a tier
(Low / Medium / High / Critical) with a suggested action
(allow / monitor / step-up verification / block & review).

Demo data is SYNTHETIC: 2,000 normal transactions plus 40 injected
anomalies (2,040 records total), generated with a fixed seed so the
run is reproducible. Swap `generate_synthetic_transactions` for real
transaction features to use this on production data.

Run:  python aegis.py [--seed 42]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "log_amount",       # log transaction amount (INR)
    "hour",             # hour of day, 0-23
    "velocity_1h",      # transactions by this account in the last hour
    "merchant_risk",    # merchant risk score, 0-1
    "device_age_days",  # age of the device used, in days
    "distance_km",      # distance from the account's usual location
]

TIERS = [
    (85, "Critical", "Block and review"),
    (65, "High", "Step-up verification"),
    (40, "Medium", "Monitor"),
    (0, "Low", "Allow"),
]


def generate_synthetic_transactions(
    n_normal: int = 2_000,
    n_anomalies: int = 40,
    seed: int = 42,
) -> pd.DataFrame:
    """Synthetic demo data: everyday spending + injected fraud-like rows."""
    rng = np.random.default_rng(seed)

    normal = pd.DataFrame({
        "log_amount": rng.normal(7.3, 0.8, n_normal),          # ~Rs 1,500 median
        "hour": rng.integers(6, 24, n_normal),
        "velocity_1h": rng.poisson(1.2, n_normal),
        "merchant_risk": rng.beta(2, 8, n_normal),
        "device_age_days": rng.integers(30, 900, n_normal),
        "distance_km": rng.gamma(2.0, 8.0, n_normal),
        "is_anomaly": 0,
    })

    anomalies = pd.DataFrame({
        "log_amount": rng.normal(10.8, 0.6, n_anomalies),      # ~Rs 49,000 median
        "hour": rng.integers(0, 5, n_anomalies),               # overnight
        "velocity_1h": rng.poisson(9, n_anomalies),            # rapid-fire
        "merchant_risk": rng.beta(8, 2, n_anomalies),
        "device_age_days": rng.integers(0, 3, n_anomalies),    # brand-new device
        "distance_km": rng.gamma(6.0, 120.0, n_anomalies),     # far from home
        "is_anomaly": 1,
    })

    data = pd.concat([normal, anomalies], ignore_index=True)
    return data.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def risk_tier(risk_score: float) -> tuple[str, str]:
    for threshold, tier, action in TIERS:
        if risk_score >= threshold:
            return tier, action
    return "Low", "Allow"


def score_transactions(data: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Fit an Isolation Forest and attach risk score, tier and action."""
    contamination = max(data["is_anomaly"].mean(), 0.001)
    scaler = StandardScaler()
    features = scaler.fit_transform(data[FEATURES])

    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=seed,
    )
    model.fit(features)

    # decision_function: higher = more normal. Flip and rescale to 0-100.
    raw = -model.decision_function(features)
    risk = 100 * (raw - raw.min()) / (raw.max() - raw.min())

    scored = data.copy()
    scored["risk_score"] = risk.round(1)
    scored["flagged"] = (model.predict(features) == -1).astype(int)
    tiers = [risk_tier(score) for score in scored["risk_score"]]
    scored["tier"] = [tier for tier, _ in tiers]
    scored["action"] = [action for _, action in tiers]
    return scored


def evaluate(scored: pd.DataFrame) -> None:
    truth, flagged = scored["is_anomaly"], scored["flagged"]
    tp = int(((flagged == 1) & (truth == 1)).sum())
    fp = int(((flagged == 1) & (truth == 0)).sum())
    fn = int(((flagged == 0) & (truth == 1)).sum())
    tn = int(((flagged == 0) & (truth == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    print(f"Records scored      : {len(scored):,} "
          f"({int(truth.sum())} injected anomalies, synthetic demo data)")
    print(f"Anomalies caught    : {tp}/{tp + fn} (recall {recall:.1%})")
    print(f"False positives     : {fp} of {tn + fp:,} normal transactions")
    print(f"Precision           : {precision:.1%}")
    print("\nRisk tiers:")
    for _, tier, action in TIERS:
        count = int((scored["tier"] == tier).sum())
        print(f"  {tier:<9} {count:>5,}  -> {action}")
    print("\nHighest-risk transactions:")
    top = scored.nlargest(5, "risk_score")
    cols = ["risk_score", "tier", "velocity_1h", "merchant_risk", "is_anomaly"]
    print(top[cols].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="AEGIS anomaly detection demo")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("AEGIS - transaction anomaly detection (synthetic demo)\n")
    data = generate_synthetic_transactions(seed=args.seed)
    scored = score_transactions(data, seed=args.seed)
    evaluate(scored)


if __name__ == "__main__":
    main()
