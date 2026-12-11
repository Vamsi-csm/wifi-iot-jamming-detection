"""Train a FORECASTING model: will the NEXT window be under attack?

Uses the last `lags` windows as input (a sliding window) and predicts whether
the window `horizon` steps ahead is jammed. Data is split in time order, with
no shuffling, so the model never sees the future during training.
"""
import argparse
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.generate_data import FEATURES, generate_timeseries


def make_windows(df, lags=5, horizon=1):
    vals = df[FEATURES].to_numpy()
    jammed = (df["label"].to_numpy() > 0).astype(int)
    X, y = [], []
    for i in range(lags, len(df) - horizon + 1):
        X.append(vals[i - lags:i].ravel())
        y.append(jammed[i + horizon - 1])
    return np.array(X), np.array(y)


def main(lags=5, horizon=1, out_dir="."):
    df = generate_timeseries()
    X, y = make_windows(df, lags, horizon)
    split = int(len(X) * 0.8)                       # chronological split
    X_tr, X_te, y_tr, y_te = X[:split], X[split:], y[:split], y[split:]

    model = GradientBoostingClassifier(random_state=42)
    model.fit(X_tr, y_tr)
    prob = model.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)

    # Baseline: "next window equals the current one". Beating it shows the
    # model learns early-warning signs and does not just copy the present.
    base = X_te[:, (lags - 1) * len(FEATURES)] < 0.7  # latest pdr low -> jammed
    metrics = {
        "lags": lags, "horizon": horizon,
        "roc_auc": round(roc_auc_score(y_te, prob), 4),
        "precision": round(precision_score(y_te, pred), 4),
        "recall": round(recall_score(y_te, pred), 4),
        "f1": round(f1_score(y_te, pred), 4),
        "baseline_f1_persistence": round(f1_score(y_te, base.astype(int)), 4),
    }
    print(metrics)
    joblib.dump({"model": model, "lags": lags, "horizon": horizon},
                f"{out_dir}/models/forecaster.joblib")
    with open(f"{out_dir}/results/forecaster_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    n = min(300, len(y_te))
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(y_te[:n], label="actual jammed", drawstyle="steps-post")
    ax.plot(prob[:n], label="predicted probability", alpha=0.8)
    ax.set_xlabel("time window (test set)")
    ax.set_title(f"Jamming forecast, {horizon} step ahead")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out_dir}/results/forecast.png", dpi=150)
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lags", type=int, default=5)
    p.add_argument("--horizon", type=int, default=1)
    a = p.parse_args()
    main(a.lags, a.horizon)
