"""Train and evaluate the jamming DETECTION model."""
import argparse
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import train_test_split

from src.generate_data import CLASSES, FEATURES, generate_iid


def main(n_samples=8000, out_dir="."):
    df = generate_iid(n_samples)
    X, y = df[FEATURES], df["label"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    metrics = {
        "accuracy": round(accuracy_score(y_te, pred), 4),
        "macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
        "n_train": len(X_tr), "n_test": len(X_te),
    }
    print(classification_report(y_te, pred,
          target_names=list(CLASSES.values()), digits=3))
    print(metrics)

    joblib.dump(model, f"{out_dir}/models/detector.joblib")
    with open(f"{out_dir}/results/detector_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_te, pred, display_labels=list(CLASSES.values()), ax=ax, colorbar=False)
    ax.set_title("Jamming detection: confusion matrix")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/results/confusion_matrix.png", dpi=150)

    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    imp.plot.barh(ax=ax)
    ax.set_title("Feature importance")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/results/feature_importance.png", dpi=150)
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-samples", type=int, default=8000)
    a = p.parse_args()
    main(a.n_samples)
