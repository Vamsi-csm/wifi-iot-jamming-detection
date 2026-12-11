"""Run the trained detector on a single observation window."""
import argparse
import joblib
import pandas as pd

from src.generate_data import CLASSES, FEATURES


def predict(values, model_path="models/detector.joblib"):
    model = joblib.load(model_path)
    probs = model.predict_proba(pd.DataFrame([values], columns=FEATURES))[0]
    idx = int(probs.argmax())
    return CLASSES[idx], dict(zip(CLASSES.values(), probs.round(3).tolist()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for f in FEATURES:
        p.add_argument(f"--{f}", type=float, required=True)
    a = p.parse_args()
    label, probs = predict([getattr(a, f) for f in FEATURES])
    print("Prediction:", label)
    print("Probabilities:", probs)
