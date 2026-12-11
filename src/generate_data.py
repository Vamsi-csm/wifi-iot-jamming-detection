"""Generate a synthetic Wi-Fi IoT transport-layer traffic dataset.

Each row is one observation window (for example 1 second) of a link.
Features are transport-layer measurements. The label is the link state:
  0 = normal, 1 = constant jammer, 2 = random jammer, 3 = reactive jammer.

The data is SIMULATED, not captured from real hardware. Replace it with real
traces (same column names) to use the pipeline on real data.
"""
import argparse
import numpy as np
import pandas as pd

CLASSES = {0: "normal", 1: "constant", 2: "random", 3: "reactive"}
FEATURES = ["pdr", "throughput_kbps", "rtt_ms", "retransmit_rate",
            "jitter_ms", "timeout_rate"]


def _window(rng, label):
    """Return one feature row for the given link state."""
    if label == 0:    # healthy link
        pdr = rng.normal(0.96, 0.02)
        thr = rng.normal(900, 80)
        rtt = rng.normal(20, 4)
        ret = rng.normal(0.03, 0.01)
        jit = rng.normal(3, 1)
        tmo = rng.normal(0.01, 0.005)
    elif label == 1:  # constant jammer: link almost dead
        pdr = rng.normal(0.08, 0.05)
        thr = rng.normal(60, 30)
        rtt = rng.normal(140, 30)
        ret = rng.normal(0.80, 0.08)
        jit = rng.normal(25, 6)
        tmo = rng.normal(0.60, 0.10)
    elif label == 2:  # random jammer: bursty, medium damage
        pdr = rng.normal(0.50, 0.15)
        thr = rng.normal(420, 120)
        rtt = rng.normal(70, 25)
        ret = rng.normal(0.35, 0.10)
        jit = rng.normal(15, 5)
        tmo = rng.normal(0.20, 0.08)
    else:             # reactive jammer: targets packets, RTT stays odd
        pdr = rng.normal(0.30, 0.10)
        thr = rng.normal(250, 90)
        rtt = rng.normal(45, 12)
        ret = rng.normal(0.55, 0.10)
        jit = rng.normal(9, 3)
        tmo = rng.normal(0.35, 0.09)
    row = np.array([pdr, thr, rtt, ret, jit, tmo])
    row[[0, 3, 5]] = np.clip(row[[0, 3, 5]], 0, 1)      # rates stay in [0, 1]
    row[[1, 2, 4]] = np.clip(row[[1, 2, 4]], 0.1, None)  # no negatives
    return row


def generate_iid(n_samples=8000, seed=42):
    """Independent windows, used to train the detector."""
    rng = np.random.default_rng(seed)
    labels = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.4, 0.2, 0.2, 0.2])
    X = np.vstack([_window(rng, l) for l in labels])
    df = pd.DataFrame(X, columns=FEATURES)
    df["label"] = labels
    return df


def generate_timeseries(n_steps=6000, seed=7):
    """One long link timeline with attack episodes, used for forecasting.

    An attack is preceded by a short degradation phase, so the next window
    can be predicted from recent windows.
    """
    rng = np.random.default_rng(seed)
    rows, labels, t = [], [], 0
    while t < n_steps:
        if rng.random() < 0.7:                      # quiet period
            length = int(rng.integers(30, 90))
            for _ in range(length):
                rows.append(_window(rng, 0)); labels.append(0)
        else:                                       # warning then attack
            warn = int(rng.integers(3, 7))
            attack = int(rng.integers(20, 60))
            kind = int(rng.integers(1, 4))
            for i in range(warn):                   # gradual degradation
                w = _window(rng, 0)
                mix = (i + 1) / (warn + 1)
                w = (1 - mix) * w + mix * _window(rng, kind)
                rows.append(w); labels.append(0)
            for _ in range(attack):
                rows.append(_window(rng, kind)); labels.append(kind)
        t = len(rows)
    df = pd.DataFrame(np.vstack(rows)[:n_steps], columns=FEATURES)
    df["label"] = labels[:n_steps]
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="data")
    a = p.parse_args()
    generate_iid().to_csv(f"{a.out_dir}/jamming_windows.csv", index=False)
    generate_timeseries().to_csv(f"{a.out_dir}/jamming_timeline.csv", index=False)
    print("Saved datasets to", a.out_dir)
