import numpy as np
from src.generate_data import FEATURES, generate_iid, generate_timeseries
from src.train_forecaster import make_windows


def test_dataset_shape_and_ranges():
    df = generate_iid(500)
    assert list(df.columns) == FEATURES + ["label"]
    assert df["pdr"].between(0, 1).all()
    assert (df["throughput_kbps"] > 0).all()
    assert set(df["label"].unique()) <= {0, 1, 2, 3}


def test_dataset_is_reproducible():
    a = generate_iid(100, seed=1)
    b = generate_iid(100, seed=1)
    assert a.equals(b)


def test_window_shapes():
    df = generate_timeseries(500)
    X, y = make_windows(df, lags=5, horizon=1)
    assert X.shape[1] == 5 * len(FEATURES)
    assert len(X) == len(y)
    assert set(np.unique(y)) <= {0, 1}
