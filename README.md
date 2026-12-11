# Jamming Detection and Forecasting in Wi-Fi Based IoT Systems

A machine learning project that **detects** and **forecasts** jamming attacks on Wi-Fi IoT links using **transport-layer parameters** (packet delivery ratio, throughput, RTT, retransmission rate, jitter, timeout rate).

> **Data note:** the dataset is **simulated** with `src/generate_data.py`. It is not captured from real hardware, so the scores below show that the pipeline works, not real-world performance. To use real traces, save them as CSV with the same column names and point the training scripts at them.

## What it does

| Task | Model | Question it answers |
|---|---|---|
| Detection | Random Forest | Is this window normal, or a constant, random or reactive jammer? |
| Forecasting | Gradient Boosting on a sliding window of the last 5 windows | Will the **next** window be under attack? |

The forecaster is split **in time order** (first 80% train, last 20% test), so it never sees the future during training.

## Results (simulated data)

| Model | Metric | Value |
|---|---|---|
| Detector | Accuracy | 0.992 |
| Detector | Macro F1 | 0.990 |
| Forecaster | ROC-AUC | 0.996 |
| Forecaster | F1 | 0.959 |
| Persistence baseline | F1 | 0.929 |

Plots are saved in `results/`: confusion matrix, feature importance and forecast curve.

## Project structure

```
src/generate_data.py     simulate transport-layer traffic with 3 jammer types
src/train_detector.py    train and evaluate the detector, save plots
src/train_forecaster.py  sliding-window forecaster, time-ordered split
src/predict.py           classify one window from the command line
tests/                   pytest checks on data and windowing
.github/workflows/ci.yml GitHub Actions: tests and training on every push
```

## Quick start

```bash
git clone https://github.com/<your-username>/wifi-iot-jamming-detection.git
cd wifi-iot-jamming-detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.generate_data        # creates data/*.csv
python -m src.train_detector       # trains detector, writes results/
python -m src.train_forecaster     # trains forecaster
pytest -q                          # run tests

python -m src.predict --pdr 0.07 --throughput_kbps 55 --rtt_ms 150 \
  --retransmit_rate 0.82 --jitter_ms 26 --timeout_rate 0.6
```

## Jammer types simulated

- **Constant:** link almost dead, very low PDR and very high retransmissions
- **Random:** bursty, medium damage
- **Reactive:** targets packets, so RTT stays moderate while PDR drops

## Limitations and future work

- Replace the simulated data with real Wi-Fi IoT traces (for example from an ESP32 testbed).
- Compare with other models (XGBoost, LSTM) and test on unseen jammer patterns.
- Add a lightweight version for edge devices.

## Author

Gunturu Vamsi, B.Tech CSE (AI and Machine Learning). Licensed under the MIT License.
