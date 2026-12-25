# Hybrid AI-Based Anomaly Detection System Using Autoencoder and Isolation Forest

An AI-based intrusion detection project for securing hospital Internet of Medical Things (IoMT) devices, combining an **Autoencoder** and **Isolation Forest** to identify suspicious network activity.

> **Status:** Major project — ongoing. A runnable demo pipeline is included; it currently runs on synthetic demo data (see [Data](#data)).

## Overview

Hospital IoMT devices generate continuous network traffic, and unusual patterns in that traffic can indicate intrusion attempts or compromised devices. This project applies machine-learning methods to analyse network traffic and flag potential intrusions, supporting threat detection in healthcare IoT environments.

## Approach

The detector is **unsupervised** — it only ever learns from normal traffic, so it does not need labelled attack examples:

1. **Autoencoder** — a neural network with a narrow bottleneck layer (`features → 32 → 8 → 32 → features`) trained to reconstruct normal traffic. Attack traffic does not fit the learned normal pattern, so its reconstruction error is high.
2. **Isolation Forest** — isolates unusual points in feature space; points isolated in few splits are likely anomalies.
3. **Hybrid score** — both scores are normalised using normal validation traffic and averaged. A sample is flagged when its hybrid score passes the 95th percentile of normal validation scores.

Combining both signals is intended to make detection more robust than either method alone: the autoencoder captures complex patterns in normal behaviour, while Isolation Forest provides a fast check on feature-level outliers.

## Tech Stack

- **Language:** Python
- **Libraries:** Scikit-learn, Pandas, NumPy
- **Traffic analysis:** Wireshark (for capturing/inspecting real traffic)

The autoencoder is implemented with Scikit-learn's `MLPRegressor` to keep the demo lightweight and runnable anywhere; the same design can be swapped for a TensorFlow/Keras autoencoder for larger datasets.

## Project Structure

```text
.
├── data/
│   └── README.md              # About the data (synthetic demo vs real datasets)
├── src/
│   ├── generate_sample_data.py  # Synthetic IoMT traffic generator (demo only)
│   ├── model.py                 # HybridAnomalyDetector (Autoencoder + Isolation Forest)
│   ├── train.py                 # Train + evaluate, saves model and metrics
│   └── predict.py               # Score new traffic with a trained model
├── tests/
│   └── test_pipeline.py         # Smoke test for the detector
├── requirements.txt
└── README.md
```

## Getting Started

```bash
git clone https://github.com/harshavardhansai13-design/Hybrid-AI-Based-Anomaly-Detection-System-Using-Autoencoder-And-Isolation-Forest-.git
cd Hybrid-AI-Based-Anomaly-Detection-System-Using-Autoencoder-And-Isolation-Forest-
pip install -r requirements.txt

# Train (generates synthetic demo data if data/sample_traffic.csv is missing)
python -m src.train

# Score traffic with the trained model
python -m src.predict --data data/sample_traffic.csv --output results/predictions.csv
```

To train on your own dataset, provide a CSV with the feature columns listed in `src/generate_sample_data.py` and an optional `label` column (0 = normal, 1 = attack):

```bash
python -m src.train --data data/your_dataset.csv
```

## Data

The included sample data is **synthetic** — generated to mimic regular device telemetry versus scanning/flooding attack patterns so the pipeline runs end to end. It is not real hospital traffic. For real results, use a licensed public IoMT/IIoT intrusion dataset; see `data/README.md`.

## Demo Results (synthetic data)

On the synthetic demo set (4,000 normal + 600 attack rows), the hybrid detector flagged all 600 attack rows, with 182 false positives among normal rows (≈4.6%, in line with the 95th-percentile threshold). These numbers only show the pipeline works — they are **not** a claim about performance on real IoMT traffic.

## Roadmap

- [x] Synthetic demo data generator
- [x] Hybrid Autoencoder + Isolation Forest detector
- [x] Training, evaluation, and prediction scripts
- [ ] Train and evaluate on a real public IoMT intrusion dataset
- [ ] Capture and analyse real device traffic with Wireshark
- [ ] Tune thresholds and compare against each model alone
- [ ] Add charts and a small demo dashboard

## Author

**E. Harsha Vardhan Sai** — Computer Science and Design, SJC Institute of Technology

- GitHub: [@harshavardhansai13-design](https://github.com/harshavardhansai13-design)
- LinkedIn: [e-harsha-vardhan-sai](https://www.linkedin.com/in/e-harsha-vardhan-sai-b896272bb)
