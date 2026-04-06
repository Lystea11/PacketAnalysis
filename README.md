# PacketAnalysis

Network traffic anomaly detection using unsupervised statistical methods and supervised machine learning. Trained and validated on the [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) dataset with cross-dataset evaluation on [CICIDS 2017](https://www.unb.ca/cic/datasets/ids-2017.html).

## Overview

This project implements two complementary detection approaches:

**Unsupervised Detection** (`statistical_detection.py`) — Three methods combined via ensemble scoring:
- **Isolation Forest** — Multi-dimensional outlier detection in network flow feature space
- **Flow-Level Anomaly Detection** — Per-flow indicators for scanning, DDoS, and connection state anomalies
- **Behavioral Profiling** — Statistical baselines per service-protocol combination with z-score deviation scoring

**Supervised Detection** (`supervised_detection.py`) — Trains and compares multiple classifiers:
- XGBoost, Random Forest, Gradient Boosting, LightGBM, Extra Trees
- Optimized for precision with class-balanced training
- Saves the best-performing model for reuse

## Project Structure

```
PacketAnalysis/
├── main.py                    # Basic traffic summary (packet volume per IP/port/protocol)
├── statistical_detection.py   # Unsupervised anomaly detection (3-method ensemble)
├── supervised_detection.py    # Supervised ML model training and comparison
├── validation_evaluation.py   # Performance evaluation against ground truth labels
├── cicids_data_mapper.py      # Maps CICIDS features to UNSW-NB15 format
├── test_model_on_cicids.py    # Cross-dataset generalization test
├── requirements.txt
├── data/                      # Dataset files (not tracked in git)
└── docs/
    ├── methodology.md         # Detailed methodology and math behind each method
    └── IMPROVEMENTS.md        # Changelog of detection system improvements
```

## Setup

```bash
pip install -r requirements.txt
```

### Data

Download the datasets and place them in `data/`:

- **UNSW-NB15**: `UNSW-NB15_1.csv`, `UNSW-NB15_2.csv` — [Download](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
- **CICIDS 2017** (optional, for cross-dataset testing): `Monday-WorkingHours.pcap_ISCX.csv`, `Tuesday-WorkingHours.pcap_ISCX.csv` — [Download](https://www.unb.ca/cic/datasets/ids-2017.html)

## Usage

**Run unsupervised detection:**
```bash
python statistical_detection.py
```
Outputs an anomaly-scored CSV to `data/detection_results.csv`.

**Train supervised models:**
```bash
python supervised_detection.py
```
Trains all classifiers, compares them, and saves the best model to `data/best_attack_detector.pkl`.

**Evaluate detection performance:**
```bash
python validation_evaluation.py
```
Runs the unsupervised pipeline and evaluates against ground truth labels (precision, recall, F1, per-attack-type breakdown, threshold sensitivity).

**Cross-dataset test:**
```bash
python test_model_on_cicids.py
```
Tests the UNSW-NB15-trained model on CICIDS data to measure generalization.

## Documentation

- [`docs/methodology.md`](docs/methodology.md) — Full description of each detection method, mathematical foundations, feature engineering, ensemble scoring, and tuning guidance.
- [`docs/IMPROVEMENTS.md`](docs/IMPROVEMENTS.md) — Record of performance improvements (fixing broken entropy analysis, rebalancing ensemble weights, threshold optimization).
