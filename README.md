# Turbofan engine Remaining Useful Life (RUL) prediction

Capstone project, Deep Learning course (semester 20261), Hanoi University of Science and Technology.

We estimate how many operating cycles a turbofan engine has left before failure from its
sensor history. We compare four deep learning architectures on the
[NASA C-MAPSS](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
dataset: an **MLP** baseline, a **1D-CNN**, an **LSTM** and a **Transformer encoder**. A
**Gradio** demo shows the predictions of every model along the life of an engine.

![Demo](docs/demo.png)

## Results

Test RMSE in cycles, mean ± standard deviation over 3 seeds (lower is better). The
full tables are in [`results/summary.csv`](results/summary.csv) and every single run is
in [`results/all_runs.csv`](results/all_runs.csv).

**Against the true RUL given by NASA**

| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| MLP | **15.00 ± 0.57** | 27.24 ± 0.68 | **14.27 ± 0.29** | 27.67 ± 0.28 |
| 1D-CNN | 17.25 ± 1.52 | 29.11 ± 2.03 | 17.48 ± 1.15 | 30.10 ± 0.76 |
| LSTM | 15.48 ± 0.73 | **27.07 ± 0.68** | 16.38 ± 1.13 | **26.59 ± 0.20** |
| Transformer | 18.78 ± 0.98 | 28.05 ± 0.92 | 18.63 ± 0.74 | 28.85 ± 0.84 |

**Against the true RUL capped at 125 cycles** (the training target)

| Model | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| MLP | **13.78 ± 0.67** | **14.21 ± 0.88** | **12.88 ± 0.24** | 15.34 ± 0.57 |
| 1D-CNN | 15.96 ± 2.07 | 17.21 ± 0.81 | 16.09 ± 1.26 | 17.84 ± 0.82 |
| LSTM | 14.43 ± 0.57 | 14.23 ± 0.26 | 15.27 ± 1.46 | **14.84 ± 0.31** |
| Transformer | 17.73 ± 1.00 | 16.17 ± 0.23 | 17.62 ± 0.82 | 18.00 ± 0.57 |

Best value per subset in bold. On FD002 and FD004, 22 % and 27 % of the test engines still have more than 125 cycles left; the models never predict much above 125, which explains most of the gap between the two tables.

![RMSE by subset](results/figures/rmse_by_subset.png)

## Repository structure

```
├── app.py                  Gradio demo
├── Dockerfile              image for the demo (and for retraining)
├── docker-compose.yml      `demo` and `train` services
├── requirements.txt
├── data/CMAPSS/            NASA C-MAPSS dataset (train/test/RUL files for FD001–FD004)
├── models/                 trained models used by the demo (one per subset and model)
├── results/                summary tables, every run, figures
├── docs/                   demo screenshots
└── src/rul/
    ├── data.py             loading, operating-condition normalisation, sliding windows
    ├── models.py           MLP, 1D-CNN, LSTM, Transformer
    ├── metrics.py          RMSE and NASA scoring function
    ├── train.py            training of one model on one subset
    ├── run_all.py          full experiment (4 models × 4 subsets × 3 seeds)
    └── summarize.py        tables, figures and selection of the demo models
```

## Quick start

### With Docker (recommended)

```bash
docker compose up --build demo          # demo on http://localhost:7860
docker compose run --rm train           # optional: retrain everything (~1 h on CPU)
```

### Without Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py                           # demo on http://localhost:7860

# retrain
export PYTHONPATH=src
python -m rul.train --subset FD001 --model lstm      # one model
python -m rul.run_all --seeds 0 1 2 --workers 2      # full experiment
python -m rul.summarize                               # tables, figures, demo models
```

## Method

**Data.** C-MAPSS contains simulated run-to-failure trajectories of a fleet of turbofan
engines (21 sensors, 3 operational settings, one row per cycle) in four subsets:

| Subset | Train engines | Test engines | Operating conditions | Fault modes |
|---|---|---|---|---|
| FD001 | 100 | 100 | 1 | HPC degradation |
| FD002 | 260 | 259 | 6 | HPC degradation |
| FD003 | 100 | 100 | 1 | HPC + fan degradation |
| FD004 | 249 | 248 | 6 | HPC + fan degradation |

**Preprocessing** (`src/rul/data.py`)
- 14 informative sensors are kept (s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21).
- Operating conditions are found with K-Means on the 3 settings (6 clusters for FD002/FD004);
  each sensor is z-score normalised **per operating condition**, and the condition is added
  as a one-hot input.
- Target: piecewise-linear RUL capped at 125 cycles (an engine is considered healthy early in its life).
- Sliding windows of 30 cycles; short test engines are left-padded.
- 20 % of the training **engines** are held out for validation (early stopping, model selection).
  Statistics are computed on the training engines only.

**Training** (`src/rul/train.py`): MSE loss on RUL/125, Adam (lr 1e-3, weight decay 1e-4),
batch 256, ReduceLROnPlateau, gradient clipping, early stopping on validation RMSE (patience 12,
max 60 epochs).

**Evaluation**: the last window of every test engine is compared with the true RUL given by
NASA. We report RMSE and the asymmetric NASA scoring function, which penalises late predictions
more than early ones.

## References

1. A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation", PHM 2008.
2. F. O. Heimes, "Recurrent neural networks for remaining useful life estimation", PHM 2008.
3. G. S. Babu, P. Zhao, X.-L. Li, "Deep convolutional neural network based regression approach for estimation of remaining useful life", DASFAA 2016.
4. S. Zheng, K. Ristovski, A. Farahat, C. Gupta, "Long short-term memory network for remaining useful life estimation", IEEE ICPHM 2017.
5. A. Vaswani et al., "Attention is all you need", NeurIPS 2017.
