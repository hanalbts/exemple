# Turbofan engine Remaining Useful Life (RUL) prediction

Capstone project, Deep Learning course (semester 20261), Hanoi University of Science and Technology.

This project predicts how many operating cycles remain before a turbofan engine failure using the NASA C-MAPSS data set. It compares:

- `mlp` — MLP
- `cnn` — 1D-CNN
- `lstm` — LSTM
- `transformer` — Transformer encoder

## Repository structure

```text
├── app.py                  Gradio demo
├── Dockerfile              demo container
├── docker-compose.yml      Docker demo service
├── requirements.txt
├── checkpoints/            trained model checkpoints
├── data/CMAPSS/            NASA C-MAPSS FD001–FD004 data
└── src/
    ├── data.py             loading and preprocessing utilities
    ├── metrics.py          RMSE, MAE, and NASA PHM08 score
    ├── models.py           MLP, 1D-CNN, LSTM, Transformer
    └── train.py            training and evaluation entry point
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train a model

```bash
python src/train.py --model lstm --subset FD001
python src/train.py --model cnn --subset FD001
python src/train.py --model mlp --subset FD001
python src/train.py --model transformer --subset FD001
```

Checkpoints are written to `checkpoints/`, with the fitted preprocessing, so the demo applies exactly the same normalisation. The command reports RMSE, MAE and the asymmetric NASA PHM08 score on the test set, and the RMSE against the true RUL capped at 125.

Run `python src/train.py --help` for all options.

## Gradio demo

After training at least one model:

```bash
python app.py
```

Open `http://localhost:7860`. Select a C-MAPSS subset and test engine to compare available trained predictions across its operating cycles.

### Docker

```bash
docker compose up --build demo
```

## Method

**Preprocessing** (`src/data.py`)

- 14 informative sensors are kept (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21); the other 7 are constant or flat.
- Operating conditions are found with K-Means on the 3 settings (6 for FD002 and FD004, 1 otherwise). Each sensor is z-score normalised **per operating condition**, and the condition is added as a one-hot input (20 features instead of 14).
- Training targets are the RUL capped at 125 cycles.
- 30-cycle sliding windows; test engines shorter than 30 cycles are left-padded by repeating their first cycle.
- 20 % of the training **engines** (not windows) are held out for validation, so overlapping windows of one engine never appear in both sets. Normalisation statistics come from the training engines only.

**Training** (`src/train.py`)

- MSE loss on RUL / 125, so every model trains on targets in [0, 1].
- Adam (learning rate 1e-3, weight decay 1e-4), batch size 256, gradient clipping at norm 1.
- The learning rate is halved when the validation RMSE stops improving for 4 epochs.
- Early stopping after 12 epochs without improvement (at most 60 epochs); the best validation checkpoint is kept.

The demo evaluates a prediction at every observed cycle of the selected engine.
