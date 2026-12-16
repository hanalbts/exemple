"""Loading and preprocessing of the NASA C-MAPSS turbofan degradation dataset.

Pipeline
--------
1. Read the raw space-separated files (26 columns: unit, cycle, 3 settings, 21 sensors).
2. Build the training target: piecewise-linear RUL, i.e. RUL = min(max_cycle - cycle, RUL_CAP).
3. Identify the operating condition of every cycle (1 condition for FD001/FD003,
   6 conditions for FD002/FD004, found with K-Means on the 3 operational settings).
4. Normalise each sensor separately for each operating condition (z-score, statistics
   computed on the training engines only).
5. Cut every engine into sliding windows of WINDOW cycles. Short test engines are
   left-padded by repeating their first cycle.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "CMAPSS"

SETTINGS = ["setting_1", "setting_2", "setting_3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTINGS + SENSORS

# Sensors kept as model inputs. The 7 others (s1, s5, s6, s10, s16, s18, s19) are
# constant or carry no degradation trend in the single-condition subsets.
USED_SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11",
                "s12", "s13", "s14", "s15", "s17", "s20", "s21"]

N_CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}
RUL_CAP = 125
WINDOW = 30


def read_raw(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, :26]
    df.columns = COLUMNS
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def add_train_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    df = df.copy()
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = np.minimum(max_cycle - df["cycle"], cap).astype(np.float32)
    return df


@dataclass
class Preprocessor:
    """Fitted on the training set, then applied unchanged to validation/test/demo data."""

    n_conditions: int
    kmeans: KMeans | None = None
    mean: dict = field(default_factory=dict)   # condition -> np.ndarray (n_sensors,)
    std: dict = field(default_factory=dict)

    @property
    def n_features(self) -> int:
        # normalised sensors + one-hot operating condition (only if > 1 condition)
        return len(USED_SENSORS) + (self.n_conditions if self.n_conditions > 1 else 0)

    def _conditions(self, df: pd.DataFrame) -> np.ndarray:
        if self.n_conditions == 1:
            return np.zeros(len(df), dtype=int)
        return self.kmeans.predict(df[SETTINGS].to_numpy())

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        if self.n_conditions > 1:
            self.kmeans = KMeans(self.n_conditions, n_init=10, random_state=0)
            self.kmeans.fit(df[SETTINGS].to_numpy())
        cond = self._conditions(df)
        x = df[USED_SENSORS].to_numpy(dtype=np.float64)
        for c in range(self.n_conditions):
            xc = x[cond == c]
            self.mean[c] = xc.mean(axis=0)
            self.std[c] = xc.std(axis=0) + 1e-8
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cond = self._conditions(df)
        x = df[USED_SENSORS].to_numpy(dtype=np.float64)
        out = np.empty_like(x)
        for c in range(self.n_conditions):
            m = cond == c
            out[m] = (x[m] - self.mean[c]) / self.std[c]
        if self.n_conditions > 1:
            onehot = np.eye(self.n_conditions)[cond]
            out = np.concatenate([out, onehot], axis=1)
        return out.astype(np.float32)

    def state_dict(self) -> dict:
        return {
            "n_conditions": self.n_conditions,
            "centers": None if self.kmeans is None else self.kmeans.cluster_centers_.tolist(),
            "mean": {int(k): v.tolist() for k, v in self.mean.items()},
            "std": {int(k): v.tolist() for k, v in self.std.items()},
        }

    @classmethod
    def from_state_dict(cls, d: dict) -> "Preprocessor":
        p = cls(n_conditions=d["n_conditions"])
        if d["centers"] is not None:
            centers = np.asarray(d["centers"])
            p.kmeans = KMeans(len(centers), n_init=1)
            p.kmeans.fit(centers)                      # sets internal attributes
            p.kmeans.cluster_centers_ = centers        # exact fitted centres
        p.mean = {int(k): np.asarray(v) for k, v in d["mean"].items()}
        p.std = {int(k): np.asarray(v) for k, v in d["std"].items()}
        return p


def pad_left(x: np.ndarray, window: int) -> np.ndarray:
    if len(x) >= window:
        return x
    pad = np.repeat(x[:1], window - len(x), axis=0)
    return np.concatenate([pad, x], axis=0)


def make_windows(features: np.ndarray, units: np.ndarray, targets: np.ndarray | None,
                 window: int = WINDOW):
    """All sliding windows of every engine (training/validation)."""
    xs, ys = [], []
    for u in np.unique(units):
        m = units == u
        fu = pad_left(features[m], window)
        n = len(fu) - window + 1
        idx = np.arange(window)[None, :] + np.arange(n)[:, None]
        xs.append(fu[idx])
        if targets is not None:
            tu = targets[m]
            tu = np.concatenate([np.full(len(fu) - len(tu), tu[0]), tu])
            ys.append(tu[window - 1:])
    x = np.concatenate(xs).astype(np.float32)
    y = None if targets is None else np.concatenate(ys).astype(np.float32)
    return x, y


def last_windows(features: np.ndarray, units: np.ndarray, window: int = WINDOW):
    """Only the last window of every engine (test set evaluation)."""
    out, ids = [], []
    for u in np.unique(units):
        fu = pad_left(features[units == u], window)
        out.append(fu[-window:])
        ids.append(u)
    return np.stack(out).astype(np.float32), np.asarray(ids)


def engine_history_windows(features: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """One window ending at every cycle of a single engine (used by the demo)."""
    w = [pad_left(features[: t + 1], window)[-window:] for t in range(len(features))]
    return np.stack(w).astype(np.float32)


@dataclass
class SubsetData:
    subset: str
    prep: Preprocessor
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray          # true RUL of the test engines (not capped)
    test_units: np.ndarray


def load_subset(subset: str, val_fraction: float = 0.2, seed: int = 0,
                window: int = WINDOW, data_dir: Path = DATA_DIR) -> SubsetData:
    train = add_train_rul(read_raw(data_dir / f"train_{subset}.txt"))
    test = read_raw(data_dir / f"test_{subset}.txt")
    rul_test = pd.read_csv(data_dir / f"RUL_{subset}.txt", sep=r"\s+", header=None)[0].to_numpy()

    # split the training ENGINES (not windows) into train / validation
    rng = np.random.default_rng(seed)
    units = train["unit"].unique()
    rng.shuffle(units)
    n_val = int(round(len(units) * val_fraction))
    val_units = set(units[:n_val].tolist())
    is_val = train["unit"].isin(val_units).to_numpy()

    prep = Preprocessor(N_CONDITIONS[subset]).fit(train[~is_val])
    f_train = prep.transform(train)
    u = train["unit"].to_numpy()
    y = train["RUL"].to_numpy()
    x_tr, y_tr = make_windows(f_train[~is_val], u[~is_val], y[~is_val], window)
    x_va, y_va = make_windows(f_train[is_val], u[is_val], y[is_val], window)

    f_test = prep.transform(test)
    x_te, test_units = last_windows(f_test, test["unit"].to_numpy(), window)
    return SubsetData(subset, prep, x_tr, y_tr, x_va, y_va, x_te,
                      rul_test.astype(np.float32), test_units)
