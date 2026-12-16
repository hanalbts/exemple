"""Loading and preprocessing utilities for the NASA C-MAPSS dataset."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


COLUMN_NAMES = [
    "unit", "cycle", "setting_1", "setting_2", "setting_3",
] + [f"sensor_{i}" for i in range(1, 22)]

SETTING_COLUMNS = ["setting_1", "setting_2", "setting_3"]

# The 14 sensors that carry a degradation trend. The other 7 (1, 5, 6, 10, 16,
# 18, 19) are constant or flat within each operating condition.
SENSOR_COLUMNS = [f"sensor_{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]

# FD002 and FD004 mix six flight conditions; FD001 and FD003 have only one.
N_CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}


def load_data(path: str | Path) -> pd.DataFrame:
    """Load a C-MAPSS text file and add conventional column names."""
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != len(COLUMN_NAMES):
        raise ValueError(
            f"Expected 26 columns in {path}, but found {frame.shape[1]}"
        )
    frame.columns = COLUMN_NAMES
    return frame


load_cmapss = load_data


def add_rul(df: pd.DataFrame, clip: Optional[int] = None) -> pd.DataFrame:
    """Append the remaining useful life for each row in a training frame."""
    result = df.copy()
    max_cycles = result.groupby("unit", sort=False)["cycle"].transform("max")
    result["RUL"] = max_cycles - result["cycle"]
    if clip is not None:
        result["RUL"] = result["RUL"].clip(upper=clip)
    return result


add_remaining_useful_life = add_rul


def get_feature_columns(df: pd.DataFrame, exclude_constant: bool = True) -> list[str]:
    """Return settings and sensor columns, optionally removing constants."""
    columns = [f"setting_{i}" for i in range(1, 4)] + [
        f"sensor_{i}" for i in range(1, 22)
    ]
    if exclude_constant:
        columns = [c for c in columns if df[c].nunique(dropna=False) > 1]
    return columns


def fit_scaler(train_df: pd.DataFrame, feature_columns: Iterable[str]) -> StandardScaler:
    """Fit a standard scaler on training observations only."""
    feature_columns = list(feature_columns)
    scaler = StandardScaler()
    scaler.fit(train_df[feature_columns].to_numpy(dtype=np.float32))
    return scaler


def scale_dataframe(
    df: pd.DataFrame,
    scaler: StandardScaler,
    feature_columns: Iterable[str],
) -> pd.DataFrame:
    """Scale selected feature columns without modifying any identifying columns."""
    result = df.copy()
    feature_columns = list(feature_columns)
    result[feature_columns] = scaler.transform(result[feature_columns].to_numpy(dtype=np.float32))
    return result


def create_sequences(
    df: pd.DataFrame,
    feature_columns: Iterable[str],
    window_size: int = 30,
    rul_column: str = "RUL",
) -> Tuple[np.ndarray, np.ndarray]:
    """Create one window/target pair for every valid engine cycle."""
    if window_size < 1:
        raise ValueError("window_size must be at least 1")

    feature_columns = list(feature_columns)
    x_windows: list[np.ndarray] = []
    y_targets: list[float] = []

    for _, engine in df.groupby("unit", sort=False):
        values = engine[feature_columns].to_numpy(dtype=np.float32)
        targets = engine[rul_column].to_numpy(dtype=np.float32)
        for end in range(window_size - 1, len(engine)):
            x_windows.append(values[end - window_size + 1:end + 1])
            y_targets.append(targets[end])

    if not x_windows:
        return (
            np.empty((0, window_size, len(feature_columns)), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    return np.asarray(x_windows, dtype=np.float32), np.asarray(y_targets, dtype=np.float32)


prepare_sequences = create_sequences


class ConditionNormalizer:
    """Z-score each sensor separately for each operating condition.

    In FD002 and FD004 the flight condition (altitude, Mach number, throttle)
    shifts every sensor much more than degradation does. The conditions are
    found with K-Means on the three settings, each sensor is normalised with
    the mean and standard deviation of its own condition, and the condition is
    appended as a one-hot vector. Statistics come from training engines only.
    """

    def __init__(self, n_conditions: int = 1):
        self.n_conditions = n_conditions
        self.centers: Optional[np.ndarray] = None
        self.mean: Optional[np.ndarray] = None   # (n_conditions, n_sensors)
        self.std: Optional[np.ndarray] = None

    @property
    def feature_names(self) -> list[str]:
        names = list(SENSOR_COLUMNS)
        if self.n_conditions > 1:
            names += [f"condition_{c}" for c in range(self.n_conditions)]
        return names

    def conditions(self, df: pd.DataFrame) -> np.ndarray:
        if self.n_conditions == 1:
            return np.zeros(len(df), dtype=int)
        settings = df[SETTING_COLUMNS].to_numpy(dtype=np.float64)
        distances = ((settings[:, None, :] - self.centers[None, :, :]) ** 2).sum(axis=2)
        return distances.argmin(axis=1)

    def fit(self, df: pd.DataFrame) -> "ConditionNormalizer":
        if self.n_conditions > 1:
            kmeans = KMeans(self.n_conditions, n_init=10, random_state=0)
            kmeans.fit(df[SETTING_COLUMNS].to_numpy(dtype=np.float64))
            self.centers = kmeans.cluster_centers_
        condition = self.conditions(df)
        values = df[SENSOR_COLUMNS].to_numpy(dtype=np.float64)
        self.mean = np.stack([values[condition == c].mean(axis=0)
                              for c in range(self.n_conditions)])
        self.std = np.stack([values[condition == c].std(axis=0) + 1e-8
                             for c in range(self.n_conditions)])
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        condition = self.conditions(df)
        values = df[SENSOR_COLUMNS].to_numpy(dtype=np.float64)
        out = (values - self.mean[condition]) / self.std[condition]
        if self.n_conditions > 1:
            out = np.concatenate([out, np.eye(self.n_conditions)[condition]], axis=1)
        return out.astype(np.float32)

    def state_dict(self) -> dict:
        """Plain Python values, so the state can be stored in a checkpoint."""
        return {
            "n_conditions": self.n_conditions,
            "centers": None if self.centers is None else self.centers.tolist(),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "ConditionNormalizer":
        normalizer = cls(state["n_conditions"])
        if state["centers"] is not None:
            normalizer.centers = np.asarray(state["centers"], dtype=np.float64)
        normalizer.mean = np.asarray(state["mean"], dtype=np.float64)
        normalizer.std = np.asarray(state["std"], dtype=np.float64)
        return normalizer


def split_engines(df: pd.DataFrame, validation_fraction: float = 0.2,
                  seed: int = 0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole engines for validation.

    Splitting windows instead would put overlapping windows of the same engine
    in both sets and make the validation error too optimistic.
    """
    units = df["unit"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(units)
    n_val = int(round(len(units) * validation_fraction))
    val_units = set(units[:n_val].tolist())
    is_val = df["unit"].isin(val_units)
    return df[~is_val].copy(), df[is_val].copy()


def pad_left(values: np.ndarray, window_size: int) -> np.ndarray:
    """Return the last `window_size` rows, repeating the first row if too short."""
    if len(values) >= window_size:
        return values[-window_size:]
    padding = np.repeat(values[:1], window_size - len(values), axis=0)
    return np.concatenate([padding, values], axis=0)


def engine_windows(df: pd.DataFrame, features: np.ndarray, window_size: int = 30,
                   targets: Optional[np.ndarray] = None):
    """Every sliding window of every engine, from already normalised features."""
    x_windows, y_targets = [], []
    units = df["unit"].to_numpy()
    for unit in pd.unique(units):
        mask = units == unit
        values = features[mask]
        for end in range(len(values)):
            if end + 1 < window_size and len(values) >= window_size:
                continue  # use only full windows when the engine is long enough
            x_windows.append(pad_left(values[:end + 1], window_size))
            if targets is not None:
                y_targets.append(targets[mask][end])
    x = np.asarray(x_windows, dtype=np.float32)
    y = None if targets is None else np.asarray(y_targets, dtype=np.float32)
    return x, y


@dataclass
class TrainingData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    normalizer: ConditionNormalizer


def prepare_training_data(
    data_dir: str | Path,
    subset: str = "FD001",
    window_size: int = 30,
    rul_clip: Optional[int] = 125,
    validation_fraction: float = 0.2,
    seed: int = 0,
) -> TrainingData:
    """Load a training split, hold out engines, normalise per condition, cut windows."""
    data_dir = Path(data_dir)
    train = add_rul(load_data(data_dir / f"train_{subset}.txt"), clip=rul_clip)
    train_part, val_part = split_engines(train, validation_fraction, seed)
    normalizer = ConditionNormalizer(N_CONDITIONS[subset]).fit(train_part)
    x_train, y_train = engine_windows(train_part, normalizer.transform(train_part),
                                      window_size, train_part["RUL"].to_numpy(np.float32))
    x_val, y_val = engine_windows(val_part, normalizer.transform(val_part),
                                  window_size, val_part["RUL"].to_numpy(np.float32))
    return TrainingData(x_train, y_train, x_val, y_val, normalizer)


def prepare_test_windows(
    data_dir: str | Path,
    subset: str,
    normalizer: ConditionNormalizer,
    window_size: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    """Last window of every test engine and NASA's true RUL for it."""
    data_dir = Path(data_dir)
    test = load_data(data_dir / f"test_{subset}.txt")
    features = normalizer.transform(test)
    units = test["unit"].to_numpy()
    windows = [pad_left(features[units == unit], window_size) for unit in pd.unique(units)]
    true_rul = np.loadtxt(data_dir / f"RUL_{subset}.txt", dtype=np.float32).reshape(-1)
    if len(true_rul) != len(windows):
        raise ValueError(
            f"RUL file has {len(true_rul)} values but test split has {len(windows)} engines"
        )
    return np.stack(windows).astype(np.float32), true_rul


def prepare_train_data(
    data_dir: str | Path,
    subset: str = "FD001",
    window_size: int = 30,
    rul_clip: Optional[int] = 125,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler, list[str]]:
    """Load and preprocess a C-MAPSS training split."""
    data_dir = Path(data_dir)
    train = load_data(data_dir / f"train_{subset}.txt")
    train = add_rul(train, clip=rul_clip)
    features = get_feature_columns(train)
    scaler = fit_scaler(train, features)
    train = scale_dataframe(train, scaler, features)
    x, y = create_sequences(train, features, window_size=window_size)
    return x, y, scaler, features


def prepare_test_sequences(
    data_dir: str | Path,
    subset: str,
    scaler: StandardScaler,
    feature_columns: Iterable[str],
    window_size: int = 30,
) -> Tuple[list[np.ndarray], np.ndarray]:
    """Prepare test engine histories and the true RUL values."""
    data_dir = Path(data_dir)
    test = load_data(data_dir / f"test_{subset}.txt")
    test = scale_dataframe(test, scaler, feature_columns)

    engines: list[np.ndarray] = []
    for _, engine in test.groupby("unit", sort=False):
        values = engine[list(feature_columns)].to_numpy(dtype=np.float32)
        engines.append(values[-window_size:] if len(values) >= window_size else values)

    rul_path = data_dir / f"RUL_{subset}.txt"
    true_rul = np.loadtxt(rul_path, dtype=np.float32).reshape(-1)
    if len(true_rul) != len(engines):
        raise ValueError(
            f"RUL file has {len(true_rul)} values but test split has {len(engines)} engines"
        )
    return engines, true_rul

