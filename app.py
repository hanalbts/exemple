"""Gradio demo: predict the Remaining Useful Life of a turbofan engine.

    python app.py            # then open http://localhost:7860

Two ways to use it:
  * pick an engine from the NASA C-MAPSS test set (true RUL is known, so the
    predictions can be compared with the truth), or
  * upload the sensor history of one engine in the C-MAPSS text format
    (26 space-separated columns: unit, cycle, 3 settings, 21 sensors).
"""
from __future__ import annotations

import sys
from pathlib import Path

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr  # noqa: E402
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rul.data import (DATA_DIR, Preprocessor, engine_history_windows,  # noqa: E402
                      read_raw)
from rul.models import MODEL_NAMES, build_model  # noqa: E402

MODELS_DIR = ROOT / "models"
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
SUBSET_INFO = {
    "FD001": "1 operating condition, 1 fault mode (HPC degradation)",
    "FD002": "6 operating conditions, 1 fault mode (HPC degradation)",
    "FD003": "1 operating condition, 2 fault modes (HPC + fan degradation)",
    "FD004": "6 operating conditions, 2 fault modes (HPC + fan degradation)",
}
COLORS = {"mlp": "#257de0", "cnn": "#f47230", "lstm": "#00b894", "transformer": "#f2a600"}
SENSORS_TO_PLOT = {"s2": "T24 – LPC outlet temp.", "s3": "T30 – HPC outlet temp.",
                   "s4": "T50 – LPT outlet temp.", "s11": "Ps30 – HPC static pressure"}

torch.set_num_threads(2)
_cache: dict = {}


def load_models(subset: str):
    """Load the 4 trained models (and the preprocessing fitted on training data) of a subset."""
    if subset in _cache:
        return _cache[subset]
    models, prep = {}, None
    for name in MODEL_NAMES:
        ck = torch.load(MODELS_DIR / f"{subset}_{name}.pt", map_location="cpu",
                        weights_only=False)
        m = build_model(name, ck["n_features"], ck["window"])
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models[name] = (m, ck["window"])
        prep = Preprocessor.from_state_dict(ck["prep"])
    _cache[subset] = (models, prep)
    return _cache[subset]


@torch.no_grad()
def predict_history(engine_df: pd.DataFrame, subset: str, selected: list[str]):
    """RUL predicted at every cycle of the engine, for each selected model."""
    models, prep = load_models(subset)
    feats = prep.transform(engine_df)
    preds = {}
    for name in selected:
        m, window = models[name]
        x = torch.from_numpy(engine_history_windows(feats, window))
        preds[name] = np.clip(m(x).numpy() * 125, 0, None)
    return preds


def make_figures(engine_df, preds, true_final_rul=None, title=""):
    cycles = engine_df["cycle"].to_numpy()

    fig1, ax = plt.subplots(figsize=(9, 4.2))
    if true_final_rul is not None:
        true_rul = true_final_rul + (cycles[-1] - cycles)
        ax.plot(cycles, true_rul, "k--", lw=1.5, label="True RUL")
        ax.plot(cycles, np.minimum(true_rul, 125), color="k", lw=0.8, alpha=0.35,
                label="True RUL capped at 125 (training target)")
    for name, p in preds.items():
        ax.plot(cycles, p, color=COLORS[name], lw=1.8, label=MODEL_NAMES[name])
    ax.set_xlabel("Operating cycle")
    ax.set_ylabel("Remaining Useful Life (cycles)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig1.tight_layout()

    fig2, axes = plt.subplots(1, len(SENSORS_TO_PLOT), figsize=(12, 2.8))
    for a, (col, label) in zip(axes, SENSORS_TO_PLOT.items()):
        a.plot(cycles, engine_df[col], color="#444", lw=1)
        a.set_title(label, fontsize=9)
        a.set_xlabel("cycle", fontsize=8)
        a.tick_params(labelsize=7)
        a.grid(alpha=0.3)
    fig2.suptitle("Raw sensor history", fontsize=10)
    fig2.tight_layout()
    return fig1, fig2


def summary_table(preds, true_final_rul=None):
    rows = []
    for name, p in preds.items():
        row = {"Model": MODEL_NAMES[name], "Predicted RUL (cycles)": round(float(p[-1]), 1)}
        if true_final_rul is not None:
            row["True RUL"] = int(true_final_rul)
            row["Error (pred - true)"] = round(float(p[-1]) - true_final_rul, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def run_test_engine(subset: str, engine_id: int, selected: list[str]):
    if not selected:
        raise gr.Error("Select at least one model.")
    test = read_raw(DATA_DIR / f"test_{subset}.txt")
    rul = pd.read_csv(DATA_DIR / f"RUL_{subset}.txt", sep=r"\s+", header=None)[0].to_numpy()
    engine_id = int(engine_id)
    if engine_id not in set(test["unit"]):
        raise gr.Error(f"{subset} test set has engines 1 to {test['unit'].max()}.")
    eng = test[test["unit"] == engine_id].reset_index(drop=True)
    true_final = float(rul[engine_id - 1])
    preds = predict_history(eng, subset, selected)
    f1, f2 = make_figures(eng, preds, true_final,
                          f"{subset} – test engine {engine_id} ({len(eng)} cycles observed)")
    return summary_table(preds, true_final), f1, f2


def run_upload(file, subset: str, selected: list[str]):
    if file is None:
        raise gr.Error("Upload a file first.")
    if not selected:
        raise gr.Error("Select at least one model.")
    df = read_raw(file if isinstance(file, str) else file.name)
    unit = df["unit"].iloc[0]
    eng = df[df["unit"] == unit].reset_index(drop=True)
    preds = predict_history(eng, subset, selected)
    f1, f2 = make_figures(eng, preds, None,
                          f"Uploaded engine (unit {unit}, {len(eng)} cycles), models trained on {subset}")
    return summary_table(preds), f1, f2


def max_engine(subset):
    n = read_raw(DATA_DIR / f"test_{subset}.txt")["unit"].max()
    return gr.update(maximum=int(n), value=1, label=f"Test engine (1 – {n})"), SUBSET_INFO[subset]


with gr.Blocks(title="Turbofan RUL prediction") as demo:
    gr.Markdown(
        "# Turbofan engine Remaining Useful Life (RUL) prediction\n"
        "Four deep learning models (MLP, 1D-CNN, LSTM, Transformer) trained on the "
        "NASA C-MAPSS dataset estimate how many operating cycles an engine has left "
        "before failure, from its sensor history. The curve shows the prediction made "
        "at every cycle of the engine's life.")
    models_box = gr.CheckboxGroup(list(MODEL_NAMES), value=list(MODEL_NAMES), label="Models",
                                  info="mlp = MLP, cnn = 1D-CNN, lstm = LSTM")
    with gr.Tab("NASA test engine"):
        with gr.Row():
            subset = gr.Dropdown(SUBSETS, value="FD001", label="Dataset")
            engine = gr.Number(value=49, precision=0, minimum=1, maximum=100,
                               label="Test engine (1 – 100)")
            btn = gr.Button("Predict", variant="primary")
        info = gr.Markdown(SUBSET_INFO["FD001"])
        subset.change(max_engine, subset, [engine, info])
    with gr.Tab("Upload your own engine"):
        gr.Markdown("Text file in the C-MAPSS format: 26 space-separated columns "
                    "(unit, cycle, 3 settings, 21 sensors), one row per cycle.")
        with gr.Row():
            file = gr.File(label="Sensor history (.txt or .csv)")
            subset_up = gr.Dropdown(SUBSETS, value="FD001", label="Use models trained on")
            btn_up = gr.Button("Predict", variant="primary")
    table = gr.Dataframe(label="Prediction at the last observed cycle")
    plot_rul = gr.Plot(label="Predicted RUL over the engine's life")
    plot_sens = gr.Plot(label="Sensors")

    btn.click(run_test_engine, [subset, engine, models_box], [table, plot_rul, plot_sens])
    btn_up.click(run_upload, [file, subset_up, models_box], [table, plot_rul, plot_sens])
    demo.load(run_test_engine, [subset, engine, models_box], [table, plot_rul, plot_sens])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
