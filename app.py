"""Gradio demo for comparing C-MAPSS RUL model predictions."""

from pathlib import Path

import numpy as np
import os
import pandas as pd
import torch

try:
    import gradio as gr
except ImportError:
    gr = None

from src.data import ConditionNormalizer, load_data, pad_left
from src.models import MODEL_NAMES, build_model

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "CMAPSS"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"


def available_checkpoints(subset: str) -> list[str]:
    if not CHECKPOINT_DIR.exists():
        return []
    return [path.stem.rsplit("_", 1)[-1]
            for path in sorted(CHECKPOINT_DIR.glob(f"{subset}_*.pt"))]


def predict_engine(subset: str, engine: int) -> pd.DataFrame:
    test = load_data(DATA_DIR / f"test_{subset}.txt")
    engine_data = test[test["unit"] == engine].copy()
    if engine_data.empty:
        return pd.DataFrame(columns=["cycle", "RUL"])

    device = torch.device("cpu")
    rows = []
    for model_key in available_checkpoints(subset):
        checkpoint = torch.load(CHECKPOINT_DIR / f"{subset}_{model_key}.pt",
                                map_location=device, weights_only=True)
        window_size = int(checkpoint["window_size"])
        rul_clip = float(checkpoint["rul_clip"])
        # Same preprocessing as in training, fitted on the training engines only.
        normalizer = ConditionNormalizer.from_state_dict(checkpoint["normalizer"])
        values = normalizer.transform(engine_data)
        model = build_model(model_key, values.shape[1], window_size,
                            hidden_size=int(checkpoint["hidden_size"]))
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        # One window ending at every observed cycle, left-padded at the start.
        windows = np.stack([pad_left(values[:end + 1], window_size)
                            for end in range(len(values))])
        with torch.no_grad():
            predictions = model(torch.from_numpy(windows)).numpy() * rul_clip
        rows.append((MODEL_NAMES[model_key], np.maximum(predictions, 0.0).tolist()))

    result = pd.DataFrame({"cycle": engine_data["cycle"].to_numpy()})
    for display_name, predictions in rows:
        result[display_name] = predictions
    return result


def engine_choices(subset: str) -> list[int]:
    test = load_data(DATA_DIR / f"test_{subset}.txt")
    return sorted(test["unit"].unique().tolist())


def true_rul_for_engine(subset: str, engine: int) -> tuple[float, np.ndarray]:
    test = load_data(DATA_DIR / f"test_{subset}.txt")
    rul_path = DATA_DIR / f"RUL_{subset}.txt"
    true_final = float(np.loadtxt(rul_path, dtype=np.float32).reshape(-1)[engine - 1])
    cycles = test[test["unit"] == engine]["cycle"].to_numpy(dtype=int)
    true_rul = true_final + (cycles[-1] - cycles)
    return true_final, true_rul


def make_rul_plot(subset: str, engine: int) -> tuple[plt.Figure, pd.DataFrame]:
    frame = predict_engine(subset, engine)
    if frame.empty:
        return plt.figure(), pd.DataFrame()

    true_final, true_rul = true_rul_for_engine(subset, engine)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(frame["cycle"], true_rul, "k--", linewidth=1.5, label="True RUL")
    ax.plot(frame["cycle"], np.minimum(true_rul, 125), color="k", linewidth=0.8,
            alpha=0.35, label="True RUL capped at 125")
    model_columns = [column for column in frame.columns if column != "cycle"]
    for column in model_columns:
        ax.plot(frame["cycle"], frame[column], linewidth=1.8, label=column)
    ax.set_xlabel("Operating cycle")
    ax.set_ylabel("Remaining Useful Life (cycles)")
    ax.set_title(f"{subset} – test engine {engine}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()

    summary = pd.DataFrame({
        "Model": model_columns,
        "Predicted RUL (cycles)": [round(float(frame[column].iloc[-1]), 1)
                                   for column in model_columns],
        "True RUL": [round(true_final, 1)] * len(model_columns),
    })
    return fig, summary


def launch() -> None:
    if gr is None:
        raise RuntimeError("Gradio is not installed. Run: pip install gradio")

    subset_info = {
        "FD001": "1 operating condition, 1 fault mode (HPC degradation)",
        "FD002": "6 operating conditions, 1 fault mode (HPC degradation)",
        "FD003": "1 operating condition, 2 fault modes (HPC + fan degradation)",
        "FD004": "6 operating conditions, 2 fault modes (HPC + fan degradation)",
    }

    with gr.Blocks(title="Turbofan RUL prediction") as demo:
        gr.Markdown(
            "# Turbofan engine Remaining Useful Life (RUL) prediction\n"
            "Compare trained MLP, 1D-CNN, LSTM, and Transformer predictions from "
            "NASA C-MAPSS engine sensor histories."
        )
        with gr.Row():
            subset = gr.Dropdown(["FD001", "FD002", "FD003", "FD004"], value="FD001", label="Dataset")
            engine = gr.Number(value=1, precision=0, minimum=1, maximum=100, label="Test engine")
            btn = gr.Button("Predict", variant="primary")
        info = gr.Markdown(subset_info["FD001"])
        table = gr.Dataframe(label="Prediction at the last observed cycle")
        plot = gr.Plot(label="Predicted RUL over the engine's life")

        def update_engine(subset_name: str):
            choices = engine_choices(subset_name)
            return (
                gr.update(maximum=max(choices), value=choices[0],
                          label=f"Test engine (1 – {max(choices)})"),
                subset_info[subset_name],
            )

        def update_plot(subset_name: str, engine_id: int):
            engine_id = int(engine_id)
            choices = engine_choices(subset_name)
            if engine_id not in choices:
                raise gr.Error(f"Choose an engine from 1 to {max(choices)}.")
            fig, summary = make_rul_plot(subset_name, engine_id)
            return summary, fig

        subset.change(update_engine, subset, [engine, info])
        btn.click(update_plot, [subset, engine], [table, plot])
        demo.load(update_plot, [subset, engine], [table, plot])

    demo.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    launch()
