"""Turn results/runs.jsonl into the tables and figures used in the report and slides,
and copy the demo models (best validation RMSE per subset/model) into models/.

    python -m rul.summarize
"""
from __future__ import annotations

import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import DATA_DIR, RUL_CAP, add_train_rul, read_raw
from .models import MODEL_NAMES
from .run_all import RESULTS, RUNS_FILE
from .train import CKPT_DIR, ROOT

FIG = RESULTS / "figures"
ORDER = ["mlp", "cnn", "lstm", "transformer"]
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
COLORS = {"mlp": "#257de0", "cnn": "#f47230", "lstm": "#00b894", "transformer": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load_runs() -> pd.DataFrame:
    return pd.DataFrame([json.loads(l) for l in RUNS_FILE.read_text().splitlines()])


def summary_table(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["subset", "model"])
    t = g.agg(rmse_mean=("test_rmse", "mean"), rmse_std=("test_rmse", "std"),
              score_mean=("test_score", "mean"), score_std=("test_score", "std"),
              rmse_capped_mean=("test_rmse_capped", "mean"),
              rmse_capped_std=("test_rmse_capped", "std"),
              val_rmse_mean=("best_val_rmse", "mean"),
              epochs_mean=("epochs_run", "mean"), time_mean_s=("train_time_s", "mean"),
              params=("params", "first"), n_seeds=("seed", "count")).reset_index()
    t["model"] = pd.Categorical(t["model"], ORDER)
    return t.sort_values(["subset", "model"]).reset_index(drop=True)


def fig_rmse_bars(t: pd.DataFrame):
    """Test RMSE per subset and model, against the true RUL and against the RUL capped at 125."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    w = 0.19
    x = np.arange(len(SUBSETS))
    panels = [("rmse_mean", "rmse_std", "Against the true RUL"),
              ("rmse_capped_mean", "rmse_capped_std", "Against the true RUL capped at 125")]
    for ax, (col, err, title) in zip(axes, panels):
        for i, m in enumerate(ORDER):
            d = t[t.model == m].set_index("subset").loc[SUBSETS]
            ax.bar(x + (i - 1.5) * w, d[col], w * 0.9, yerr=d[err],
                   color=COLORS[m], label=MODEL_NAMES[m], capsize=2,
                   error_kw={"elinewidth": 0.8, "ecolor": INK2})
        ax.set_xticks(x, SUBSETS)
        ax.set_title(title, fontsize=11, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test RMSE (cycles), lower is better")
    axes[0].legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.2))
    fig.savefig(FIG / "rmse_by_subset.png")
    plt.close(fig)


def fig_learning_curves(subset="FD001", seed=0):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    import torch
    for m in ORDER:
        ck = torch.load(CKPT_DIR / f"{subset}_{m}_s{seed}.pt", weights_only=False)
        h = ck["history"]
        ep = np.arange(1, len(h["val_rmse"]) + 1)
        ax.plot(ep, h["val_rmse"], color=COLORS[m], lw=2, label=MODEL_NAMES[m])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation RMSE (cycles)")
    ax.set_ylim(10, 25)
    ax.legend()
    fig.savefig(FIG / f"learning_curves_{subset}.png")
    plt.close(fig)


def fig_test_predictions(runs: pd.DataFrame, subset="FD001", seed=0):
    """Test engines sorted by true RUL, with each model's prediction."""
    r = runs[(runs.subset == subset) & (runs.seed == seed)].set_index("model")
    true = np.asarray(r.loc["lstm", "test_true"])
    order = np.argsort(true)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
    for ax, m in zip(axes, ORDER):
        pred = np.asarray(r.loc[m, "test_pred"])
        ax.plot(np.arange(len(true)), true[order], color=INK, lw=1.5, label="True RUL")
        ax.scatter(np.arange(len(true)), pred[order], s=10, color=COLORS[m],
                   label="Prediction", zorder=3)
        ax.set_title(f"{MODEL_NAMES[m]} — RMSE {r.loc[m, 'test_rmse']:.1f}", fontsize=10)
        ax.set_xlabel("Test engines (sorted by true RUL)")
    axes[0].set_ylabel("RUL (cycles)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"test_predictions_{subset}.png")
    plt.close(fig)


def fig_error_hist(runs: pd.DataFrame, subset="FD001", seed=0):
    r = runs[(runs.subset == subset) & (runs.seed == seed)].set_index("model")
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.8), sharey=True)
    bins = np.arange(-60, 61, 5)
    for ax, m in zip(axes, ORDER):
        d = np.asarray(r.loc[m, "test_pred"]) - np.asarray(r.loc[m, "test_true"])
        ax.hist(d, bins=bins, color=COLORS[m], edgecolor="white", linewidth=1)
        ax.axvline(0, color=INK, lw=1)
        late = (d > 0).mean() * 100
        ax.set_title(f"{MODEL_NAMES[m]} — {late:.0f}% late", fontsize=10)
        ax.set_xlabel("Prediction − true RUL (cycles)")
    axes[0].set_ylabel("Engines")
    fig.tight_layout()
    fig.savefig(FIG / f"error_hist_{subset}.png")
    plt.close(fig)


def fig_dataset(subset="FD001", unit=1):
    """One training engine: a few sensors and the piecewise-linear target."""
    df = add_train_rul(read_raw(DATA_DIR / f"train_{subset}.txt"))
    e = df[df.unit == unit]
    sensors = {"s2": "T24 (°R)", "s3": "T30 (°R)", "s4": "T50 (°R)", "s11": "Ps30 (psia)"}
    fig, axes = plt.subplots(1, 5, figsize=(14, 2.7))
    for ax, (c, lab) in zip(axes, sensors.items()):
        ax.plot(e.cycle, e[c], color="#257de0", lw=1)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("Cycle")
    true = e.cycle.max() - e.cycle
    axes[-1].plot(e.cycle, true, color=INK2, lw=1, ls="--", label="Linear RUL")
    axes[-1].plot(e.cycle, e.RUL, color=INK, lw=2, label=f"Capped at {RUL_CAP}")
    axes[-1].set_title("Training target", fontsize=10)
    axes[-1].set_xlabel("Cycle")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"dataset_engine_{subset}_{unit}.png")
    plt.close(fig)


def copy_demo_models(runs: pd.DataFrame):
    """For the demo, keep the seed with the best VALIDATION RMSE (never chosen on test)."""
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    chosen = []
    for (s, m), g in runs.groupby(["subset", "model"]):
        best = g.sort_values("best_val_rmse").iloc[0]
        shutil.copy(CKPT_DIR / f"{s}_{m}_s{best.seed}.pt", out / f"{s}_{m}.pt")
        chosen.append({"subset": s, "model": m, "seed": int(best.seed),
                       "val_rmse": best.best_val_rmse, "test_rmse": best.test_rmse})
    pd.DataFrame(chosen).to_csv(RESULTS / "demo_models.csv", index=False)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    t = summary_table(runs)
    t.to_csv(RESULTS / "summary.csv", index=False)
    runs.drop(columns=["history", "test_pred", "test_true"]).to_csv(RESULTS / "all_runs.csv",
                                                                     index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(t.round(2))
    fig_rmse_bars(t)
    for s in SUBSETS:
        fig_test_predictions(runs, s)
        fig_error_hist(runs, s)
    fig_learning_curves("FD001")
    fig_dataset()
    copy_demo_models(runs)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
