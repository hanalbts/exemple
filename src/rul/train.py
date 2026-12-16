"""Train one model on one C-MAPSS subset.

Example
-------
    python -m rul.train --subset FD001 --model lstm --seed 0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import RUL_CAP, WINDOW, load_subset
from .metrics import nasa_score, rmse
from .models import build_model, count_parameters

ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / "checkpoints"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        out.append(model(torch.from_numpy(x[i:i + batch_size])).numpy())
    # models are trained on RUL / RUL_CAP, so scale back to cycles
    return np.clip(np.concatenate(out) * RUL_CAP, 0, None)


def train_one(subset: str, model_name: str, seed: int = 0, epochs: int = 60,
              batch_size: int = 256, lr: float = 1e-3, weight_decay: float = 1e-4,
              patience: int = 12, window: int = WINDOW, save: bool = True,
              verbose: bool = True) -> dict:
    set_seed(seed)
    data = load_subset(subset, seed=seed, window=window)
    n_features = data.x_train.shape[-1]
    model = build_model(model_name, n_features, window)

    loader = DataLoader(TensorDataset(torch.from_numpy(data.x_train),
                                      torch.from_numpy(data.y_train / RUL_CAP)),
                        batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    loss_fn = nn.MSELoss()

    best_val, best_state, bad_epochs = float("inf"), None, 0
    history = {"train_rmse": [], "val_rmse": [], "lr": []}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)
        train_rmse = (total / n) ** 0.5 * RUL_CAP
        val_rmse = rmse(data.y_val, predict(model, data.x_val))
        sched.step(val_rmse)
        history["train_rmse"].append(train_rmse)
        history["val_rmse"].append(val_rmse)
        history["lr"].append(opt.param_groups[0]["lr"])
        if verbose:
            print(f"[{subset} {model_name} s{seed}] epoch {epoch:3d}  "
                  f"train {train_rmse:6.2f}  val {val_rmse:6.2f}")
        if val_rmse < best_val - 1e-3:
            best_val, bad_epochs = val_rmse, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:          # early stopping
                break
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    pred = predict(model, data.x_test)
    result = {
        "subset": subset, "model": model_name, "seed": seed,
        "params": count_parameters(model),
        "epochs_run": len(history["val_rmse"]),
        "best_val_rmse": best_val,
        "test_rmse": rmse(data.y_test, pred),
        "test_score": nasa_score(data.y_test, pred),
        "test_rmse_capped": rmse(np.minimum(data.y_test, 125), pred),
        "train_time_s": train_time,
    }
    if save:
        CKPT_DIR.mkdir(exist_ok=True)
        torch.save({"model": model_name, "subset": subset, "window": window,
                    "n_features": n_features, "state_dict": model.state_dict(),
                    "prep": data.prep.state_dict(), "result": result,
                    "history": history},
                   CKPT_DIR / f"{subset}_{model_name}_s{seed}.pt")
    result["history"] = history
    result["test_pred"] = pred.tolist()
    result["test_true"] = data.y_test.tolist()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subset", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"])
    p.add_argument("--model", default="lstm", choices=["mlp", "cnn", "lstm", "transformer"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60)
    a = p.parse_args()
    r = train_one(a.subset, a.model, a.seed, a.epochs)
    print(json.dumps({k: v for k, v in r.items()
                      if k not in ("history", "test_pred", "test_true")}, indent=2))


if __name__ == "__main__":
    main()
