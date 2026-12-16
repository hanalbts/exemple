"""Train and evaluate one C-MAPSS RUL model."""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from .data import prepare_test_windows, prepare_training_data
    from .metrics import evaluate, rmse
    from .models import MODEL_NAMES, build_model
except ImportError:
    from data import prepare_test_windows, prepare_training_data
    from metrics import evaluate, rmse
    from models import MODEL_NAMES, build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, rul_clip: float, device: torch.device,
            batch_size: int = 1024) -> np.ndarray:
    """Predict in cycles: the model is trained on RUL / rul_clip."""
    model.eval()
    out = [model(torch.from_numpy(x[i:i + batch_size]).to(device)).cpu().numpy()
           for i in range(0, len(x), batch_size)]
    return np.maximum(np.concatenate(out) * rul_clip, 0.0)


def train(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    project_dir = Path(__file__).resolve().parents[1]
    data_dir = project_dir / "data" / "CMAPSS"

    data = prepare_training_data(
        data_dir,
        subset=args.subset,
        window_size=args.window_size,
        rul_clip=args.rul_clip,
        validation_fraction=args.validation_split,
        seed=args.seed,
    )
    if len(data.x_train) == 0:
        raise RuntimeError("No training sequences were generated")
    n_features = data.x_train.shape[-1]

    # Targets are scaled to [0, 1] so that all models train at the same pace.
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(data.x_train),
                      torch.from_numpy(data.y_train / args.rul_clip)),
        batch_size=args.batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = build_model(args.model, input_features=n_features,
                        window_size=args.window_size, hidden_size=args.hidden_size).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=4)

    best_rmse, best_state, bad_epochs = float("inf"), None, 0
    history = {"train_rmse": [], "val_rmse": [], "lr": []}
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        val_rmse = rmse(data.y_val, predict(model, data.x_val, args.rul_clip, device))
        scheduler.step(val_rmse)
        history["train_rmse"].append(float(np.sqrt(np.mean(losses))) * args.rul_clip)
        history["val_rmse"].append(val_rmse)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        if epoch == 1 or epoch % args.log_every == 0:
            print(f"Epoch {epoch:03d}/{args.epochs} - train_RMSE={history['train_rmse'][-1]:.2f} "
                  f"- val_RMSE={val_rmse:.2f}")

        if val_rmse < best_rmse - 1e-3:
            best_rmse, bad_epochs = val_rmse, 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch} (best val_RMSE={best_rmse:.2f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_x, true_rul = prepare_test_windows(data_dir, args.subset, data.normalizer,
                                            args.window_size)
    test_prediction = predict(model, test_x, args.rul_clip, device)
    test_metrics = evaluate(true_rul, test_prediction)
    # Same error against the capped RUL, the target the model was trained on.
    test_metrics["RMSE_capped"] = rmse(np.minimum(true_rul, args.rul_clip), test_prediction)
    test_metrics["best_val_RMSE"] = best_rmse
    test_metrics["epochs_run"] = len(history["val_rmse"])

    checkpoint_dir = project_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{args.subset}_{args.model}.pt"
    torch.save({
        "model_name": args.model,
        "model_state": model.state_dict(),
        "window_size": args.window_size,
        "hidden_size": args.hidden_size,
        "rul_clip": args.rul_clip,
        "feature_columns": data.normalizer.feature_names,
        "normalizer": data.normalizer.state_dict(),
        "subset": args.subset,
        "seed": args.seed,
        "metrics": test_metrics,
        "history": history,
    }, checkpoint_path)

    print("Test metrics:", json.dumps(test_metrics, indent=2))
    print("Checkpoint:", checkpoint_path)
    return test_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a C-MAPSS RUL model")
    parser.add_argument("--model", choices=sorted(MODEL_NAMES), default="lstm")
    parser.add_argument("--subset", choices=["FD001", "FD002", "FD003", "FD004"],
                        default="FD001")
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=12,
                        help="early stopping: epochs without validation improvement")
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--rul-clip", type=int, default=125)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
    sys.exit(0)