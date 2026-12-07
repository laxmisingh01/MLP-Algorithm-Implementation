"""Stage 4: train constrained EG MLPs with validation-based tuning/stopping."""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from mlp_model import EGParameterMLP, MLPConfig, model_configuration, normalized_parameter_mse

FEATURES = {"histogram": "histogram", "histogram_plus_statistics": "histogram_plus_statistics"}
LOSS_NAMES = ("parameter", "hybrid")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def pdf_reconstruction_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE of true/predicted EG densities on a fixed positive intensity grid."""
    grid = torch.linspace(0.02, 15.0, 160, dtype=pred.dtype, device=pred.device).unsqueeze(0)

    def density(theta: torch.Tensor) -> torch.Tensor:
        w, lam, alpha, beta = (theta[:, i:i + 1] for i in range(4))
        exp_pdf = torch.exp(-grid / lam) / lam
        log_gamma_pdf = ((alpha - 1.0) * torch.log(grid) - grid / beta
                         - torch.lgamma(alpha) - alpha * torch.log(beta))
        gamma_pdf = torch.exp(log_gamma_pdf)
        return w * exp_pdf + (1.0 - w) * gamma_pdf

    return torch.mean((density(pred) - density(target)) ** 2)


def combined_loss(pred: torch.Tensor, target: torch.Tensor, scales: torch.Tensor,
                  loss_kind: str, gamma: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    param = normalized_parameter_mse(pred, target, scales)
    pdf = pdf_reconstruction_loss(pred, target) if loss_kind == "hybrid" else pred.new_zeros(())
    return param + (gamma * pdf if loss_kind == "hybrid" else 0.0), param, pdf


def train_trial(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
                input_dim: int, lr: float, batch_size: int, loss_kind: str, gamma: float,
                seed: int, epochs: int, patience: int, device: torch.device) -> dict:
    set_seed(seed)
    # Standardization is fitted only on training records and reused unchanged on validation.
    x_mean = x_train.mean(axis=0, keepdims=True)
    x_scale = x_train.std(axis=0, keepdims=True)
    x_scale[x_scale < 1e-6] = 1.0
    y_scale = y_train.std(axis=0, keepdims=True)
    y_scale[y_scale < 1e-6] = 1.0
    xtr = ((x_train - x_mean) / x_scale).astype(np.float32)
    xva = ((x_val - x_mean) / x_scale).astype(np.float32)
    tx_train = torch.from_numpy(xtr)
    ty_train = torch.from_numpy(y_train.astype(np.float32))
    tx_val = torch.from_numpy(xva)
    ty_val = torch.from_numpy(y_val.astype(np.float32))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(tx_train, ty_train), batch_size=batch_size,
                        shuffle=True, generator=generator)
    model = EGParameterMLP(MLPConfig(input_dim=input_dim)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scales_t = torch.as_tensor(y_scale.astype(np.float32), device=device)
    tx_val, ty_val = tx_val.to(device), ty_val.to(device)
    history = {"train_loss": [], "validation_loss": [], "train_parameter_loss": [],
               "validation_parameter_loss": [], "validation_pdf_loss": []}
    best_loss, best_epoch, best_state, stale = float("inf"), 0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        sums = np.zeros(3, dtype=np.float64)
        seen = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            total, param, pdf = combined_loss(pred, yb, scales_t, loss_kind, gamma)
            total.backward()
            optimizer.step()
            b = len(xb)
            sums += np.asarray([total.detach().item(), param.detach().item(), pdf.detach().item()]) * b
            seen += b
        model.eval()
        with torch.no_grad():
            val_total, val_param, val_pdf = combined_loss(model(tx_val), ty_val, scales_t, loss_kind, gamma)
        train_vals = sums / max(seen, 1)
        vtotal, vparam, vpdf = val_total.item(), val_param.item(), val_pdf.item()
        for key, value in zip(history, (train_vals[0], vtotal, train_vals[1], vparam, vpdf)):
            history[key].append(float(value))
        if vtotal < best_loss - 1e-10:
            best_loss, best_epoch, stale = vtotal, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    return {"state_dict": best_state, "best_epoch": best_epoch, "best_validation_loss": best_loss,
            "epochs_run": len(history["train_loss"]), "history": history,
            "x_mean": x_mean.astype(np.float32), "x_scale": x_scale.astype(np.float32),
            "y_scale": y_scale.astype(np.float32), "learning_rate": lr, "batch_size": batch_size,
            "loss_kind": loss_kind, "seed": seed, "input_dim": input_dim}


def train(data_path: Path, output_dir: Path, seed: int = 20261206,
          epochs: int = 200, patience: int = 15, gamma: float = 1.0) -> dict:
    set_seed(seed)
    if not data_path.exists():
        raise FileNotFoundError(f"Missing preprocessing output: {data_path}; run preprocess.py first")
    with np.load(data_path) as data:
        splits = data["splits"].astype(str)
        y = data["targets"].astype(np.float32)
        feature_arrays = {name: data[key].astype(np.float32) for name, key in FEATURES.items()}
    train_mask, val_mask = splits == "train", splits == "validation"
    if not train_mask.any() or not val_mask.any():
        raise ValueError("Both training and validation records are required")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)
    experiment = {"seed": seed, "device": str(device), "epochs_max": epochs, "patience": patience,
                  "gamma_pdf": gamma, "learning_rates": [1e-3, 3e-4], "batch_sizes": [32, 64],
                  "feature_variants": list(FEATURES), "losses": list(LOSS_NAMES), "runs": []}
    for feature_name, x in feature_arrays.items():
        variant_dir = output_dir / feature_name
        variant_dir.mkdir(parents=True, exist_ok=True)
        for loss_kind in LOSS_NAMES:
            trials = []
            for lr in experiment["learning_rates"]:
                for batch_size in experiment["batch_sizes"]:
                    trials.append(train_trial(x[train_mask], y[train_mask], x[val_mask], y[val_mask],
                                              x.shape[1], lr, batch_size, loss_kind, gamma, seed,
                                              epochs, patience, device))
            best = min(trials, key=lambda t: t["best_validation_loss"])
            config = {"model": model_configuration(MLPConfig(input_dim=x.shape[1])),
                      "optimizer": "Adam", "learning_rate": best["learning_rate"],
                      "batch_size": best["batch_size"], "loss": best["loss_kind"], "gamma_pdf": gamma,
                      "epochs_max": epochs, "patience": patience, "selected_epoch": best["best_epoch"],
                      "seed": seed, "device": str(device), "feature_variant": feature_name,
                      "normalization": "input mean/std and target std fitted on training partition only",
                      "validation_selection_metric": "combined loss"}
            dest = variant_dir / loss_kind
            dest.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": best["state_dict"], "config": config,
                        "x_mean": best["x_mean"], "x_scale": best["x_scale"],
                        "y_scale": best["y_scale"]}, dest / "best_model.pt")
            (dest / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            (dest / "history.json").write_text(json.dumps(best["history"], indent=2), encoding="utf-8")
            fig, ax = plt.subplots(figsize=(7.0, 4.2))
            ax.plot(best["history"]["train_loss"], label="Training")
            ax.plot(best["history"]["validation_loss"], label="Validation")
            ax.set(xlabel="Epoch", ylabel="Loss", title=f"{feature_name}: {loss_kind} loss")
            ax.legend(); fig.tight_layout(); fig.savefig(dest / "loss_curve.png", dpi=180); plt.close(fig)
            experiment["runs"].append({"feature_variant": feature_name, "loss": loss_kind,
                                       "best_epoch": best["best_epoch"], "epochs_run": best["epochs_run"],
                                       "best_validation_loss": best["best_validation_loss"],
                                       "learning_rate": best["learning_rate"], "batch_size": best["batch_size"]})
    (output_dir / "training_summary.json").write_text(json.dumps(experiment, indent=2), encoding="utf-8")
    return experiment


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/eg_features.npz"))
    p.add_argument("--output-dir", type=Path, default=Path("models"))
    p.add_argument("--seed", type=int, default=20261206)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--gamma-pdf", type=float, default=1.0)
    args = p.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.gamma_pdf < 0:
        p.error("epochs and patience must be positive; gamma-pdf must be nonnegative")
    summary = train(args.data, args.output_dir, args.seed, args.epochs, args.patience, args.gamma_pdf)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
