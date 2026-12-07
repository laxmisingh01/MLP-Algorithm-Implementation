"""Stage 6: nested grouped generalization CV and boundary/noise stress tests."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import kstest

from eg_model import eg_cdf, sample_eg
from evaluate_mlp import log_likelihood_per_sample, parameter_metrics
from mlp_model import EGParameterMLP, MLPConfig
from preprocess import extract_features
from train_mlp import train_trial

FEATURE_KEYS = {"histogram": "histogram", "histogram_plus_statistics": "histogram_plus_statistics"}
LOSSES = ("parameter", "hybrid")
LRATES = (1e-3, 3e-4)
BATCHES = (32, 64)
NOISES = (0.0, 0.05, 0.10)
SIZES = (100, 500, 1_000, 5_000, 10_000)
STRESS_SIZES = (100, 1_000, 10_000)
PARAMS = ("w", "lambda", "alpha", "beta")


def make_noise(x: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    if sigma == 0:
        return x
    rng = np.random.default_rng(seed)
    return x * np.exp(rng.normal(-0.5 * sigma**2, sigma, size=len(x)))


def evaluate_one(net, checkpoint, feature_name, loss, group, record_id, x, theta,
                 n, realization, noise, seed, device):
    observed = make_noise(x, noise, seed)
    feats = dict(zip(("histogram", "histogram_plus_statistics"), extract_features(observed)))
    fv = (feats[feature_name][None, :] - checkpoint["x_mean"]) / checkpoint["x_scale"]
    with torch.inference_mode():
        pred = net(torch.from_numpy(fv.astype(np.float32)).to(device)).cpu().numpy()[0]
    scale = np.asarray(checkpoint["y_scale"]).reshape(-1)
    errors = parameter_metrics(theta, pred, scale)
    return {"dataset_id": record_id, "parameter_combo_id": group, "sample_size": int(n),
            "realization": int(realization), "noise_log_sigma": float(noise),
            "feature_variant": feature_name, "loss": loss,
            "ks_distance": float(kstest(observed, lambda z: eg_cdf(z, *pred)).statistic),
            "negative_log_likelihood_per_sample": -log_likelihood_per_sample(observed, pred),
            **errors}


def nested_group_cv(dataset_dir: Path, output_dir: Path, seed: int,
                    epochs: int, patience: int, gamma: float, device: torch.device) -> tuple[list[dict], list[dict]]:
    with np.load(dataset_dir / "eg_dataset.npz") as ds:
        samples, offsets = ds["samples"], ds["offsets"]
    with np.load(dataset_dir / "eg_features.npz") as ds:
        splits = ds["splits"].astype(str)
        # Data is sorted in the same record order as eg_metadata.json.
        feature_data = {name: ds[key].astype(np.float32) for name, key in FEATURE_KEYS.items()}
        targets = ds["targets"].astype(np.float32)
        combo_ids = ds["parameter_combo_ids"].astype(str)
        sample_sizes = ds["sample_sizes"].astype(int)
        dataset_ids = ds["dataset_ids"].astype(str)
    groups = sorted(set(combo_ids))
    tune_rows, result_rows = [], []
    cv_root = output_dir / "cross_validation_models"
    for fold_index, test_group in enumerate(groups):
        remaining = [g for g in groups if g != test_group]
        val_group = remaining[(fold_index + 1) % len(remaining)]
        train_groups = [g for g in remaining if g != val_group]
        train_mask = np.isin(combo_ids, train_groups)
        val_mask = combo_ids == val_group
        test_mask = combo_ids == test_group
        fold_dir = cv_root / f"heldout_{test_group}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        for feature_name, feature_matrix in feature_data.items():
            for loss in LOSSES:
                trials = []
                for lr in LRATES:
                    for batch in BATCHES:
                        trial = train_trial(feature_matrix[train_mask], targets[train_mask],
                            feature_matrix[val_mask], targets[val_mask], feature_matrix.shape[1],
                            lr, batch, loss, gamma, seed + 100 * fold_index, epochs, patience, device)
                        trials.append(trial)
                        tune_rows.append({"heldout_combo": test_group, "validation_combo": val_group,
                            "feature_variant": feature_name, "loss": loss, "learning_rate": lr,
                            "batch_size": batch, "best_epoch": trial["best_epoch"],
                            "validation_loss": trial["best_validation_loss"]})
                best = min(trials, key=lambda t: t["best_validation_loss"])
                config = {"heldout_combo": test_group, "validation_combo": val_group,
                          "training_combos": train_groups, "feature_variant": feature_name,
                          "loss": loss, "learning_rate": best["learning_rate"],
                          "batch_size": best["batch_size"], "selected_epoch": best["best_epoch"],
                          "seed": seed + 100 * fold_index, "input_dim": feature_matrix.shape[1],
                          "gamma_pdf": gamma, "early_stopping_patience": patience,
                          "selection": "nested validation combo, no held-out combo used for tuning"}
                dest = fold_dir / feature_name / loss
                dest.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": best["state_dict"], "config": config,
                    "x_mean": best["x_mean"], "x_scale": best["x_scale"], "y_scale": best["y_scale"]},
                    dest / "best_model.pt")
                (dest / "history.json").write_text(json.dumps(best["history"], indent=2), encoding="utf-8")
                (dest / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
                net = EGParameterMLP(MLPConfig(input_dim=feature_matrix.shape[1])).to(device)
                net.load_state_dict(best["state_dict"]); net.eval()
                for i in np.flatnonzero(test_mask):
                    raw = samples[offsets[i]:offsets[i+1]]
                    for sigma_index, sigma in enumerate(NOISES):
                        evaluation = evaluate_one(net, best, feature_name, loss, test_group,
                            dataset_ids[i], raw, targets[i], sample_sizes[i], i % 5, sigma,
                            seed + i * 1009 + sigma_index * 917, device)
                        evaluation["holdout_combo"] = test_group
                        result_rows.append(evaluation)
    return result_rows, tune_rows


def boundary_grid_dataset(seed: int, realizations: int = 5) -> tuple[list[dict], list[np.ndarray]]:
    # q=w*lambda, alpha values deliberately approach and exceed the Stage 4 training range.
    settings = [
        (0.22, 0.32, 0.8), (0.78, 0.68, 3.8),
        (0.18, 0.28, 0.6), (0.82, 0.72, 4.2),
        (0.05, 0.15, 0.2), (0.95, 0.85, 10.0),
        (0.10, 0.90, 0.4), (0.90, 0.10, 8.0),
    ]
    rng = np.random.default_rng(seed)
    metadata, arrays = [], []
    for j, (w, q, alpha) in enumerate(settings):
        lam = q / w
        beta = (1.0 - q) / ((1.0 - w) * alpha)
        for n in STRESS_SIZES:
            for r in range(realizations):
                arrays.append(sample_eg(rng, n, w, lam, alpha, beta))
                metadata.append({"dataset_id": f"boundary_b{j:02d}_n{n}_r{r:02d}",
                    "parameter_combo_id": f"boundary_b{j:02d}", "sample_size": n,
                    "realization": r, "w": w, "lambda": lam, "alpha": alpha,
                    "beta": beta, "q": q, "within_training_range": False if j >= 4 else "near-range"})
    return metadata, arrays


def evaluate_boundary(metadata, arrays, model_dir: Path, seed: int, device: torch.device) -> list[dict]:
    models = {}
    for feature in FEATURE_KEYS:
        for loss in LOSSES:
            d = model_dir / feature / loss
            ck = torch.load(d / "best_model.pt", map_location=device, weights_only=False)
            net = EGParameterMLP(MLPConfig(**ck["config"]["model"])).to(device)
            net.load_state_dict(ck["state_dict"]); net.eval()
            models[(feature, loss)] = net, ck
    rows = []
    for i, (meta, raw) in enumerate(zip(metadata, arrays)):
        theta = np.asarray([meta[k] for k in PARAMS])
        for si, sigma in enumerate(NOISES):
            for (feature, loss), (net, ck) in models.items():
                rows.append(evaluate_one(net, ck, feature, loss, meta["parameter_combo_id"],
                    meta["dataset_id"], raw, theta, meta["sample_size"], meta["realization"],
                    sigma, seed + i * 5003 + si * 107, device))
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows: return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def summarize(rows: list[dict], group_keys: tuple[str, ...]) -> list[dict]:
    buckets = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        buckets.setdefault(key, []).append(row)
    result = []
    metrics = ["parameter_normalized_mae", "parameter_normalized_rmse", "ks_distance",
               "negative_log_likelihood_per_sample"]
    for key, bucket in buckets.items():
        item = {name: value for name, value in zip(group_keys, key)}
        item["realization_count"] = len(bucket)
        for metric in metrics:
            values = np.asarray([r[metric] for r in bucket], dtype=float)
            item[f"{metric}_mean"] = float(values.mean())
            item[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        for p in PARAMS:
            ae = np.asarray([r[f"{p}_absolute_error"] for r in bucket], dtype=float)
            item[f"{p}_mae"] = float(ae.mean())
            item[f"{p}_rmse"] = float(np.sqrt(np.mean(ae**2)))
        result.append(item)
    return result


def save_plots(cv_summary, boundary_summary, out: Path):
    configs = sorted({(r["feature_variant"], r["loss"]) for r in cv_summary})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for feature, loss in configs:
        part = [r for r in cv_summary if r["feature_variant"] == feature and r["loss"] == loss and r["noise_log_sigma"] == 0]
        by_combo = {}
        for r in part: by_combo.setdefault(r["holdout_combo"], []).append(r["parameter_normalized_rmse_mean"])
        axes[0].plot(list(by_combo), [np.mean(x) for x in by_combo.values()], marker="o", label=f"{feature}/{loss}")
        part = [r for r in cv_summary if r["feature_variant"] == feature and r["loss"] == loss and r["noise_log_sigma"] == 0]
        sizes = sorted({int(r["sample_size"]) for r in part})
        axes[1].plot(sizes, [np.mean([r["parameter_normalized_rmse_mean"] for r in part if int(r["sample_size"]) == n]) for n in sizes], marker="o", label=f"{feature}/{loss}")
    axes[0].set(xlabel="Held-out parameter combination", ylabel="Normalized parameter RMSE", title="Leave-one-combination-out")
    axes[1].set(xlabel="Sample size", ylabel="Normalized parameter RMSE", title="Across held-out groups, clean")
    for ax in axes: ax.legend(fontsize=6); ax.tick_params(axis="x", labelrotation=25)
    fig.tight_layout(); fig.savefig(out / "cross_validation_generalization.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    noise_levels = sorted({float(r["noise_log_sigma"]) for r in cv_summary})
    for feature, loss in configs:
        vals = []
        for sigma in noise_levels:
            subset = [float(r["parameter_normalized_rmse_mean"]) for r in cv_summary
                      if r["feature_variant"] == feature and r["loss"] == loss
                      and float(r["noise_log_sigma"]) == sigma]
            vals.append(np.mean(subset))
        ax.plot(noise_levels, vals, marker="o", label=f"{feature}/{loss}")
    ax.set(xlabel="Lognormal measurement-noise sigma", ylabel="Normalized parameter RMSE",
           title="Noise stress across held-out combinations")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "noise_robustness.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    configs = sorted({(r["feature_variant"], r["loss"]) for r in boundary_summary})
    labels = sorted({r["parameter_combo_id"] for r in boundary_summary if r["noise_log_sigma"] == 0 and r["sample_size"] == 1000})
    width = .8 / max(1, len(configs)); x = np.arange(len(labels))
    for j, (feature, loss) in enumerate(configs):
        vals = []
        for group in labels:
            match = [r["parameter_normalized_rmse_mean"] for r in boundary_summary if r["feature_variant"] == feature and r["loss"] == loss and r["parameter_combo_id"] == group and r["noise_log_sigma"] == 0 and r["sample_size"] == 1000]
            vals.append(match[0] if match else np.nan)
        ax.bar(x - .4 + width/2 + j*width, vals, width, label=f"{feature}/{loss}")
    ax.set_xticks(x, labels, rotation=30); ax.set_ylabel("Normalized parameter RMSE"); ax.set_title("Boundary stress, n=1,000, clean")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "boundary_parameter_stress.png", dpi=180); plt.close(fig)


def run(dataset_dir: Path, model_dir: Path, output_dir: Path, seed: int,
        epochs: int, patience: int, gamma: float) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cv_rows, tuning_rows = nested_group_cv(dataset_dir, output_dir, seed, epochs, patience, gamma, device)
    write_csv(output_dir / "leave_one_combo_out_results.csv", cv_rows)
    write_csv(output_dir / "cv_tuning.csv", tuning_rows)
    cv_summary = summarize(cv_rows, ("holdout_combo", "sample_size", "noise_log_sigma", "feature_variant", "loss"))
    write_csv(output_dir / "leave_one_combo_out_summary.csv", cv_summary)
    (output_dir / "leave_one_combo_out_summary.json").write_text(json.dumps(cv_summary, indent=2), encoding="utf-8")
    stress_meta, stress_samples = boundary_grid_dataset(seed + 77)
    np.savez_compressed(output_dir / "boundary_stress_dataset.npz", samples=np.concatenate(stress_samples),
        offsets=np.cumsum([0] + [len(a) for a in stress_samples]))
    (output_dir / "boundary_stress_metadata.json").write_text(json.dumps({"seed": seed + 77,
        "sample_sizes": list(STRESS_SIZES), "realizations_per_combo_size": 5,
        "noise_levels_log_sigma": list(NOISES), "parameter_combinations": stress_meta}, indent=2), encoding="utf-8")
    boundary_rows = evaluate_boundary(stress_meta, stress_samples, model_dir, seed + 1009, device)
    write_csv(output_dir / "boundary_stress_results.csv", boundary_rows)
    boundary_summary = summarize(boundary_rows, ("parameter_combo_id", "sample_size", "noise_log_sigma", "feature_variant", "loss"))
    write_csv(output_dir / "boundary_stress_summary.csv", boundary_summary)
    save_plots(cv_summary, boundary_summary, output_dir)
    result = {"device": str(device), "seed": seed, "folds": 6, "cv_result_rows": len(cv_rows),
        "cv_summary_rows": len(cv_summary), "boundary_datasets": len(stress_meta),
        "boundary_result_rows": len(boundary_rows), "noise_levels_log_sigma": list(NOISES),
        "boundary_parameters": stress_meta}
    (output_dir / "stage6_config.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, default=Path("data"))
    p.add_argument("--model-dir", type=Path, default=Path("models"))
    p.add_argument("--output-dir", type=Path, default=Path("results/stage6"))
    p.add_argument("--seed", type=int, default=20261206)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--gamma-pdf", type=float, default=1.0)
    a = p.parse_args()
    result = run(a.dataset_dir, a.model_dir, a.output_dir, a.seed, a.epochs, a.patience, a.gamma_pdf)
    print(json.dumps({k: result[k] for k in ("device", "folds", "cv_result_rows", "cv_summary_rows", "boundary_datasets", "boundary_result_rows")}, indent=2))


if __name__ == "__main__":
    main()
