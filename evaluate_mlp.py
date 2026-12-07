"""Stage 5: evaluate saved MLPs on held-out EG parameter combinations."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import gammaln, logsumexp
from scipy.stats import kstest

from eg_model import eg_cdf, eg_pdf
from mlp_model import EGParameterMLP, MLPConfig
from preprocess import extract_features

NOISE_LEVELS = (0.0, 0.02, 0.05, 0.10)
PARAMS = ("w", "lambda", "alpha", "beta")
MODEL_VARIANTS = ("histogram", "histogram_plus_statistics")
LOSSES = ("parameter", "hybrid")


def log_likelihood_per_sample(x: np.ndarray, theta: np.ndarray) -> float:
    w, lam, alpha, beta = map(float, theta)
    xx = np.maximum(np.asarray(x, dtype=np.float64), np.finfo(float).tiny)
    log_exp = np.log(w) - np.log(lam) - xx / lam
    log_gamma = (np.log1p(-w) + (alpha - 1.0) * np.log(xx) - xx / beta
                 - gammaln(alpha) - alpha * np.log(beta))
    return float(logsumexp(np.stack((log_exp, log_gamma)), axis=0).mean())


def parameter_metrics(true: np.ndarray, pred: np.ndarray, scales: np.ndarray) -> dict:
    errors = pred - true
    result = {}
    for j, name in enumerate(PARAMS):
        result[f"{name}_true"] = float(true[j])
        result[f"{name}_pred"] = float(pred[j])
        result[f"{name}_error"] = float(errors[j])
        result[f"{name}_absolute_error"] = float(abs(errors[j]))
        result[f"{name}_normalized_absolute_error"] = float(abs(errors[j]) / scales[j])
        result[f"{name}_normalized_squared_error"] = float((errors[j] / scales[j]) ** 2)
    result["parameter_normalized_mae"] = float(np.mean(np.abs(errors) / scales))
    result["parameter_normalized_rmse"] = float(np.sqrt(np.mean((errors / scales) ** 2)))
    return result


def run_evaluation(dataset_dir: Path, model_dir: Path, output_dir: Path,
                   seed: int = 20261206, repeats: int = 10) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(dataset_dir / "eg_dataset.npz") as ds:
        samples, offsets = ds["samples"], ds["offsets"]
    metadata = json.loads((dataset_dir / "eg_metadata.json").read_text(encoding="utf-8"))
    rows = metadata["records"]
    split_info_path = dataset_dir / "preprocessing_manifest.json"
    if not split_info_path.exists():
        raise FileNotFoundError("Missing preprocessing_manifest.json; run preprocess.py first")
    manifest = json.loads(split_info_path.read_text(encoding="utf-8"))
    test_groups = set(manifest["split_group_ids"]["test"])
    indices = [i for i, record in enumerate(rows) if record["parameter_combo_id"] in test_groups]
    if not indices:
        raise ValueError("No test datasets found in the saved split")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = {}
    for feature in MODEL_VARIANTS:
        for loss in LOSSES:
            folder = model_dir / feature / loss
            config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            checkpoint = torch.load(folder / "best_model.pt", map_location=device, weights_only=False)
            net = EGParameterMLP(MLPConfig(**config["model"])).to(device)
            net.load_state_dict(checkpoint["state_dict"])
            net.eval()
            with torch.no_grad():
                _ = net(torch.zeros((1, config["model"]["input_dim"]), device=device))
            loaded[(feature, loss)] = (net, checkpoint, config)

    records = []
    for dataset_index in indices:
        meta = rows[dataset_index]
        clean = np.asarray(samples[offsets[dataset_index]:offsets[dataset_index + 1]], dtype=np.float64)
        true_theta = np.asarray([meta[k] for k in PARAMS], dtype=np.float64)
        for noise_index, sigma in enumerate(NOISE_LEVELS):
            # Mean-corrected multiplicative lognormal noise preserves nonnegative intensity.
            if sigma == 0:
                observed = clean
            else:
                rng = np.random.default_rng(seed + 10_007 * dataset_index + 1_009 * noise_index)
                observed = clean * np.exp(rng.normal(-0.5 * sigma**2, sigma, size=clean.size))
            representations = dict(zip(("histogram", "histogram_plus_statistics"), extract_features(observed)))
            for (feature, loss), (net, checkpoint, config) in loaded.items():
                feature_vector = representations[feature][None, :].astype(np.float32)
                xnorm = (feature_vector - checkpoint["x_mean"]) / checkpoint["x_scale"]
                input_tensor = torch.from_numpy(xnorm).to(device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode():
                    for _ in range(repeats):
                        output = net(input_tensor)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - start) * 1000.0 / repeats
                pred = output.cpu().numpy()[0]
                scales = np.asarray(checkpoint["y_scale"]).reshape(-1)
                metric = parameter_metrics(true_theta, pred, scales)
                ks = kstest(observed, lambda value: eg_cdf(value, *pred)).statistic
                ll = log_likelihood_per_sample(observed, pred)
                # Numerical PDF distance on a common grid over the main intensity support.
                upper = max(25.0, float(np.quantile(np.concatenate((clean, observed)), 0.999)) * 1.2)
                grid = np.linspace(1e-5, upper, 3000)
                true_pdf = eg_pdf(grid, *true_theta)
                pred_pdf = eg_pdf(grid, *pred)
                pdf_iae = float(np.trapezoid(np.abs(true_pdf - pred_pdf), grid))
                pdf_ise = float(np.trapezoid((true_pdf - pred_pdf) ** 2, grid))
                rec = {"dataset_id": meta["dataset_id"], "parameter_combo_id": meta["parameter_combo_id"],
                       "sample_size": int(meta["sample_size"]), "realization": int(meta["realization"]),
                       "noise_log_sigma": sigma, "feature_variant": feature, "loss": loss,
                       "inference_time_ms": elapsed_ms, "ks_distance": float(ks),
                       "negative_log_likelihood_per_sample": -ll,
                       "pdf_integrated_absolute_error_finite_grid": pdf_iae,
                       "pdf_integrated_squared_error_finite_grid": pdf_ise,
                       "pdf_grid_upper": upper, **metric}
                records.append(rec)

    fields = list(records[0])
    with (output_dir / "mlp_test_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(records)
    summary = summarize(records)
    (output_dir / "mlp_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output_dir / "mlp_test_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    make_plots(records, rows, indices, samples, offsets, loaded, output_dir)
    (output_dir / "evaluation_config.json").write_text(json.dumps({"seed": seed, "noise_levels_log_sigma": list(NOISE_LEVELS),
        "noise_model": "mean-corrected multiplicative lognormal; evaluated with unnoised EG PDFs",
        "repeats_per_condition": repeats, "inference_timing": "forward pass only, batch size 1",
        "test_parameter_combinations": sorted(test_groups), "test_datasets": len(indices),
        "models": [{"feature_variant": k[0], "loss": k[1], "config": v[2]} for k, v in loaded.items()]}, indent=2), encoding="utf-8")
    return summary


def summarize(records: list[dict]) -> list[dict]:
    keys = sorted({(r["feature_variant"], r["loss"], r["noise_log_sigma"], r["sample_size"]) for r in records})
    measures = ["parameter_normalized_mae", "parameter_normalized_rmse", "ks_distance", "negative_log_likelihood_per_sample",
        "pdf_integrated_absolute_error_finite_grid", "inference_time_ms"]
    result = []
    for feature, loss, noise, n in keys:
        subset = [r for r in records if (r["feature_variant"], r["loss"], r["noise_log_sigma"], r["sample_size"]) == (feature, loss, noise, n)]
        row = {"feature_variant": feature, "loss": loss, "noise_log_sigma": noise,
               "sample_size": n, "independent_realizations": len(subset)}
        for metric in measures:
            values = np.asarray([r[metric] for r in subset], dtype=float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        for name in PARAMS:
            values = np.asarray([r[f"{name}_absolute_error"] for r in subset])
            row[f"{name}_mae"] = float(values.mean())
            row[f"{name}_rmse"] = float(np.sqrt(np.mean(values**2)))
            normalized_abs = np.asarray([r[f"{name}_normalized_absolute_error"] for r in subset])
            normalized_sq = np.asarray([r[f"{name}_normalized_squared_error"] for r in subset])
            row[f"{name}_normalized_mae"] = float(normalized_abs.mean())
            row[f"{name}_normalized_rmse"] = float(np.sqrt(normalized_sq.mean()))
        result.append(row)
    return result


def make_plots(records: list[dict], rows: list[dict], test_indices: list[int], samples: np.ndarray,
               offsets: np.ndarray, loaded: dict, out: Path) -> None:
    summary = summarize(records)
    # Per-parameter true-vs-predicted points (one test parameter combination here).
    clean = [r for r in records if r["noise_log_sigma"] == 0]
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for j, (name, ax) in enumerate(zip(PARAMS, axes.flat)):
        for feature, loss in loaded:
            part = [r for r in clean if r["feature_variant"] == feature and r["loss"] == loss]
            ax.scatter([r[f"{name}_true"] for r in part], [r[f"{name}_pred"] for r in part], s=14, alpha=.5,
                       label=f"{feature.replace('_',' ')} / {loss}")
        lo = min(r[f"{name}_true"] for r in clean); hi = max(r[f"{name}_true"] for r in clean)
        ax.plot([lo, hi], [lo, hi], "k--", lw=1); ax.set(xlabel=f"True {name}", ylabel=f"Predicted {name}")
    axes[0, 0].legend(fontsize=6); fig.tight_layout(); fig.savefig(out / "true_vs_predicted_parameters.png", dpi=180); plt.close(fig)

    # Parameter-wise MAE/RMSE on clean observations.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    representative = [r for r in summary if r["noise_log_sigma"] == 0 and r["sample_size"] == 100]
    for ax, metric in zip(axes, ("mae", "rmse")):
        xx = np.arange(4); width = .8 / max(len(representative), 1)
        for k, row in enumerate(representative):
            vals = [row[f"{p}_{metric}"] for p in PARAMS]
            ax.bar(xx - .4 + width/2 + k*width, vals, width, label=f"{row['feature_variant']} / {row['loss']}")
        ax.set_xticks(xx, PARAMS); ax.set_ylabel(metric.upper()); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "parameter_mae_rmse.png", dpi=180); plt.close(fig)

    # Error vs sample size and noise, averaged over independent realizations.
    configs = list(loaded)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for feature, loss in configs:
        label = f"{feature.replace('_',' ')} / {loss}"
        part = [r for r in summary if r["feature_variant"] == feature and r["loss"] == loss and r["noise_log_sigma"] == 0]
        axes[0].plot([r["sample_size"] for r in part], [r["parameter_normalized_rmse_mean"] for r in part], marker="o", label=label)
        partn = [r for r in summary if r["feature_variant"] == feature and r["loss"] == loss and r["sample_size"] == 1000]
        axes[1].plot([r["noise_log_sigma"] for r in partn], [r["parameter_normalized_rmse_mean"] for r in partn], marker="o", label=label)
    axes[0].set(xlabel="Sample size", ylabel="Normalized parameter RMSE", title="Clean test samples")
    axes[1].set(xlabel="Lognormal noise sigma", ylabel="Normalized parameter RMSE", title="Sample size 1,000")
    for ax in axes: ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "error_vs_sample_size_and_noise.png", dpi=180); plt.close(fig)

    # Inference time and error distribution across clean held-out datasets.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labels, timing, errs = [], [], []
    for feature, loss in configs:
        part = [r for r in clean if r["feature_variant"] == feature and r["loss"] == loss]
        labels.append(f"{feature.replace('_',' ')}\n{loss}")
        timing.append(np.mean([r["inference_time_ms"] for r in part]))
        errs.append([r["parameter_normalized_rmse"] for r in part])
    axes[0].bar(range(len(labels)), timing); axes[0].set_xticks(range(len(labels)), labels, rotation=15, ha="right")
    axes[0].set_ylabel("Forward-pass time (ms/dataset)")
    axes[1].boxplot(errs, tick_labels=labels); axes[1].set_ylabel("Normalized parameter RMSE"); axes[1].tick_params(axis="x", labelrotation=15)
    fig.tight_layout(); fig.savefig(out / "inference_time_and_error_distribution.png", dpi=180); plt.close(fig)

    # Example PDF and empirical histogram/CDF, using one held-out dataset and histogram+parameter model.
    example_i = next(i for i in test_indices if rows[i]["sample_size"] == 1000)
    example = np.asarray(samples[offsets[example_i]:offsets[example_i + 1]], dtype=float)
    feature, loss = "histogram", "parameter"
    net, ckpt, _ = loaded[(feature, loss)]
    hist, _ = extract_features(example)
    xx = (hist[None, :] - ckpt["x_mean"]) / ckpt["x_scale"]
    with torch.inference_mode(): pred = net(torch.from_numpy(xx).to(next(net.parameters()).device)).cpu().numpy()[0]
    true = np.asarray([rows[example_i][p] for p in PARAMS])
    grid = np.linspace(0.001, max(10, float(np.quantile(example, .999)) * 1.2), 1000)
    fig, ax = plt.subplots(figsize=(7, 4.5)); ax.hist(example, bins=35, density=True, alpha=.45, label="Empirical")
    ax.plot(grid, eg_pdf(grid, *true), label="True PDF"); ax.plot(grid, eg_pdf(grid, *pred), label="MLP PDF")
    ax.set(xlabel="Intensity", ylabel="Density", title=f"Held-out EG PDF example (n={len(example)})"); ax.legend(); fig.tight_layout()
    fig.savefig(out / "example_pdf_and_histogram.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5)); xx = np.sort(example); ecdf = np.arange(1, len(xx)+1)/len(xx)
    ax.step(xx, ecdf, where="post", label="Empirical CDF"); ax.plot(xx, eg_cdf(xx, *pred), label="Predicted EG CDF")
    ax.set(xlabel="Intensity", ylabel="CDF", title=f"Empirical and estimated CDF (KS={kstest(example, lambda z: eg_cdf(z,*pred)).statistic:.3f})")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "example_cdf.png", dpi=180); plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, default=Path("data"))
    p.add_argument("--model-dir", type=Path, default=Path("models"))
    p.add_argument("--output-dir", type=Path, default=Path("results/stage5"))
    p.add_argument("--seed", type=int, default=20261206)
    p.add_argument("--repeats", type=int, default=10, help="Reserved repeat count for timing; evaluation uses all stored realizations")
    args = p.parse_args()
    summary = run_evaluation(args.dataset_dir, args.model_dir, args.output_dir, args.seed, args.repeats)
    print(json.dumps({"summary_rows": len(summary), "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
