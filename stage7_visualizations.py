"""Stage 7: assemble publication-ready figures and reusable result tables."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eg_model import eg_pdf

MODELS = (("histogram", "parameter"), ("histogram", "hybrid"),
          ("histogram_plus_statistics", "parameter"),
          ("histogram_plus_statistics", "hybrid"))
PARAMS = ("w", "lambda", "alpha", "beta")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
LABELS = ("Histogram · parameter", "Histogram · hybrid",
          "Histogram + stats · parameter", "Histogram + stats · hybrid")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_plot(fig, path: Path) -> None:
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def make_plots(dataset_dir: Path, model_dir: Path, stage5_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 120, "savefig.facecolor": "white"})
    predictions = read_csv(stage5_dir / "mlp_test_results.csv")
    summary = read_csv(stage5_dir / "mlp_test_summary.csv")
    clean = [r for r in predictions if float(r["noise_log_sigma"]) == 0.0]
    summaries_clean = [r for r in summary if float(r["noise_log_sigma"]) == 0.0]

    with np.load(dataset_dir / "eg_dataset.npz") as z:
        sample_values, offsets = z["samples"], z["offsets"]
    metadata = json.loads((dataset_dir / "eg_metadata.json").read_text(encoding="utf-8"))
    chosen = next(r for r in clean if int(r["sample_size"]) == 5_000 and int(r["realization"]) == 0)
    record_index = next(i for i, r in enumerate(metadata["records"]) if r["dataset_id"] == chosen["dataset_id"])
    observations = np.asarray(sample_values[offsets[record_index]:offsets[record_index+1]], dtype=float)
    true_theta = [float(chosen[f"{p}_true"]) for p in PARAMS]
    extent = max(20.0, float(np.quantile(observations, .999)) * 1.2)
    grid = np.linspace(1e-4, extent, 2_500)

    # 1. True and estimated PDFs across the four MLP variants.
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(grid, eg_pdf(grid, *true_theta), color="#222222", lw=2.5, label="True EG PDF")
    for (feature, loss), color, label in zip(MODELS, COLORS, LABELS):
        row = next(r for r in clean if r["dataset_id"] == chosen["dataset_id"] and
                   r["feature_variant"] == feature and r["loss"] == loss)
        theta = [float(row[f"{p}_pred"]) for p in PARAMS]
        ax.plot(grid, eg_pdf(grid, *theta), color=color, lw=1.5, label=label)
    ax.set(xlabel="Normalized intensity, I", ylabel="Probability density",
           title="True and MLP-estimated EG densities (held-out data)")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); save_plot(fig, output_dir / "01_pdf_true_vs_estimated")

    # 2. Empirical histogram and predicted density overlay.
    row = next(r for r in clean if r["dataset_id"] == chosen["dataset_id"] and
               r["feature_variant"] == "histogram" and r["loss"] == "parameter")
    pred_theta = [float(row[f"{p}_pred"]) for p in PARAMS]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.hist(observations, bins=45, density=True, alpha=.45, color="#8DBBD2", label="Empirical histogram")
    ax.plot(grid, eg_pdf(grid, *true_theta), color="#222222", lw=2, label="True EG PDF")
    ax.plot(grid, eg_pdf(grid, *pred_theta), color="#D55E00", lw=1.8, label="MLP estimated PDF")
    ax.set(xlabel="Normalized intensity, I", ylabel="Probability density",
           title=f"Empirical sample and estimated density (n={len(observations):,})")
    ax.legend(frameon=False); fig.tight_layout(); save_plot(fig, output_dir / "02_histogram_with_estimated_pdf")

    # 3. Training and validation loss curves for selected checkpoints.
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.0), sharex=False, sharey=False)
    for ax, (feature, loss), color, label in zip(axes.flat, MODELS, COLORS, LABELS):
        history = json.loads((model_dir / feature / loss / "history.json").read_text(encoding="utf-8"))
        ax.plot(np.arange(1, len(history["train_loss"])+1), history["train_loss"], color=color, lw=1.7, label="Training")
        ax.plot(np.arange(1, len(history["validation_loss"])+1), history["validation_loss"], color="#333333", ls="--", lw=1.4, label="Validation")
        ax.set(title=label, xlabel="Epoch", ylabel="Loss"); ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Training and validation histories", y=1.02); fig.tight_layout()
    save_plot(fig, output_dir / "03_training_validation_loss")

    # 4. Parameter scatter plots; note one held-out ground-truth combination.
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.5))
    for ax, name in zip(axes.flat, PARAMS):
        for (feature, loss), color, label in zip(MODELS, COLORS, LABELS):
            part = [r for r in clean if r["feature_variant"] == feature and r["loss"] == loss]
            tx = np.asarray([float(r[f"{name}_true"]) for r in part])
            py = np.asarray([float(r[f"{name}_pred"]) for r in part])
            ax.scatter(tx, py, s=19, alpha=.48, color=color, label=label, edgecolors="none")
        lo = min(float(r[f"{name}_true"]) for r in clean); hi = max(float(r[f"{name}_true"]) for r in clean)
        pad = max((hi-lo)*.1, abs(hi)*.03, 1e-4)
        ax.plot([lo-pad, hi+pad], [lo-pad, hi+pad], color="#222222", ls="--", lw=1)
        ax.set(xlabel=f"True {name}", ylabel=f"Predicted {name}", title=name)
    axes[0, 0].legend(frameon=False, fontsize=6, loc="best")
    fig.suptitle("True versus predicted parameters (one held-out parameter combination)", y=1.02)
    fig.tight_layout(); save_plot(fig, output_dir / "04_true_vs_predicted_scatter")

    # 5. Parameter-wise absolute MAE and RMSE, separate small multiples.
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    for ax, name in zip(axes.flat, PARAMS):
        maes, rmses = [], []
        for feature, loss in MODELS:
            part = [r for r in clean if r["feature_variant"] == feature and r["loss"] == loss]
            errors = np.asarray([float(r[f"{name}_error"]) for r in part])
            maes.append(np.mean(np.abs(errors))); rmses.append(np.sqrt(np.mean(errors**2)))
        x = np.arange(len(MODELS)); width = .36
        ax.bar(x-width/2, maes, width, color=COLORS, alpha=.65, label="MAE")
        ax.bar(x+width/2, rmses, width, color=COLORS, alpha=1.0, label="RMSE", hatch="//")
        ax.set_xticks(x, ["Hist/P", "Hist/H", "Hist+S/P", "Hist+S/H"], rotation=15)
        ax.set_yscale("log"); ax.set_ylabel(f"Absolute error ({name}; log scale)"); ax.set_title(name)
    axes[0, 0].legend(frameon=False, fontsize=8); fig.tight_layout()
    save_plot(fig, output_dir / "05_parameter_mae_rmse")

    # 6. Error versus sample size, showing mean and standard deviation over realizations.
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for (feature, loss), color, label in zip(MODELS, COLORS, LABELS):
        part = [r for r in summaries_clean if r["feature_variant"] == feature and r["loss"] == loss]
        part.sort(key=lambda r: int(r["sample_size"]))
        xs = np.asarray([int(r["sample_size"]) for r in part])
        means = np.asarray([float(r["parameter_normalized_rmse_mean"]) for r in part])
        stds = np.asarray([float(r["parameter_normalized_rmse_std"]) for r in part])
        lower = np.minimum(stds, means * .99)
        ax.errorbar(xs, means, yerr=np.vstack((lower, stds)), marker="o", capsize=3, color=color, label=label)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set(xlabel="Samples per dataset", ylabel="Normalized parameter RMSE",
           title="Held-out error versus sample size (mean ± SD, 5 realizations)")
    ax.legend(frameon=False, fontsize=7); fig.tight_layout(); save_plot(fig, output_dir / "06_error_vs_sample_size")

    # 7. Noise level effect at n=1,000.
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for (feature, loss), color, label in zip(MODELS, COLORS, LABELS):
        part = sorted([r for r in summary if r["feature_variant"] == feature and r["loss"] == loss and int(r["sample_size"]) == 1_000],
                      key=lambda r: float(r["noise_log_sigma"]))
        xs = np.asarray([100*float(r["noise_log_sigma"]) for r in part])
        means = np.asarray([float(r["parameter_normalized_rmse_mean"]) for r in part])
        stds = np.asarray([float(r["parameter_normalized_rmse_std"]) for r in part])
        lower = np.minimum(stds, means * .99)
        ax.errorbar(xs, means, yerr=np.vstack((lower, stds)), marker="o", capsize=3, color=color, label=label)
    ax.set(xlabel="Lognormal noise sigma (%)", ylabel="Normalized parameter RMSE",
           title="Held-out error versus measurement noise (n=1,000)")
    ax.legend(frameon=False, fontsize=7); fig.tight_layout(); save_plot(fig, output_dir / "07_error_vs_noise")

    # 8. Inference-time distribution on clean held-out records.
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    time_data = [[float(r["inference_time_ms"]) for r in clean if r["feature_variant"] == f and r["loss"] == l]
                 for f, l in MODELS]
    ax.boxplot(time_data, tick_labels=["Hist/P", "Hist/H", "Hist+S/P", "Hist+S/H"], showfliers=True)
    ax.set(ylabel="Forward pass time (ms per dataset)", title="Inference-time distribution (CPU, batch size 1)")
    fig.tight_layout(); save_plot(fig, output_dir / "08_inference_time")

    # 9. Parameter-wise normalized absolute-error distributions.
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4))
    for ax, name in zip(axes.flat, PARAMS):
        distributions = [[float(r[f"{name}_normalized_absolute_error"]) for r in clean
                          if r["feature_variant"] == f and r["loss"] == l] for f, l in MODELS]
        ax.boxplot(distributions, tick_labels=["Hist/P", "Hist/H", "Hist+S/P", "Hist+S/H"], showfliers=True)
        ax.set_yscale("log"); ax.set_ylabel("Normalized absolute error"); ax.set_title(name)
    fig.suptitle("Parameter-error distributions across held-out datasets", y=1.02)
    fig.tight_layout(); save_plot(fig, output_dir / "09_parameter_error_distributions")


def build_tables(stage5_dir: Path, stage6_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = [
        (stage5_dir / "mlp_test_results.csv", "heldout_predictions.csv"),
        (stage5_dir / "mlp_test_summary.csv", "heldout_summary.csv"),
        (stage6_dir / "leave_one_combo_out_results.csv", "grouped_cv_predictions.csv"),
        (stage6_dir / "leave_one_combo_out_summary.csv", "grouped_cv_summary.csv"),
        (stage6_dir / "boundary_stress_results.csv", "boundary_stress_predictions.csv"),
        (stage6_dir / "boundary_stress_summary.csv", "boundary_stress_summary.csv"),
    ]
    for source, name in files:
        shutil.copy2(source, output_dir / name)


def write_results_note(stage5_dir: Path, output_dir: Path) -> None:
    rows = [r for r in read_csv(stage5_dir / "mlp_test_results.csv") if float(r["noise_log_sigma"]) == 0.0]
    lines = ["# Stage 7 results note", "",
        "The figures and tables summarize synthetic simulations. Stage 5 test data contains five realizations at each sample size for a single unseen parameter combination; results are exploratory and are not real-world UWOC validation.", "",
        "Clean held-out metrics averaged over 25 records per model:", "",
        "| Feature/loss | Normalized MAE | Normalized RMSE | KS distance | NLL per sample | w MAE | lambda MAE | alpha MAE | beta MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (feature, loss), label in zip(MODELS, LABELS):
        part = [r for r in rows if r["feature_variant"] == feature and r["loss"] == loss]
        mean = lambda key: float(np.mean([float(r[key]) for r in part]))
        maes = [float(np.mean([float(r[f"{p}_absolute_error"]) for r in part])) for p in PARAMS]
        lines.append(f"| {label} | {mean('parameter_normalized_mae'):.3f} | {mean('parameter_normalized_rmse'):.3f} | {mean('ks_distance'):.3f} | {mean('negative_log_likelihood_per_sample'):.3f} | " + " | ".join(f"{x:.3f}" for x in maes) + " |")
    lines += ["", "Large parameter errors, especially beta, remain visible in the held-out plots. Error bars summarize only five independent realizations per sample-size/noise condition. Log-scale error plots cap the lower error whisker at a positive value because the plotted metric cannot be negative.", ""]
    (output_dir / "stage7_results_note.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--stage5-dir", type=Path, default=Path("results/stage5"))
    parser.add_argument("--stage6-dir", type=Path, default=Path("results/stage6"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/stage7"))
    args = parser.parse_args()
    make_plots(args.dataset_dir, args.model_dir, args.stage5_dir, args.output_dir)
    build_tables(args.stage5_dir, args.stage6_dir, args.output_dir)
    write_results_note(args.stage5_dir, args.output_dir)
    manifest = {"plots": ["01_pdf_true_vs_estimated", "02_histogram_with_estimated_pdf",
        "03_training_validation_loss", "04_true_vs_predicted_scatter", "05_parameter_mae_rmse",
        "06_error_vs_sample_size", "07_error_vs_noise", "08_inference_time",
        "09_parameter_error_distributions"], "formats": ["PNG (300 dpi)", "PDF (vector)"],
        "tables": ["heldout_predictions.csv", "heldout_summary.csv", "grouped_cv_predictions.csv",
                   "grouped_cv_summary.csv", "boundary_stress_predictions.csv", "boundary_stress_summary.csv"],
        "evaluation_scope": "Synthetic data only; held-out Stage 5 test contains one parameter combination"}
    (args.output_dir / "visualization_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"plots": len(manifest["plots"]), "tables": len(manifest["tables"]), "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
