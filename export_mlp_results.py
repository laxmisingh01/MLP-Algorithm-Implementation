"""Export Stage 5 MLP predictions using the Stage 8 comparison CSV contract."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

PARAMS = ("w", "lambda", "alpha", "beta")
FIELDS = ["dataset_id", "algorithm", "parameter_combo_id", "sample_size", "realization",
          "noise_model", "noise_level", "feature_variant", "loss",
          *[f"true_{p}" for p in PARAMS], *[f"pred_{p}" for p in PARAMS],
          *[f"{p}_absolute_error" for p in PARAMS], "parameter_mae", "parameter_rmse",
          "ks_distance", "negative_log_likelihood_per_sample", "pdf_integrated_absolute_error",
          "pdf_integrated_squared_error", "pdf_metric_definition", "inference_time_ms"]


def export(source: Path, destination: Path) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open(newline="", encoding="utf-8") as inp, destination.open("w", newline="", encoding="utf-8") as out:
        reader = csv.DictReader(inp)
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        count = 0
        for row in reader:
            sigma = float(row["noise_log_sigma"])
            algorithm = f"MLP_{row['feature_variant']}_{row['loss']}"
            result = {"dataset_id": row["dataset_id"], "algorithm": algorithm,
                "parameter_combo_id": row["parameter_combo_id"], "sample_size": row["sample_size"],
                "realization": row["realization"],
                "noise_model": "none" if sigma == 0 else "mean_corrected_lognormal",
                "noise_level": sigma, "feature_variant": row["feature_variant"], "loss": row["loss"],
                "parameter_mae": row["parameter_normalized_mae"],
                "parameter_rmse": "", "ks_distance": row["ks_distance"],
                "negative_log_likelihood_per_sample": row["negative_log_likelihood_per_sample"],
                "pdf_integrated_absolute_error": row["pdf_integrated_absolute_error_finite_grid"],
                "pdf_integrated_squared_error": row["pdf_integrated_squared_error_finite_grid"],
                "pdf_metric_definition": "IAE/ISE on 3000 equally spaced points [1e-5, max(25, 1.2*q0.999(concat(clean, observed)))]; trapezoidal integration",
                "inference_time_ms": row["inference_time_ms"]}
            pred_errors = []
            for param in PARAMS:
                result[f"true_{param}"] = row[f"{param}_true"]
                result[f"pred_{param}"] = row[f"{param}_pred"]
                error = float(row[f"{param}_pred"]) - float(row[f"{param}_true"])
                result[f"{param}_absolute_error"] = abs(error)
                pred_errors.append(error)
            result["parameter_mae"] = float(np.mean(np.abs(pred_errors)))
            result["parameter_rmse"] = float(np.sqrt(np.mean(np.square(pred_errors))))
            writer.writerow(result)
            count += 1
    return count


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("results/stage5/mlp_test_results.csv"))
    p.add_argument("--output", type=Path, default=Path("integration/mlp_predictions.csv"))
    args = p.parse_args()
    n = export(args.source, args.output)
    print(f"Exported {n} standardized MLP result rows to {args.output}")


if __name__ == "__main__":
    main()
