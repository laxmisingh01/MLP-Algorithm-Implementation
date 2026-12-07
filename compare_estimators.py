"""Normalize external EM/MoM CSVs and compare estimates on matched datasets."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PARAMS = ("w", "lambda", "alpha", "beta")
OPTIONAL = ("ks_distance", "negative_log_likelihood_per_sample", "pdf_integrated_absolute_error",
            "pdf_integrated_squared_error", "pdf_metric_definition", "inference_time_ms")
KEY = ("dataset_id", "sample_size", "noise_model", "noise_level")

ALIASES = {
    "dataset_id": ("dataset_id", "dataset", "record_id", "sample_set_id"),
    "algorithm": ("algorithm", "method", "estimator"),
    "sample_size": ("sample_size", "n_samples", "sample_count", "n"),
    "noise_model": ("noise_model", "noise_type"),
    "noise_level": ("noise_level", "noise_sigma", "noise_log_sigma", "measurement_noise"),
    "ks_distance": ("ks_distance", "ks", "ks_statistic", "kolmogorov_smirnov"),
    "negative_log_likelihood_per_sample": ("negative_log_likelihood_per_sample", "nll_per_sample", "nll"),
    "pdf_integrated_absolute_error": ("pdf_integrated_absolute_error", "pdf_iae", "iae"),
    "pdf_integrated_squared_error": ("pdf_integrated_squared_error", "pdf_ise", "ise"),
    "pdf_metric_definition": ("pdf_metric_definition", "pdf_metric", "pdf_error_definition"),
    "inference_time_ms": ("inference_time_ms", "runtime_ms", "inference_time", "execution_time_ms"),
}
for _p in PARAMS:
    ALIASES[f"true_{_p}"] = (f"true_{_p}", f"{_p}_true", f"{_p}_gt", f"{_p}_actual")
    ALIASES[f"pred_{_p}"] = (f"pred_{_p}", f"{_p}_pred", f"{_p}_hat", f"{_p}_est", f"estimated_{_p}")


def get_value(row: dict, canonical: str, required: bool, label: str):
    lower = {k.strip().lower(): v for k, v in row.items() if k is not None}
    for alias in ALIASES.get(canonical, (canonical,)):
        if alias.lower() in lower and lower[alias.lower()] not in (None, ""):
            return lower[alias.lower()]
    if required:
        raise ValueError(f"{label}: missing required column for {canonical}; accepted names: {ALIASES.get(canonical, (canonical,))}")
    return None


def normalize_input(path: Path, label: str | None = None) -> list[dict]:
    label = label or path.stem
    result = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"{path}: CSV has no header")
        for line_no, raw in enumerate(reader, 2):
            algorithm = get_value(raw, "algorithm", False, label) or label
            sample_size_value = float(get_value(raw, "sample_size", True, label))
            noise_level = float(get_value(raw, "noise_level", False, label) or 0.0)
            if not np.isfinite(sample_size_value) or not sample_size_value.is_integer():
                raise ValueError(f"{path}:{line_no}: sample_size must be a finite integer")
            if not np.isfinite(noise_level):
                raise ValueError(f"{path}:{line_no}: noise_level must be finite")
            item = {"dataset_id": str(get_value(raw, "dataset_id", True, label)).strip(),
                    "algorithm": str(algorithm).strip(),
                    "sample_size": int(sample_size_value),
                    "noise_model": get_value(raw, "noise_model", False, label),
                    "noise_level": noise_level}
            if item["noise_model"] in (None, ""):
                item["noise_model"] = "none" if item["noise_level"] == 0 else "unspecified"
            else:
                item["noise_model"] = str(item["noise_model"]).strip()
            if not item["dataset_id"] or item["sample_size"] <= 0 or item["noise_level"] < 0:
                raise ValueError(f"{path}:{line_no}: invalid dataset_id, sample_size, or noise_level")
            for p in PARAMS:
                item[f"true_{p}"] = float(get_value(raw, f"true_{p}", True, label))
                item[f"pred_{p}"] = float(get_value(raw, f"pred_{p}", True, label))
                if not np.isfinite(item[f"true_{p}"]) or not np.isfinite(item[f"pred_{p}"]):
                    raise ValueError(f"{path}:{line_no}: non-finite {p} truth or estimate")
                err = item[f"pred_{p}"] - item[f"true_{p}"]
                item[f"{p}_error"] = err
                item[f"{p}_absolute_error"] = abs(err)
            errors = np.asarray([item[f"{p}_error"] for p in PARAMS])
            item["parameter_mae"] = float(np.mean(np.abs(errors)))
            item["parameter_rmse"] = float(np.sqrt(np.mean(errors ** 2)))
            item["estimate_valid"] = bool(0 < item["pred_w"] < 1 and item["pred_lambda"] > 0
                and item["pred_alpha"] > 0 and item["pred_beta"] > 0)
            for metric in OPTIONAL:
                value = get_value(raw, metric, False, label)
                if metric == "pdf_metric_definition":
                    item[metric] = str(value).strip() if value else "unspecified"
                else:
                    item[metric] = float(value) if value not in (None, "") else None
                    if item[metric] is not None and not np.isfinite(item[metric]):
                        raise ValueError(f"{path}:{line_no}: non-finite value for {metric}")
            result.append(item)
    if not result:
        raise ValueError(f"{path}: CSV has no result rows")
    identities = set()
    for row in result:
        key = (row["algorithm"], *(row[k] for k in KEY))
        if key in identities:
            raise ValueError(f"{path}: duplicate algorithm/dataset/condition key {key}")
        identities.add(key)
    return result


def aggregate(rows: list[dict]) -> list[dict]:
    buckets = defaultdict(list)
    group_fields = ("algorithm", "noise_model", "noise_level", "sample_size")
    for row in rows:
        buckets[tuple(row[k] for k in group_fields)].append(row)
    metrics = ["parameter_mae", "parameter_rmse", "ks_distance",
               "negative_log_likelihood_per_sample", "pdf_integrated_absolute_error",
               "pdf_integrated_squared_error", "inference_time_ms"]
    summaries = []
    for key, group in sorted(buckets.items(), key=lambda it: tuple(map(str, it[0]))):
        item = dict(zip(group_fields, key)); item["dataset_count"] = len(group)
        item["invalid_estimate_count"] = sum(not r["estimate_valid"] for r in group)
        pdf_defs = sorted({r["pdf_metric_definition"] for r in group if r["pdf_integrated_absolute_error"] is not None})
        item["pdf_metric_definition"] = "; ".join(pdf_defs) if pdf_defs else "unavailable"
        for metric in metrics:
            comparable_pdf = metric not in ("pdf_integrated_absolute_error", "pdf_integrated_squared_error") or len(pdf_defs) <= 1
            vals = np.asarray([r[metric] for r in group if r[metric] is not None], dtype=float) if comparable_pdf else np.asarray([])
            item[f"{metric}_mean"] = float(vals.mean()) if len(vals) else None
            item[f"{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else (0.0 if len(vals) else None)
        for p in PARAMS:
            errors = np.asarray([r[f"{p}_error"] for r in group])
            item[f"{p}_mae"] = float(np.mean(np.abs(errors)))
            item[f"{p}_rmse"] = float(np.sqrt(np.mean(errors ** 2)))
        summaries.append(item)
    return summaries


def matched_comparisons(rows: list[dict]) -> list[dict]:
    index = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in KEY)
        index[key][row["algorithm"]] = row
    algorithms = sorted({r["algorithm"] for r in rows})
    metrics = ["parameter_mae", "parameter_rmse", "ks_distance",
               "negative_log_likelihood_per_sample", "pdf_integrated_absolute_error",
               "pdf_integrated_squared_error", "inference_time_ms"]
    out = []
    for key, methods in index.items():
        for i, a in enumerate(algorithms):
            for b in algorithms[i+1:]:
                if a not in methods or b not in methods:
                    continue
                left, right = methods[a], methods[b]
                truth_a = np.asarray([left[f"true_{p}"] for p in PARAMS])
                truth_b = np.asarray([right[f"true_{p}"] for p in PARAMS])
                if not np.allclose(truth_a, truth_b, rtol=1e-9, atol=1e-12):
                    raise ValueError(f"Matched dataset {key} has inconsistent ground truth for {a} and {b}")
                item = dict(zip(KEY, key)); item.update({"algorithm_a": a, "algorithm_b": b})
                for metric in metrics:
                    av, bv = left[metric], right[metric]
                    if metric.startswith("pdf_") and left["pdf_metric_definition"] != right["pdf_metric_definition"]:
                        item[f"{metric}_delta_b_minus_a"] = None
                        item[f"{metric}_comparability"] = "skipped: PDF metric definitions differ"
                    elif av is None or bv is None:
                        item[f"{metric}_delta_b_minus_a"] = None
                        item[f"{metric}_comparability"] = "unavailable for one or both methods"
                    else:
                        item[f"{metric}_delta_b_minus_a"] = float(bv - av)
                        item[f"{metric}_comparability"] = "comparable; negative favors algorithm_b for this error/time metric"
                for p in PARAMS:
                    item[f"{p}_mae_delta_b_minus_a"] = right[f"{p}_absolute_error"] - left[f"{p}_absolute_error"]
                out.append(item)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8"); return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def parse_input(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError("External input must be LABEL=PATH, e.g. EM=em_results.csv")
    label, path = spec.split("=", 1)
    if not label.strip():
        raise argparse.ArgumentTypeError("Input label cannot be empty")
    return label.strip(), Path(path.strip())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mlp", type=Path, default=Path("integration/mlp_predictions.csv"), help="Standardized MLP CSV")
    p.add_argument("--input", action="append", default=[], type=parse_input, metavar="LABEL=PATH",
                   help="External EM/MoM CSV; repeat for multiple methods")
    p.add_argument("--output-dir", type=Path, default=Path("integration/comparison"))
    args = p.parse_args()
    rows = normalize_input(args.mlp, "MLP")
    for label, path in args.input:
        rows.extend(normalize_input(path, label))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "normalized_results.csv", rows)
    summary = aggregate(rows)
    write_csv(args.output_dir / "method_summary.csv", summary)
    pairs = matched_comparisons(rows)
    write_csv(args.output_dir / "matched_comparisons.csv", pairs)
    report = {"method_count": len({r["algorithm"] for r in rows}), "input_rows": len(rows),
        "matched_pair_rows": len(pairs), "external_files": [str(p) for _, p in args.input],
        "pair_key": list(KEY), "comparison_direction": "delta = algorithm_b - algorithm_a; negative favors B for errors and runtime",
        "pdf_metrics": "compared only when pdf_metric_definition strings match exactly"}
    (args.output_dir / "comparison_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
