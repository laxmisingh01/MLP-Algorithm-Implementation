# Estimator comparison interface (Stage 8)

This folder defines the file-based interface for integrating independently implemented EM and MoM outputs. It contains no EM or MoM implementation.

## Export the current MLP results

```powershell
python export_mlp_results.py --source results/stage5/mlp_test_results.csv --output integration/mlp_predictions.csv
```

The canonical schema and field meanings are in `comparison_schema.json`; `external_results_template.csv` is a header-only template. Each row is one method on one dataset/noise condition. Required fields include stable `dataset_id`, method label, sample count, noise model/level, ground-truth parameters, and estimates. Optional PDF metrics must include their exact `pdf_metric_definition`.

## Compare external result files

Provide one `LABEL=PATH` argument per external method:

```powershell
python compare_estimators.py --mlp integration/mlp_predictions.csv --input EM=path\to\em_results.csv --input MoM=path\to\mom_results.csv --output-dir integration/comparison
```

The importer accepts canonical column names and common aliases such as `n_samples`, `w_hat`, `w_est`, and `nll`. It derives signed and absolute parameter errors, parameter MAE/RMSE, and aggregates methods by sample size and noise condition. Pairwise differences use only records matched on `dataset_id`, `sample_size`, `noise_model`, and `noise_level`. A delta is `algorithm_b - algorithm_a`; for errors and runtime, a negative value favors B. PDF distance deltas are skipped when the methods declare different PDF metric definitions. The comparison report has no requirement on external code structure.

## Current status

The Stage 5 MLP export contains 400 rows for four MLP variants. A smoke run normalized the export and verified 600 matched pairs among those variants. No EM or MoM result files have been supplied, so this verifies the interchange path and does not constitute an EM/MoM performance comparison. Add external files with their matching dataset IDs and condition definitions to produce those comparisons.
