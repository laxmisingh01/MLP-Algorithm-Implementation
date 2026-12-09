# Supplied bubble data: MLP and EM comparison

This folder contains a reproducible comparison against the ten CSVs listed in
`data/generated_data/generation_manifest.json` (in the user's downloaded data
folder). Each CSV has 100,000 normalized intensity samples. The manifest says
these are **synthetic bubble-obstruction Monte Carlo traces calibrated to the
paper's scintillation indices**, not the paper's raw measured observations.

## Result at a glance

The standalone MLP did not match EM on this input: its mean 100-bin PDF MSE was
1.50845 and mean R-squared was 0.37263; EM achieved 0.0129409 and 0.984806.
The MLP is much faster as a forward pass, but those fit scores are too poor to
use its unrefined predictions.

Starting from MLP parameters and refining them by minimizing the exact binned
PDF MSE gives a hybrid estimator. It achieved lower MSE and higher R-squared
than the EM baseline on all 10 conditions: mean MSE 0.00998222 (22.9% lower)
and mean R-squared 0.987982 (0.00318 higher). The direct refinement averaged
15.9 ms per condition after feature extraction. This is **not standalone MLP**:
it uses nonlinear least squares after the neural estimate, and it optimizes
the score being reported. See `comparison_summary.md` for the full protocol
and caveats.

## Files

- `condition_results.csv`: standalone MLP and EM parameter estimates and fit
  metrics for each water/bubble condition.
- `refinement_results.csv`: MLP-initialized histogram-MSE refinement results.
- `paper_style_water_plots.pdf`: two-page paper-style figure with measured
  histograms and both EM-fitted EG and Exponential-Lognormal PDFs for salty
  and fresh water. The PNG versions are also saved separately.
- `paper_style_fit_table.pdf`: parameter, scintillation-index, MSE, and
  R-squared table, one page per water type.
- `paper_style_fit_table.csv` and `.md`: machine-readable and text versions of
  the same table for all five bubble levels in both water types.
- `results.json` and `refinement_results.json`: machine-readable summaries.
- `comparison_summary.md`: interpretation and result table context.
- `eg_fit_overlay.png`: sample histograms with EM and standalone MLP PDFs.
- `three_method_comparison.png`: MSE and R-squared for EM, MLP only, and
  MLP-initialized MSE refinement.
- `mlp_pipeline_and_metrics_one_page.pdf`: one-page presentation sheet with
  the EM/MLP/hybrid mean MSE and R-squared comparison and all nine pipeline
  stages, including a note on the actual train/validation/test scope.
- `mlp_checkpoint.pt`: trained MLP state and input/target scaling values.
- `run_experiment.py`: generates training samples, trains the MLP, estimates
  EM and MLP parameters, scores all ten inputs, and writes plots/results.
- `refine_mlp.py`: applies the optional direct MSE refinement starting from
  the MLP estimate.
- `baseline_v1/`: preserved first-run comparison from the coarser 100-bin
  feature version.

## Re-run

Use Python 3.12 and install `torch`, `scipy`, and `matplotlib` in that
environment. From the BTP project root, run:

```powershell
python paper_dataset_mlp\run_experiment.py
python paper_dataset_mlp\refine_mlp.py
python paper_dataset_mlp\paper_style_results.py
python paper_dataset_mlp\build_one_page_summary.py
python build_combined_pdf.py
```

The input directory is currently set to
`C:\Users\Lakshmi Singh\Downloads\data.afreen\data\generated_data` in
`run_experiment.py`; update `INPUT` there if the CSVs are moved.

## Metric definition

For each condition, both methods use the same 100 density-histogram bins over
`0` to `max(3.5, 1.01 * observed maximum)`. The EG density is integrated over
each bin and divided by bin width. MSE is the mean squared difference between
empirical and fitted bin densities; R-squared is `1 - SSE/SST`. These values
are internally matched across estimators. The original paper's exact bins and
raw samples are unavailable, so the paper's tabulated MSE values are not
directly comparable to the numbers here.
