# UWOC EG parameter estimation

This repository is being built in stages. Stages 1 and 2 implement the Exponential-Gamma (EG) distribution utilities, reproducible synthetic data, feature extraction, and leakage-safe grouped splits. Stage 3 adds the constrained MLP architecture. Stage 4 adds training and validation tuning.

## Stage 1: generate and validate data

```powershell
python generate_dataset.py --output-dir data --realizations 5 --seed 20261206
```

The default study contains six normalized parameter combinations, five sample sizes (100, 500, 1,000, 5,000, 10,000), and five independent realizations per combination and size (150 datasets total). Parameters are selected through (w, q=w\lambda, \alpha); (\lambda=q/w) and \(\beta=(1-q)/((1-w)\alpha)) enforce unit theoretical mean. This is an initial finite parameter range for simulation, not a coverage claim about all UWOC channels.

Outputs:

- `data/eg_dataset.npz`: concatenated observations in `samples` and record boundaries in `offsets`.
- `data/eg_metadata.json`: dataset IDs, parameter-combination IDs, sample sizes, seeds, and ground-truth parameters. Record `i` corresponds to `samples[offsets[i]:offsets[i+1]]`.
- `data/validation.json`: adaptive PDF integrals over [0, infinity) and empirical versus theoretical mean summaries.
- `data/eg_sample_validation.png`: an example empirical histogram overlaid with its generating PDF.

`eg_model.py` provides parameter validation, PDF, CDF, theoretical mean, and sampling functions. Intensities are nonnegative and continuous; the gamma component can have an integrable density singularity at zero when shape is below one.

## Stage 2: preprocess features and split by parameter combination

```powershell
python preprocess.py --dataset-dir data --output-dir data --seed 20261206
```

`data/eg_features.npz` contains a 100-value normalized-frequency histogram, a 105-value histogram-plus-summary feature vector (mean, variance, standard deviation, skewness, excess kurtosis), the parameter targets, IDs, sample sizes, and split labels. Histogram binning is fixed in advance: 99 regular bins across [0, 20) and one overflow bin for intensity >= 20. This captures every observation while keeping a constant feature width.

The split is assigned by `parameter_combo_id`, so repeated realizations and sample sizes from one parameter combination cannot cross partitions. Since there are only six parameter combinations, the closest practical group allocation to 70/15/15 is 4/1/1 groups, yielding 100/25/25 records (66.7/16.7/16.7). The split seed and group assignments are in `data/preprocessing_manifest.json`. The two feature representations are prepared for the requested ablation; their relative performance requires training/evaluation and has not yet been measured.

## Stage 3: constrained MLP architecture

`mlp_model.py` defines a 100-input MLP (or 105 inputs for the augmented feature ablation) with hidden widths 128, 64, and 32, ReLU activations, and three latent outputs. The latent outputs are transformed to bounded `w`, mixture mean contribution `q=w*lambda`, and bounded positive `alpha`; then `lambda=q/w` and `beta=(1-q)/((1-w)*alpha)` are derived. The returned order is `[w, lambda, alpha, beta]`, and the unit-mean constraint is algebraically satisfied. Small probability floors and finite logit clamps prevent divisions by zero and extreme overflow.

This parameterization restricts alpha to [0.001, 100] and keeps w and q away from 0 and 1; predictions outside those limits cannot be represented. Those bounds are numerical safeguards, not learned from or fitted to held-out data. `normalized_parameter_mse` is provided as the initial Stage 4 loss helper; its scales must be computed from training data only. Install dependencies with `python -m pip install -r requirements.txt`. The current workspace Python does not have PyTorch installed, so the module has not yet had a runtime forward-pass check here.

## Stage 4: train and select by validation

Install project dependencies, then run:

```powershell
python train_mlp.py --data data/eg_features.npz --output-dir models --seed 20261206
```

The script trains histogram-only and histogram-plus-statistics variants, each with normalized parameter MSE and a hybrid loss. The hybrid adds a PDF-density MSE on a fixed intensity grid with configurable weight `--gamma-pdf` (default 1.0). It tries learning rates 0.001 and 0.0003 with batch sizes 32 and 64, uses Adam, and applies validation early stopping (200 epochs, patience 15 by default). It writes the selected checkpoint, train-only feature/target scales, configuration, loss history, and curve for each run under `models/`. The grouped test partition is not used for training or tuning.

Run completed with PyTorch 2.15.0+cpu, seed `20261206`, gamma 1.0, and all four learning-rate/batch-size candidates for each variant/loss. Validation selected learning rate 0.001 and batch size 32 in every case. The selected epoch and validation terms were:

| Features | Loss | Epoch | Validation parameter MSE | Validation PDF MSE |
|---|---:|---:|---:|---:|
| Histogram | Parameter | 13 | 0.2533 | — |
| Histogram | Hybrid | 13 | 0.2547 | 0.00221 |
| Histogram + statistics | Parameter | 12 | 0.4802 | — |
| Histogram + statistics | Hybrid | 12 | 0.4763 | 0.00341 |

The histogram-only features had lower validation parameter error on this split. The hybrid loss slightly raised the histogram-only parameter MSE, while slightly lowering it for histogram-plus-statistics. These results are preliminary: validation contains only one held-out parameter combination, and the same parameter set is represented at each sample size. They do not establish generalization or superiority. All four checkpoints were reloaded and their validation predictions were finite, positive, and unit-mean normalized. Checkpoints, configs, histories, and loss plots are under `models/`; see `models/training_summary.json` for the tuning summary.

## Stage 5: held-out testing and evaluation

```powershell
python evaluate_mlp.py --dataset-dir data --model-dir models --output-dir results/stage5 --seed 20261206 --repeats 10
```

Evaluation uses only the saved test split: one unseen parameter combination (`eg_c01`), represented by five realizations at each of the five sample sizes (25 clean datasets). For noise evaluation, mean-corrected multiplicative lognormal factors with log standard deviations 0%, 2%, 5%, and 10% are applied reproducibly. This keeps intensities positive; noisy observations are nevertheless scored against the unnoised EG model, so NLL and KS describe model mismatch under measurement noise, not a noise-aware likelihood.

Per-dataset predictions and parameter-wise absolute/normalized errors are in `results/stage5/mlp_test_results.csv`. Group means and standard deviations across the five independent realizations are in `mlp_test_summary.csv` and `.json`. The export includes parameter errors, sample size, inference time, KS distance, NLL per observation, and finite-grid PDF distances. The PDF distances integrate from 1e-5 to an observation-dependent upper endpoint `max(25, 1.2 * 99.9th percentile)` on a 3,000-point grid; they are approximate finite-range metrics. Inference time measures only a batch-size-one forward pass, averaged over 10 repetitions, and excludes feature extraction.

In the clean test records, histogram-only / parameter-loss achieved mean KS 0.351 and NLL 1.544 per observation; histogram-plus-statistics / parameter-loss achieved KS 0.434 and NLL 1.946. Yet parameter estimates were poor: for histogram-only / parameter-loss the mean absolute errors were 0.265 (`w`), 2.254 (`lambda`), 1.547 (`alpha`), and 401.448 (`beta`). Large beta predictions drove severe parameter error. The 2x2 scatter plot also shows the test set has just one true value per parameter, so it measures realization variability at one point rather than a broad calibration curve. This is clear evidence that these trained models do not generalize adequately to the current unseen combination. Do not interpret the sample-size/noise curves as robust generalization claims; a substantially larger and denser parameter-combination grid and retraining are needed.

Stage 5 plots are saved under `results/stage5/`: `example_pdf_and_histogram.png`, `example_cdf.png`, `true_vs_predicted_parameters.png`, `parameter_mae_rmse.png`, `error_vs_sample_size_and_noise.png`, and `inference_time_and_error_distribution.png`. Stage 4 training/validation loss curves remain under `models/`.

## Stage 6: robustness and generalization stress study

```powershell
python stage6_robustness.py --dataset-dir data --model-dir models --output-dir results/stage6 --seed 20261206
```

The script runs six nested leave-one-parameter-combination-out folds. Each fold selects its validation combination and learning-rate/batch-size configuration only from the remaining groups, applies early stopping, and then evaluates the held-out group. It repeats clean, 5%, and 10% mean-corrected lognormal-noise evaluation at the original five sample sizes. A separate 120-dataset boundary grid spans eight additional normalized combinations, five realizations each, and sample sizes 100, 1,000, and 10,000. Four are close to the original training region, including two slightly outside it; four are farther extrapolations in `w`, `q=w*lambda`, and/or `alpha`. These boundary samples evaluate the Stage 4 checkpoints without retraining on them.

The grouped CV produced 1,800 per-dataset rows. Across clean grouped folds, mean normalized parameter RMSE was 35.77 for histogram/parameter loss, 34.46 for histogram/hybrid, 11.23 for histogram-plus-statistics/parameter, and 11.40 for histogram-plus-statistics/hybrid. The lower relative error with the augmented features still represents poor absolute parameter accuracy: in grouped CV, histogram-plus-statistics/parameter loss had mean absolute errors of 0.260 (`w`), 1.124 (`lambda`), 3.032 (`alpha`), and 11.338 (`beta`). Error was not monotonic at small sample sizes; for that model it was lower at 5,000 and 10,000 observations than at 100–1,000.

Across CV configurations and sample sizes, mean normalized RMSE was 23.21 with no noise, 21.49 at 5%, and 27.38 at 10%. The slight reduction at 5% is not evidence that noise helps; replicate variability, the small number of parameter groups, and the feature mapping make this trend inconclusive. The Stage 4 checkpoint boundary study produced mean normalized RMSE 287.16 for histogram/parameter loss and 256.27 for histogram-plus-statistics/parameter loss. The four farther extrapolations averaged 571.05 for histogram/parameter loss versus 3.27 over the four near-region combinations, showing sharp degradation at the extremes. Results vary strongly by combination and include outliers.

Stage 6 result tables and fold checkpoints are under `results/stage6/`: `leave_one_combo_out_results.csv`, `leave_one_combo_out_summary.csv`, `cv_tuning.csv`, `boundary_stress_results.csv`, and `boundary_stress_summary.csv`. The generated boundary samples and ground-truth metadata are also saved there. Plots show held-out-combination/sample-size behavior, noise stress, and boundary error. Normalized errors use each fold's training-only target standard deviations, so the normalized scale varies by fold. All findings are synthetic and exploratory; they do not establish performance on measured UWOC data.

## Stage 7: publication figures and consolidated tables

```powershell
python stage7_visualizations.py --dataset-dir data --model-dir models --stage5-dir results/stage5 --stage6-dir results/stage6 --output-dir results/stage7
```

This creates nine named figures as both 300-dpi PNGs and vector PDFs: true/estimated PDFs; empirical histogram with estimated density; training/validation loss; true/predicted parameter scatter; parameter-wise MAE/RMSE; error versus sample size; error versus noise; inference-time distribution; and parameter-error distributions. The scatter and error figures retain the Stage 5 test scope of one unseen true parameter combination. `stage7_results_note.md` contains a compact metric summary and scope reminder. `visualization_manifest.json` lists generated outputs.

Consolidated machine-readable tables include held-out predictions and summaries plus grouped-CV and boundary-stress predictions and summaries. Prediction rows use consistent parameter names (`w`, `lambda`, `alpha`, `beta`) with true, predicted, absolute and normalized errors, sample size, noise, KS/NLL/PDF metrics, and runtime where available. Source tables remain under `results/stage5/` and `results/stage6/`.

## Stage 8: EM/MoM result integration

The MLP-to-comparison CSV exporter and external-result comparator are `export_mlp_results.py` and `compare_estimators.py`. See [`integration/README.md`](integration/README.md) and [`integration/comparison_schema.json`](integration/comparison_schema.json) for the input/output contract and examples. Export MLP results, then pass externally generated files with `--input EM=path\to\em.csv --input MoM=path\to\mom.csv`. Comparisons match on dataset ID, sample size, noise model, and noise level; PDF-distance differences are only calculated when definitions match. No EM or MoM code is included. The current self-check validates the 400-row MLP export and 600 matched pairs among its four variants; external algorithm results have not been supplied yet.

## Stage 9: methodology and results report

The complete synthetic-study methodology, recorded results, limitations, and future work are documented in [`reports/uwoc_eg_mlp_methodology_results.md`](reports/uwoc_eg_mlp_methodology_results.md). The report distinguishes simulation from real-world validation and describes the absence of EM/MoM comparison data.

To assemble the methodology, plots, aggregate tables, detailed per-dataset Stage 5/6 results, and Stage 8 comparison output into one PDF, run `python build_combined_pdf.py`. The combined file is written to `output/pdf/uwoc_eg_mlp_complete_results.pdf`.

## Validation observed

With seed `20261206`, all six EG PDFs integrated to within `7.4e-15` of one using adaptive quadrature. Across all generated records, the average empirical mean was `0.9988` versus theoretical mean `1.0000`; the median relative per-record mean error was `1.90%`. A largest relative error of `41.90%` occurred in one small-sample realization, consistent with sampling variability and a heavy-tailed mixture. These are synthetic simulation checks, not real-world UWOC validation.
#   M L P - A l g o r i t h m - I m p l e m e n t a t i o n  
 