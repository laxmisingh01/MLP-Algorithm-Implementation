# MLP-Based Parameter Estimation for Exponential-Gamma UWOC Channels

## Research methodology and synthetic results report

**Report status:** Version 1, based on the reproducible synthetic experiments in this repository.  
**Scope:** MLP implementation, synthetic validation, and evaluation. No EM or MoM estimator was implemented or evaluated.  
**Evidence boundary:** All reported performance numbers come from generated EG samples. No measured UWOC data or real-world channel validation was available.

## Abstract

This project implemented a feedforward multilayer perceptron (MLP) that maps intensity-sample histograms to parameters of a unit-mean Exponential-Gamma (EG) mixture. The model predicts a constrained parameterization so its output satisfies the unit-mean equation. A reproducible synthetic dataset was generated, two feature representations and two losses were compared, and evaluation included held-out parameter groups, multiple sample sizes, multiplicative measurement noise, and a separate boundary-stress grid.

The MLP did not estimate parameters reliably on the current experiment. On the original held-out test combination, predictions frequently pushed the gamma scale to very large values. Six-fold grouped evaluation and boundary stress testing also showed large normalized errors, especially for combinations outside the training region. Histogram-plus-statistics features reduced the grouped cross-validation error relative to histograms alone, but the remaining errors were still large. The results do not support a claim that this MLP is accurate, robust, or superior to traditional estimators. The comparison interface is ready for future EM/MoM result files, but no such results have been supplied.

## 1. Motivation and research question

The proposed estimator tests whether a feedforward network can map a fixed-length empirical representation of observed intensity samples to EG mixture parameters. A learned estimator may offer a compact inference step once trained. This project treats that as a hypothesis: parameter accuracy, distribution fit, stability, and runtime must be measured before drawing a conclusion. EM and MoM are independently owned by other project members and are outside this implementation.

The main question is: **Can this constrained MLP recover normalized EG parameters from finite intensity samples, including parameter combinations not used during training?** Secondary questions examine whether summary statistics help beyond a histogram, whether a PDF reconstruction term improves parameter recovery, how performance changes with sample count and measurement noise, and how the estimator behaves near or beyond the training range.

## 2. Mathematical model

The EG mixture density is

\[
f(I;\theta)=w f_E(I;\lambda)+(1-w)f_G(I;\alpha,\beta),
\qquad \theta=[w,\lambda,\alpha,\beta],
\]

where

\[
f_E(I;\lambda)=\lambda^{-1}\exp(-I/\lambda),\qquad
f_G(I;\alpha,\beta)=\frac{I^{\alpha-1}\exp(-I/\beta)}{\Gamma(\alpha)\beta^\alpha},
\]

for nonnegative intensity \(I\), with \(0<w<1\) and positive \(\lambda,\alpha,\beta\). For unit normalized mean intensity, the model must satisfy

\[
w\lambda+(1-w)\alpha\beta=1.
\]

The implementation samples the exponential component with probability \(w\), otherwise samples a Gamma(shape \(\alpha\), scale \(\beta\)) value. The Gamma distribution uses its scale parameterization.

To generate normalized parameters, the generator selects \(w\), \(q=w\lambda\), and \(\alpha\), then derives

\[
\lambda=q/w,\qquad \beta=(1-q)/((1-w)\alpha).
\]

This construction guarantees the unit-mean equation for valid \(w,q,\alpha\). The EG PDF implementation supports the integrable density singularity at zero that occurs for \(\alpha<1\); adaptive quadrature is used for its normalization check.

## 3. Synthetic data generation and validation

The initial dataset uses seed `20261206`, six normalized parameter combinations, five sample sizes (100, 500, 1,000, 5,000, and 10,000), and five independent realizations per combination and size: 150 datasets total. Parameter combinations cover \(w=0.2\) to 0.8, \(q=0.3\) to 0.7, and \(\alpha=0.7\) to 4.0. This is a small simulation grid, not a claim that it spans real UWOC channel conditions.

Each dataset stores its intensity observations and ground-truth parameters. Samples are concatenated into an NPZ file with offset indices; a JSON metadata file maps each dataset ID to its parameters, sample size, and realization.

Validation findings:

- Adaptive quadrature over \([0,\infty)\) placed all six PDF integral estimates within \(7.4\times10^{-15}\) of 1.
- Across the 150 datasets, the average empirical mean was 0.9988 and the theoretical mean was 1.0000.
- The median relative empirical-mean error per dataset was 1.90%; the maximum was 41.90%, observed in a small-sample realization.

These are checks of the sampler and finite-sample variability, not parameter-estimator accuracy or real-world validation.

## 4. Feature extraction and data separation

Each sample set is converted to one of two fixed-size feature vectors:

1. **Histogram:** 100 relative-frequency bins. Ninety-nine equal-width bins partition \([0,20)\); a final overflow bin collects every value \(I\ge20\). Each vector sums to 1.
2. **Histogram plus statistics:** the same 100 frequencies followed by mean, variance, standard deviation, skewness, and excess kurtosis (105 features total).

The initial split groups entire parameter combinations to prevent repeated realizations or sample sizes of the same underlying parameters crossing partitions. Of six groups, four are training, one validation, and one test (100/25/25 records, or 66.7/16.7/16.7%). The original split assigns `eg_c00`, `eg_c03`, `eg_c04`, and `eg_c05` to training, `eg_c02` to validation, and `eg_c01` to test. This is the closest practical grouped approximation to 70/15/15 with only six groups.

Input means and standard deviations and target standard deviations are fitted on training records only. Those transformations are reused unchanged for validation or test records. Zero-variance input scales are set to 1.0. Parameter normalization scales for the loss are training-only standard deviations.

## 5. MLP architecture and constrained outputs

The network has 100 inputs (or 105 for the feature ablation), three fully connected hidden layers of widths 128, 64, and 32 with ReLU activations, and three latent outputs. The latent outputs are transformed to \(w\), \(q=w\lambda\), and \(\alpha\). Then \(\lambda=q/w\) and \(\beta=(1-q)/((1-w)\alpha)\) are derived, and the returned order is \([w,\lambda,\alpha,\beta]\). The normalization constraint follows algebraically:

\[
w(q/w)+(1-w)\alpha\frac{1-q}{(1-w)\alpha}=q+1-q=1.
\]

For numerical protection, the implementation bounds \(w\) and \(q\) away from 0 and 1 by \(10^{-4}\), clamps latent logits to \([-15,15]\), and bounds \(\alpha\) to [0.001, 100]. As a consequence, parameter values beyond those bounds cannot be represented. Although these safeguards prevent invalid division, the resulting \(\beta\) may still become very large when predicted \(\alpha\) approaches its lower bound; this behavior occurred in the experiments.

The base architecture contains 23,363 trainable weights and biases for 100 inputs and 24,003 for 105 inputs. Its dense forward pass requires approximately 23,136 multiply-accumulate operations for the 100-input configuration, excluding activations and output transformations. These operation counts are architecture-derived, not measured throughput claims.

## 6. Training procedure and losses

Training uses PyTorch, Adam, mini-batches, and validation early stopping. The tuning grid was learning rates 0.001 and 0.0003 with batch sizes 32 and 64. Maximum training length was 200 epochs and patience was 15. Seed `20261206` was used for the original experiments. Checkpoints store model weights, train-only normalization arrays, and configuration; JSON histories and loss plots are saved alongside.

The base parameter loss is

\[
L_{param}=\frac14\sum_{j=1}^{4}\left(\frac{\hat\theta_j-\theta_j}{s_j}\right)^2,
\]

where \(s_j\) is the training-set standard deviation of target parameter \(j\). The hybrid loss adds PDF-density mean squared error with \(\gamma=1\), evaluated on 160 uniformly spaced positive intensity points from 0.02 to 15:

\[
L=L_{param}+\gamma L_{pdf}.
\]

The PDF term is a fixed-grid density comparison, not an observation likelihood. The same two losses were trained for both feature representations. In the original split, all selected trials used learning rate 0.001 and batch size 32. The selected epochs were 12 or 13; early stopping ended between epochs 27 and 28.

## 7. Testing and evaluation methods

### 7.1 Original held-out test

The four Stage 4 checkpoints were evaluated on the 25 records in the single unseen group `eg_c01`: five independent realizations at each sample size. The parameter values are \(w=0.2,\lambda=3,\alpha=2,\beta=0.25\). Test data was not used for Stage 4 model selection.

For each record, the evaluation computes parameter-wise MAE and RMSE across records, normalized absolute errors and normalized RMSE using the training target scales, true/predicted PDF integrated absolute and squared errors, empirical-versus-predicted CDF Kolmogorov-Smirnov distance, negative log likelihood per observation, and batch-size-one forward-pass time. The PDF error is approximate: trapezoidal integration on 3,000 points from \(10^{-5}\) to `max(25, 1.2 × q99.9(concatenated clean and observed samples))`. Inference time averages ten forward passes and excludes feature extraction.

Measurement noise uses mean-corrected multiplicative lognormal factors at log standard deviations 0.02, 0.05, and 0.10. The noisy observations are scored against the unnoised EG density; therefore the NLL and KS statistics under noise measure mismatch to an unnoised model, not a noise-aware likelihood.

### 7.2 Grouped generalization and boundary stress

Stage 6 runs six leave-one-parameter-combination-out folds. In each fold, one of the five remaining groups is the validation group, four groups train the model, and the held-out group is used only for evaluation. Each fold repeats the four learning-rate/batch-size candidates, early stopping, and both losses across both feature representations. This yields 1,800 per-dataset results across six test groups, five sample sizes, three noise conditions (0%, 5%, 10%), and four model variants.

The separate boundary study evaluates the original Stage 4 models on eight additional normalized parameter combinations: four near the original region (two slightly outside its edge) and four farther extrapolations. It contains 120 sample sets: five realizations at sample sizes 100, 1,000, and 10,000 for each combination. No boundary samples were used to train these checkpoints.

## 8. Results

### 8.1 Original held-out combination

Clean-data means across the 25 held-out records are:

| Feature/loss | Normalized MAE | Normalized RMSE | KS | NLL/sample | \(w\) MAE | \(\lambda\) MAE | \(\alpha\) MAE | \(\beta\) MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Histogram, parameter | 123.707 | 244.781 | 0.351 | 1.544 | 0.265 | 2.254 | 1.547 | 401.448 |
| Histogram, hybrid | 134.372 | 266.057 | 0.350 | 1.562 | 0.274 | 2.292 | 1.547 | 436.463 |
| Histogram + statistics, parameter | 152.188 | 302.293 | 0.434 | 1.946 | 0.181 | 219.462 | 1.609 | 110.530 |
| Histogram + statistics, hybrid | 153.040 | 303.983 | 0.434 | 1.946 | 0.181 | 220.839 | 1.609 | 110.894 |

The large \(\beta\) errors for histogram-only models and large \(\lambda\) errors for the augmented models indicate severe parameter-recovery failures. Despite the unit-mean constraint, many estimates place other parameters near limiting values, yielding implausible component scales. The histogram-only estimates had lower KS and NLL than histogram-plus-statistics in this specific test, but neither representation recovered the parameters adequately. The hybrid loss did not consistently improve parameter accuracy.

Mean clean-data forward-pass times were 0.52 ms for histogram/parameter, 0.63 ms for histogram/hybrid, 0.46 ms for histogram-plus-statistics/parameter, and 0.47 ms for histogram-plus-statistics/hybrid on the recorded CPU environment. These small timing differences are environment-dependent and exclude preprocessing; they do not establish an end-to-end speed advantage over any other estimator.

### 8.2 Grouped cross-validation

Across clean folds and sample sizes, mean normalized parameter RMSE was 35.77 (histogram/parameter), 34.46 (histogram/hybrid), 11.23 (histogram-plus-statistics/parameter), and 11.40 (histogram-plus-statistics/hybrid). The augmented representation scored lower on this normalized metric, but its mean absolute parameter errors for the parameter loss were still \(0.260, 1.124, 3.032, 11.338\) for \(w,\lambda,\alpha,\beta\), respectively.

For histogram-plus-statistics with parameter loss, normalized RMSE across clean held-out groups averaged 11.49, 13.53, 23.42, 3.94, and 3.80 at sample sizes 100, 500, 1,000, 5,000, and 10,000. This is non-monotonic at the lower sample sizes and suggests strong realization/parameter sensitivity. Noise-averaged results were also non-monotonic: across all folds/configurations/sample sizes, mean normalized RMSE was 23.21 at 0% noise, 21.49 at 5%, and 27.38 at 10%. This does not show that moderate noise helps; the limited number of parameter groups and independent realizations makes the noise trend inconclusive.

### 8.3 Boundary stress

Across clean boundary records, mean normalized RMSE for histogram/parameter loss was 3.27 on the four near-region combinations and 571.05 on the four farther extrapolations. Averaged over all eight stress combinations and sample sizes, normalized RMSE was 287.16 for histogram/parameter, 308.94 for histogram/hybrid, 256.27 for histogram-plus-statistics/parameter, and 256.82 for histogram-plus-statistics/hybrid. Results vary sharply by combination; they show that valid constrained outputs alone do not guarantee useful estimates near parameter limits.

## 9. Interpretation and limitations

1. **No accuracy claim is supported.** The observed parameter errors are large, including several scale estimates many orders of magnitude beyond the generating values. The current MLP is not ready for use as an accurate channel parameter estimator.
2. **The initial train/validation/test split is very small at the group level.** Validation and test each contain only one distinct underlying parameter combination. Many records at different sample sizes and realizations do not replace parameter-space coverage.
3. **The grouped cross-validation results are exploratory.** Six synthetic combinations provide only a coarse view of generalization. Fold-specific target scales also differ, so normalized errors are relative to different training distributions across folds.
4. **The boundary range is deliberately limited.** Eight hand-selected normalized combinations are not a systematic parameter-space design. Extreme small \(\alpha\) can create heavy concentration near zero and high variability.
5. **Noise is simplified.** Multiplicative lognormal perturbation is a controlled simulation, not a calibrated sensor or optical-channel measurement model. NLL under noise is not noise-aware.
6. **PDF metrics are approximate and protocol-sensitive.** The finite grid omits a small interval near zero and truncates the tail; cross-method PDF distances require identical metric definitions and integration domains.
7. **Inference time is a forward-pass microbenchmark.** Feature extraction, data transfer, deployment overhead, and alternative estimators are excluded.
8. **There is no real-world validation or EM/MoM comparison.** No measured data or external EM/MoM result files were available. The Stage 8 CSV interface was smoke-tested with four MLP variants only.

## 10. Future work

- Expand synthetic training to a dense, space-filling parameter design; retain genuinely unseen grouped test regions and repeated random seeds.
- Improve conditioning of the constrained outputs. Consider predicting transformed parameters (for example, logits for \(w,q\), log-\(\alpha\), and a carefully scaled latent) and evaluate loss weighting that does not permit one derived scale to dominate.
- Train with a broader range of sample sizes and explicitly condition on sample size if histogram uncertainty varies materially with \(n\).
- Compare histogram-only, histogram-plus-statistics, and alternative fixed representations under nested group validation.
- Revisit the PDF loss with an explicitly justified quadrature/range and tune \(\gamma\) only inside training/validation folds.
- Calibrate noise models from sensor data and use likelihoods that account for the measurement process.
- Add independent experimental seeds and uncertainty intervals over parameter combinations, not only realizations at one combination.
- Import the EM and MoM teams' standardized CSVs and compare methods on identical sample sets, noise conditions, metric definitions, and timing protocols.
- Validate on real UWOC measurements before making deployment or channel-model claims.

## 11. Reproducibility and project artifacts

Python 3.13.7, NumPy 2.3.2, SciPy 1.17.1, Matplotlib 3.10.5, and PyTorch 2.15.0+cpu were used in the recorded environment. Seeds and configurations are included in the generated metadata, manifests, and checkpoint JSON files.

To regenerate the complete synthetic MLP pipeline and reports:

```powershell
python generate_dataset.py --output-dir data --realizations 5 --seed 20261206
python preprocess.py --dataset-dir data --output-dir data --seed 20261206
python train_mlp.py --data data/eg_features.npz --output-dir models --seed 20261206
python evaluate_mlp.py --dataset-dir data --model-dir models --output-dir results/stage5 --seed 20261206 --repeats 10
python stage6_robustness.py --dataset-dir data --model-dir models --output-dir results/stage6 --seed 20261206
python stage7_visualizations.py --dataset-dir data --model-dir models --stage5-dir results/stage5 --stage6-dir results/stage6 --output-dir results/stage7
python export_mlp_results.py --source results/stage5/mlp_test_results.csv --output integration/mlp_predictions.csv
```

Key implementation files are `eg_model.py`, `generate_dataset.py`, `preprocess.py`, `mlp_model.py`, `train_mlp.py`, `evaluate_mlp.py`, `stage6_robustness.py`, `stage7_visualizations.py`, `export_mlp_results.py`, and `compare_estimators.py`. Stage-specific results and plots are under `data/`, `models/`, `results/stage5/`, `results/stage6/`, and `results/stage7/`. The Stage 8 schema and comparator are documented in `integration/README.md`.

## 12. Conclusion

The constrained MLP pipeline is implemented and reproducible, but the experiment found major parameter-estimation failures, especially for derived scale parameters and extrapolation near the tested limits. The current evidence favors continued methodological development and broader synthetic design before any comparison or channel-estimation claim. The next scientifically meaningful step is to diagnose parameterization and training coverage without reusing held-out test combinations, then evaluate the revised method on fresh grouped test data and, eventually, real measurements.
