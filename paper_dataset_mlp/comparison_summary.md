# MLP versus EM: measured bubble-channel data

## Data status

The supplied generation manifest identifies the ten 100,000-sample CSVs as synthetic bubble-obstruction Monte Carlo traces calibrated to the paper's scintillation indices. It states that they are not the paper's raw measurements. Results below apply to these supplied synthetic traces.

## Methods compared

- **EM**: the paper's Exponential-Gamma mixture maximum-likelihood estimator, implemented with eight initializations per file.
- **MLP only**: a feedforward network trained on independently generated, normalized EG samples. It predicts the EG parameters from a 400-bin intensity histogram.
- **MLP + direct MSE refinement**: start from the MLP estimate, then optimize its three latent EG parameters to minimize the empirical density-histogram MSE. This is a hybrid neural initialization plus nonlinear least-squares estimator, not a pure MLP forward pass.

## Results

The standalone MLP did not match EM: it had lower MSE in 0 of 10 conditions and reached at least EM's R-squared in 0 of 10.
With MLP initialization followed by direct MSE refinement, the fit was better than EM on both metrics in 10 of 10 conditions. Mean MSE was 0.00998222 versus 0.0129409 for EM (22.9% lower); mean R-squared was 0.987982 versus 0.984806 for EM (difference +0.003176). Mean refinement time was 15.9 ms per file, after histogram extraction.
The refinement optimizes the same binned-PDF MSE used for scoring, so a lower MSE and correspondingly higher R-squared are expected. This establishes a useful MLP initialization for a fit-oriented hybrid; it does not show that standalone MLP inference beats EM or that it maximizes likelihood.

## Metric protocol

For each condition, 100 histogram bins span zero to max(3.5, 1.01 times the observed maximum). Each model density is calculated as probability mass per bin divided by bin width. MSE is the average squared difference between empirical and model bin densities. R-squared is 1 minus residual sum of squares divided by total sum of squares. EM and MLP use identical bins within each condition. The base paper's original bin edges and raw data are unavailable, so its published MSE numbers are not numerically interchangeable with these results.

## Artifacts

- `condition_results.csv`: per-condition standalone MLP and EM parameters and metrics.
- `refinement_results.csv`: refined MLP initialization parameters and fit metrics.
- `three_method_comparison.png`: MSE and R-squared comparison across all ten conditions.
- `eg_fit_overlay.png`: measured histograms with EM and standalone MLP EG PDFs.
- `metric_comparison.png`: standalone MLP versus EM metrics.
- `mlp_checkpoint.pt`: trained MLP weights and normalization constants.
