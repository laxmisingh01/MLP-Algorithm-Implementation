# Bubble-channel EG fitting: MLP vs EM

## Scope and data provenance

The ten input CSVs each contain 100,000 normalized intensity samples. Their accompanying generation manifest describes them as synthetic bubble-obstruction Monte Carlo data calibrated to the paper's measured scintillation indices; it explicitly says they are not the paper's raw measurements. The MLP training set was generated independently from the unit-mean Exponential-Gamma family, so none of these ten evaluation files was used for training or model selection.

## Method

Both methods estimate the same normalized Exponential-Gamma mixture: f(I)=w Exp(I;lambda)+(1-w) Gamma(I;alpha,beta), with q=w*lambda and beta=(1-q)/((1-w)*alpha) enforcing mean one. EM maximizes the sample likelihood using multiple starts. The MLP maps a fixed 400-bin histogram to latent logits for w and q and log(alpha); beta and lambda are derived from the mean-one constraint. Its synthetic training prior reflects the paper's near-zero-weight/high-shape and strong-bubble/moderate-shape regimes.

For each file, the MSE and R-squared compare the empirical density histogram with the model's probability averaged over each bin. Both methods use the same 100 bins and same support within that file. MSE is lower-is-better; R-squared is higher-is-better. These values are protocol-specific: the paper does not provide its original bin edges/raw samples, so its tabulated MSE values should not be compared numerically as if computed on identical bins.

## Overall comparison

- Conditions with lower MSE for MLP: 0 of 10
- Conditions where MLP R-squared is at least EM: 0 of 10
- Mean MSE: EM 0.0129409; MLP 1.50845
- Mean R-squared: EM 0.984806; MLP 0.372634
- Mean inference time: EM 1404.439 ms; MLP 1.269 ms (timing excludes CSV reading and histogram extraction for MLP).

## Per-condition estimates and fit metrics

See `condition_results.csv` for all four parameters, MSE, R-squared, and runtime per condition. `eg_fit_overlay.png` and `metric_comparison.png` visualize the comparison.

## Interpretation limits

The EG family is being fitted to synthetic bubble-channel traces; if those traces do not follow an EG mixture, neither method can remove that model mismatch. EM is a likelihood optimizer, whereas the reported MSE/R-squared score density-histogram agreement; therefore an MLP can have a smaller histogram MSE without being a better maximum-likelihood estimator. MLP estimates are point predictions from synthetic EG training, not an experimental validation or proof of better generalization to raw UWOC measurements.
