# Stage 7 results note

The figures and tables summarize synthetic simulations. Stage 5 test data contains five realizations at each sample size for a single unseen parameter combination; results are exploratory and are not real-world UWOC validation.

Clean held-out metrics averaged over 25 records per model:

| Feature/loss | Normalized MAE | Normalized RMSE | KS distance | NLL per sample | w MAE | lambda MAE | alpha MAE | beta MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Histogram · parameter | 123.707 | 244.781 | 0.351 | 1.544 | 0.265 | 2.254 | 1.547 | 401.448 |
| Histogram · hybrid | 134.372 | 266.057 | 0.350 | 1.562 | 0.274 | 2.292 | 1.547 | 436.463 |
| Histogram + stats · parameter | 152.188 | 302.293 | 0.434 | 1.946 | 0.181 | 219.462 | 1.609 | 110.530 |
| Histogram + stats · hybrid | 153.040 | 303.983 | 0.434 | 1.946 | 0.181 | 220.839 | 1.609 | 110.894 |

Large parameter errors, especially beta, remain visible in the held-out plots. Error bars summarize only five independent realizations per sample-size/noise condition. Log-scale error plots cap the lower error whisker at a positive value because the plotted metric cannot be negative.
