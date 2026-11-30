# Can a label-free XGBoost be made the best? · English v8

Version: EN v8 (2026-11-30). Chinese version: [KNOB_XGB_REPORT_CN_v8.md](KNOB_XGB_REPORT_CN_v8.md). Earlier: [EN v7](KNOB_XGB_REPORT_EN_v7.md) compared the supervised combined XGBoost with the label-free methods of [Financial_unsuperviesdAD](https://github.com/SansaZheng/Financial_unsuperviesdAD). That comparison was not like for like. This version removes the labels from our side and tries to make XGBoost the best label-free method under that repository's protocol.

## Conclusion

**No. None of the label-free XGBoost designs tried here is the best method on any of the 11 tasks in a way that holds up, and most are far behind the best recorded label-free method.** What makes XGBoost strong on these tasks is the labels; without them it loses its advantage.

- **The main design, fixed before any test result (XGBoost density estimate), is behind the best recorded method on all 11 tasks.**
- **Three further designs, added after seeing those results, did not change the picture.** The best single case is SD-FMM stock with a flat reference: 0.654 ± 0.009 against Isolation Forest 0.639 ± 0.033, on six test sequences and inside the seed spread.
- **The simple histogram score with no XGBoost in it is as good as or better than the XGBoost scores on 7 of 11 tasks.** XGBoost added nothing reliable to it.
- **A fallback for the supervised model on S-FFSD does not work either.** Choosing between the supervised model and a label-free score on validation never switches, because on S-FFSD the supervised model looks better on validation (0.401 against 0.189) and is worse on test (0.290 against 0.535).
- **Where this leaves the method**: with labels, clearly ahead on 9 of 11 tasks (v7). Without labels, not competitive. The useful middle ground is few labels: 10 labelled anomalies already beat the best label-free result on 7 of 11 tasks (v7).

## Protocol

Copied from that repository so the numbers are comparable with its tables: at most 8,192 unlabelled training rows sampled with the same rule, its robust scaling fitted on those rows, the full test part, seeds 42 / 43 / 44, test AP on rows with a known label. No label is read before the final metric and nothing is chosen on labels.

## The designs

A "field" is one continuous column or one block of 0/1 columns of the same category.

| Score | What it is | When it was fixed |
|---|---|---|
| marginal | Sum over fields of −log histogram density. No XGBoost; a reference, close to HBOS | before results |
| density (main) | marginal + XGBoost margin of "real row vs row whose fields are shuffled independently". Together an estimate of −log p(x) | before results |
| residual | Each column predicted from the others by XGBoost; standardised squared errors weighted by out-of-fold R² | before results |
| uniform | XGBoost margin of "real row vs row drawn uniformly over the training range" | after the first results |
| corrupt | XGBoost margin of "real row vs real row with one to three fields replaced by a flat draw" | after the first results |

## Results: test AP

Mean ± sample standard deviation over three seeds. "Best recorded" is the best label-free method in that repository's tables; the last column is the supervised combined XGBoost of v7 for scale.

| Task | Best recorded | marginal | density (main) | uniform | corrupt | residual | Supervised (v7) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ULB | 0.301 | 0.098 ± 0.003 | 0.164 ± 0.015 | 0.116 ± 0.025 | 0.058 ± 0.015 | 0.042 ± 0.011 | 0.796 |
| BankSim | 0.409 | 0.411 ± 0.014 | 0.308 ± 0.020 | 0.199 ± 0.052 | 0.204 ± 0.025 | 0.181 ± 0.040 | 0.876 |
| S-FFSD transactions | 0.561 | 0.535 ± 0.003 | 0.394 ± 0.002 | 0.458 ± 0.067 | 0.442 ± 0.066 | 0.343 ± 0.017 | 0.290 |
| Sapienza 5S | 0.762 | 0.553 ± 0.139 | 0.537 ± 0.149 | 0.055 ± 0.001 | 0.010 ± 0.006 | 0.075 ± 0.066 | 0.928 |
| Sapienza 15S | 0.826 | 0.324 ± 0.033 | 0.305 ± 0.030 | 0.050 ± 0.010 | 0.007 ± 0.003 | 0.052 ± 0.006 | 0.964 |
| Sapienza 25S | 0.840 | 0.430 ± 0.215 | 0.415 ± 0.219 | 0.077 ± 0.050 | 0.025 ± 0.034 | 0.138 ± 0.182 | 0.967 |
| SD-FMM stock | 0.639 | 0.589 ± 0.000 | 0.602 ± 0.002 | 0.654 ± 0.009 | 0.521 ± 0.020 | 0.356 ± 0.019 | 0.713 |
| SD-FMM crypto | 0.337 | 0.025 ± 0.002 | 0.025 ± 0.003 | 0.016 ± 0.001 | 0.016 ± 0.001 | 0.020 ± 0.002 | 0.662 |
| SD-FMM synthetic | 0.771 | 0.540 ± 0.012 | 0.511 ± 0.024 | 0.285 ± 0.030 | 0.227 ± 0.025 | 0.312 ± 0.006 | 0.908 |
| BankSim accounts | 0.613 | 0.319 ± 0.000 | 0.206 ± 0.003 | 0.196 ± 0.008 | 0.152 ± 0.009 | 0.341 ± 0.008 | 0.805 |
| S-FFSD accounts | 0.904 | 0.849 ± 0.000 | 0.845 ± 0.003 | 0.841 ± 0.025 | 0.876 ± 0.005 | 0.840 ± 0.006 | 0.913 |

## Why the XGBoost scores fail

- **A classifier only does the work needed to separate real from reference rows.** Against shuffled or flat reference rows it can separate with a few easy fields (for example the time-of-day columns on Sapienza, which lie on a circle that reference rows miss). It then has no reason to model the other fields, where the anomalies are.
- **Real anomalies here are extreme in several fields at once.** Independently shuffled rows almost never are, so the classifier learns that jointly extreme rows are real. The dependence margin alone ranks Sapienza anomalies below chance (AP 0.0002–0.0003 against an anomaly share of 0.0004–0.0006).
- **Making the reference harder (corrupt) did not help.** It is the best of the five scores on one task only, S-FFSD accounts (0.876), and still below Audit-HCL there (0.904).
- **Variance is high.** On Sapienza the histogram score ranges from 0.25 to 0.71 across seeds, because 8,192 sampled rows hold very few extreme rows.

## Fallback for the supervised model

For each task, the supervised combined model and the label-free histogram score, compared on validation AP. The fallback would switch when the label-free score is higher on validation; it never is.

| Task | Supervised, validation | Label-free, validation | Supervised, test | Label-free, test |
|---|---:|---:|---:|---:|
| ULB | 0.827 | 0.427 | 0.796 | 0.098 |
| BankSim | 0.879 | 0.416 | 0.876 | 0.411 |
| S-FFSD transactions | 0.401 | 0.189 | 0.290 | 0.535 |
| Sapienza 5S | 0.914 | 0.486 | 0.928 | 0.553 |
| Sapienza 15S | 0.966 | 0.375 | 0.964 | 0.324 |
| Sapienza 25S | 0.973 | 0.411 | 0.967 | 0.430 |
| SD-FMM stock | 0.522 | 0.468 | 0.713 | 0.589 |
| SD-FMM crypto | 0.839 | 0.021 | 0.662 | 0.025 |
| SD-FMM synthetic | 0.900 | 0.445 | 0.908 | 0.540 |
| BankSim accounts | 0.796 | 0.319 | 0.805 | 0.319 |
| S-FFSD accounts | 0.594 | 0.556 | 0.913 | 0.849 |

On S-FFSD transactions the order reverses between validation and test, so no rule based on validation can catch it. The anomaly share of known-label rows is 12 % in training, 12 % in validation and 39 % in test.

## Limits

- Four XGBoost designs were tried, not every possible one. Tree-based density estimators with a different construction (for example isolation-style trees) are outside what XGBoost fits and were not tried.
- uniform and corrupt were added after seeing test results, so the single case where one of them edges ahead (SD-FMM stock) is not evidence.
- The recorded numbers come from that repository's tables and were not re-run.

## Reproduce

```bash
python -m baselines.unsup_xgb --tabular CACHE --graphs GRAPHS        # CACHE, GRAPHS as in v7
python -m baselines.fallback_xgb --tabular CACHE --graphs GRAPHS
```

Results: [`results/unsup_xgb/`](../results/unsup_xgb/).
