# SSL-Mamba-LNN | Final experimental findings

Selected model: ssl_survival_weighted (retained; no operational approval).

## 30-day forecast ranking

| Cohort | AP | AUROC | Prevalence | AP lift | Positive groups | AP 95% interval |
|---|---:|---:|---:|---:|---:|---|
| Model validation | 0.0510425 | 0.735997 | 0.00403684 | 12.6442 | 20 | Not reported in this table |
| Internal test (primary) | 0.0375193 | 0.662581 | 0.00417595 | 8.98461 | 17 | 0.00817561–0.107366 |
| External r6.2 (secondary) | 2.16888e-05 | 0.247753 | 3.54456e-05 | 0.611889 | 2 | Suppressed |

## Interpretation

The framework provides above-prevalence 30-day ranking on the internal test, but it does not transfer reliably to r6.2. Its external AP30 is below prevalence and its AUROC below 0.5.
No superiority claim is supported: the tuned XGBoost had higher development AP30, while the selected model was retained under the original development protocol. The auxiliary detection endpoint is not the forecasting endpoint.
Phase 18 follow-ups and Phases 21–24 did not justify replacement. Feature harmonisation did not improve worst-release AP30. The original results remain frozen.

## Limitations

- Primary endpoint: raw cumulative 30-day risk average precision on pooled internal eligible employee-cutoffs; unknown horizon labels excluded. No IPCW or time-dependent concordance claim.
- External ranking is weak, uses one release and only two supported positive identities. Three of five annotated scenarios remain unresolved; hypothetical inclusion cannot validate performance.
- Both development releases contributed training examples; validation differences do not establish unseen-release generalisation.
- Repeated development selection and post-test exploration limit inference. Phase 21–24 candidates were not promoted.
- Baselines and ablations are development-only; no independent head-to-head comparison. Tuning budgets differ. Fusion ablations do not isolate the final BCE configuration.
- The selected model uses weighted survival and auxiliary binary cross entropy; focal losses were evaluated but not selected.
- Calibration is distinct from ranking and operating-point feasibility. None of 18 settings qualified. No approved operational thresholds, confusion matrix, F1, or three-state alert policy.
- CERT is a synthetic benchmark with proxy labels; performance must not be interpreted as real-world effectiveness or employee-level intent.
- This audit checks selected registered artifacts and aggregate-result consistency only. It does not rerun training, rederive individual test labels, or independently reproduce predictions.

## Next research work

- Independently adjudicate unresolved scenario onsets with reviewers blinded to scores.
- Obtain a genuinely fresh release/cohort; pre-register inclusion, temporal split, uncertainty and primary endpoint before scoring.
- Evaluate baselines under matched training budgets and independent data; develop calibration and alert operating points on separate development roles.
- Preserve original code, environment pins, registered input hashes and checkpoints; exclude raw data, identities and private artifacts from public Git exports.
