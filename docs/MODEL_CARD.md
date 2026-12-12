# Model Card — Loan Approval Prediction

Following Mitchell et al. (2019), *Model Cards for Model Reporting*.

## Model details
- **Developer:** Jobanpreet Gill ([@JOBANPREET20](https://github.com/JOBANPREET20)), 2026.
- **Model:** calibrated LightGBM, selected from 8 candidates by 5-fold x 3 repeats cross-validated ROC AUC.
- **Hyper-parameters:** tuned with Optuna (30 trials); see `reports/best_params.json`.
- **Output:** calibrated probability of Approved and a binary decision at threshold 0.450.
- **License:** Apache 2.0.

## Intended use
- **Primary use:** education, research and demonstration of a rigorous ML workflow in consumer credit decisioning.
- **Out of scope:** real-world financial, lending or pricing decisions; use on populations unlike the training data.

## Factors
- Training population: home-loan applicants of a single Indian housing-finance company.
- Performance has not been audited across demographic subgroups; subgroup sample sizes are small.

## Metrics
ROC AUC (discrimination), PR AUC (positive-class focus), Brier score and ECE (calibration), sensitivity, specificity, PPV, NPV, F1 and MCC at the chosen threshold. Uncertainty is quantified with 95% bootstrap confidence intervals.

## Training and evaluation data
- Analytics Vidhya Loan Prediction (Dream Housing Finance) — n = 614; 491 training / 123 held-out test rows (stratified, seed 42).
- See [DATASHEET.md](DATASHEET.md).

## Quantitative analysis (held-out test set)
| Metric | Value |
|---|---|
| ROC AUC | 0.785 (95% CI 0.674–0.883) |
| PR AUC | 0.855 (95% CI 0.759–0.933) |
| Brier score | 0.136 (95% CI 0.096–0.179) |
| ECE | 0.134 (95% CI 0.097–0.199) |
| Accuracy | 0.854 (95% CI 0.789–0.919) |
| Balanced accuracy | 0.778 (95% CI 0.694–0.864) |
| Sensitivity | 0.976 (95% CI 0.939–1.000) |
| Specificity | 0.579 (95% CI 0.414–0.744) |
| PPV (precision) | 0.838 (95% CI 0.762–0.909) |
| NPV | 0.917 (95% CI 0.783–1.000) |
| F1 | 0.902 (95% CI 0.854–0.945) |
| MCC | 0.648 (95% CI 0.497–0.789) |

## Ethical considerations
- Small dataset (614 applications) from a single lender; historical approvals may encode the lender's past biases.
- Gender and marital status are included because they are in the public dataset; using them in real credit decisions may be unlawful in many jurisdictions.
- Credit history dominates the signal, so the model adds limited value beyond that single rule.

## Caveats and recommendations
- Internal validation only; validate externally before any real-world use.
- Re-check calibration and the decision threshold when applying to a new population.
- SHAP values explain model behaviour, not causal mechanisms.
