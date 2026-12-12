# 🏦 Loan Approval Prediction: a reproducible machine-learning study

[![CI](https://github.com/JOBANPREET20/Loan_Approval_Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/JOBANPREET20/Loan_Approval_Prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-orange)
![License](https://img.shields.io/badge/license-Apache%202.0-green)

> **Abstract.** Predict whether a home loan application is likely to be approved from applicant details. We study binary classification of **Approved** vs **Rejected** (prevalence 68.7%) on the public *Analytics Vidhya Loan Prediction (Dream Housing Finance)* dataset
> (n = 614, 11 features). 8 model families — from a dummy baseline and
> logistic regression to gradient-boosted trees (XGBoost, LightGBM, CatBoost)
> and a stacking ensemble — were tuned with Bayesian optimisation (Optuna TPE) and compared with
> 5-fold x 3 repeats cross-validation. The best model by mean CV ROC AUC, **LightGBM**, achieved a held-out
> ROC AUC of **0.785 (95% CI 0.674–0.883)**, PR AUC 0.855 (95% CI 0.759–0.933), sensitivity 0.976 and specificity 0.579 at a decision threshold of 0.45. All results are reported with 95% bootstrap confidence intervals, and predictions are explained
> with SHAP. The most influential features were Credit History Meets Guidelines, Loan Amount (in thousands), Property Area, Applicant Monthly Income and Co-applicant Monthly Income.

<p align="center"><img src="reports/figures/cv_model_comparison.png" width="80%"></p>

## Contents

1. [Introduction](#1-introduction)
2. [Data](#2-data)
3. [Methods](#3-methods)
4. [Results](#4-results)
5. [Explainability](#5-explainability)
6. [Limitations and ethical considerations](#6-limitations-and-ethical-considerations)
7. [Reproducing this study](#7-reproducing-this-study)
8. [Interactive app](#8-interactive-app)
9. [Citation](#9-citation)
10. [References](#10-references)

## 1. Introduction

Machine-learning models in consumer credit decisioning are often reported with a single accuracy number from a single
train/test split, which hides variance, miscalibration and the gap to simple baselines. This repository applies a
more rigorous protocol, following the TRIPOD reporting guideline (Collins et al., 2015) where applicable:

- every model is compared against a **dummy baseline** and a **linear model**;
- hyper-parameters are tuned **inside** the training data only; the test set is used **once**;
- performance is reported as **mean ± SD over repeated cross-validation** and with **bootstrap confidence intervals**;
- differences between models are tested with the **corrected resampled t-test** (Nadeau & Bengio, 2003);
- the deployed model is **calibrated**, has a principled decision threshold and is **explained with SHAP**;
- a [model card](docs/MODEL_CARD.md) and a [datasheet](docs/DATASHEET.md) document intended use and data provenance.

## 2. Data

| Property | Value |
|---|---|
| Source | [Analytics Vidhya Loan Prediction (Dream Housing Finance)](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) |
| Population | home-loan applicants of a single Indian housing-finance company |
| Rows / features | 614 / 11 (5 numeric, 6 categorical) |
| Target | `Loan_Status` — binary classification of **Approved** vs **Rejected** (prevalence 68.7%) |
| Missing values | 2.2% of feature cells (imputed inside the CV pipeline) |
| Split | stratified 80% train (n = 491) / 20% test (n = 123), seed 42 |

![target distribution](reports/figures/target_distribution.png)

See [`docs/DATASHEET.md`](docs/DATASHEET.md) for collection details and known biases.

## 3. Methods

**Pre-processing.** Median imputation and standardisation for numeric features; most-frequent imputation and
one-hot encoding for categorical features. All steps are fitted inside each CV fold (scikit-learn `Pipeline`) to
avoid information leakage.

**Models.** Dummy baseline, Logistic Regression, SVM (RBF kernel), Random Forest, XGBoost, LightGBM, CatBoost, Stacking Ensemble. The stacking ensemble combines the tuned base learners with a
logistic-regression meta-learner trained on out-of-fold predictions.

**Hyper-parameter optimisation.** Optuna TPE sampler (Akiba et al., 2019), 30 trials per model,
3-fold CV on the training set, objective = ROC AUC.

**Model selection.** 5-fold x 3 repeats stratified cross-validation on the training set; the model with
the best mean ROC AUC is selected and refitted on the full training set.

**Evaluation.**
- Held-out test metrics with 95% percentile bootstrap confidence intervals (1,000 resamples).
- Corrected resampled t-test comparing the selected model with every other model on CV ROC AUC.
- **Calibration.** The selected model's out-of-fold training probabilities are recalibrated with Platt scaling (logistic recalibration), and calibration is reported with the Brier score, expected calibration error (ECE) and reliability diagrams.
- **Decision threshold.** Chosen on out-of-fold training predictions by maximising F1, never on the test set.
- **Caveats.** Hyper-parameters were tuned on the same training data used for repeated CV, so CV scores are
  mildly optimistic and are used only to rank models; the held-out test set gives the unbiased estimate.
  Percentile bootstrap intervals collapse to a single value when a rate is 0% or 100% on the test set
  (e.g. no false positives); such intervals understate uncertainty. The t-test p-values compare the CV winner on
  the same folds that selected it and are not adjusted for selection or multiple comparisons, so treat them as
  descriptive.

**Explainability.** Model-agnostic SHAP values (Lundberg & Lee, 2017) computed in the original feature space for the
complete deployed pipeline, using a background sample of 50 training rows.

All settings live in [`config.yaml`](config.yaml); the full pipeline is in [`src/train.py`](src/train.py).

## 4. Results

Selected model: **LightGBM** (highest mean CV ROC AUC).

### Cross-validation (5-fold x 3 repeats, training set, n=491)

| Model | ROC AUC | PR AUC | Brier score | Balanced accuracy | Sensitivity (recall) | Specificity | F1 score | Fit time (s) |
|---|---|---|---|---|---|---|---|---|
| **LightGBM** | 0.761 ± 0.064 | 0.859 ± 0.048 | 0.160 ± 0.021 | 0.687 ± 0.058 | 0.972 ± 0.020 | 0.401 ± 0.116 | 0.866 ± 0.022 | 0.04 |
| XGBoost | 0.759 ± 0.068 | 0.859 ± 0.049 | 0.164 ± 0.025 | 0.682 ± 0.056 | 0.947 ± 0.033 | 0.418 ± 0.120 | 0.856 ± 0.021 | 0.07 |
| Stacking Ensemble | 0.754 ± 0.063 | 0.857 ± 0.042 | 0.159 ± 0.023 | 0.688 ± 0.056 | 0.976 ± 0.020 | 0.399 ± 0.111 | 0.868 ± 0.022 | 2.95 |
| CatBoost | 0.754 ± 0.057 | 0.858 ± 0.038 | 0.164 ± 0.022 | 0.683 ± 0.058 | 0.953 ± 0.028 | 0.414 ± 0.118 | 0.858 ± 0.023 | 0.17 |
| Random Forest | 0.750 ± 0.068 | 0.856 ± 0.046 | 0.164 ± 0.018 | 0.689 ± 0.056 | 0.982 ± 0.014 | 0.396 ± 0.111 | 0.870 ± 0.022 | 0.20 |
| SVM (RBF kernel) | 0.733 ± 0.055 | 0.813 ± 0.037 | 0.159 ± 0.024 | 0.689 ± 0.056 | 0.982 ± 0.014 | 0.396 ± 0.111 | 0.870 ± 0.022 | 0.02 |
| Logistic Regression | 0.726 ± 0.055 | 0.828 ± 0.041 | 0.162 ± 0.023 | 0.691 ± 0.055 | 0.980 ± 0.015 | 0.401 ± 0.109 | 0.870 ± 0.021 | 0.01 |
| Dummy baseline | 0.500 ± 0.000 | 0.686 ± 0.004 | 0.215 ± 0.002 | 0.500 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.814 ± 0.003 | 0.01 |

### Held-out test set (n=123), 95% bootstrap CI

| Model | ROC AUC | PR AUC | Brier score | Balanced accuracy | Sensitivity (recall) | Specificity | F1 score |
|---|---|---|---|---|---|---|---|
| LightGBM | 0.785 (0.674–0.883) | 0.855 (0.759–0.933) | 0.137 (0.099–0.178) | 0.778 (0.694–0.864) | 0.976 (0.939–1.000) | 0.579 (0.414–0.744) | 0.902 (0.854–0.945) |
| XGBoost | 0.786 (0.665–0.890) | 0.850 (0.752–0.934) | 0.135 (0.097–0.177) | 0.811 (0.729–0.891) | 0.965 (0.921–1.000) | 0.658 (0.500–0.814) | 0.911 (0.864–0.953) |
| Stacking Ensemble | 0.802 (0.690–0.898) | 0.869 (0.774–0.943) | 0.123 (0.087–0.161) | 0.770 (0.684–0.855) | 0.988 (0.963–1.000) | 0.553 (0.378–0.721) | 0.903 (0.854–0.947) |
| CatBoost | 0.790 (0.675–0.892) | 0.863 (0.777–0.938) | 0.133 (0.093–0.176) | 0.773 (0.688–0.856) | 0.941 (0.892–0.988) | 0.605 (0.444–0.763) | 0.889 (0.838–0.934) |
| Random Forest | 0.791 (0.674–0.890) | 0.854 (0.755–0.935) | 0.139 (0.108–0.175) | 0.770 (0.684–0.855) | 0.988 (0.963–1.000) | 0.553 (0.378–0.721) | 0.903 (0.854–0.947) |
| SVM (RBF kernel) | 0.782 (0.675–0.881) | 0.860 (0.770–0.943) | 0.123 (0.085–0.162) | 0.770 (0.684–0.855) | 0.988 (0.963–1.000) | 0.553 (0.378–0.721) | 0.903 (0.854–0.947) |
| Logistic Regression | 0.853 (0.770–0.923) | 0.909 (0.841–0.965) | 0.116 (0.082–0.154) | 0.784 (0.698–0.871) | 0.988 (0.963–1.000) | 0.579 (0.406–0.750) | 0.908 (0.860–0.950) |
| Dummy baseline | 0.500 (0.500–0.500) | 0.691 (0.610–0.772) | 0.214 (0.183–0.244) | 0.500 (0.500–0.500) | 1.000 (1.000–1.000) | 0.000 (0.000–0.000) | 0.817 (0.758–0.872) |
| **Final: calibrated LightGBM @ threshold 0.452** | 0.785 (0.674–0.883) | 0.855 (0.759–0.933) | 0.136 (0.096–0.179) | 0.778 (0.694–0.864) | 0.976 (0.939–1.000) | 0.579 (0.414–0.744) | 0.902 (0.854–0.945) |

### Statistical comparison (corrected resampled t-test on CV ROC AUC)

| Comparison | t | p-value |
|---|---|---|
| LightGBM vs Dummy baseline | 7.24 | <0.0001 |
| LightGBM vs Logistic Regression | 2.09 | 0.0558 |
| LightGBM vs SVM (RBF kernel) | 0.88 | 0.3963 |
| LightGBM vs Random Forest | 1.44 | 0.1726 |
| LightGBM vs XGBoost | 0.21 | 0.8397 |
| LightGBM vs CatBoost | 0.45 | 0.6602 |
| LightGBM vs Stacking Ensemble | 0.82 | 0.4285 |


| | |
|---|---|
| ![roc curves](reports/figures/roc_curves.png) | ![pr curves](reports/figures/pr_curves.png) |
| ![calibration](reports/figures/calibration.png) | ![confusion matrix](reports/figures/confusion_matrix.png) |

Machine-readable results: [`reports/metrics.json`](reports/metrics.json), [`reports/cv_results.csv`](reports/cv_results.csv),
[`reports/test_metrics.csv`](reports/test_metrics.csv), [`reports/best_params.json`](reports/best_params.json).

## 5. Explainability

| Global importance (mean \|SHAP\|) | SHAP summary (beeswarm) |
|---|---|
| ![SHAP importance](reports/figures/shap_importance.png) | ![SHAP summary](reports/figures/shap_summary.png) |

The five most important features were **Credit History Meets Guidelines**, **Loan Amount (in thousands)**, **Property Area**, **Applicant Monthly Income**, **Co-applicant Monthly Income**. SHAP values describe the model's behaviour, not
causal effects. The app shows a per-prediction SHAP waterfall for every input.

## 6. Limitations and ethical considerations

- Small dataset (614 applications) from a single lender; historical approvals may encode the lender's past biases.
- Gender and marital status are included because they are in the public dataset; using them in real credit decisions may be unlawful in many jurisdictions.
- Credit history dominates the signal, so the model adds limited value beyond that single rule.
- Results come from a single public dataset with internal validation only; **external validation** on an independent cohort has not been performed.
- This is a research and educational project and must not be used for real financial decisions.

## 7. Reproducing this study

```bash
git clone https://github.com/JOBANPREET20/Loan_Approval_Prediction.git && cd Loan_Approval_Prediction
python -m venv .venv && source .venv/bin/activate
make install     # pip install -r requirements.txt
make train       # full study: tuning, repeated CV, bootstrap CIs, SHAP (~2 min on 2 CPUs)
make test        # unit, data, model and app tests (pytest)
make app         # streamlit run app.py
```

`python -m src.train --fast --output-dir /tmp/run` runs a quick smoke version (used in CI). Results are
deterministic for a fixed `seed` in `config.yaml`. The study was run with Python 3.10.12,
scikit-learn 1.7.2, XGBoost 3.2.0, LightGBM
4.7.0, CatBoost 1.2.10, Optuna 5.1.0 and
SHAP 0.49.1.

```
Loan_Approval_Prediction/
├── app.py                 # Streamlit app (prediction + SHAP, model comparison, dataset, model card)
├── config.yaml            # experiment configuration (features, models, tuning, evaluation)
├── dataset/               # raw public dataset
├── src/
│   ├── data.py            # loading, target mapping, stratified split
│   ├── features.py        # leakage-safe preprocessing pipeline
│   ├── models.py          # model zoo, search spaces, stacking, Platt calibration
│   ├── tuning.py          # Optuna hyper-parameter search
│   ├── evaluation.py      # metrics, repeated CV, bootstrap CIs, corrected t-test, decision curves
│   ├── explain.py         # SHAP in the raw feature space
│   ├── plots.py           # publication-style figures
│   ├── predict.py         # inference API
│   └── train.py           # end-to-end experiment
├── reports/               # generated tables, metrics and figures
├── saved_models/          # final model bundle (joblib)
├── docs/                  # model card, datasheet, references
├── tests/                 # pytest suite
└── .github/workflows/     # continuous integration
```

## 8. Interactive app

`streamlit run app.py` opens an app with five pages: **Prediction** (with a calibrated
probability and a per-prediction SHAP explanation), **Model Comparison**, **Explainability**,
**Dataset** and **Model Card**.

## 9. Citation

If you use this code, please cite it (see also [`CITATION.cff`](CITATION.cff)) and the original dataset:

```bibtex
@software{gill2026loan,
  author = {Gill, Jobanpreet},
  title = {Loan Approval Prediction: a reproducible machine-learning study},
  year = {2026},
  url = {https://github.com/JOBANPREET20/Loan_Approval_Prediction},
  license = {Apache-2.0}
}

@misc{av_loan_prediction,
  author = {{Analytics Vidhya}},
  title = {Loan Prediction Practice Problem (Dream Housing Finance)},
  year = {2016},
  url = {https://datahack.analyticsvidhya.com/contest/practice-problem-loan-prediction-iii/}
}
```

## 10. References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*.
- Collins, G. S., Reitsma, J. B., Altman, D. G., & Moons, K. G. M. (2015). Transparent reporting of a multivariable prediction model for individual prognosis or diagnosis (TRIPOD). *BMJ*, 350, g7594.
- Gebru, T., et al. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12).
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Mitchell, M., et al. (2019). Model cards for model reporting. *FAT\**.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3).
- Platt, J. (1999). Probabilistic outputs for support vector machines. *Advances in Large Margin Classifiers*.
- Prokhorenkova, L., et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*.
- Vickers, A. J., & Elkin, E. B. (2006). Decision curve analysis. *Medical Decision Making*, 26(6).
- Dataset: see [`docs/references.bib`](docs/references.bib).

## License

Code is released under the [Apache 2.0 License](LICENSE). The dataset is redistributed under its original terms; see the source link above.
