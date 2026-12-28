# Datasheet — Analytics Vidhya Loan Prediction (Dream Housing Finance)

Following Gebru et al. (2021), *Datasheets for Datasets*. Facts are from the public source; this repository did not collect any data.

## Motivation
- **Purpose:** public benchmark for consumer credit decisioning.
- **Source:** [https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset).

## Composition
- **Instances:** 614 rows; each row is one record.
- **Target:** `Loan_Status` — 68.7% positive (Approved).
- **Population:** home-loan applicants of a single Indian housing-finance company.
- **Missing data:** 2.2% of feature cells overall.

| Column | Description | Type | Missing |
|---|---|---|---|
| `Gender` | Gender | categorical | 2.1% |
| `Married` | Married | categorical | 0.5% |
| `Dependents` | Dependents | categorical | 2.4% |
| `Education` | Education | categorical | 0.0% |
| `Self_Employed` | Self Employed | categorical | 5.2% |
| `ApplicantIncome` | Applicant Monthly Income | numeric | 0.0% |
| `CoapplicantIncome` | Co-applicant Monthly Income | numeric | 0.0% |
| `LoanAmount` | Loan Amount (in thousands) | numeric | 3.6% |
| `Loan_Amount_Term` | Loan Term (months) | numeric | 2.3% |
| `Credit_History` | Credit History Meets Guidelines | numeric | 8.1% |
| `Property_Area` | Property Area | categorical | 0.0% |

## Collection process
See the original source and citation. Collection protocol, consent and sampling are as documented by the dataset authors.

## Preprocessing in this repository
- Target mapped to 0/1 (`{'Y': 1, 'N': 0}`); rows with missing target and exact duplicate records dropped (so duplicates cannot straddle train/test or CV folds).
- Imputation, scaling and encoding happen inside the model pipeline (see `src/features.py`); the raw CSV in `dataset/` is unchanged.

## Uses and known limitations
- Small dataset (614 applications) from a single lender; historical approvals may encode the lender's past biases.
- Gender and marital status are included because they are in the public dataset; using them in real credit decisions may be unlawful in many jurisdictions.
- Credit history dominates the signal, so the model adds limited value beyond that single rule.

## Distribution and maintenance
Redistributed here for reproducibility under the source's terms. Please cite the original authors:

```bibtex
@misc{av_loan_prediction,
  author = {{Analytics Vidhya}},
  title = {Loan Prediction Practice Problem (Dream Housing Finance)},
  year = {2016},
  url = {https://datahack.analyticsvidhya.com/contest/practice-problem-loan-prediction-iii/}
}
```
