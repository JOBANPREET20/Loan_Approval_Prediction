# 🏦 Loan Approval Prediction

Predict whether a home loan application is likely to be approved from applicant details. Built with **Streamlit** and **scikit-learn**.

## Features

- Interactive prediction form with sensible default values
- Prediction with probability score
- Insights page: model metrics, feature importance, target distribution, correlation heatmap and dataset explorer
- Single scikit-learn `Pipeline` (imputation, scaling, one-hot encoding and model) saved as one pickle file

## Project Structure

```
Loan_Approval_Prediction/
│
├── app.py                 # Streamlit web application
├── train_model.py         # Trains the model and saves it to saved_models/
├── requirements.txt       # Python dependencies
├── dataset/
│   └── loan_data.csv       # Dataset
├── saved_models/
│   ├── model.pkl          # Trained pipeline
│   └── metrics.json       # Test metrics and feature importance
└── README.md
```

## Setup and Installation

1. **Clone the repository**
   ```
   git clone https://github.com/JOBANPREET20/Loan_Approval_Prediction.git
   cd Loan_Approval_Prediction
   ```

2. **Create and activate a virtual environment**
   ```
   python -m venv .venv
   .\.venv\Scripts\activate     # Windows
   source .venv/bin/activate    # Linux/Mac
   ```

3. **Install required packages**
   ```
   pip install -r requirements.txt
   ```

4. **(Optional) Retrain the model**
   ```
   python train_model.py
   ```

5. **Run the application**
   ```
   streamlit run app.py
   ```

## Inputs

- Gender
- Married
- Dependents
- Education
- Self Employed
- Applicant Monthly Income
- Co-applicant Monthly Income
- Loan Amount (in thousands)
- Loan Term (months)
- Credit History Meets Guidelines
- Property Area

## Model

- **Task:** Binary classification of `Loan_Status`
- **Algorithm:** Random Forest Classifier
- **Train/test split:** 80/20 (491 / 123 rows)
- **Most important features:** Credit History Meets Guidelines, Property Area, Co-applicant Monthly Income, Gender, Education

| Metric | Test score |
|---|---|
| Accuracy | 0.8537 |
| Precision | 0.8317 |
| Recall | 0.9882 |
| F1 Score | 0.9032 |
| ROC AUC | 0.8065 |

## Dataset

[Analytics Vidhya Loan Prediction (Dream Housing Finance)](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) — 614 rows, 13 columns.

## Disclaimer

This project is for educational purposes only and must not be used as financial advice.

## Acknowledgements

- Dataset: Analytics Vidhya Loan Prediction (Dream Housing Finance)
- Streamlit for the interactive web interface
- Scikit-learn for machine learning models
