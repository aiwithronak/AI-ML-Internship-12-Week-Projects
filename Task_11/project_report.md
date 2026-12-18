# Project Report — Feature Engineering and Hyperparameter Tuning

## Problem
Predict a binary customer churn label using a structured dataset, while demonstrating a disciplined ML workflow.

## Dataset
The project uses 1,200 synthetic customer records with numeric and categorical variables. Missing values are intentionally included in selected input columns to demonstrate pipeline imputation.

## Feature engineering
Four features are added without accessing the target: tenure in years, service count, monthly charges per service, and support tickets per tenure year.

## Feature preprocessing and selection
A scikit-learn `ColumnTransformer` imputes and scales numeric variables and imputes/one-hot-encodes categorical variables. `SelectKBest` performs supervised feature selection. Both are inside the model pipeline, so they are refit independently within each CV fold and do not learn from the held-out test set.

## Cross-validation and tuning
`RandomizedSearchCV` evaluates Random Forest parameter combinations using stratified 5-fold cross-validation on the training partition. The search optimizes F1-score. A Logistic Regression pipeline provides a baseline comparison.

## Overfitting prevention and evaluation
A separate stratified 20% test partition is kept untouched during model selection. The report compares training F1, best mean CV F1 and held-out test F1. The train/test F1 gap is a diagnostic, not proof by itself. Test accuracy, precision, recall, F1 and ROC-AUC are reported, along with a confusion matrix and ROC curve.

## User interface
The Streamlit app accepts customer attributes and displays the model's predicted class and estimated probability. It is intended only as a demonstration.

## Limitations
The data is synthetic and may encode simplified relationships. The model and UI are not suitable for real customer retention decisions without representative real data, monitoring, fairness assessment and validation.
