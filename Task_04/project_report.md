# Week 4 Project Report — Customer Churn Prediction

## Objective
Build a first supervised machine-learning model that predicts whether a customer will churn.

## Problem type
Binary classification. Target: `Churn` (1 = churn, 0 = no churn).

## Dataset
600 synthetic customer records with demographic, account, service, and support features. The dataset was generated for practice and is not real customer data.

## Features
Age, tenure, monthly charges, support tickets, contract type, payment method, internet service, and auto-pay status. Customer ID is excluded from training.

## Method
An 80/20 stratified train-test split was used. A scikit-learn Pipeline applies median imputation and standard scaling to numeric columns, most-frequent imputation and one-hot encoding to categorical columns, then trains Logistic Regression.

## Test results
- Test rows: 120
- Accuracy: 0.733
- Confusion matrix (rows = actual, columns = predicted; order: no churn, churn): `[[61, 22], [10, 27]]`

See `evaluation_results.json` for precision, recall, and F1-score details. Results are illustrative because the dataset is synthetic.

## Deliverables
Notebook, dataset, trained model (`customer_churn_model.joblib`), test predictions, README, training script, evaluation JSON, and confusion-matrix image.

## Conclusion
The project demonstrates the basic supervised-learning workflow: labelled data, features and target, train/test split, model training, prediction, evaluation, and saving a trained model. Real-world validity must be checked using a properly sourced real dataset.
