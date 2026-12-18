# Task 3 — Data Preprocessing Report

**Dataset:** Synthetic customer practice data, not real-world customer data.

## Problems identified
Missing numeric and categorical values; duplicate rows; inconsistent category labels; implausible age; unusually high income; negative monthly spending.

## Cleaning
Removed exact duplicates; standardized text categories; treated invalid values as missing; imputed numeric columns with median and categorical columns with mode.

## Feature selection
Features: Age, Annual_Income, Tenure_Months, Plan, City, Monthly_Spend. Target: Churn.

## Preprocessing and reasons
One-hot encoding converts categories to numeric columns. StandardScaler standardizes numeric scales. Stratified 80/20 split preserves target proportions. Pipelines are fitted on training data only to reduce data leakage.

## Generated outputs
cleaned_customer_data.csv, ml_ready_train.csv, ml_ready_test.csv (generated when the notebook is run).
