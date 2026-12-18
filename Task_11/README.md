# Task 11 — Feature Engineering, Model Selection, Tuning and Prediction UI

## Objective
Build a more complete machine-learning workflow that includes feature engineering, feature selection, cross-validation, hyperparameter tuning, overfitting checks and a simple user interface.

## Dataset
`customer_churn_task11.csv` contains 1,200 synthetic customer records. It is generated for this internship project and is not real customer data. The report and app disclose this limitation.

## What the project does
- Creates engineered features: tenure in years, number of subscribed services, charge per service and support-ticket rate.
- Handles missing values and scales numeric columns; one-hot encodes categorical columns.
- Uses `SelectKBest` feature selection within a scikit-learn pipeline.
- Runs 5-fold stratified cross-validation and `RandomizedSearchCV` (8 parameter trials) to tune a Random Forest.
- Compares the tuned Random Forest with a Logistic Regression baseline.
- Evaluates on a held-out test set, reports accuracy, precision, recall, F1 and ROC-AUC.
- Checks the train/test F1 gap as one indicator of possible overfitting.
- Provides a Streamlit form to try predictions.

All learned preprocessing, feature selection and model fitting occur inside each CV pipeline fold to reduce data leakage.

## Run in VS Code

### 1. Install packages
Open the extracted folder in VS Code, then run in the terminal:

```bash
python -m pip install -r requirements.txt
```

### 2. Train and tune the model

```bash
python train_and_tune.py
```

This creates the trained pipeline, cross-validation results, feature-selection table, predictions, metrics JSON and plots.

### 3. Launch the prediction app

```bash
python -m streamlit run app.py
```

Open the local address Streamlit prints in the terminal (usually `http://localhost:8501`).

### 4. Notebook alternative
Open `Task11_Feature_Engineering_Tuning.ipynb`, select your Python kernel and choose **Run All**. The notebook calls the same training script.

## Submission checklist
- [ ] Notebook and Python scripts
- [ ] Dataset and README
- [ ] Engineered feature and feature-selection results
- [ ] Cross-validation and hyperparameter-search results
- [ ] Evaluation metrics, confusion matrix and ROC curve
- [ ] Screenshot of the running Streamlit interface and a sample prediction
- [ ] Screenshot of notebook/script execution

## Important limitation
The dataset is synthetic. Strong scores do not establish real-world performance. Describe the project as a workflow demonstration, not a deployed production churn model.
