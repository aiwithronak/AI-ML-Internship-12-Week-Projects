# Week 4 — Supervised Machine Learning: Customer Churn Prediction

## Project choice
**Classification: Customer Churn Prediction**, one of the classification project options in the Week 4 internship task.

## What is included
- `Task4_Customer_Churn_Prediction.ipynb` — complete Jupyter notebook
- `customer_churn_data.csv` — dataset used by the project
- `train_model.py` — standalone script to train/evaluate/save the model
- `customer_churn_model.joblib` — trained scikit-learn Pipeline
- `test_set_predictions.csv` — actual vs predicted labels and churn probabilities for the held-out test set
- `evaluation_results.json` — test-set metrics
- `confusion_matrix.png` — evaluation visualization

## Important dataset disclosure
The included customer dataset is **synthetic practice data generated for this assignment**, not a real company's customer records and not an externally sourced public dataset. The model results are demonstration results only. If your evaluator explicitly requires a real-world dataset, replace this CSV with a properly sourced public churn dataset and rerun the notebook/script.

## Run in VS Code
1. Extract the ZIP file.
2. Open the extracted folder in VS Code.
3. Open Terminal → New Terminal.
4. Install dependencies:

```bash
python -m pip install pandas numpy matplotlib scikit-learn joblib jupyter
```

5. Run either:
   - Open `Task4_Customer_Churn_Prediction.ipynb`, select a Python 3 kernel, and choose **Run All**; or
   - Run `python train_model.py` (Windows alternative: `py train_model.py`).

The script regenerates the model, predictions, evaluation JSON, and confusion-matrix image.

## Model workflow
1. Load and inspect the labelled dataset.
2. Separate input features (`X`) and target (`y = Churn`).
3. Split into 80% training and 20% testing data using stratification.
4. Impute and scale numeric features; impute and one-hot encode categorical features.
5. Train Logistic Regression.
6. Predict churn labels/probabilities on held-out test data.
7. Evaluate with accuracy, classification report, and confusion matrix.
8. Save the trained model and prediction results.

## Submission checklist
- [x] Jupyter Notebook
- [x] Dataset
- [x] Trained model
- [x] Predictions
- [x] README
- [ ] Run the notebook yourself and capture genuine screenshots of the executed notebook, metrics, confusion matrix, and sample predictions.

Do not submit screenshots that you have not personally captured from your own run.
