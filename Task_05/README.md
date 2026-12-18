# Week 5 — Classification Model Comparison

## Assignment
Train multiple classification algorithms on the same dataset and compare performance using accuracy, precision, recall, F1-score, and confusion matrices.

## Models implemented
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors

## Files
- `Task5_Classification_Model_Comparison.ipynb` — Jupyter notebook
- `customer_churn_data.csv` — same customer churn dataset used in Task 4
- `compare_models.py` — standalone training/evaluation script
- `model_comparison.csv` — metric comparison table
- `detailed_evaluation.json` — per-model classification reports and confusion matrices
- `performance_analysis.txt` — short written interpretation
- `model_comparison.png` — metric comparison chart
- `confusion_matrices.png` — confusion matrices for all four models
- `*.joblib` — trained model pipelines

## Dataset disclosure
The included customer churn dataset is **synthetic practice data**, not a real company's customer records or an externally sourced public dataset. The results are for demonstrating model comparison only. If the evaluator requires a real-world dataset, replace the CSV with a properly sourced public churn dataset and rerun the notebook/script.

## Run in VS Code
Install dependencies:

```bash
python -m pip install pandas numpy matplotlib scikit-learn joblib jupyter
```

Open the notebook, select Python 3, and choose **Run All**. Or run:

```bash
python compare_models.py
```

## Evaluation
All models use the same stratified 80/20 train-test split. Preprocessing is placed inside each model pipeline to avoid fitting transformations on the test data. The comparison includes accuracy, precision, recall, F1-score, and confusion matrices.

## Submission checklist
- [x] Jupyter Notebook
- [x] Model comparison table
- [x] Evaluation results
- [x] Performance analysis
- [ ] Run the notebook yourself and capture genuine screenshots of the metric table, comparison chart, and confusion matrices.
