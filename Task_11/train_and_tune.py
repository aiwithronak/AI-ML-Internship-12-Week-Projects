from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, ConfusionMatrixDisplay, RocCurveDisplay
)
from ml_utils import TARGET, make_tuning_pipeline, make_baseline_pipeline

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "customer_churn_task11.csv")
X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# All learned preprocessing and feature selection stay inside the pipeline.
# RandomizedSearchCV sees only the training partition; the test set is held back.
pipeline = make_tuning_pipeline()
param_distributions = {
    "feature_selection__k": [8, 12, 16, "all"],
    "model__n_estimators": [80, 120, 160, 200],
    "model__max_depth": [None, 5, 8, 12, 16],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", "log2", 0.8]
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=8,
    scoring="f1",
    cv=cv,
    refit=True,
    random_state=42,
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)
search.fit(X_train, y_train)
best_model = search.best_estimator_

# A baseline is included for comparison; tuning remains confined to train data.
baseline = make_baseline_pipeline()
baseline.fit(X_train, y_train)

def calculate_metrics(model, X_part, y_part):
    predictions = model.predict(X_part)
    probabilities = model.predict_proba(X_part)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_part, predictions)),
        "precision": float(precision_score(y_part, predictions, zero_division=0)),
        "recall": float(recall_score(y_part, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_part, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_part, probabilities))
    }, predictions

train_metrics, _ = calculate_metrics(best_model, X_train, y_train)
test_metrics, test_predictions = calculate_metrics(best_model, X_test, y_test)
baseline_metrics, baseline_predictions = calculate_metrics(baseline, X_test, y_test)

best_cv_f1 = float(search.best_score_)
overfit_gap = float(train_metrics["f1_score"] - test_metrics["f1_score"])
results = {
    "best_cross_validation_f1": best_cv_f1,
    "tuned_model_train_metrics": train_metrics,
    "tuned_model_test_metrics": test_metrics,
    "baseline_logistic_regression_test_metrics": baseline_metrics,
    "train_test_f1_gap": overfit_gap,
    "best_parameters": search.best_params_,
    "cross_validation_folds": 5,
    "random_search_iterations": 8,
    "classification_report": classification_report(
        y_test, test_predictions, output_dict=True, zero_division=0
    )
}
(ROOT / "evaluation_results.json").write_text(json.dumps(results, indent=2))
pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(
    ROOT / "cross_validation_results.csv", index=False
)
pd.DataFrame({
    "actual_churn": y_test.to_numpy(),
    "tuned_model_prediction": test_predictions,
    "baseline_prediction": baseline_predictions
}).to_csv(ROOT / "test_predictions.csv", index=False)

# Save selected transformed feature names and scores for the report.
preprocessor = best_model.named_steps["preprocessor"]
selector = best_model.named_steps["feature_selection"]
feature_names = preprocessor.get_feature_names_out()
selected = selector.get_support()
scores = selector.scores_
feature_report = pd.DataFrame({
    "feature": feature_names,
    "f_score": scores,
    "selected": selected
}).sort_values("f_score", ascending=False)
feature_report.to_csv(ROOT / "feature_selection_results.csv", index=False)

joblib.dump(best_model, ROOT / "best_churn_pipeline.joblib")
joblib.dump(baseline, ROOT / "baseline_logistic_pipeline.joblib")

ConfusionMatrixDisplay.from_predictions(y_test, test_predictions, cmap="Blues")
plt.title("Tuned Random Forest — Test Confusion Matrix")
plt.tight_layout()
plt.savefig(ROOT / "confusion_matrix.png", dpi=160)
plt.close()

RocCurveDisplay.from_estimator(best_model, X_test, y_test)
plt.title("Tuned Random Forest — Test ROC Curve")
plt.tight_layout()
plt.savefig(ROOT / "roc_curve.png", dpi=160)
plt.close()

cv_results = pd.read_csv(ROOT / "cross_validation_results.csv")
top = cv_results.head(8)
plt.figure(figsize=(9, 5))
plt.bar(range(1, len(top)+1), top["mean_test_score"])
plt.xticks(range(1, len(top)+1), [f"Trial {i}" for i in range(1, len(top)+1)])
plt.ylabel("Mean CV F1-score")
plt.xlabel("Top randomized-search trials")
plt.title("Cross-validation Scores for Top Search Trials")
plt.tight_layout()
plt.savefig(ROOT / "cv_scores.png", dpi=160)
plt.close()

summary_lines = [
    "Task 11 — Feature Engineering, Selection and Hyperparameter Tuning",
    "",
    f"Best 5-fold CV F1-score: {best_cv_f1:.4f}",
    f"Test accuracy: {test_metrics['accuracy']:.4f}",
    f"Test precision: {test_metrics['precision']:.4f}",
    f"Test recall: {test_metrics['recall']:.4f}",
    f"Test F1-score: {test_metrics['f1_score']:.4f}",
    f"Test ROC-AUC: {test_metrics['roc_auc']:.4f}",
    f"Train-test F1 gap: {overfit_gap:.4f}",
    "",
    "Baseline Logistic Regression test F1-score: "
    f"{baseline_metrics['f1_score']:.4f}",
    "",
    "Overfitting check: compare train F1, cross-validation F1 and held-out test F1. "
    "A large positive train-test gap may indicate overfitting; do not judge from training "
    "score alone.",
    "",
    "Best parameters:",
    json.dumps(search.best_params_, indent=2)
]
(ROOT / "results_summary.txt").write_text("\n".join(summary_lines))
print("\n".join(summary_lines[:15]))
