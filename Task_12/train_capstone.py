from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from capstone_utils import make_pipeline, TARGET, ID_COLUMN, original_feature_names

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "wine_cleaned.csv")
feature_cols = [c for c in df.columns if c not in [ID_COLUMN, TARGET]]
X = df[feature_cols]
y = df[TARGET].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Compare three baseline algorithms using cross-validation on training data only.
baseline_models = {
    "Logistic Regression": make_pipeline(LogisticRegression(max_iter=3000, C=1.0)),
    "Support Vector Machine": make_pipeline(SVC(C=1.0, kernel="rbf", probability=True)),
    "Random Forest (default)": make_pipeline(RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    ))
}
cv_records = []
fitted_models = {}
for name, pipeline in baseline_models.items():
    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
    pipeline.fit(X_train, y_train)
    fitted_models[name] = pipeline
    cv_records.append({"model": name, "mean_cv_f1_macro": float(scores.mean()),
                       "std_cv_f1_macro": float(scores.std())})

# Tune a Random Forest; feature selection and preprocessing remain inside each fold.
tuning_pipe = make_pipeline(RandomForestClassifier(random_state=42, class_weight="balanced"))
param_distributions = {
    "feature_selection__k": [8, 10, 13, 15, "all"],
    "model__n_estimators": [100, 150, 200, 300, 400],
    "model__max_depth": [None, 3, 5, 7, 10],
    "model__min_samples_split": [2, 4, 6, 8],
    "model__min_samples_leaf": [1, 2, 3],
    "model__max_features": ["sqrt", "log2", 0.8]
}
search = RandomizedSearchCV(
    tuning_pipe, param_distributions, n_iter=16, scoring="f1_macro",
    cv=cv, random_state=42, n_jobs=-1, refit=True, return_train_score=True
)
search.fit(X_train, y_train)
fitted_models["Random Forest (tuned)"] = search.best_estimator_
cv_records.append({"model": "Random Forest (tuned)",
                   "mean_cv_f1_macro": float(search.best_score_),
                   "std_cv_f1_macro": float(search.cv_results_["std_test_score"][search.best_index_])})

comparison_rows = []
prediction_map = {}
metric_map = {}
for name, model in fitted_models.items():
    pred = model.predict(X_test)
    prediction_map[name] = pred
    metric_map[name] = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision_macro": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, pred, average="macro", zero_division=0))
    }
    row = next(r for r in cv_records if r["model"] == name)
    comparison_rows.append({
        "model": name,
        "mean_cv_f1_macro": row["mean_cv_f1_macro"],
        "std_cv_f1_macro": row["std_cv_f1_macro"],
        **metric_map[name]
    })

# Select final model based on training-only CV score; report held-out test metrics once.
best_name = max(cv_records, key=lambda r: r["mean_cv_f1_macro"])["model"]
best_model = fitted_models[best_name]
best_pred = prediction_map[best_name]
best_train_pred = best_model.predict(X_train)
train_f1 = float(f1_score(y_train, best_train_pred, average="macro", zero_division=0))
test_f1 = float(f1_score(y_test, best_pred, average="macro", zero_division=0))

comparison = pd.DataFrame(comparison_rows).sort_values("mean_cv_f1_macro", ascending=False)
comparison.to_csv(ROOT / "model_comparison.csv", index=False)
pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(
    ROOT / "hyperparameter_search_results.csv", index=False
)
pd.DataFrame({
    "record_id": df.loc[X_test.index, ID_COLUMN].to_numpy(),
    "actual_class": y_test.to_numpy(),
    "predicted_class": best_pred
}).to_csv(ROOT / "test_predictions.csv", index=False)

results = {
    "dataset_rows": int(len(df)),
    "feature_count_original": int(len(feature_cols)),
    "engineered_feature_count": 4,
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "selected_model": best_name,
    "selected_model_test_metrics": metric_map[best_name],
    "selected_model_train_f1_macro": train_f1,
    "selected_model_test_f1_macro": test_f1,
    "train_test_f1_gap": float(train_f1 - test_f1),
    "best_random_forest_parameters": search.best_params_,
    "classification_report": classification_report(
        y_test, best_pred, output_dict=True, zero_division=0
    )
}
(ROOT / "evaluation_results.json").write_text(json.dumps(results, indent=2))
(ROOT / "model_comparison.txt").write_text(comparison.to_string(index=False))

# Save final fitted pipeline. Utility module is included in the ZIP and imported by the app.
joblib.dump(best_model, ROOT / "best_wine_classifier.joblib")
joblib.dump(fitted_models["Logistic Regression"], ROOT / "logistic_regression_baseline.joblib")

ConfusionMatrixDisplay.from_predictions(y_test, best_pred, cmap="Blues")
plt.title(f"Test Confusion Matrix — {best_name}")
plt.tight_layout()
plt.savefig(ROOT / "confusion_matrix.png", dpi=160)
plt.close()

plt.figure(figsize=(8, 5))
plt.bar(comparison["model"], comparison["mean_cv_f1_macro"])
plt.ylabel("Mean 5-fold CV Macro F1")
plt.title("Model Comparison (Training Data CV)")
plt.xticks(rotation=18, ha="right")
plt.tight_layout()
plt.savefig(ROOT / "model_comparison.png", dpi=160)
plt.close()

# Feature importance where supported (Random Forest final model).
model_step = best_model.named_steps["model"]
selector = best_model.named_steps["feature_selection"]
engineered_names = feature_cols + [
    "phenolics_ratio", "alcohol_to_malic_ratio",
    "color_to_proline_ratio", "phenolic_sum"
]
selected_names = np.array(engineered_names)[selector.get_support()]
if hasattr(model_step, "feature_importances_"):
    fi = pd.DataFrame({"feature": selected_names, "importance": model_step.feature_importances_})
    fi.sort_values("importance", ascending=False).to_csv(ROOT / "feature_importance.csv", index=False)
    plt.figure(figsize=(8, 5))
    fi.sort_values("importance").plot(
        x="feature", y="importance", kind="barh", legend=False, figsize=(8, 5)
    )
    plt.xlabel("Importance")
    plt.title("Selected Feature Importance")
    plt.tight_layout()
    plt.savefig(ROOT / "feature_importance.png", dpi=160)
    plt.close()

summary = [
    "End-to-End Wine Cultivar Classification Capstone",
    f"Selected model: {best_name}",
    f"Test accuracy: {metric_map[best_name]['accuracy']:.4f}",
    f"Test macro precision: {metric_map[best_name]['precision_macro']:.4f}",
    f"Test macro recall: {metric_map[best_name]['recall_macro']:.4f}",
    f"Test macro F1: {metric_map[best_name]['f1_macro']:.4f}",
    f"Train-test macro F1 gap: {train_f1-test_f1:.4f}",
    "",
    "Model comparison:",
    comparison.to_string(index=False),
    "",
    "Caution: results are from a small benchmark dataset; do not interpret them as production performance."
]
(ROOT / "results_summary.txt").write_text("\n".join(summary))
print("\n".join(summary))
