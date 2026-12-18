from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "customer_churn_data.csv")
X = df.drop(columns=["Customer_ID", "Churn"])
y = df["Churn"]

numeric_features = ["Age", "Tenure_Months", "Monthly_Charges", "Support_Tickets"]
categorical_features = ["Contract_Type", "Payment_Method", "Internet_Service", "AutoPay"]

def make_pipeline(classifier, scale_numeric=True):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features)
    ])
    return Pipeline([("preprocessing", prep), ("classifier", classifier)])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

models = {
    "Logistic Regression": make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    "Decision Tree": make_pipeline(DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, class_weight="balanced", random_state=42), False),
    "Random Forest": make_pipeline(RandomForestClassifier(n_estimators=250, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1), False),
    "K-Nearest Neighbors": make_pipeline(KNeighborsClassifier(n_neighbors=7))
}

rows = []
reports = {}
confusion_matrices = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1_Score": f1_score(y_test, pred, zero_division=0)
    })
    reports[name] = classification_report(y_test, pred, output_dict=True, zero_division=0)
    confusion_matrices[name] = confusion_matrix(y_test, pred).tolist()
    joblib.dump(model, ROOT / (name.lower().replace(" ", "_").replace("-", "") + ".joblib"))

comparison = pd.DataFrame(rows).sort_values("F1_Score", ascending=False)
comparison.to_csv(ROOT / "model_comparison.csv", index=False)
(ROOT / "detailed_evaluation.json").write_text(json.dumps({
    "test_rows": int(len(y_test)),
    "positive_class": "Churn = 1",
    "metrics": rows,
    "classification_reports": reports,
    "confusion_matrices": confusion_matrices,
    "confusion_matrix_label_order": ["No Churn", "Churn"]
}, indent=2))

ax = comparison.set_index("Model")[["Accuracy", "Precision", "Recall", "F1_Score"]].plot(
    kind="bar", figsize=(11, 6), ylim=(0, 1), rot=15
)
ax.set_title("Classification Model Comparison")
ax.set_ylabel("Score")
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(ROOT / "model_comparison.png", dpi=160)
plt.close()

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, (name, model) in zip(axes.ravel(), models.items()):
    pred = model.predict(X_test)
    ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(y_test, pred),
        display_labels=["No Churn", "Churn"]
    ).plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title(name)
fig.tight_layout()
fig.savefig(ROOT / "confusion_matrices.png", dpi=160)
plt.close(fig)

best = comparison.iloc[0]
summary = (
    f"Four classifiers were evaluated on the same held-out test set of {len(y_test)} records. "
    f"The highest F1-score in this run was achieved by {best['Model']} "
    f"(F1={best['F1_Score']:.3f}, accuracy={best['Accuracy']:.3f}, "
    f"precision={best['Precision']:.3f}, recall={best['Recall']:.3f}). "
    "Use the metric trade-offs and confusion matrices rather than accuracy alone when selecting a model."
)
(ROOT / "performance_analysis.txt").write_text(summary + "\n\n" + comparison.to_string(index=False))
print(comparison.to_string(index=False))
print("\n" + summary)
