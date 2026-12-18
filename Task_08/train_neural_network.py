from pathlib import Path
import json, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "customer_churn_neural_network.csv")
X, y = df.drop(columns="Churn"), df["Churn"]
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

num = ["Age", "Tenure_Months", "Monthly_Charges", "Support_Calls"]
cat = ["Contract", "Internet_Service", "Payment_Method"]
pre = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat)
])
model = Pipeline([
    ("preprocess", pre),
    ("neural_network", MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu",
        solver="adam", alpha=0.001, learning_rate_init=0.001, max_iter=300,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
        random_state=42))
])
model.fit(X_train, y_train)
pred = model.predict(X_test)
nn = model.named_steps["neural_network"]
metrics = {
    "test_accuracy": float(accuracy_score(y_test, pred)),
    "precision": float(precision_score(y_test, pred, zero_division=0)),
    "recall": float(recall_score(y_test, pred, zero_division=0)),
    "f1_score": float(f1_score(y_test, pred, zero_division=0)),
    "training_iterations": int(nn.n_iter_),
    "validation_score": float(nn.best_validation_score_) if hasattr(nn, "best_validation_score_") else None,
    "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0)
}
(ROOT/"evaluation_results.json").write_text(json.dumps(metrics, indent=2))
pd.DataFrame({"actual": y_test.to_numpy(), "predicted": pred}).to_csv(ROOT/"test_predictions.csv", index=False)
joblib.dump(model, ROOT/"churn_neural_network.joblib")
plt.figure(figsize=(8,5))
plt.plot(nn.loss_curve_, label="Training loss")
plt.xlabel("Training iteration"); plt.ylabel("Loss"); plt.title("Neural Network Training Loss"); plt.legend(); plt.tight_layout()
plt.savefig(ROOT/"training_loss_curve.png", dpi=160); plt.close()
ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues")
plt.title("Test Set Confusion Matrix"); plt.tight_layout()
plt.savefig(ROOT/"confusion_matrix.png", dpi=160); plt.close()
(ROOT/"results_summary.txt").write_text(
    "Neural Network (MLPClassifier) test results\\n"
    f"Accuracy: {metrics['test_accuracy']:.3f}\\nPrecision: {metrics['precision']:.3f}\\n"
    f"Recall: {metrics['recall']:.3f}\\nF1: {metrics['f1_score']:.3f}\\n"
    f"Training iterations: {metrics['training_iterations']}\\n"
)
print(json.dumps({k:v for k,v in metrics.items() if k!="classification_report"}, indent=2))
