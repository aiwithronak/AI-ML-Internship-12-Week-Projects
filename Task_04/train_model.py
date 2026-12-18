from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "customer_churn_data.csv"
df = pd.read_csv(DATA_PATH)

target = "Churn"
drop_cols = ["Customer_ID", target]
X = df.drop(columns=drop_cols)
y = df[target]

numeric_features = ["Age", "Tenure_Months", "Monthly_Charges", "Support_Tickets"]
categorical_features = ["Contract_Type", "Payment_Method", "Internet_Service", "AutoPay"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, predictions)
report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
cm = confusion_matrix(y_test, predictions)

metrics = {
    "test_rows": int(len(y_test)),
    "accuracy": float(accuracy),
    "classification_report": report,
    "confusion_matrix": cm.tolist()
}
(ROOT / "evaluation_results.json").write_text(json.dumps(metrics, indent=2))

results = X_test.copy()
results.insert(0, "Customer_ID", df.loc[X_test.index, "Customer_ID"])
results["Actual_Churn"] = y_test
results["Predicted_Churn"] = predictions
results["Predicted_Churn_Probability"] = probabilities.round(4)
results.to_csv(ROOT / "test_set_predictions.csv", index=False)

joblib.dump(model, ROOT / "customer_churn_model.joblib")

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"]).plot(
    ax=ax, cmap="Blues", colorbar=False
)
ax.set_title("Customer Churn - Confusion Matrix")
fig.tight_layout()
fig.savefig(ROOT / "confusion_matrix.png", dpi=160)
plt.close(fig)

print(f"Rows: {len(df)}")
print(f"Churn rate: {y.mean():.1%}")
print(f"Test accuracy: {accuracy:.3f}")
print(classification_report(y_test, predictions, zero_division=0))
print("Saved model, predictions, evaluation_results.json and confusion_matrix.png")

# Example prediction for one hypothetical new customer.
new_customer = pd.DataFrame([{
    "Age": 35,
    "Tenure_Months": 8,
    "Monthly_Charges": 89.50,
    "Support_Tickets": 3,
    "Contract_Type": "Month-to-month",
    "Payment_Method": "Electronic check",
    "Internet_Service": "Fiber",
    "AutoPay": "No"
}])
new_pred = int(model.predict(new_customer)[0])
new_prob = float(model.predict_proba(new_customer)[0, 1])
print("Example new-customer prediction:", "Churn" if new_pred == 1 else "No Churn",
      f"(probability={new_prob:.3f})")
