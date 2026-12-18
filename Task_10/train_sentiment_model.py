from pathlib import Path
import json, joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "product_reviews_dataset.csv")
X, y = df["text"].astype(str), df["sentiment"].astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1,2), max_features=5000)),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
])
model.fit(X_train, y_train)
pred = model.predict(X_test)
precision, recall, f1, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
metrics = {
    "test_accuracy": float(accuracy_score(y_test,pred)),
    "weighted_precision": float(precision),
    "weighted_recall": float(recall),
    "weighted_f1_score": float(f1),
    "classification_report": classification_report(y_test,pred,target_names=["Negative","Positive","Neutral"],output_dict=True,zero_division=0)
}
(ROOT/"evaluation_results.json").write_text(json.dumps(metrics,indent=2))
pd.DataFrame({"text":X_test.to_numpy(),"actual":y_test.to_numpy(),"predicted":pred,
              "actual_label":y_test.map({0:"Negative",1:"Positive",2:"Neutral"}).to_numpy(),
              "predicted_label":pd.Series(pred).map({0:"Negative",1:"Positive",2:"Neutral"}).to_numpy()
             }).to_csv(ROOT/"test_predictions.csv",index=False)
joblib.dump(model, ROOT/"sentiment_classifier.joblib")
ConfusionMatrixDisplay.from_predictions(y_test,pred,display_labels=["Negative","Positive","Neutral"],cmap="Blues",xticks_rotation=15)
plt.title("Sentiment Classification — Test Set")
plt.tight_layout()
plt.savefig(ROOT/"confusion_matrix.png",dpi=160)
plt.close()
summary = (
    "TF-IDF + Logistic Regression sentiment classification\\n"
    f"Accuracy: {metrics['test_accuracy']:.4f}\\n"
    f"Weighted precision: {precision:.4f}\\n"
    f"Weighted recall: {recall:.4f}\\n"
    f"Weighted F1: {f1:.4f}\\n"
)
(ROOT/"results_summary.txt").write_text(summary)
print(summary)
print("Class distribution:")
print(df["sentiment_name"].value_counts().to_string())
