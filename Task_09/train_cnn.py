from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay, classification_report

ROOT = Path(__file__).resolve().parent
torch.manual_seed(42)
np.random.seed(42)
df = pd.read_csv(ROOT / "digits_dataset.csv")
X = df.drop(columns="label").to_numpy(dtype=np.float32).reshape(-1, 1, 8, 8)
y = df["label"].to_numpy(dtype=np.int64)

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

def loader(a, b, shuffle=False):
    return DataLoader(TensorDataset(torch.tensor(a), torch.tensor(b)), batch_size=64, shuffle=shuffle)

train_loader, val_loader, test_loader = loader(X_train,y_train,True), loader(X_val,y_val), loader(X_test,y_test)

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(32*2*2, 64), nn.ReLU(), nn.Dropout(0.25), nn.Linear(64, 10)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DigitCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
epochs = 30
history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
best_val = float("inf")
best_state = None
patience, stale = 5, 0

for epoch in range(epochs):
    model.train()
    total = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(yb)
    train_loss = total / len(train_loader.dataset)

    model.eval()
    val_total, val_preds, val_true = 0.0, [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            val_total += criterion(logits, yb).item() * len(yb)
            val_preds.extend(logits.argmax(1).cpu().numpy())
            val_true.extend(yb.cpu().numpy())
    val_loss = val_total / len(val_loader.dataset)
    val_acc = accuracy_score(val_true, val_preds)
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_accuracy"].append(float(val_acc))
    if val_loss < best_val:
        best_val, best_state, stale = val_loss, {k:v.cpu().clone() for k,v in model.state_dict().items()}, 0
    else:
        stale += 1
    print(f"Epoch {epoch+1:02d}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_accuracy={val_acc:.4f}")
    if stale >= patience:
        print("Early stopping.")
        break

if best_state is not None:
    model.load_state_dict(best_state)
model.eval()
preds, actual = [], []
with torch.no_grad():
    for xb, yb in test_loader:
        logits = model(xb.to(device))
        preds.extend(logits.argmax(1).cpu().numpy())
        actual.extend(yb.numpy())

precision, recall, f1, _ = precision_recall_fscore_support(actual, preds, average="weighted", zero_division=0)
metrics = {
    "test_accuracy": float(accuracy_score(actual,preds)),
    "weighted_precision": float(precision),
    "weighted_recall": float(recall),
    "weighted_f1_score": float(f1),
    "training_epochs": len(history["train_loss"]),
    "device": str(device),
    "classification_report": classification_report(actual,preds,output_dict=True,zero_division=0)
}
(ROOT/"evaluation_results.json").write_text(json.dumps(metrics, indent=2))
(ROOT/"training_history.json").write_text(json.dumps(history, indent=2))
pd.DataFrame({"actual":actual,"predicted":preds}).to_csv(ROOT/"test_predictions.csv",index=False)
torch.save({"model_state_dict":model.cpu().state_dict(),"model_architecture":"DigitCNN","classes":list(range(10))}, ROOT/"digit_cnn_model.pth")

plt.figure(figsize=(8,5))
plt.plot(history["train_loss"],label="Training loss")
plt.plot(history["val_loss"],label="Validation loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("CNN Training and Validation Loss"); plt.legend(); plt.tight_layout()
plt.savefig(ROOT/"training_loss_curve.png",dpi=160); plt.close()
ConfusionMatrixDisplay.from_predictions(actual,preds,cmap="Blues")
plt.title("Test Set Confusion Matrix"); plt.tight_layout()
plt.savefig(ROOT/"confusion_matrix.png",dpi=160); plt.close()

summary = (
    "CNN handwritten digit classification results\\n"
    f"Test accuracy: {metrics['test_accuracy']:.4f}\\n"
    f"Weighted precision: {precision:.4f}\\nWeighted recall: {recall:.4f}\\n"
    f"Weighted F1: {f1:.4f}\\nEpochs: {len(history['train_loss'])}\\n"
)
(ROOT/"results_summary.txt").write_text(summary)
print(summary)
