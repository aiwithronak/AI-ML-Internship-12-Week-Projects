"""
Task 7: Customer Segmentation using K-Means.
Dataset is synthetic practice data; no real customer records are used.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "customer_segmentation_data.csv")
features = ["Annual_Income_INR", "Annual_Spend_INR", "Store_Visits_Per_Month", "Loyalty_Score"]
X = df[features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method and silhouette scores for candidate cluster counts.
inertias, silhouettes = [], []
for k in range(2, 9):
    candidate = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = candidate.fit_predict(X_scaled)
    inertias.append(float(candidate.inertia_))
    silhouettes.append(float(silhouette_score(X_scaled, labels)))

elbow = pd.DataFrame({"k": list(range(2,9)), "inertia": inertias, "silhouette_score": silhouettes})
elbow.to_csv(HERE / "cluster_selection_metrics.csv", index=False)

# Three clusters are used for an interpretable demonstration.
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# Label clusters descriptively by average annual spend (labels are interpretations, not ground truth).
profiles = df.groupby("Cluster")[features].mean().round(2)
order = profiles["Annual_Spend_INR"].sort_values().index.tolist()
name_map = {order[0]: "Lower Spend", order[1]: "Mid Spend", order[2]: "Higher Spend"}
df["Segment"] = df["Cluster"].map(name_map)
profiles["Customer_Count"] = df.groupby("Cluster").size()
profiles["Segment_Name"] = profiles.index.map(name_map)
profiles.to_csv(HERE / "segment_profiles.csv")

df.to_csv(HERE / "customer_segments.csv", index=False)
joblib.dump({"scaler": scaler, "kmeans": kmeans, "features": features, "cluster_name_map": name_map},
            HERE / "customer_segmentation_model.joblib")

# Elbow plot
plt.figure(figsize=(8,5))
plt.plot(elbow["k"], elbow["inertia"], marker="o")
plt.title("Elbow Method for K-Means")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.xticks(elbow["k"])
plt.grid(alpha=.25)
plt.tight_layout()
plt.savefig(HERE / "elbow_method.png", dpi=160)
plt.close()

# 2D cluster plot
plt.figure(figsize=(8,5))
for seg, group in df.groupby("Segment"):
    plt.scatter(group["Annual_Income_INR"], group["Annual_Spend_INR"], label=seg, alpha=.65)
plt.title("Customer Segments: Income vs Annual Spend")
plt.xlabel("Annual Income (INR)")
plt.ylabel("Annual Spend (INR)")
plt.legend()
plt.tight_layout()
plt.savefig(HERE / "customer_clusters.png", dpi=160)
plt.close()

summary = {
    "rows": int(len(df)),
    "features_used": features,
    "k_selected": 3,
    "silhouette_score_k3": float(silhouette_score(X_scaled, df["Cluster"])),
    "cluster_counts": {str(k): int(v) for k,v in df["Cluster"].value_counts().sort_index().items()},
    "segment_profiles": profiles.reset_index().to_dict(orient="records"),
    "data_note": "Synthetic practice dataset; not real customer data."
}
(HERE / "evaluation_summary.json").write_text(json.dumps(summary, indent=2))
print("K-Means customer segmentation completed.")
print("\\nCluster selection metrics:\\n", elbow.to_string(index=False))
print("\\nSegment profiles:\\n", profiles.to_string())
print(f"\\nSilhouette score for k=3: {summary['silhouette_score_k3']:.3f}")
