from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
raw_path = ROOT / "wine_raw.csv"
df = pd.read_csv(raw_path)

initial_rows = len(df)
initial_duplicates = int(df.duplicated(subset=["record_id"]).sum())
df = df.drop_duplicates(subset=["record_id"]).copy()

target = "target"
feature_cols = [c for c in df.columns if c not in ["record_id", target]]
for col in feature_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

missing_before = df[feature_cols].isna().sum().to_dict()
# Keep missing-value handling in the training pipeline to prevent leakage.
# This output is cleaned for duplicate/type issues and preserves missing values if any.
df.to_csv(ROOT / "wine_cleaned.csv", index=False)

report = {
    "source_file": "wine_raw.csv",
    "cleaned_file": "wine_cleaned.csv",
    "rows_before": int(initial_rows),
    "rows_after": int(len(df)),
    "duplicate_record_ids_removed": initial_duplicates,
    "missing_values_by_feature": {k:int(v) for k,v in missing_before.items()},
    "feature_count": len(feature_cols),
    "target_classes": sorted(df[target].dropna().astype(int).unique().tolist())
}
(ROOT / "data_quality_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
