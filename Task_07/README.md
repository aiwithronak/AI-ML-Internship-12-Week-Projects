# Task 7 — Customer Segmentation using K-Means

## Files
- `customer_segmentation_data.csv` — synthetic customer data (750 rows).
- `Task7_Customer_Segmentation.ipynb` — step-by-step notebook.
- `customer_segmentation.py` — runnable Python script.
- `customer_segments.csv` — customer rows with cluster and segment assignments (generated after running).
- `segment_profiles.csv` — average feature values and customer count per segment (generated after running).
- `cluster_selection_metrics.csv` — inertia and silhouette scores for k=2 to 8 (generated after running).
- `elbow_method.png`, `customer_clusters.png` — generated visualizations.
- `customer_segmentation_model.joblib` — saved scaler and K-Means model.
- `evaluation_summary.json` — generated evaluation summary.
- `project_report.md` — report for submission.

## Run in VS Code
1. Extract this ZIP.
2. Open the extracted folder in VS Code.
3. In the VS Code terminal, run:
   `python -m pip install pandas numpy matplotlib scikit-learn joblib jupyter`
4. Open `Task7_Customer_Segmentation.ipynb`, select a Python 3 kernel, and choose **Run All**.
5. Alternatively run `python customer_segmentation.py` from the project folder.
6. Keep the generated CSVs, PNG charts, JSON, and model file with your submission.

## Important data note
The dataset is synthetically generated for practice. It is not collected from a real company or actual customers. If the evaluator explicitly requires a real-world dataset, replace it with a properly sourced public customer dataset and rerun the workflow. Do not claim these are real customer findings.
