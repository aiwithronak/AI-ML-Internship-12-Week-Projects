# Task 7 Project Report: Customer Segmentation using K-Means

## Objective
Apply K-Means clustering to group customers based on selected numerical behavior and value features, inspect the number of clusters using the elbow method, visualize the groups, and explain their profiles.

## Dataset
The project uses 750 synthetically generated customer records. Features include age, annual income, annual spend, monthly store visits, and loyalty score. Customer_ID is an identifier and is not used as a clustering feature. This is practice data, not real customer information.

## Methodology
1. Loaded and inspected the dataset, shape, missing values, and descriptive statistics.
2. Selected annual income, annual spend, monthly store visits, and loyalty score.
3. Standardized the selected features using StandardScaler because their scales differ.
4. Evaluated k values from 2 through 8 using K-Means inertia (elbow method) and silhouette score.
5. Fit a final K-Means model with k=3 for an interpretable demonstration.
6. Visualized clusters using annual income and annual spend.
7. Calculated cluster averages and customer counts, then assigned neutral labels based on average annual spend.

## Segment interpretation
- Lower Spend: cluster with the lowest average annual spend.
- Mid Spend: cluster with the middle average annual spend.
- Higher Spend: cluster with the highest average annual spend.

The labels are descriptive only. Cluster numbers are arbitrary, and the model does not establish customer motivations or prove a business strategy.

## Outputs
Running the notebook or script creates:
- `customer_segments.csv`
- `segment_profiles.csv`
- `cluster_selection_metrics.csv`
- `elbow_method.png`
- `customer_clusters.png`
- `customer_segmentation_model.joblib`
- `evaluation_summary.json`

## Limitations
The dataset is synthetic, so the clusters demonstrate the K-Means workflow only. Results must not be represented as real market research or real customer segmentation. Real-world use requires a representative, legally obtained dataset and validation with business stakeholders.
