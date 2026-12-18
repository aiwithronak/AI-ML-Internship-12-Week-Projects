# Week 5 Project Report — Classification Model Comparison

## Objective
Compare at least three classification algorithms on one labelled dataset.

## Dataset and target
Customer churn practice dataset; `Churn` is the binary target (1 = churn, 0 = no churn). The data is synthetic, not real-world customer data.

## Models
Logistic Regression, Decision Tree, Random Forest, and K-Nearest Neighbors.

## Evaluation method
A stratified 80/20 train-test split with a fixed random seed was shared by all models. Metrics: accuracy, precision, recall, F1-score, and confusion matrix. Numeric/categorical preprocessing is fitted within each model's pipeline.

## Results

| Model               |   Accuracy |   Precision |   Recall |   F1_Score |
|:--------------------|-----------:|------------:|---------:|-----------:|
| Logistic Regression |   0.733333 |    0.55102  | 0.72973  |   0.627907 |
| Random Forest       |   0.741667 |    0.588235 | 0.540541 |   0.56338  |
| K-Nearest Neighbors |   0.766667 |    0.714286 | 0.405405 |   0.517241 |
| Decision Tree       |   0.625    |    0.42     | 0.567568 |   0.482759 |

## Interpretation

Four classifiers were evaluated on the same held-out test set of 120 records. The highest F1-score in this run was achieved by Logistic Regression (F1=0.628, accuracy=0.733, precision=0.551, recall=0.730). Use the metric trade-offs and confusion matrices rather than accuracy alone when selecting a model.

              Model  Accuracy  Precision   Recall  F1_Score
Logistic Regression  0.733333   0.551020 0.729730  0.627907
      Random Forest  0.741667   0.588235 0.540541  0.563380
K-Nearest Neighbors  0.766667   0.714286 0.405405  0.517241
      Decision Tree  0.625000   0.420000 0.567568  0.482759

## Conclusion
The experiment demonstrates a fair baseline comparison using a common held-out test set. The preferred model should be selected according to the cost of false positives versus false negatives, not accuracy alone. Since the dataset is synthetic, these metrics are not evidence of performance on real customers.
