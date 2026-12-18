# Project Report — Customer Churn Prediction with a Neural Network

## Objective
Train a basic feed-forward neural network to classify whether a customer is likely to churn.

## Workflow
1. Load and inspect the synthetic dataset.
2. Separate features and target.
3. Split data into training, validation and testing partitions.
4. Impute and scale numerical features; impute and one-hot encode categorical features.
5. Train an MLP with two hidden layers, ReLU activation, Adam optimization and early stopping.
6. Evaluate on the held-out test set using accuracy, precision, recall, F1-score and a confusion matrix.
7. Plot the training loss and save the fitted pipeline.

## Interpretation
Use `evaluation_results.json`, `results_summary.txt`, `training_loss_curve.png` and `confusion_matrix.png` after running the script. The test metrics describe only this generated dataset and split.

## Data limitation
The 900-row dataset is synthetic, generated for practice. It is not collected from a real company or customers. Do not present the results as real-world performance.
