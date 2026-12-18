# Task 8 — Basic Neural Network for Customer Churn Prediction

## Objective
Build and evaluate a basic feed-forward neural network for binary customer-churn classification.

## Dataset
`customer_churn_neural_network.csv` contains 900 **synthetic practice records**. It is generated for this internship exercise and is not real customer data.

## Model
A Multi-Layer Perceptron (MLP) neural network built with scikit-learn:
- Input preprocessing: median imputation + standard scaling for numeric fields; most-frequent imputation + one-hot encoding for categorical fields.
- Hidden layers: 32 and 16 neurons, ReLU activation.
- Optimizer: Adam.
- Early stopping: enabled.
- Data split: 70% training, 15% validation, 15% testing (stratified).

## Run in VS Code
1. Extract the ZIP and open this folder in VS Code.
2. In the terminal run:
   `python -m pip install pandas numpy matplotlib scikit-learn joblib jupyter`
3. Run:
   `python train_neural_network.py`
4. Optional: open `Task8_Neural_Network.ipynb`, select your Python kernel, and choose **Run All**.

The script creates the evaluation JSON, predictions CSV, saved model, loss curve and confusion matrix.

## Submission checklist
- [ ] Source code and notebook
- [ ] Dataset
- [ ] Evaluation metrics/report
- [ ] Training loss curve and confusion matrix
- [ ] Screenshots captured from your own VS Code execution

## Limitation
Results on synthetic data are only a demonstration that the workflow runs. They do not establish real-world predictive performance.
