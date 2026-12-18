# Task 9 — Handwritten Digit Image Classification using CNN

## Objective
Build a Convolutional Neural Network (CNN) to classify handwritten digit images (0–9).

## Dataset
`digits_dataset.csv` contains 1,797 grayscale 8×8 handwritten digit images from scikit-learn's built-in Optical Recognition of Handwritten Digits dataset. Pixel values are normalized to 0–1. This is a public educational benchmark dataset, not private or customer data.

## CNN architecture
- Conv2D (16 filters) + ReLU + MaxPooling
- Conv2D (32 filters) + ReLU + MaxPooling
- Flatten + Dense (64) + ReLU + Dropout + 10-class output
- Adam optimizer and cross-entropy loss
- Stratified train/validation/test split: 70% / 15% / 15%
- Early stopping based on validation loss

## Run in VS Code
1. Extract the ZIP and open this folder in VS Code.
2. Install packages:
   `python -m pip install pandas numpy matplotlib scikit-learn torch torchvision jupyter`
3. Run:
   `python train_cnn.py`
4. Or open `Task9_CNN_Image_Classification.ipynb`, select the Python kernel, and click **Run All**.

The script saves the trained model, test predictions, evaluation metrics, loss plot and confusion matrix.

## Submission checklist
- [ ] Notebook and Python source
- [ ] Dataset
- [ ] Trained CNN model
- [ ] Evaluation metrics and predictions
- [ ] Training/validation loss graph and confusion matrix
- [ ] Genuine screenshots from your own execution

## Note
This is a small 8×8 image benchmark suitable for demonstrating a basic CNN. It is not a production-grade image recognition system.
