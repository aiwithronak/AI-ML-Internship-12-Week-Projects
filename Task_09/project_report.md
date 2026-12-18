# Project Report — Handwritten Digit Classification using CNN

## Objective
Classify grayscale images of handwritten digits into ten classes (0–9) using a convolutional neural network.

## Dataset and preprocessing
The project uses the scikit-learn Optical Recognition of Handwritten Digits dataset: 1,797 labeled 8×8 grayscale images. Pixel values are scaled to [0, 1]. A stratified split creates training, validation and test sets (70%, 15%, 15%).

## Model and training
The CNN uses two convolutional blocks (16 and 32 filters), ReLU activations, max pooling, a 64-unit dense layer, dropout and a ten-class output. It is trained with Adam and cross-entropy loss. Early stopping selects the best validation-loss model.

## Evaluation
After running `train_cnn.py`, review `evaluation_results.json`, `results_summary.txt`, `training_loss_curve.png` and `confusion_matrix.png`. Test metrics are computed only on the held-out test partition.

## Limitations
The dataset images are very small (8×8), so results do not imply performance on real-world photographs or larger handwritten documents.
