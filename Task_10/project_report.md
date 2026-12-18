# Project Report — Product Review Sentiment Analysis

## Objective
Classify a review as Positive, Negative or Neutral using a basic NLP machine-learning pipeline.

## Dataset
The project uses 1,200 synthetic product-review sentences created from templates. The dataset is balanced across three sentiment classes and is intended for demonstrating the workflow only.

## Methodology
1. Load the text and sentiment labels.
2. Split into stratified training and test sets (80/20).
3. Convert text into TF-IDF unigram and bigram features.
4. Train a Logistic Regression classifier.
5. Evaluate with accuracy, weighted precision, recall, F1-score and a confusion matrix.
6. Save the fitted vectorizer-classifier pipeline and test predictions.

## Results
Run `train_sentiment_model.py` to generate `evaluation_results.json`, `results_summary.txt`, `test_predictions.csv` and `confusion_matrix.png`. Use the generated metrics in the final submission.

## Limitations
Template-based synthetic text is much simpler than naturally occurring reviews, slang, sarcasm, mixed sentiment or multilingual content. The model is a learning demonstration, not a production sentiment system.
