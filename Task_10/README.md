# Task 10 — NLP Text Classification / Sentiment Analysis

## Objective
Build a Natural Language Processing (NLP) pipeline that classifies product-review text as Positive, Negative or Neutral.

## Dataset
`product_reviews_dataset.csv` contains 1,200 generated practice reviews across three sentiment classes. It is synthetic template-based data, not collected customer reviews. This is explicitly disclosed so the results are not mistaken for real-world sentiment performance.

## Approach
- Text preprocessing through TF-IDF vectorization (unigrams and bigrams; English stop-word removal).
- Logistic Regression classifier with balanced class weights.
- Stratified 80% training / 20% testing split.
- Evaluation using accuracy, weighted precision, recall, F1-score and a confusion matrix.

## Run in VS Code
1. Extract the ZIP and open the folder in VS Code.
2. Install dependencies:
   `python -m pip install pandas numpy matplotlib scikit-learn joblib jupyter`
3. Run:
   `python train_sentiment_model.py`
4. Or open `Task10_NLP_Sentiment_Analysis.ipynb`, select the Python kernel and click **Run All**.

The script saves the trained pipeline, test predictions, evaluation JSON, summary and confusion matrix.

## Submission checklist
- [ ] Notebook and Python source code
- [ ] Text dataset
- [ ] Trained sentiment model
- [ ] Evaluation metrics and prediction examples
- [ ] Confusion matrix
- [ ] Genuine screenshots from your own execution

## Limitation
Because the dataset is synthetic and template-based, high scores mainly demonstrate the pipeline and should not be presented as evidence of robust performance on natural, real-world language.
