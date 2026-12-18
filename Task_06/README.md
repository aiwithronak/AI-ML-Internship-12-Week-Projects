# Week 6 — Regression & Model Evaluation: House Price Prediction

## Implemented models
- Simple Linear Regression (Area only)
- Multiple Linear Regression (all selected features)
- Decision Tree Regression
- Random Forest Regression

## Evaluation
MAE, MSE, RMSE and R². All models use the same 80/20 train-test split.

## Files
- `Task6_House_Price_Regression.ipynb` — notebook
- `house_price_data.csv` — dataset
- `train_regression_models.py` — runnable script
- `model_comparison.csv` — comparison table
- `prediction_results.csv` — actual and predicted prices
- `evaluation_results.json` — metrics and selected model
- `best_house_price_model.joblib` and individual `.joblib` models — trained pipelines
- `regression_error_comparison.png` — error comparison chart
- `actual_vs_predicted.png` — prediction plot
- `sample_prediction.txt` — sample prediction
- `conclusion.md` — conclusion

## Dataset disclosure
The 900-row dataset is **synthetic practice data generated for this assignment**. It is not real estate listing data or sourced from a public repository. Metrics are for demonstrating regression only. If a real-world dataset is required, replace the CSV with a properly sourced housing dataset and rerun.

## Run in VS Code
Install: `python -m pip install pandas numpy matplotlib scikit-learn joblib jupyter`

Open the notebook, select Python 3, and click Run All. Alternatively run `python train_regression_models.py`.

## Submission checklist
- [x] Notebook
- [x] Dataset
- [x] Prediction results
- [x] Model comparison
- [x] Conclusion
- [ ] Capture your own screenshots after running the notebook.
