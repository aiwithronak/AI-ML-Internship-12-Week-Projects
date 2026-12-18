# Task 12 — End-to-End Machine Learning Capstone
## Wine Cultivar Classification with a Streamlit Prediction App

### Project objective
Build a complete machine-learning workflow that predicts one of three wine cultivar classes from 13 chemical measurements. The project covers data acquisition, cleaning, EDA, preprocessing, feature engineering, model comparison, hyperparameter optimization, evaluation, prediction and a local web UI.

### Dataset
- **Dataset:** scikit-learn's bundled Wine Recognition dataset (originally from the UCI Machine Learning Repository).
- **Rows:** 178.
- **Input features:** 13 numeric chemical measurements.
- **Target:** 3 cultivar classes (0, 1, 2).
- **Data:** Public benchmark dataset, not synthetic and not personally collected.
- Source details: see `dataset_source.txt`.

### Project workflow
1. `wine_raw.csv` is the bundled raw source dataset.
2. `prepare_data.py` checks duplicate record IDs and data types, then creates `wine_cleaned.csv` and a data-quality report.
3. The notebook and training script inspect class distribution, summary statistics, missing values and feature relationships.
4. A train/test split is created with stratification.
5. Four derived features are added: phenolics ratio, alcohol-to-malic ratio, color-to-proline ratio and phenolic sum.
6. Imputation, scaling and SelectKBest feature selection are placed inside the scikit-learn pipeline to avoid fitting transformations on test data.
7. Logistic Regression, SVM and default Random Forest are compared using 5-fold cross-validation on the training data.
8. RandomizedSearchCV tunes a Random Forest using 5-fold CV.
9. The candidate with the strongest training-only CV macro F1 is evaluated on the held-out test set.
10. The selected pipeline is saved and used by the Streamlit prediction app.

### Run in VS Code
Open the extracted folder in VS Code.

**1. Install dependencies**
```bash
python -m pip install -r requirements.txt
```

**2. Prepare and inspect the data**
```bash
python prepare_data.py
```

**3. Train, compare, tune and evaluate**
```bash
python train_capstone.py
```

**4. Launch the local prediction app**
```bash
python -m streamlit run app.py
```
Streamlit prints a local URL, usually `http://localhost:8501`. Open it in your browser.

**Notebook option:** Open `Task12_End_to_End_Capstone.ipynb`, choose your Python kernel and select Run All. The notebook calls the same preparation and training scripts.

### Main deliverables
- Notebook and Python source files
- Raw and cleaned CSV datasets
- Data-quality report
- Model comparison and hyperparameter-search results
- Saved final model pipeline
- Held-out test predictions and evaluation metrics
- Confusion matrix, model comparison and feature-importance charts
- Streamlit app
- Project report and deployment guide

### Deployment
The app is runnable locally. To publish it, push this project folder to a GitHub repository and deploy `app.py` using Streamlit Community Cloud, with `requirements.txt` at the repository root. A public deployment is not included in this ZIP; deployment requires the user's own GitHub/Streamlit account and approval.

### Limitations
The dataset is small (178 records) and intended for teaching. High test scores on this dataset do not prove generalization to wines from new sources. The model is a classroom demonstration, not a certified wine-authentication or quality-control system.

### Submission checklist
- [ ] Run `prepare_data.py`
- [ ] Run `train_capstone.py`
- [ ] Run all notebook cells
- [ ] Open the Streamlit app and make a sample prediction
- [ ] Capture genuine screenshots of EDA, model comparison, evaluation charts and the app
- [ ] Submit the complete project folder and report
