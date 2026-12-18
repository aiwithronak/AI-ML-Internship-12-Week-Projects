# Deployment Guide — Streamlit Community Cloud

The project ZIP includes a locally runnable Streamlit app. No public deployment URL is generated automatically.

1. Create a GitHub repository in your own account.
2. Extract this ZIP and upload the project files to the repository root. Keep `app.py`, `capstone_utils.py`, `best_wine_classifier.joblib` and `requirements.txt` together.
3. Ensure the trained model exists by running `python train_capstone.py` before uploading.
4. Sign in to Streamlit Community Cloud with your GitHub account.
5. Create a new app, select the repository, branch and `app.py` as the main file.
6. Deploy and test the generated URL.
7. Add the real public URL to your report only after confirming it works.

Do not upload secrets or private credentials to the repository. This project does not require API keys.
