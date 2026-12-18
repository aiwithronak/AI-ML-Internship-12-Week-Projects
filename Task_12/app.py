from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Wine Cultivar Classifier", page_icon="🍇", layout="centered")
st.title("Wine Cultivar Classification")
st.write("Enter the chemical measurements to predict one of the three wine classes.")
st.caption("Educational capstone demo using a small public benchmark dataset.")

MODEL_PATH = ROOT / "best_wine_classifier.joblib"
if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train_capstone.py` first.")
    st.stop()

@st.cache_resource
def load_model():
    # capstone_utils is shipped in this same project folder for custom pipeline steps.
    return joblib.load(MODEL_PATH)

model = load_model()

defaults = {
    "alcohol": 13.0,
    "malic_acid": 2.3,
    "ash": 2.4,
    "alcalinity_of_ash": 19.0,
    "magnesium": 100.0,
    "total_phenols": 2.3,
    "flavanoids": 2.0,
    "nonflavanoid_phenols": 0.35,
    "proanthocyanins": 1.5,
    "color_intensity": 5.0,
    "hue": 1.0,
    "od280/od315_of_diluted_wines": 2.8,
    "proline": 750.0
}
labels = {0: "Class 0", 1: "Class 1", 2: "Class 2"}

with st.form("wine_form"):
    st.subheader("Chemical measurements")
    columns = st.columns(2)
    values = {}
    for i, (feature, default) in enumerate(defaults.items()):
        with columns[i % 2]:
            values[feature] = st.number_input(
                feature.replace("_", " ").replace("/", " / "),
                value=float(default),
                format="%.4f"
            )
    submitted = st.form_submit_button("Predict wine class", type="primary")

if submitted:
    sample = pd.DataFrame([values])
    predicted = int(model.predict(sample)[0])
    st.subheader("Prediction")
    st.success(f"Predicted class: {labels.get(predicted, str(predicted))}")
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(sample)[0]
        prob_df = pd.DataFrame({
            "Wine class": [labels.get(int(c), str(c)) for c in model.classes_],
            "Probability": probabilities
        })
        st.dataframe(prob_df, hide_index=True, use_container_width=True)
        st.bar_chart(prob_df.set_index("Wine class"))
    st.caption("Prediction is an educational demonstration, not a wine-authentication or quality certification.")
