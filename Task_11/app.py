from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from ml_utils import add_engineered_features  # Ensures custom transformer is importable.

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "best_churn_pipeline.joblib"

st.set_page_config(page_title="Customer Churn Risk Demo", page_icon="📊", layout="centered")
st.title("Customer Churn Prediction")
st.caption("Task 11 demonstration app — enter customer details to receive a model prediction.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python train_and_tune.py` first.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

with st.form("customer_input"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        tenure = st.number_input("Tenure (months)", min_value=1, max_value=120, value=18)
        monthly = st.number_input("Monthly charges", min_value=0.0, max_value=1000.0, value=85.0)
        support = st.number_input("Support tickets", min_value=0, max_value=50, value=2)
        contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet service", ["Fiber", "DSL", "None"])
    with col2:
        payment = st.selectbox("Payment method", ["Card", "Bank transfer", "E-wallet"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        streaming = st.selectbox("Streaming service", ["Yes", "No"])
        phone = st.selectbox("Phone service", ["Yes", "No"])
    submitted = st.form_submit_button("Predict churn risk", type="primary")

if submitted:
    row = pd.DataFrame([{
        "age": age,
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "support_tickets": support,
        "contract_type": contract,
        "internet_service": internet,
        "payment_method": payment,
        "paperless_billing": paperless,
        "streaming": streaming,
        "phone_service": phone
    }])
    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0, 1])
    st.subheader("Prediction")
    st.metric("Estimated churn probability", f"{probability:.1%}")
    if prediction == 1:
        st.warning("Model prediction: Higher churn risk")
    else:
        st.success("Model prediction: Lower churn risk")
    st.caption("Educational demonstration only. Predictions are based on synthetic training data and should not guide real customer decisions.")
