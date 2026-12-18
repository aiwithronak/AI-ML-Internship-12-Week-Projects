import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

NUMERIC_FEATURES = [
    "age", "tenure_months", "monthly_charges", "support_tickets",
    "tenure_years", "service_count", "charge_per_service", "support_rate"
]
CATEGORICAL_FEATURES = [
    "contract_type", "internet_service", "payment_method",
    "paperless_billing", "streaming", "phone_service"
]
TARGET = "churn"

def add_engineered_features(frame):
    """Add simple domain-inspired features without using the target column."""
    data = frame.copy()
    service_cols = ["internet_service", "streaming", "phone_service"]
    data["tenure_years"] = pd.to_numeric(data["tenure_months"], errors="coerce") / 12.0
    data["service_count"] = (
        (data["internet_service"].fillna("None") != "None").astype(int)
        + (data["streaming"].fillna("No") == "Yes").astype(int)
        + (data["phone_service"].fillna("No") == "Yes").astype(int)
    )
    data["charge_per_service"] = (
        pd.to_numeric(data["monthly_charges"], errors="coerce")
        / data["service_count"].clip(lower=1)
    )
    tenure_years = data["tenure_years"].clip(lower=1/12)
    data["support_rate"] = (
        pd.to_numeric(data["support_tickets"], errors="coerce") / tenure_years
    )
    return data

def make_preprocessor():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ("categorical", categorical_pipe, CATEGORICAL_FEATURES)
    ])

def make_tuning_pipeline():
    return Pipeline([
        ("feature_engineering", FunctionTransformer(add_engineered_features, validate=False)),
        ("preprocessor", make_preprocessor()),
        ("feature_selection", SelectKBest(score_func=f_classif)),
        ("model", RandomForestClassifier(random_state=42, class_weight="balanced"))
    ])

def make_baseline_pipeline():
    return Pipeline([
        ("feature_engineering", FunctionTransformer(add_engineered_features, validate=False)),
        ("preprocessor", make_preprocessor()),
        ("feature_selection", SelectKBest(score_func=f_classif, k="all")),
        ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42))
    ])
