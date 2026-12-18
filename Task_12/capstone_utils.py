import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

TARGET = "target"
ID_COLUMN = "record_id"

def add_engineered_features(frame):
    """Add deterministic domain-inspired ratios; uses input features only."""
    data = frame.copy()
    eps = 1e-9
    data["phenolics_ratio"] = data["total_phenols"] / (data["flavanoids"] + eps)
    data["alcohol_to_malic_ratio"] = data["alcohol"] / (data["malic_acid"] + eps)
    data["color_to_proline_ratio"] = data["color_intensity"] / (data["proline"] + eps)
    data["phenolic_sum"] = (
        data["total_phenols"] + data["flavanoids"] + data["nonflavanoid_phenols"]
    )
    return data

def make_pipeline(classifier, k="all"):
    from sklearn.preprocessing import FunctionTransformer
    return Pipeline([
        ("feature_engineering", FunctionTransformer(add_engineered_features, validate=False)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("feature_selection", SelectKBest(score_func=f_classif, k=k)),
        ("model", classifier)
    ])

def original_feature_names():
    return [
        "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium",
        "total_phenols", "flavanoids", "nonflavanoid_phenols",
        "proanthocyanins", "color_intensity", "hue",
        "od280/od315_of_diluted_wines", "proline"
    ]
