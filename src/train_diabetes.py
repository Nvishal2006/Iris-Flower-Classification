# -*- coding: utf-8 -*-
"""
Train a healthcare diagnosis model (Diabetes) with Explainable AI (SHAP)
Artifacts saved:
  - models/diabetes_model.pkl
  - models/scaler.pkl
  - reports/metrics.txt
  - reports/roc_curve.png, 
  - reports/confusion_matrix.png
  - reports/shap_summary.png,
  - reports/shap_bar.png
If local CSV not found, downloads the Pima dataset automatically.
"""

import os
import io
import sys
import json
import math
import urllib.request
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer # need to know what is does
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline  # need to know
from sklearn.compose import ColumnTransformer # need to know
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, RocCurveDisplay, ConfusionMatrixDisplay, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight # need to know
import matplotlib.pyplot as plt
import joblib  # need to know

# Try to import xgboost, fallback to LogisticRegression if unavailable
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False

# -----------------------------
# Paths & constants
# -----------------------------
DATA_LOCAL = "data/pima_diabetes.csv"
DATA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
COLUMNS = [
    "Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin",
    "BMI","DiabetesPedigreeFunction","Age","Outcome"
]
SEED = 42  # need to know

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# -----------------------------
# Data loading
# -----------------------------
def load_data():
    if os.path.exists(DATA_LOCAL):
        df = pd.read_csv(DATA_LOCAL)
        # Ensure expected columns
        if "Outcome" not in df.columns and df.shape[1] == 9: # need to know
            df.columns = COLUMNS
        return df

    # Try download
    try:
        print("Downloading dataset...")
        with urllib.request.urlopen(DATA_URL) as resp:
            data = resp.read().decode("utf-8")  # need to know why utf-8 is used
        df = pd.read_csv(io.StringIO(data), header=None) # need to what does this line does
        df.columns = COLUMNS
        df.to_csv(DATA_LOCAL, index=False)
        print(f"Saved to {DATA_LOCAL}")
        return df
    except Exception as e:
        print(f"Could not download dataset automatically: {e}")
        print(f"Please place a CSV with columns {COLUMNS} at {DATA_LOCAL} and rerun.")
        sys.exit(1)

# -----------------------------
# EDA (quick summary)
# -----------------------------
def quick_eda(df):
    # Replace obvious "zeros-as-missing" for certain physiological columns
    zero_as_nan_cols = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
    df[zero_as_nan_cols] = df[zero_as_nan_cols].replace(0, np.nan)

    # Basic info
    eda = {
        "shape": df.shape,
        "target_distribution": df["Outcome"].value_counts().to_dict(),
        "missing_counts": df.isna().sum().to_dict(),
        "feature_stats": df.describe(include="all").to_dict()
    }
    with open("reports/eda_summary.json", "w") as f:
        json.dump(eda, f, indent=2)
    print("Saved EDA summary to reports/eda_summary.json")
    return df

# -----------------------------
# Preprocess & split
# -----------------------------
def preprocess_split(df):
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"].astype(int)

    num_features = list(X.columns)

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_transformer, num_features)],
        remainder="drop"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    return preprocessor, X_train, X_test, y_train, y_test, num_features

# -----------------------------
# Train models
# -----------------------------
def train_models(preprocessor, X_train, y_train):
    # class_weight for imbalance
    classes = np.unique(y_train)
    class_weights = compute_class_weight(
        class_weight="balanced", classes=classes, y=y_train
    )
    cw = {cls: w for cls, w in zip(classes, class_weights)}

    # Logistic Regression baseline
    logreg = Pipeline(steps=[
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=200, class_weight=cw, random_state=SEED))
    ])
    logreg.fit(X_train, y_train)

    # XGBoost (if available)
    xgb_model = None
    if XGB_AVAILABLE:
        xgb_model = Pipeline(steps=[
            ("prep", preprocessor),
            ("clf", xgb.XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                random_state=SEED,
                scale_pos_weight=float((y_train==0).sum())/max(1,(y_train==1).sum()),
                eval_metric="logloss",
            ))
        ])
        xgb_model.fit(X_train, y_train)

    return logreg, xgb_model

# -----------------------------
# Evaluate model
# -----------------------------
def evaluate(model, X_test, y_test, tag="model"):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
    }
    print(f"[{tag}] Metrics:", metrics)

    # Save text report
    with open(f"reports/metrics_{tag}.txt", "w") as f:
        f.write(json.dumps(metrics, indent=2))
        f.write("\n\n")
        f.write(classification_report(y_test, pred))

    # ROC curve
    RocCurveDisplay.from_predictions(y_test, proba)
    plt.title(f"ROC Curve - {tag}")
    plt.savefig(f"reports/roc_curve_{tag}.png", bbox_inches="tight", dpi=150)
    plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_test, pred)
    ConfusionMatrixDisplay(cm, display_labels=["No Diabetes","Diabetes"]).plot()
    plt.title(f"Confusion Matrix - {tag}")
    plt.savefig(f"reports/confusion_matrix_{tag}.png", bbox_inches="tight", dpi=150)
    plt.close()

    return metrics

# -----------------------------
# SHAP Explainability
# -----------------------------
def run_shap(model, X_train, X_test, feature_names, tag="model"):
    try:
        import shap
    except Exception as e:
        print("SHAP not installed or failed to import:", e)
        return

    # Extract trained classifier & preprocessor
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]

    # Transform features (imputed & scaled values)
    X_test_trans = prep.transform(X_test)
    X_train_trans = prep.transform(X_train)

    # Pick explainer based on model type
    if XGB_AVAILABLE and "XGBClassifier" in clf.__class__.__name__:
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_test_trans)
    else:
        # model-agnostic KernelExplainer (slower)
        background = shap.sample(X_train_trans, 200) if X_train_trans.shape[0] > 200 else X_train_trans
        explainer = shap.KernelExplainer(clf.predict_proba, background)
        shap_values = explainer.shap_values(X_test_trans, nsamples=200)

        # KernelExplainer returns list [class0, class1]; take class1
        if isinstance(shap_values, list) and len(shap_values) == 2:
            shap_values = shap_values[1]

    # Summary plot (beeswarm)
    shap.summary_plot(shap_values, X_test_trans, feature_names=feature_names, show=False)
    plt.title(f"SHAP Summary - {tag}")
    plt.savefig(f"reports/shap_summary_{tag}.png", bbox_inches="tight", dpi=150)
    plt.close()

    # Global importance bar
    shap.summary_plot(shap_values, X_test_trans, feature_names=feature_names, plot_type="bar", show=False)
    plt.title(f"SHAP Importance (Bar) - {tag}")
    plt.savefig(f"reports/shap_bar_{tag}.png", bbox_inches="tight", dpi=150)
    plt.close()

    # Save one local explanation as example
    try:
        idx = 0
        shap_values_single = shap_values[idx] if isinstance(shap_values, np.ndarray) else shap_values.values[idx]
        contrib = pd.Series(shap_values_single, index=feature_names).sort_values(key=np.abs, ascending=False)
        contrib.to_csv(f"reports/example_local_shap_{tag}.csv")
    except Exception:
        pass

# -----------------------------
# Save best model
# -----------------------------
def save_artifacts(model, preprocessor, tag):
    # Extract and save scaler separately for app inputs
    scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    joblib.dump(model, f"models/diabetes_model_{tag}.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    print(f"Saved model to models/diabetes_model_{tag}.pkl and scaler to models/scaler.pkl")

# -----------------------------
# Main
# -----------------------------
def main():
    df = load_data()
    df = quick_eda(df)

    preprocessor, X_train, X_test, y_train, y_test, feat_names = preprocess_split(df)
    logreg, xgb_model = train_models(preprocessor, X_train, y_train)

    # Evaluate both; choose best by ROC-AUC
    results = {}
    results["logreg"] = evaluate(logreg, X_test, y_test, tag="logreg")
    best_model = logreg
    best_tag = "logreg"

    if xgb_model is not None:
        results["xgb"] = evaluate(xgb_model, X_test, y_test, tag="xgb")
        if results["xgb"]["roc_auc"] >= results["logreg"]["roc_auc"]:
            best_model = xgb_model
            best_tag = "xgb"

    # SHAP on best
    run_shap(best_model, X_train, X_test, feat_names, tag=best_tag)

    # Save artifacts
    save_artifacts(best_model, preprocessor, tag=best_tag)

    # Write combined metrics
    with open("reports/metrics.txt", "w") as f:
        f.write(json.dumps(results, indent=2))
    print("All done. Check the 'reports/' folder for charts and 'models/' for artifacts.")

if __name__ == "__main__":
    main()
