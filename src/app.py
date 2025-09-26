# -*- coding: utf-8 -*-
"""
Streamlit app for Diabetes Diagnosis with SHAP-based explanations
Run: streamlit run app.py
Requires: models/diabetes_model_*.pkl + models/scaler.pkl (from train_diabetes.py)
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Feature schema (order must match training)
FEATURES = [
    "Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin",
    "BMI","DiabetesPedigreeFunction","Age"
]

# Load best available model
def load_model():
    # prefer xgb if present
    paths = [
        "models/diabetes_model_xgb.pkl",
        "models/diabetes_model_logreg.pkl",
    ]
    for p in paths:
        if os.path.exists(p):
            return joblib.load(p), p
    st.error("Model not found. Please run train_diabetes.py first.")
    st.stop()

def main():
    st.set_page_config(page_title="Healthcare Diagnosis (Diabetes) with XAI", layout="centered")
    st.title("🩺 Healthcare Disease Diagnosis — Diabetes (with Explainable AI)")
    st.write("Enter patient features to predict diabetes risk and see top contributing factors.")

    model, model_path = load_model()
    st.caption(f"Loaded model: `{os.path.basename(model_path)}`")

    # Collect inputs
    with st.form("patient_form"):
        c1, c2 = st.columns(2)
        Pregnancies = c1.number_input("Pregnancies", min_value=0, max_value=20, value=2)
        Glucose = c2.number_input("Glucose (mg/dL)", min_value=0, max_value=300, value=120)
        BloodPressure = c1.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70)
        SkinThickness = c2.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20)
        Insulin = c1.number_input("Insulin (mu U/ml)", min_value=0, max_value=1000, value=80)
        BMI = c2.number_input("BMI", min_value=0.0, max_value=80.0, value=28.5, step=0.1)
        DiabetesPedigreeFunction = c1.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.3, step=0.01)
        Age = c2.number_input("Age (years)", min_value=10, max_value=100, value=35)

        submitted = st.form_submit_button("Predict")

    if submitted:
        x = pd.DataFrame([[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
                           BMI, DiabetesPedigreeFunction, Age]], columns=FEATURES)

        # Prediction
        proba = model.predict_proba(x)[0,1]
        pred = int(proba >= 0.5)

        st.subheader("Prediction")
        st.metric(
            label="Probability of Diabetes",
            value=f"{proba*100:.1f}%",
            delta="High Risk" if pred==1 else "Low Risk",
            delta_color="inverse" if pred==0 else "normal"
        )
        st.caption("Threshold: 0.50 (adjust in code for clinical preferences)")

        # Explainability (local contributions)
        try:
            import shap
            # Retrieve trained steps
            prep = model.named_steps["prep"]
            clf = model.named_steps["clf"]

            x_trans = prep.transform(x)

            if "XGBClassifier" in clf.__class__.__name__:
                explainer = shap.TreeExplainer(clf)
                sv = explainer.shap_values(x_trans)
                # xgboost returns array, single row -> (n_features,)
                local = sv[0] if isinstance(sv, np.ndarray) else sv.values[0]
            else:
                # KernelExplainer for logistic regression
                # Use a tiny background (mean of features) to keep it fast
                bg = np.zeros_like(x_trans) + x_trans.mean(axis=0)
                explainer = shap.KernelExplainer(clf.predict_proba, bg)
                sv = explainer.shap_values(x_trans, nsamples=200)
                # Take class-1 explanations if list
                if isinstance(sv, list) and len(sv)==2:
                    local = sv[1][0]
                else:
                    local = sv[0]

            contrib = pd.Series(local, index=FEATURES).sort_values(key=np.abs, ascending=False)
            st.subheader("Top Contributing Features (this patient)")
            st.dataframe(contrib.to_frame("SHAP contribution").round(4))

        except Exception as e:
            st.warning(f"Explainability unavailable: {e}")

        st.divider()
        st.write("**Disclaimer:** Educational demo. Not a medical device. Consult qualified clinicians for any medical decisions.")

if __name__ == "__main__":
    main()
