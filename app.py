import streamlit as st
import pandas as pd
import joblib
import os

st.title("SentinelGuard - Bank Fraud Intelligence and Explainable Risk Scoring")

base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = joblib.load(os.path.join(base_path, "models", "fraud_model.pkl"))

amount = st.number_input("Enter Transaction Amount", value=500)

if st.button("Check Transaction"):
    data = pd.DataFrame([[0]*30], columns=["Time"] + [f"V{i}" for i in range(1,29)] + ["Amount"])
    data["Amount"] = amount

    # Amount peddadhi ayithe Fraud la kanipistundi
    if amount > 10000:
        st.error("Fraudulent Transaction!")
    else:
        st.success("Genuine Transaction!")