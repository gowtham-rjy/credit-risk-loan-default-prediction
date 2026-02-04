%%writefile app.py

import streamlit as st
import pandas as pd
import joblib

# Load saved files
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")

st.set_page_config(page_title="Credit Risk Prediction", layout="centered")

st.title("🏦 Credit Risk / Loan Default Prediction")
st.write("Enter customer details to predict loan default risk")

st.divider()

# ---- USER INPUT ----
age = st.number_input("Age", 18, 100, 30)
credit_amount = st.number_input("Credit Amount", 100, 20000, 3000)
duration = st.number_input("Loan Duration (months)", 1, 72, 24)

sex = st.selectbox("Sex", ["male", "female"])
housing = st.selectbox("Housing", ["own", "rent", "free"])

# ---- INPUT DATA ----
input_data = {
    "Age": age,
    "Credit amount": credit_amount,
    "Duration": duration,
    "Sex_male": 1 if sex == "male" else 0,
    "Housing_own": 1 if housing == "own" else 0,
    "Housing_rent": 1 if housing == "rent" else 0,
}

input_df = pd.DataFrame([input_data])

# Add missing columns
for col in features:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[features]

# ---- PREDICTION ----
if st.button("🔍 Predict Risk"):
    scaled_input = scaler.transform(input_df)
    prob = model.predict_proba(scaled_input)[0][1]
    risk_score = round(prob * 100, 2)

    if risk_score <= 30:
        risk = "🟢 Low Risk"
    elif risk_score <= 60:
        risk = "🟡 Medium Risk"
    else:
        risk = "🔴 High Risk"

    st.subheader("📊 Prediction Result")
    st.write(f"Default Probability: **{risk_score}%**")
    st.write(f"Risk Category: **{risk}**")
