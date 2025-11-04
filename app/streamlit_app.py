# app/streamlit_app.py
import sys
import os

# Add project root to sys.path so 'src' can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
from src.utils import load_pipeline
from src.preprocess import preprocess_features
from src import config

st.title("Telco Customer Churn Predictor")

# Load pipeline
preprocessor, model = load_pipeline()

# Input widgets
tenure = st.number_input("Tenure (months)", 0, 100, 12)
monthly = st.number_input("Monthly Charges", 0.0, 500.0, 70.0)
total = st.number_input("Total Charges", 0.0, 20000.0, 1000.0)
gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("SeniorCitizen", ["0", "1"])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
phoneservice = st.selectbox("PhoneService", ["Yes", "No"])
multiplelines = st.selectbox("MultipleLines", ["Yes", "No", "No phone service"])
internet = st.selectbox("InternetService", ["DSL", "Fiber optic", "No"])
onlinesecurity = st.selectbox("OnlineSecurity", ["Yes", "No", "No internet service"])
onlinebackup = st.selectbox("OnlineBackup", ["Yes", "No", "No internet service"])
device = st.selectbox("DeviceProtection", ["Yes", "No", "No internet service"])
techsupport = st.selectbox("TechSupport", ["Yes", "No", "No internet service"])
streamtv = st.selectbox("StreamingTV", ["Yes", "No", "No internet service"])
streammovies = st.selectbox("StreamingMovies", ["Yes", "No", "No internet service"])
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.selectbox("PaperlessBilling", ["Yes", "No"])
payment = st.selectbox("PaymentMethod", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])

# Create input dataframe
input_df = pd.DataFrame({
    'tenure':[tenure],
    'MonthlyCharges':[monthly],
    'TotalCharges':[total],
    'gender':[gender],
    'SeniorCitizen':[senior],
    'Partner':[partner],
    'Dependents':[dependents],
    'PhoneService':[phoneservice],
    'MultipleLines':[multiplelines],
    'InternetService':[internet],
    'OnlineSecurity':[onlinesecurity],
    'OnlineBackup':[onlinebackup],
    'DeviceProtection':[device],
    'TechSupport':[techsupport],
    'StreamingTV':[streamtv],
    'StreamingMovies':[streammovies],
    'Contract':[contract],
    'PaperlessBilling':[paperless],
    'PaymentMethod':[payment]
})

# Predict
if st.button("Predict Churn"):
    X_transformed = preprocess_features(input_df, fit_encoder=False, encoder=preprocessor)
    pred = model.predict(X_transformed)
    proba = model.predict_proba(X_transformed)[:,1][0]
    
    st.write(f"Predicted Churn: {'Yes' if pred[0]==1 else 'No'}")
    st.write(f"Probability of Churn: {proba:.2f}")
