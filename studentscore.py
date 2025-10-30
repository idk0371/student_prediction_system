# -*- coding: utf-8 -*-


import streamlit as st
import numpy as np
import tensorflow as tf
import joblib
import pandas as pd
import os

# Configure page only once, right at the start
#st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")


# Load trained model and saved scaler
BASE_DIR = os.path.dirname(__file__)
model = tf.keras.models.load_model(os.path.join(BASE_DIR, "student_lstm_model.h5"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))  # <-- Use the original scaler

st.title("🎓 Student Exam Pass/Fail Predictor")
st.write("This system predicts whether a studen has earned the eligibility for the main exam based on lab performance across four subjects.")
st.write("Enter Student and the batch they belong to as well as the Lab Marks (Out Of 50).")


#batch and student dropdowns
st.subheader("Select Batch and Student")

batch = st.selectbox("Select Batch", ["B1", "B2", "B3"])
student = st.selectbox("Select Student", [f"Student {i+1}" for i in range(50)])


# Input fields
Lab1 = st.number_input("Data Science Lab", 0, 50, 25)
Lab2 = st.number_input("Recent Open Source Lab (ROSPL)", 0, 50, 25)
Lab3 = st.number_input("Secure Application Development Lab (SAD)", 0, 50, 25)
Lab4 = st.number_input("Internet Of Everything (IOE)", 0, 50, 25)


if st.button("Predict"):
    # Prepare input array in same order as training
    X_input = np.array([[Lab1, Lab2, Lab3, Lab4]], dtype=float)
    
    # Use transform, not fit_transform
    X_scaled = scaler.transform(X_input)
    X_scaled = X_scaled.reshape((1, X_scaled.shape[1], 1))
    
    # Predict
    y_pred = float(model.predict(X_scaled)[0][0])
    result = "✅ PASS" if y_pred > 0.5 else "❌ FAIL"
    
    #save record
    record = {
        "Batch": batch,
        "Student": student,
        "Lab1": Lab1,
        "Lab2": Lab2,
        "Lab3": Lab3,
        "Lab4": Lab4,
        "Predictions": result,
        "Confidence": round(y_pred, 2)
        }
    
    file_path = os.path.join(os.path.dirname(__file__), "student_predictions.csv")
    df = pd.DataFrame([record])
    
    if os.path.exists(file_path):
        df.to_csv(file_path, mode='a', header=False, index=False)
    else:
        df.to_csv(file_path, index=False)
    

    # Display results
    st.subheader("Prediction Result")
    if y_pred > 0.5:
        st.success(f"{result} (Confidence: {y_pred:.2f})")
    else:
        st.error(f"{result} (Confidence: {y_pred:.2f})")
    
    
    st.info("Result saved Successfully")