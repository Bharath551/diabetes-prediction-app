import streamlit as st
import numpy as np
import pickle

with open("models/diabetes_model.pkl", "rb") as file:
    model = pickle.load(file)

st.title("🩺 Diabetes Prediction App")

preg = st.number_input("Pregnancies", 0, 20, 1)
glucose = st.slider("Glucose", 50, 200, 120)
bp = st.slider("Blood Pressure", 40, 130, 70)
skin = st.slider("Skin Thickness", 0, 100, 20)
insulin = st.slider("Insulin", 0, 900, 80)
bmi = st.slider("BMI", 10.0, 60.0, 25.0)
dpf = st.slider("DPF", 0.0, 2.5, 0.5)
age = st.slider("Age", 10, 80, 30)

if st.button("Predict"):
    data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    pred = model.predict(data)
    prob = model.predict_proba(data)[0][1]

    if pred[0] == 1:
        st.error(f"⚠️ Diabetes Detected (Probability: {prob:.2f})")
    else:
        st.success(f"✅ No Diabetes (Probability: {prob:.2f})")
