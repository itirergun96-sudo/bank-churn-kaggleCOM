import streamlit as st
import pandas as pd
import joblib

# Model yükle
model = joblib.load("model.pkl")

st.title("Bank Marketing Prediction")

st.write("Enter customer information to predict campaign response.")

# Kullanıcı inputları
credit_score = st.number_input("Credit Score", 300, 900, 600)
age = st.number_input("Age", 18, 100, 30)
tenure = st.number_input("Tenure", 0, 10, 3)
balance = st.number_input("Balance", 0.0, 300000.0, 0.0)
products = st.number_input("Number of Products", 1, 4, 2)
salary = st.number_input("Estimated Salary", 0.0, 200000.0, 50000.0)

geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
gender = st.selectbox("Gender", ["Male", "Female"])
card = st.selectbox("Has Credit Card", [0, 1])
active = st.selectbox("Is Active Member", [0, 1])

# Input dataframe
input_data = pd.DataFrame({
    "CreditScore": [credit_score],
    "Geography": [geography],
    "Gender": [gender],
    "Age": [age],
    "Tenure": [tenure],
    "Balance": [balance],
    "NumOfProducts": [products],
    "HasCrCard": [card],
    "IsActiveMember": [active],
    "EstimatedSalary": [salary]
})

# Aynı encoding (LabelEncoder mantığı)
for col in input_data.select_dtypes(include="object").columns:
    input_data[col] = input_data[col].astype("category").cat.codes

# Tahmin
if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    result = "Customer WILL exit" if prediction == 1 else "Customer will NOT exit"
    st.success(result)
