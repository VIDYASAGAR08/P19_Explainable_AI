import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import shap
import joblib
from sklearn.preprocessing import LabelEncoder

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Explainable AI using SHAP",
    layout="wide"
)

st.title("Explainable AI using SHAP")
st.write("Customer Churn Prediction with SHAP Explanation")

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
df = pd.read_csv("churn.csv")

df.drop("customerID", axis=1, inplace=True)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Encode categorical features
label_encoders = {}

for column in df.columns:
    if df[column].dtype == "object":
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column].astype(str))
        label_encoders[column] = le

X = df.drop("Churn", axis=1)

# --------------------------------------------------
# Load Model
# --------------------------------------------------
model = joblib.load("shap_model.pkl")

# --------------------------------------------------
# Dataset Preview
# --------------------------------------------------
st.subheader("Dataset Preview")
st.dataframe(X.head())

# --------------------------------------------------
# Select Customer
# --------------------------------------------------
row_index = st.slider(
    "Select Customer Record",
    0,
    len(X)-1,
    0
)

input_data = X.iloc[[row_index]]

# --------------------------------------------------
# Prediction
# --------------------------------------------------
prediction = model.predict(input_data)[0]

probability = model.predict_proba(input_data)[0]

st.subheader("Prediction")

if prediction == 1:
    st.error("Prediction : Churn")
else:
    st.success("Prediction : No Churn")

st.write(f"Prediction Probability : {max(probability):.4f}")

# --------------------------------------------------
# Selected Customer
# --------------------------------------------------
st.subheader("Selected Customer Details")
st.dataframe(input_data)

# --------------------------------------------------
# SHAP Explainer
# --------------------------------------------------
explainer = shap.TreeExplainer(model)

shap_values = explainer(X)

# --------------------------------------------------
# SHAP Values
# --------------------------------------------------
single_explanation = shap_values[row_index]

values = single_explanation.values

# Handle binary classification output
if values.ndim == 2:
    values = values[:, 1]

shap_df = pd.DataFrame({
    "Feature": X.columns,
    "Feature Value": input_data.iloc[0].values,
    "SHAP Value": values
})

st.dataframe(shap_df)

# --------------------------------------------------
# Feature Importance
# --------------------------------------------------
st.subheader("Feature Importance")

importance_values = shap_values.values

if importance_values.ndim == 3:
    importance_values = importance_values[:, :, 1]

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": abs(importance_values).mean(axis=0)
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

st.dataframe(importance)

# --------------------------------------------------
# SHAP Feature Importance Plot
# --------------------------------------------------
st.subheader("SHAP Feature Importance Plot")

importance_values = shap_values.values

if importance_values.ndim == 3:
    importance_values = importance_values[:, :, 1]

importance = abs(importance_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
}).sort_values("Importance", ascending=False)

fig1, ax = plt.subplots(figsize=(10,6))

ax.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

ax.set_xlabel("Mean |SHAP Value|")
ax.set_ylabel("Features")
ax.set_title("Feature Importance")

plt.gca().invert_yaxis()

st.pyplot(fig1)

plt.close(fig1)

# --------------------------------------------------
# SHAP Summary Plot
# --------------------------------------------------
st.subheader("SHAP Summary Plot")

fig2 = plt.figure(figsize=(10,6))

summary_values = shap_values.values

if summary_values.ndim == 3:
    summary_values = summary_values[:, :, 1]

shap.summary_plot(
    summary_values,
    X,
    show=False
)

st.pyplot(fig2)

plt.close(fig2)

# --------------------------------------------------
# Completion Message
# --------------------------------------------------
st.success("Explainable AI Dashboard Loaded Successfully!")