import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# ---------------------------------------------
# 🩺 EARLY PREDICTION OF LATE-ONSET SEPSIS APP
# ---------------------------------------------

st.set_page_config(page_title="Sepsis Detection Dashboard", layout="wide")
st.title("🩸 Early Sepsis Prediction for Premature Infants")

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load("tuned_random_forest_model.pkl")

model = load_model()

# File upload section
uploaded_file = st.file_uploader("📂 Upload Infant Vitals CSV File", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.success("✅ File uploaded successfully!")
    st.write("### Sample Data")
    st.dataframe(data.head())

    # Drop label/id columns to prepare input
    X = data.drop(columns=["SepsisLabel", "PatientID"], errors="ignore")

    # Predict
    y_pred = model.predict(X)
    data["Predicted_Sepsis"] = y_pred

    # Display affected infants
    sepsis_cases = data[data["Predicted_Sepsis"] == 1]
    st.subheader("⚠️ Predicted Sepsis Cases")
    if not sepsis_cases.empty:
        st.error(f"{len(sepsis_cases)} infants predicted to develop sepsis!")
        st.dataframe(sepsis_cases)
    else:
        st.success("✅ No infants predicted with sepsis.")

    # Confusion matrix visualization (if true labels exist)
    if "SepsisLabel" in data.columns:
        st.subheader("📊 Confusion Matrix")
        cm = confusion_matrix(data["SepsisLabel"], data["Predicted_Sepsis"])
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Pred No","Pred Yes"],
                    yticklabels=["Actual No","Actual Yes"], ax=ax)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        st.pyplot(fig)

        st.subheader("📋 Classification Report")
        st.text(classification_report(data["SepsisLabel"], data["Predicted_Sepsis"]))
