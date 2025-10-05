import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# --- Load Data ---
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_enrollment_data.csv")
    forecast = pd.read_csv("forecast_results.csv")
    model = joblib.load("classification_model.pkl")
    return df, forecast, model

full_data, forecast, clf = load_data()

# --- App Layout ---
st.set_page_config(page_title="University Project", layout="wide")
st.title("🎓 University Enrollment Dashboard")

# --- Tabs ---
tab1, tab2, tab3 = st.tabs(["📁 Dataset", "🔮 Forecast", "🤖 Classification"])

# --- Tab 1: Dataset ---
with tab1:
    st.header("Cleaned Enrollment Data")
    st.dataframe(full_data)

    st.subheader("Grade Distribution")
    grade_counts = full_data["grade"].value_counts()
    st.bar_chart(grade_counts)

# --- Tab 2: Forecast ---
with tab2:
    st.header("Enrollment Forecast")
    st.line_chart(forecast[["ds", "yhat"]].set_index("ds"))

    st.write("Confidence intervals:")
    st.line_chart(forecast[["ds", "yhat_lower", "yhat_upper"]].set_index("ds"))

# --- Tab 3: Classification ---
with tab3:
    st.header("Grade Prediction")
    st.write("Model: Random Forest Classifier")

    # Input features
    credits = st.slider("Course Credits", 1, 5, 3)
    major = st.selectbox("Major", full_data["major"].unique())
    department = st.selectbox("Department", full_data["department"].unique())
    semester = st.selectbox("Semester", full_data["semester"].unique())

    # Encode input
    input_df = pd.DataFrame({
        "credits": [credits],
        "major": [major],
        "department": [department],
        "semester": [semester]
    })
    input_encoded = pd.get_dummies(input_df)
    input_encoded = input_encoded.reindex(columns=clf.feature_names_in_, fill_value=0)

    # Predict
    prediction = clf.predict(input_encoded)[0]
    st.success(f"Predicted GPA Band: **{prediction}**")