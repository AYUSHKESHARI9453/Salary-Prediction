"""
Salary Prediction - Streamlit Web Application

A simple UI for predicting salary based on Years of Experience,
Education Level, and Age. Loads the trained model from pickle.
"""

import pickle
from pathlib import Path

import numpy as np
import streamlit as st

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "model" / "salary_model.pkl"

# Education levels (must match training data)
EDUCATION_LEVELS = ["High School", "Bachelor's", "Master's", "PhD"]


def load_model():
    """Load trained model and encoders from pickle file."""
    if not MODEL_PATH.exists():
        st.error(
            "Model not found. Please run `python model/train_model.py` first to train "
            "and save the model."
        )
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict_salary(
    years_experience: float,
    education_level: str,
    age: int,
    model_data: dict,
) -> float:
    """
    Predict salary given years of experience, education level, and age.

    Args:
        years_experience: Number of years of work experience
        education_level: One of "High School", "Bachelor's", "Master's", "PhD"
        age: Age in years
        model_data: Dict with 'model' and 'encoders' keys

    Returns:
        Predicted salary value
    """
    model = model_data["model"]
    le = model_data["encoders"]["education"]
    try:
        education_encoded = le.transform([education_level])[0]
    except ValueError:
        education_encoded = le.transform(["Bachelor's"])[0]
    X = np.array([[years_experience, education_encoded, age]])
    return float(model.predict(X)[0])


def main():
    """Run the Streamlit app."""
    st.set_page_config(page_title="Salary Prediction", page_icon="💰", layout="centered")

    st.title("💰 Salary Prediction")
    st.markdown("Predict salary based on **Years of Experience**, **Education Level**, and **Age**.")

    # Load model
    model_data = load_model()
    if model_data is None:
        st.stop()

    # Input fields
    col1, col2, col3 = st.columns(3)

    with col1:
        years_experience = st.number_input(
            "Years of Experience",
            min_value=0.0,
            max_value=50.0,
            value=5.0,
            step=0.5,
            help="Number of years of professional experience",
        )

    with col2:
        education_level = st.selectbox(
            "Education Level",
            options=EDUCATION_LEVELS,
            index=1,
            help="Highest level of education completed",
        )

    with col3:
        age = st.number_input(
            "Age",
            min_value=18,
            max_value=70,
            value=30,
            step=1,
            help="Age in years",
        )

    # Predict button
    if st.button("Predict Salary", type="primary", use_container_width=True):
        predicted_salary = predict_salary(years_experience, education_level, age, model_data)
        st.success(f"### Predicted Salary: **${predicted_salary:,.2f}**")

    # Footer info
    st.markdown("---")
    st.caption("Built with Linear Regression • Trained on synthetic salary data")


if __name__ == "__main__":
    main()
