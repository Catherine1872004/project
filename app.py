import streamlit as st
import numpy as np
import joblib
import base64

# Load the saved model
loaded_model = joblib.load("breast_cancer_model.pkl")

# ---------------- BACKGROUND FUNCTION ----------------
def add_bg_from_local(breast_cancer_bg):
    with open(breast_cancer_bg, "rb") as f:
        encoded_string = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:breast_cancer_bg/png;base64,{encoded_string}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# ---------------- SAFE FLOAT INPUT FUNCTION ----------------
def safe_float_input(label, default="0.00000"):
    """Safely get float input from user (returns 0.0 if blank or invalid)."""
    val = st.text_input(label, default)
    try:
        return float(val)
    except ValueError:
        return 0.0   # fallback if user deletes or types invalid

# Call background function
add_bg_from_local("breast_cancer_bg.png")
# --------------------------------------------------------

# Title
st.title("🩺 Breast Cancer Prediction App (20 Features)")
st.write("Enter the **19 selected features** below to predict whether the tumor is Benign or Malignant.")

# ---------------- INPUT FIELDS ----------------
radius_mean = safe_float_input("Radius Mean")
texture_mean = safe_float_input("Texture Mean")
perimeter_mean = safe_float_input("Perimeter Mean")
area_mean = safe_float_input("Area Mean")
smoothness_mean = safe_float_input("Smoothness Mean")
compactness_mean = safe_float_input("Compactness Mean")
concavity_mean = safe_float_input("Concavity Mean")
concave_points_mean = safe_float_input("Concave Points Mean")
symmetry_mean = safe_float_input("Symmetry Mean")
fractal_dimension_mean = safe_float_input("fractal Dimension Mean")

radius_worst = safe_float_input("Radius Worst")
texture_worst = safe_float_input("Texture Worst")
perimeter_worst = safe_float_input("Perimeter Worst")
area_worst = safe_float_input("Area Worst")
smoothness_worst = safe_float_input("Smoothness Worst")
compactness_worst = safe_float_input("Compactness Worst")
concavity_worst = safe_float_input("Concavity Worst")
concave_points_worst = safe_float_input("Concave Points Worst")
symmetry_worst = safe_float_input("Symmetry Worst")
fractal_dimension_wrost  = safe_float_input("Fractal Dimension Worst")
# ---------------- COLLECT INPUTS ----------------
# ⚠️ Ensure the order matches the training model features!
input_data = (
    radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean,
    compactness_mean, concavity_mean, concave_points_mean, symmetry_mean,fractal_dimension_mean,
    radius_worst, texture_worst, perimeter_worst, area_worst,
    smoothness_worst, compactness_worst, concavity_worst,
    concave_points_worst, symmetry_worst,fractal_dimension_wrost
)

# ---------------- PREDICTION ----------------
if st.button("🔍 Predict"):
    input_data_as_numpy_array = np.asarray(input_data).reshape(1, -1)
    prediction = loaded_model.predict(input_data_as_numpy_array)

    if prediction[0] == 0:
        st.success("✅ The tumor is **Benign** (not cancer).")
    else:
        st.error("⚠️ The tumor is **Malignant** (cancer).")
