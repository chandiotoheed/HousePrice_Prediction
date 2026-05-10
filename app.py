import pandas as pd
import streamlit as st
import joblib
import numpy as np

# -----------------------------
# LOAD MODEL
# -----------------------------
model = joblib.load("house_price_prediction.pkl")

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="House Price Predictor", layout="centered")

# -----------------------------
# BACKGROUND IMAGE CSS
# -----------------------------
def add_bg_from_url():
    st.markdown(
        """
        <style>
        .stApp {
            background-image: url("https://images.unsplash.com/photo-1568605114967-8130f3a36994");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }

        /* dark overlay */
        .stApp::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0,0,0,0.55);
            z-index: 0;
        }

        .block-container {
            position: relative;
            z-index: 1;
        }

        h1, h2, h3, p {
            color: white;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

add_bg_from_url()

# TITLE

st.title("🏠 House Price Prediction App")
st.markdown("Predict house price instantly using Machine Learning 🚀")

# -----------------------------
# INPUTS
# -----------------------------
area = st.number_input("Area (sq ft)", 500, 20000, 1500)

bedrooms = st.number_input("Bedrooms",min_value=1, max_value=10, value=3)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=6, value=2)
stories = st.number_input("Stories", min_value=1, max_value=4, value=1)

mainroad = st.selectbox("Main Road Access", ["yes", "no"])
guestroom = st.selectbox("Guest Room", ["yes", "no"])
airconditioning = st.selectbox("Air Conditioning", ["yes", "no"])

parking = st.number_input("Parking Spaces", 0, 5, 1)
prefarea = st.checkbox("Preferred Area", ["yes", "no"])


# derived feature
total_rooms = bedrooms + bathrooms + stories

# -----------------------------
# ENCODING
# -----------------------------
def encode(val):
    return 1 if val == "yes" else 0

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("🔮 Predict Price"):

    input_data = np.array([[
        area,
        bathrooms,
        total_rooms,
        encode(airconditioning),
        stories,
        bedrooms,
        parking,
        encode(prefarea),
        encode(mainroad),
        encode(guestroom)
    ]])

    prediction = model.predict(input_data)[0]

    st.success(f"💰 Estimated House Price: PKR {prediction:,.2f}")

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
