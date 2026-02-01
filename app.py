import streamlit as st
import pandas as pd
import joblib
import numpy as np
import base64

# Page Config
st.set_page_config(
    page_title="BMW Price Predictor",
    page_icon="🚗",
    layout="centered"
)

# Custom CSS for aesthetics
st.markdown("""
<style>
    .main {
        background-color: #f5f5f5;
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }
    .stButton>button {
        color: white;
        background-color: #0066b1; /* BMW Blue */
        border: none;
        border-radius: 5px;
        padding: 10px 24px;
        font-size: 16px;
        font-weight: 600;
    }
    .stButton>button:hover {
        background-color: #004c8c;
    }
    h1 {
        color: #1c1c1c;
        font-weight: 700;
        text-align: center;
        padding-bottom: 20px;
    }
    h2, h3 {
        color: #333;
    }
    .prediction-box {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-top: 20px;
    }
    .prediction-text {
        font-size: 24px;
        font-weight: bold;
        color: #0066b1;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("<h1>🚗 BMW Used Car Price Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #666;'>Enter the vehicle details below to estimate its market value.</p>", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load('models/best_model.pkl')

@st.cache_data
def load_data_options():
    df = pd.read_csv('data/bmw.csv')
    options = {}
    options['model'] = sorted(df['model'].str.strip().unique())
    options['transmission'] = sorted(df['transmission'].str.strip().unique())
    options['fuelType'] = sorted(df['fuelType'].str.strip().unique())
    return options

try:
    model = load_model()
    options = load_data_options()
except FileNotFoundError:
    st.error("Model or Data file not found. Please ensure 'data/bmw.csv' exists and you have run 'src/train.py' to generate the model.")
    st.stop()

# Input Form
with st.container():
    st.markdown("### Vehicle Details")
    col1, col2 = st.columns(2)
    
    with col1:
        car_model = st.selectbox("Model", options['model'])
        year = st.number_input("Year", min_value=1990, max_value=2024, value=2018, step=1)
        transmission = st.selectbox("Transmission", options['transmission'])
        fuel_type = st.selectbox("Fuel Type", options['fuelType'])
        
    with col2:
        mileage = st.number_input("Mileage", min_value=0, value=20000, step=1000)
        engine_size = st.number_input("Engine Size (L)", min_value=0.0, value=2.0, step=0.1)
        mpg = st.number_input("MPG (Miles per Gallon)", min_value=0.0, value=50.0, step=0.1)
        tax = st.number_input("Road Tax (£)", min_value=0, value=145, step=5)

    # Predict Button
    if st.button("Predict Price", use_container_width=True):
        # Create input dataframe
        input_data = pd.DataFrame({
            'model': [car_model],
            'year': [year],
            'transmission': [transmission],
            'mileage': [mileage],
            'fuelType': [fuel_type],
            'tax': [tax],
            'mpg': [mpg],
            'engineSize': [engine_size]
        })
        
        # Predict
        try:
            prediction = model.predict(input_data)[0]
            
            st.markdown(f"""
            <div class='prediction-box'>
                <h3>Estimated Price</h3>
                <p class='prediction-text'>£{prediction:,.2f}</p>
            </div>
            """, unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")

# Footer
st.markdown("---")
st.markdown("<div style='text-align: center; color: #999; font-size: 12px;'>Powered by Google Antigravity & Streamlit</div>", unsafe_allow_html=True)
