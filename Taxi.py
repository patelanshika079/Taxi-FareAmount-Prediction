import streamlit as st
import pandas as pd
import pickle
from datetime import datetime

model = pickle.load(open("model.pkl", "rb"))

st.title("🚖 Taxi Fare Prediction App")

# Inputs
passenger_count = st.number_input("Passenger Count", min_value=0, step=1)

trip_distance_km = st.number_input("Trip Distance (km)", min_value=0.0, step=0.1)

trip_duration_min = st.number_input("Trip Duration (min)", min_value=0.0, step=0.1)

pickup_zone = st.selectbox("Pickup Zone",["Suburb", "Business District", "Residential", "Railway Station", "Mall", "Airport"])

vehicle_type = st.selectbox("Vehicle Type",["SUV", "Mini", "Sedan", "Auto"])

payment_method = st.selectbox("Payment Method",["Cash", "UPI", "Card", "Wallet"])

date = st.date_input("Pickup Date")
time = st.time_input("Pickup Time")

if st.button("Predict Fare"):
    
    dt = datetime.combine(date, time)

    input_df = pd.DataFrame([{
        "passenger_count": passenger_count,
        "trip_distance_km": trip_distance_km,
        "trip_duration_min": trip_duration_min,
        "pickup_zone": pickup_zone,
        "vehicle_type": vehicle_type,
        "payment_method": payment_method,
        "hour": dt.hour,
        "weekday": dt.weekday(),
        "month": dt.month
    }])

    prediction = model.predict(input_df)

    st.success(f"💰 Predicted Fare: ₹ {prediction[0]:.2f}")
    st.balloons()
