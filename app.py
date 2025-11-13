


import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder


@st.cache_resource
def train_model():
    data = pd.read_csv("air_pollution_data.csv")

    # Encode cbwd
    le = LabelEncoder()
    data['cbwd'] = le.fit_transform(data['cbwd'])

    # Features & Target
    features = ['DEWP', 'TEMP', 'PRES', 'cbwd', 'Iws', 'Is', 'Ir']
    X = data[features]
    y = data['pm2.5']

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X, y)

    return model, le

model, le = train_model()


st.set_page_config(page_title="Air Pollution Predictor", page_icon="🌤️", layout="centered")
st.title(" Air Pollution Level Prediction")
st.markdown("### Predict PM2.5 concentration based on weather data")


col1, col2 = st.columns(2)

with col1:
    dewp = st.number_input("Dew Point (°C)", -20.0, 25.0, 5.0)
    temp = st.number_input("Temperature (°C)", -10.0, 40.0, 25.0)
    pres = st.number_input("Pressure (hPa)", 980.0, 1030.0, 1010.0)

with col2:
    cbwd_label = st.selectbox("Wind Direction", ["NW", "NE", "SE", "SW"])
    iws = st.slider("Wind Speed (m/s)", 0.0, 6.0, 2.5)
    is_snow = st.selectbox("Snow Present?", [0, 1])
    is_rain = st.selectbox("Rain Present?", [0, 1])


cbwd = le.transform([cbwd_label])[0]


if st.button("Predict Air Pollution Level"):
    input_data = np.array([[dewp, temp, pres, cbwd, iws, is_snow, is_rain]])
    prediction = model.predict(input_data)[0]

    st.subheader(f"Predicted PM2.5 Level: {prediction:.2f}")

    # Health Category
    if prediction <= 50:
        status = " Good"
    elif prediction <= 100:
        status = " Moderate"
    elif prediction <= 150:
        status = " Unhealthy for Sensitive Groups"
    elif prediction <= 200:
        status = " Unhealthy"
    elif prediction <= 300:
        status = " Very Unhealthy"
    else:
        status = " Hazardous"

    st.markdown(f"### Air Quality Status: **{status}**")

   
    if prediction <= 100:
        st.success(" Air quality is acceptable.")
    else:
        st.warning(" Air pollution may cause health problems — stay safe indoors.")


st.markdown("---")
st.caption("Developed by Chaya | AI & ML Project")
