import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_icon='💦',
    page_title='Drought model',
    initial_sidebar_state="expanded"
)

st.header("Drought Prediction Model💦")
st.markdown(":red[Using the Random Forest Classifier to predict drought occurance.]")

#navigation
home,dataset = st.tabs(['Home','Data Set'])

with home:
    with st.form(key='RFC_FORM'):
        rainfall_annual = st.text_input(label='Rain')
        temperature_avg = st.text_input(label='Average Temperature')
        ndvi = st.text_input(label='NDVI')
        spi_3 = st.text_input(label='SP1_3')
        spi_6 = st.text_input(label='SPI_6')
        soil_moisture = st.text_input(label='Soil Moisture')
        evapotranspiration = st.text_input(label='evapotranspiration')

        button = st.form_submit_button('Predict',icon="➡️")
        if button:
            model = joblib.load('RFC_deploy')
            features = [[float(rainfall_annual),float(temperature_avg),float(ndvi),float(spi_3),float(spi_6),float(soil_moisture),float(evapotranspiration)]]
            prediction = model.predict(features)
            st.write(f"Predicted Value: :red[{prediction}]")
            
            if prediction == 1:
                st.write("Drought will occur this year.")
            else:
                st.write("Drought will not occur.")
with dataset:
    data = pd.read_csv("drought_dataset.csv")
    dataset = st.dataframe(data=data)