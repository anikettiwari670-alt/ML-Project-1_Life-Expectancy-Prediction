import streamlit as st
import joblib
import numpy as np 
import pandas as pd
from pathlib import Path

# Load artifacts relative to this script.
APP_DIR = Path(__file__).resolve().parent
st.set_page_config(page_title="Life Expectancy Prediction", page_icon="🌍", layout="centered")

@st.cache_resource
def load_artifacts():
    names = ["Life_Expectancy_Prediction.pkl", "Scaler.pkl", "Model_Columns.pkl"]
    missing = [name for name in names if not (APP_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing model artifact(s): " + ", ".join(missing))
    return (
        joblib.load(APP_DIR / names[0]),
        joblib.load(APP_DIR / names[1]),
        list(joblib.load(APP_DIR / names[2])),
    )

try:
    model, scaler, model_columns = load_artifacts()
except Exception as exc:
    st.error("The life-expectancy model artifacts could not be loaded.")
    st.exception(exc)
    st.stop() 

# Load the dataset to get the list of countries.
DATA_PATH = APP_DIR / "Life Expectancy Data.csv"
if not DATA_PATH.is_file():
    st.error(f"Dataset file not found: {DATA_PATH}")
    st.stop()
df_lep = pd.read_csv(DATA_PATH) 

# Get unique names, remove empty ones, and sort them A-Z.
country_list = sorted(df_lep["Country"].dropna().astype(str).unique())
if not country_list:
    st.error("No country values were found in the dataset.")
    st.stop()

st.title("Life Expectancy Prediction")
st.info("Educational model estimate only; it is not an official public-health forecast or individual medical prediction.")

st.write("Please Enter the Following Details to Predict Life Expectancy:")

# Create input fields for user to enter data.
Country = st.selectbox("Select Country", options = country_list)
Year = st.number_input("Year", min_value = 1900, max_value = 2100, step = 1)
Status = st.selectbox("Status", options = ["Developed", "Developing"])  
Adult_Mortality = st.number_input("Adult Mortality (per 1000 population)", min_value = 0.0, step = 1.0)
Infant_Deaths = st.number_input("Infant Deaths (per 1000 population)", min_value = 0.0, step = 1.0) 
Alcohol = st.number_input("Alcohol Consumption (liters per capita)", min_value = 0.0, step = 0.1)
Percentage_Expenditure = st.number_input("Percentage Expenditure on Health", min_value = 0.0, step = 0.1)
Hepatitis_B = st.number_input("Hepatitis B Immunization Coverage (%)", min_value = 0.0, max_value = 100.0, step = 0.1)
Measles = st.number_input("Measles Cases per 1000 Population", min_value = 0.0, step = 1.0)
BMI = st.number_input("Body Mass Index (BMI)", min_value = 0.0, step = 0.1)
Under_Five_Deaths = st.number_input("Under-Five Deaths per 1000 Population", min_value = 0.0, step = 1.0)
Polio = st.number_input("Polio Immunization Coverage (%)", min_value = 0.0, max_value = 100.0, step = 0.1)
Total_Expenditure = st.number_input("Total Expenditure on Health (% of GDP)", min_value = 0.0, step = 0.1)
Diphtheria = st.number_input("Diphtheria Immunization Coverage (%)", min_value = 0.0, max_value = 100.0, step = 0.1)
HIV_AIDS = st.number_input("HIV/AIDS Deaths per 1000 Population", min_value = 0.0, step = 1.0)
GDP = st.number_input("Gross Domestic Product (GDP) per Capita", min_value = 0.0, step = 100.0)
Population = st.number_input("Population", min_value = 0.0, step = 1000.0)
Thinness_1_19_Years = st.number_input("Thinness (Ages 1-19) (%)", min_value = 0.0, step = 0.1)
Thinness_5_9_Years = st.number_input("Thinness (Ages 5-9) (%)", min_value = 0.0, step = 0.1) 
Income_Composition_of_Resources = st.number_input("Income Composition of Resources", min_value = 0.0, step = 0.1)
Schooling = st.number_input("Schooling (Years)", min_value = 0.0, step = 0.1)    

# When the user clicks the "Predict" button, make a prediction using the model.
if st.button("Predict"):
    # Create a dictionary of inputs.
    raw_data = {
        "Country": Country,
        "Year": Year,
        "Status": Status,
        "Adult_Mortality": Adult_Mortality,
        "Infant_Deaths": Infant_Deaths,
        "Alcohol": Alcohol,
        "Percentage_Expenditure": Percentage_Expenditure,
        "Hepatitis_B": Hepatitis_B,
        "Measles": Measles,
        "BMI": BMI,
        "Under-Five_Deaths": Under_Five_Deaths,
        "Polio": Polio,
        "Total_Expenditure": Total_Expenditure,
        "Diphtheria": Diphtheria,
        "HIV/AIDS": HIV_AIDS,
        "GDP": GDP,
        "Population": Population,
        "Thinness_1-19_Years": Thinness_1_19_Years,
        "Thinness_5-9_Years": Thinness_5_9_Years,
        "Income_Composition_of_Resources": Income_Composition_of_Resources,
        "Schooling": Schooling
    }

    # Convert to DataFrame.
    df_input = pd.DataFrame([raw_data])

    # Handle "Status" Mapping.
    df_input["Status"] = df_input["Status"].map({"Developed": 1, "Developing": 0})

    # One-Hot Encode "Country" and Align columns.
    df_encoded = pd.get_dummies(df_input) # This adds all the missing country columns as 0s so it matches 100+ columns.
    df_final = df_encoded.reindex(columns = model_columns, fill_value = 0)

    # Scale the features.
    df_scaled = scaler.transform(df_final)

    # Prediction.
    prediction = model.predict(df_scaled)
    st.success(f"Predicted Life Expectancy: {prediction[0]:.2f} years")       