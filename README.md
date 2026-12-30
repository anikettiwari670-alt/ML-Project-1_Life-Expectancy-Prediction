# Life Expectancy Prediction

A machine learning project that estimates a country's life expectancy from demographic, health, and socioeconomic indicators. The repository includes a trained regression model, preprocessing artifacts, the dataset, and a Streamlit interface for generating predictions.

## Project Overview

Life expectancy is influenced by multiple factors, including public health, healthcare access, education, income, mortality, nutrition, and immunization. This project brings several of these indicators together to estimate life expectancy in years.

**Project type:** Supervised machine learning — regression  
**Interface:** Streamlit  
**Prediction target:** Life expectancy (years)

## Dataset

The repository includes `Life Expectancy Data.csv`. It contains country-year observations and indicators such as:

- Country, year, and development status
- Adult mortality and infant deaths
- Alcohol consumption and health expenditure
- Hepatitis B, polio, and diphtheria immunization
- Measles and HIV/AIDS indicators
- BMI and child mortality
- GDP and population
- Thinness among children and adolescents
- Income composition of resources and schooling

The target variable is **Life expectancy**.

## Features

- Select a country and enter the year and development status.
- Enter health, mortality, education, and economic indicators.
- Generate a life-expectancy estimate using the saved model.
- View the prediction in years through the Streamlit app.

## Repository Structure

```text
ML-Project-1_Life-Expectancy-Prediction/
├── Life Expectancy Data.csv
├── Life_Expectancy_Prediction.pkl
├── Model_Columns.pkl
├── Scaler.pkl
├── app.py
└── requirements.txt
```

| File | Purpose |
|---|---|
| `Life Expectancy Data.csv` | Dataset used by the application to populate the country list and for model development |
| `Life_Expectancy_Prediction.pkl` | Trained prediction model |
| `Model_Columns.pkl` | Expected feature-column order after encoding |
| `Scaler.pkl` | Fitted feature scaler |
| `app.py` | Streamlit prediction interface |
| `requirements.txt` | Python dependencies |

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/anikettiwari670-alt/ML-Project-1_Life-Expectancy-Prediction.git
cd ML-Project-1_Life-Expectancy-Prediction
```

### 2. Create and activate a virtual environment (recommended)

**Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the dataset path

The current `app.py` reads the CSV from an absolute Windows path on the original developer's computer. This path will not work on another machine. Replace it with a path relative to the project directory, for example:

```python
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "Life Expectancy Data.csv"
df_lep = pd.read_csv(DATA_PATH)
```

### 5. Run the application

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open it in your browser to use the prediction interface.

## Prediction Workflow

At a high level, the application:

1. Collects country, year, development status, and health/economic indicators.
2. Converts the development status into a numeric value.
3. One-hot encodes the country field.
4. Aligns the input features to the saved model-column list.
5. Scales the features using the saved scaler.
6. Passes the processed input to the trained regression model.
7. Displays the predicted life expectancy in years.

## Important Notes and Limitations

- **Local file path:** The CSV path in the current app is machine-specific. Update it as shown above before running the project on another computer.
- **Input validation:** The app currently accepts many values without checking whether they are realistic or consistent with the selected country and year. Predictions may be unreliable for out-of-range or unusual combinations.
- **Model performance:** This README does not state an accuracy or R² score because a verified evaluation result is not documented in the repository files reviewed.
- **Prediction context:** The output is a model estimate based on the supplied indicators, not an official statistic or a causal assessment of public-health outcomes.
- **Serialized model files:** Only load pickle/joblib files from sources you trust. Such files can execute code when deserialized.

## Future Improvements

- Replace the absolute dataset path with a portable relative path.
- Add input validation and sensible defaults based on the selected country and year.
- Document the training process, model selection, and evaluation metrics.
- Add model diagnostics such as MAE, RMSE, and R² on a held-out test set.
- Add automated tests for preprocessing and prediction.
- Improve the interface with clear explanations of input units and missing-value handling.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

---

This project is intended for educational and portfolio purposes.
