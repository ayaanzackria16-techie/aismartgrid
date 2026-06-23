# ⚡ Smart Grid Energy Consumption Predictor

A machine learning project that predicts household electricity consumption
using a Random Forest model trained on real energy data.

**Model accuracy: R² = 0.9913**

## Project Structure

- `phase1_explore.py` — Dataset creation and exploration
- `phase2_data.py` — Data loading, cleaning, feature engineering
- `phase3_model.py` — Model training and evaluation
- `phase4_visualise.py` — Results dashboard and charts
- `app.py` — Streamlit web application

## How to run

### 1. Install dependencies
pip install -r requirements.txt

### 2. Download the dataset
Download the UCI Household Electric Power Consumption dataset:
https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

Save it as `household_power.txt` in the project folder.

### 3. Run the pipeline in order
python phase1_explore.py
python phase2_data.py
python phase3_model.py
python phase4_visualise.py

### 4. Launch the web app
streamlit run app.py

## Tech stack
- Python, pandas, numpy
- scikit-learn (Random Forest)
- matplotlib, Streamlit

## Dataset
UCI Machine Learning Repository — Individual Household Electric Power Consumption
