# ============================================================
# PHASE 5: Streamlit Web Dashboard
# Smart Grid Energy Consumption Predictor
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from datetime import datetime, timedelta

# ── PAGE CONFIG ─────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Grid Energy Predictor",
    page_icon="⚡",
    layout="wide"
)

# ── LOAD MODEL ──────────────────────────────────────────────
@st.cache_resource   # loads once, stays in memory
def load_model():
    model  = joblib.load('model_random_forest.pkl')
    return model

model = load_model()

# ── HELPER: build one feature row from user inputs ──────────
def build_features(hour, day_of_week, month, is_weekend,
                   lag_1h, lag_2h, lag_3h,
                   lag_24h, lag_48h, lag_168h,
                   rolling_3h, rolling_6h, rolling_12h, rolling_24h):
    return pd.DataFrame([{
        'hour':         hour,
        'day_of_week':  day_of_week,
        'month':        month,
        'is_weekend':   is_weekend,
        'is_peak_hour': int(hour in [7,8,9,18,19,20,21]),
        'is_night':     int(hour <= 5),
        'hour_sin':     np.sin(2 * np.pi * hour / 24),
        'hour_cos':     np.cos(2 * np.pi * hour / 24),
        'month_sin':    np.sin(2 * np.pi * month / 12),
        'month_cos':    np.cos(2 * np.pi * month / 12),
        'lag_1h':       lag_1h,
        'lag_2h':       lag_2h,
        'lag_3h':       lag_3h,
        'lag_24h':      lag_24h,
        'lag_48h':      lag_48h,
        'lag_168h':     lag_168h,
        'rolling_3h':   rolling_3h,
        'rolling_6h':   rolling_6h,
        'rolling_12h':  rolling_12h,
        'rolling_24h':  rolling_24h,
    }])


# ══════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════

st.title("⚡ Smart Grid Energy Consumption Predictor")
st.markdown(
    "A machine learning model trained on real household energy data "
    "to forecast electricity consumption. Built with Random Forest — R² = **0.9913**."
)
st.divider()


# ══════════════════════════════════════════════════════════════
# LAYOUT: sidebar for inputs, main panel for results
# ══════════════════════════════════════════════════════════════

with st.sidebar:
    st.header("🔧 Input Conditions")
    st.caption("Adjust the values below to simulate different scenarios.")

    st.subheader("Time")
    hour        = st.slider("Hour of day", 0, 23, 18,
                            help="0 = midnight, 18 = 6 PM")
    day_of_week = st.selectbox("Day of week",
                               options=[0,1,2,3,4,5,6],
                               format_func=lambda x:
                               ['Monday','Tuesday','Wednesday',
                                'Thursday','Friday','Saturday','Sunday'][x],
                               index=3)
    month       = st.slider("Month", 1, 12, 7,
                            help="1 = January, 12 = December")
    is_weekend  = int(day_of_week >= 5)

    st.subheader("Recent Usage (kW)")
    st.caption("Enter the energy usage from recent past hours.")
    lag_1h   = st.number_input("1 hour ago",   min_value=0.0, max_value=10.0, value=2.5, step=0.1)
    lag_2h   = st.number_input("2 hours ago",  min_value=0.0, max_value=10.0, value=2.3, step=0.1)
    lag_3h   = st.number_input("3 hours ago",  min_value=0.0, max_value=10.0, value=2.1, step=0.1)
    lag_24h  = st.number_input("24 hours ago", min_value=0.0, max_value=10.0, value=2.4, step=0.1)
    lag_48h  = st.number_input("48 hours ago", min_value=0.0, max_value=10.0, value=2.2, step=0.1)
    lag_168h = st.number_input("1 week ago",   min_value=0.0, max_value=10.0, value=2.3, step=0.1)

    # Rolling averages computed automatically from lags
    rolling_3h  = np.mean([lag_1h, lag_2h, lag_3h])
    rolling_6h  = np.mean([lag_1h, lag_2h, lag_3h, lag_24h, lag_48h, lag_168h])
    rolling_12h = rolling_6h
    rolling_24h = rolling_6h

    predict_btn = st.button("⚡ Predict Energy", type="primary", use_container_width=True)


# ══════════════════════════════════════════════════════════════
# MAIN PANEL
# ══════════════════════════════════════════════════════════════

col1, col2, col3 = st.columns(3)

# Always show a prediction (updates live)
features = build_features(
    hour, day_of_week, month, is_weekend,
    lag_1h, lag_2h, lag_3h,
    lag_24h, lag_48h, lag_168h,
    rolling_3h, rolling_6h, rolling_12h, rolling_24h
)
prediction = float(model.predict(features)[0])
prediction = max(0.0, prediction)

# Context labels
day_names    = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
month_names  = ['','Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
time_label   = f"{hour:02d}:00 on {day_names[day_of_week]}, {month_names[month]}"

# ── KPI CARDS ───────────────────────────────────────────────
with col1:
    st.metric(
        label="⚡ Predicted Energy",
        value=f"{prediction:.3f} kW",
        delta=f"{prediction - lag_1h:+.3f} kW vs last hour"
    )

with col2:
    # Usage category
    if prediction < 1.0:
        category, cat_color = "🟢 Low usage", "Low"
    elif prediction < 2.5:
        category, cat_color = "🟡 Moderate usage", "Moderate"
    elif prediction < 4.0:
        category, cat_color = "🟠 High usage", "High"
    else:
        category, cat_color = "🔴 Peak usage", "Peak"
    st.metric(label="Usage Level", value=category)

with col3:
    # Estimated hourly cost (approximate Dubai tariff ~0.08 USD/kWh)
    cost = prediction * 0.08
    st.metric(label="💰 Est. Hourly Cost", value=f"${cost:.3f}",
              help="Based on approximate residential tariff of $0.08/kWh")

st.divider()


# ── 24-HOUR FORECAST ────────────────────────────────────────
st.subheader("📈 24-Hour Demand Forecast")
st.caption("Predicted energy consumption for every hour of the selected day.")

hours_24   = list(range(24))
preds_24   = []
prev_preds = [lag_168h] * 24   # use week-ago values as rolling base

for h in hours_24:
    is_wknd  = is_weekend
    is_peak  = int(h in [7,8,9,18,19,20,21])
    is_night = int(h <= 5)

    row = pd.DataFrame([{
        'hour':         h,
        'day_of_week':  day_of_week,
        'month':        month,
        'is_weekend':   is_wknd,
        'is_peak_hour': is_peak,
        'is_night':     is_night,
        'hour_sin':     np.sin(2 * np.pi * h / 24),
        'hour_cos':     np.cos(2 * np.pi * h / 24),
        'month_sin':    np.sin(2 * np.pi * month / 12),
        'month_cos':    np.cos(2 * np.pi * month / 12),
        'lag_1h':       prev_preds[h-1] if h > 0 else lag_1h,
        'lag_2h':       prev_preds[h-2] if h > 1 else lag_2h,
        'lag_3h':       prev_preds[h-3] if h > 2 else lag_3h,
        'lag_24h':      lag_24h,
        'lag_48h':      lag_48h,
        'lag_168h':     lag_168h,
        'rolling_3h':   np.mean(prev_preds[max(0,h-3):h]) if h>0 else rolling_3h,
        'rolling_6h':   np.mean(prev_preds[max(0,h-6):h]) if h>0 else rolling_6h,
        'rolling_12h':  np.mean(prev_preds[max(0,h-12):h]) if h>0 else rolling_12h,
        'rolling_24h':  np.mean(prev_preds) if h>0 else rolling_24h,
    }])

    p = float(model.predict(row)[0])
    p = max(0.0, p)
    preds_24.append(p)
    prev_preds[h] = p

# Plot the 24-hour forecast
fig, ax = plt.subplots(figsize=(12, 3.5))
hour_labels = [f"{h:02d}:00" for h in hours_24]
bar_colors  = ['#E07050' if h in [7,8,9,18,19,20,21]
               else '#3B8BD4' for h in hours_24]

bars = ax.bar(hours_24, preds_24, color=bar_colors, alpha=0.85, width=0.7)
ax.axvline(hour, color='black', linewidth=2, linestyle='--', alpha=0.6)
ax.text(hour + 0.3, max(preds_24) * 0.97,
        f"Now\n{hour:02d}:00", fontsize=8, color='black')

ax.set_xticks(hours_24)
ax.set_xticklabels([f"{h:02d}" for h in hours_24], fontsize=8)
ax.set_ylabel("Energy (kW)")
ax.set_xlabel("Hour of day")
ax.set_title(f"24-Hour Energy Forecast — {day_names[day_of_week]}, {month_names[month]}")
ax.grid(True, alpha=0.2, axis='y')

from matplotlib.patches import Patch
ax.legend(handles=[
    Patch(color='#E07050', label='Peak hours'),
    Patch(color='#3B8BD4', label='Off-peak hours')
], fontsize=9, loc='upper left')

st.pyplot(fig)
plt.close()


# ── SCENARIO COMPARISON ─────────────────────────────────────
st.divider()
st.subheader("🔄 Scenario Comparison")
st.caption("See how energy changes across all hours — weekday vs weekend.")

fig2, ax2 = plt.subplots(figsize=(12, 3.5))

for is_wknd, label, color in [(0, 'Weekday', '#3B8BD4'), (1, 'Weekend', '#E07050')]:
    scenario_preds = []
    sp = [lag_168h] * 24
    for h in range(24):
        row = pd.DataFrame([{
            'hour': h, 'day_of_week': 4 if not is_wknd else 5,
            'month': month, 'is_weekend': is_wknd,
            'is_peak_hour': int(h in [7,8,9,18,19,20,21]),
            'is_night': int(h <= 5),
            'hour_sin': np.sin(2*np.pi*h/24),
            'hour_cos': np.cos(2*np.pi*h/24),
            'month_sin': np.sin(2*np.pi*month/12),
            'month_cos': np.cos(2*np.pi*month/12),
            'lag_1h':  sp[h-1] if h>0 else lag_1h,
            'lag_2h':  sp[h-2] if h>1 else lag_2h,
            'lag_3h':  sp[h-3] if h>2 else lag_3h,
            'lag_24h': lag_24h, 'lag_48h': lag_48h, 'lag_168h': lag_168h,
            'rolling_3h':  np.mean(sp[max(0,h-3):h]) if h>0 else rolling_3h,
            'rolling_6h':  np.mean(sp[max(0,h-6):h]) if h>0 else rolling_6h,
            'rolling_12h': np.mean(sp[max(0,h-12):h]) if h>0 else rolling_12h,
            'rolling_24h': np.mean(sp) if h>0 else rolling_24h,
        }])
        p = max(0.0, float(model.predict(row)[0]))
        scenario_preds.append(p)
        sp[h] = p
    ax2.plot(range(24), scenario_preds, color=color,
             linewidth=2.2, label=label, marker='o', markersize=3)

ax2.set_xticks(range(24))
ax2.set_xticklabels([f"{h:02d}" for h in range(24)], fontsize=8)
ax2.set_ylabel("Energy (kW)")
ax2.set_xlabel("Hour of day")
ax2.set_title(f"Weekday vs Weekend Demand — {month_names[month]}")
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.25)
st.pyplot(fig2)
plt.close()


# ── MODEL INFO ──────────────────────────────────────────────
st.divider()
with st.expander("📊 About this model"):
    st.markdown(f"""
    | Property | Value |
    |---|---|
    | Algorithm | Random Forest Regressor |
    | Dataset | UCI Household Electric Power Consumption |
    | Training period | 2006–2007 (hourly) |
    | Features used | 20 engineered features |
    | R² Score | **0.9913** |
    | MAE | See Phase 4 dashboard |

    **Feature engineering highlights:**
    - Lag features (1h, 2h, 3h, 24h, 48h, 1 week)
    - Cyclical sine/cosine encoding for hour and month
    - Rolling averages (3h, 6h, 12h, 24h)
    - Binary flags for peak hours, weekends, night

    Built as a 12th-grade AI project demonstrating real-world
    machine learning applied to smart grid energy forecasting.
    """)