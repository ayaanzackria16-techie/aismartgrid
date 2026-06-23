# ============================================================
# PHASE 1: Smart Grid Energy Predictor
# Goal: Understand data and what we're working with
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
sys.stdout.reconfigure(encoding='utf-8')


# ── STEP 1: Create a realistic sample dataset ──────────────
# In Phase 2 you'll load a real CSV, but let's build one
# so we understand EXACTLY what the data looks like

np.random.seed(42)  # makes random numbers repeatable

# Create 1 year of hourly data (24 hours × 365 days = 8760 rows)
hours = pd.date_range(start='2023-01-01', periods=8760, freq='h')

df = pd.DataFrame({'timestamp': hours})

# ── STEP 2: Engineer our features ──────────────────────────

# Feature 1: Hour of day (0–23)
df['hour'] = df['timestamp'].dt.hour

# Feature 2: Day of week (0=Monday, 6=Sunday)
df['day_of_week'] = df['timestamp'].dt.dayofweek

# Feature 3: Month (1–12)
df['month'] = df['timestamp'].dt.month

# Feature 4: Is it a weekend? (1=yes, 0=no)
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

# Feature 5: Temperature (°C) — hotter in summer, cold in winter
# We simulate a realistic seasonal curve
day_of_year = df['timestamp'].dt.dayofyear
df['temperature_c'] = (
    20                                          # base temp
    + 12 * np.sin(2 * np.pi * day_of_year / 365 - 1.5)  # seasonal wave
    + np.random.normal(0, 3, 8760)             # daily noise
)

# ── STEP 3: Create the TARGET variable ────────────────────
# Energy consumption (kWh) — this is what we want to PREDICT
# We build it from known patterns + some randomness

base_energy = 2.5  # baseline usage in kWh per hour

# Pattern 1: Morning and evening peaks
hour_pattern = np.array([
    0.4, 0.3, 0.3, 0.3, 0.4, 0.6,   # 12am–5am: low usage (sleeping)
    0.8, 1.1, 1.0, 0.9, 0.9, 1.0,   # 6am–11am: morning peak
    0.9, 0.9, 0.9, 0.9, 1.0, 1.2,   # 12pm–5pm: afternoon
    1.4, 1.5, 1.3, 1.1, 0.8, 0.5    # 6pm–11pm: evening peak (highest!)
])
hour_effect = hour_pattern[df['hour'].values]

# Pattern 2: Weekends use ~20% more (people home all day)
weekend_effect = 1 + 0.2 * df['is_weekend']

# Pattern 3: Temperature effect (hot days = AC on = more energy)
temp_effect = 1 + 0.02 * np.maximum(df['temperature_c'] - 22, 0)

# Combine all patterns + add realistic noise
df['energy_kwh'] = (
    base_energy
    * hour_effect
    * weekend_effect
    * temp_effect
    + np.random.normal(0, 0.15, 8760)  # random noise
).clip(lower=0.1)  # energy can't be negative

# ── STEP 4: Explore the dataset ────────────────────────────

print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)
print(f"Total rows (hours): {len(df)}")
print(f"Date range: {df['timestamp'].min()} → {df['timestamp'].max()}")
print()

print("First 5 rows:")
print(df.head())
print()

print("Basic statistics:")
print(df[['temperature_c', 'energy_kwh']].describe().round(2))
print()

# ── STEP 5: Visualize key patterns ─────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Smart Grid Energy Data — Phase 1 Exploration', fontsize=14)

# Chart 1: Average energy by hour of day
hourly_avg = df.groupby('hour')['energy_kwh'].mean()
axes[0, 0].plot(hourly_avg.index, hourly_avg.values,
                color='steelblue', linewidth=2, marker='o', markersize=4)
axes[0, 0].set_title('Average energy by hour of day')
axes[0, 0].set_xlabel('Hour (0 = midnight)')
axes[0, 0].set_ylabel('Avg energy (kWh)')
axes[0, 0].axvspan(18, 21, alpha=0.15, color='red', label='Evening peak')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Chart 2: Average energy by day of week
day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
daily_avg = df.groupby('day_of_week')['energy_kwh'].mean()
colors = ['#5B8DB8'] * 5 + ['#E07050', '#E07050']  # weekdays blue, weekends red
axes[0, 1].bar(day_names, daily_avg.values, color=colors)
axes[0, 1].set_title('Average energy by day of week')
axes[0, 1].set_ylabel('Avg energy (kWh)')
axes[0, 1].grid(True, alpha=0.3, axis='y')

# Chart 3: Temperature vs energy (scatter plot)
sample = df.sample(500, random_state=42)  # plot 500 random points
axes[1, 0].scatter(sample['temperature_c'], sample['energy_kwh'],
                   alpha=0.3, color='teal', s=15)
axes[1, 0].set_title('Temperature vs energy consumption')
axes[1, 0].set_xlabel('Temperature (°C)')
axes[1, 0].set_ylabel('Energy (kWh)')
axes[1, 0].grid(True, alpha=0.3)

# Chart 4: One week of actual hourly data
one_week = df[df['timestamp'].dt.isocalendar().week == 15]
axes[1, 1].plot(one_week['timestamp'], one_week['energy_kwh'],
                color='coral', linewidth=1.2)
axes[1, 1].set_title('One week of hourly energy data')
axes[1, 1].set_xlabel('Date')
axes[1, 1].set_ylabel('Energy (kWh)')
axes[1, 1].tick_params(axis='x', rotation=30)
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('phase1_charts.png', dpi=150, bbox_inches='tight')
plt.show()
print("Charts saved as phase1_charts.png")

# ── STEP 6: Save dataset for Phase 2 ───────────────────────
df.to_csv('energy_data.csv', index=False)
print(f"Dataset saved as energy_data.csv ({len(df)} rows)")