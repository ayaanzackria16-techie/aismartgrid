# ============================================================
# PHASE 2: Load, Clean, Engineer, Split
# Smart Grid Energy Consumption Predictor
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
sys.stdout.reconfigure(encoding='utf-8')

# ── LOAD ────────────────────────────────────────────────────
# The UCI file uses semicolons as separators, and '?' for missing values
df = pd.read_csv(
    'household_power.txt',
    sep=';',
    na_values='?',          # treat '?' as NaN (missing)
    parse_dates={'timestamp': ['Date', 'Time']},  # merge Date + Time into one column
    dayfirst=True           # because date format is DD/MM/YYYY
)

print("=== RAW DATA ===")
print(f"Shape: {df.shape}")          # (rows, columns)
print(f"Date range: {df['timestamp'].min()} → {df['timestamp'].max()}")
print()
print(df.head())
print()
print(df.dtypes)


# ── INSPECT ─────────────────────────────────────────────────

print("=== MISSING VALUES ===")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
print(pd.DataFrame({'missing': missing, 'percent': missing_pct}))

print("\n=== BASIC STATISTICS ===")
print(df['Global_active_power'].describe().round(3))

print("\n=== SANITY CHECKS ===")
print(f"Min power: {df['Global_active_power'].min()}")   # should be >= 0
print(f"Max power: {df['Global_active_power'].max()}")   # should be realistic
print(f"Any negative values? {(df['Global_active_power'] < 0).sum()}")
# ── CLEAN ───────────────────────────────────────────────────

print(f"Rows before cleaning: {len(df)}")

# 1. Drop rows where the target (power) is missing
#    — we can't train on rows we don't know the answer for
df = df.dropna(subset=['Global_active_power'])

# 2. Resample to hourly averages
#    — raw data is per-minute; we want hourly for our predictor
#    — this also fills gaps naturally by averaging
df = df.set_index('timestamp')
df_hourly = df['Global_active_power'].resample('h').mean()
df_hourly = df_hourly.reset_index()
df_hourly.columns = ['timestamp', 'energy_kwh']

# 3. After resampling, some hours may still be NaN
#    (entire hours with no readings at all)
#    — forward fill: use the last known value
df_hourly['energy_kwh'] = df_hourly['energy_kwh'].fillna(method='ffill')
# In Phase 2, after resampling, also resample sub-meters
""" df_sub = df[['Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']].resample('h').mean() """
sub_cols = ['Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']

# Convert to numeric first
for col in sub_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Resample
df_sub = df[sub_cols].resample('h').mean()
df_hourly = df_hourly.join(df_sub)
df_hourly[['Sub_metering_1','Sub_metering_2','Sub_metering_3']] = \
df_hourly[['Sub_metering_1','Sub_metering_2','Sub_metering_3']].fillna(method='ffill')



# 4. Remove outliers — values more than 3 standard deviations from mean
#    are almost certainly sensor errors, not real usage
mean = df_hourly['energy_kwh'].mean()
std  = df_hourly['energy_kwh'].std()
lower = mean - 3 * std
upper = mean + 3 * std

outliers = ((df_hourly['energy_kwh'] < lower) | (df_hourly['energy_kwh'] > upper)).sum()
print(f"Outliers removed: {outliers}")
df_hourly = df_hourly[
    (df_hourly['energy_kwh'] >= lower) &
    (df_hourly['energy_kwh'] <= upper)
]

print(f"Rows after cleaning: {len(df_hourly)}")
print(f"\nClean data stats:")
print(df_hourly['energy_kwh'].describe().round(3))

# ── VISUALISE ───────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle('Phase 2 — Cleaned Hourly Energy Data', fontsize=14)
# Chart 1: Full time series — FIXED (use 2007)
one_year = df_hourly[df_hourly['timestamp'].dt.year == 2007]

axes[0, 0].plot(one_year['timestamp'], one_year['energy_kwh'],
                linewidth=0.5, color='steelblue', alpha=0.8)
axes[0, 0].set_title('Full year — hourly energy (2007)')
axes[0, 0].set_ylabel('kW')
axes[0, 0].tick_params(axis='x', rotation=30)

# Chart 2: Average by hour of day — the daily cycle
df_hourly['hour'] = df_hourly['timestamp'].dt.hour
hourly_avg = df_hourly.groupby('hour')['energy_kwh'].mean()
axes[0, 1].plot(hourly_avg.index, hourly_avg.values,
                color='coral', linewidth=2, marker='o', markersize=4)
axes[0, 1].set_title('Average energy by hour of day')
axes[0, 1].set_xlabel('Hour')
axes[0, 1].set_ylabel('Avg kW')
axes[0, 1].axvspan(18, 22, alpha=0.12, color='red', label='Evening peak')
axes[0, 1].legend(fontsize=9)
axes[0, 1].grid(True, alpha=0.3)

# Chart 3: Average by month — the seasonal cycle
df_hourly['month'] = df_hourly['timestamp'].dt.month
monthly_avg = df_hourly.groupby('month')['energy_kwh'].mean()
month_names = ['Jan','Feb','Mar','Apr','May','Jun',
               'Jul','Aug','Sep','Oct','Nov','Dec']
# Use only month names that are present in the monthly_avg index
filtered_month_names = [month_names[i-1] for i in monthly_avg.index]
axes[1, 0].bar(filtered_month_names, monthly_avg.values, color='mediumpurple')
axes[1, 0].set_title('Average energy by month')
axes[1, 0].set_ylabel('Avg kW')
axes[1, 0].grid(True, alpha=0.3, axis='y')

# Chart 4: Distribution of energy values
axes[1, 1].hist(df_hourly['energy_kwh'], bins=60,
                color='teal', edgecolor='white', linewidth=0.3)
axes[1, 1].set_title('Distribution of hourly energy')
axes[1, 1].set_xlabel('kW')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('phase2_charts.png', dpi=150, bbox_inches='tight')
plt.show()


# ── FEATURE ENGINEERING ─────────────────────────────────────

def engineer_features(df):
    df = df.copy()

    # Time extractions
    df['hour']         = df['timestamp'].dt.hour
    df['day_of_week']  = df['timestamp'].dt.dayofweek
    df['month']        = df['timestamp'].dt.month
    df['is_weekend']   = (df['day_of_week'] >= 5).astype(int)
    df['is_peak_hour'] = df['hour'].isin([7,8,9,18,19,20,21]).astype(int)
    df['is_night']     = (df['hour'] <= 5).astype(int)

    # Cyclical encoding (so model knows hour 23 and 0 are neighbours)
    df['hour_sin']  = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos']  = np.cos(2 * np.pi * df['hour'] / 24)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    # Lag features (past usage predicts future)
    df['lag_1h']   = df['energy_kwh'].shift(1)
    df['lag_24h']  = df['energy_kwh'].shift(24)
    df['lag_168h'] = df['energy_kwh'].shift(168)   # 1 week ago

    # Add these lines alongside your existing lag features
    df['lag_2h']  = df['energy_kwh'].shift(2)
    df['lag_3h']  = df['energy_kwh'].shift(3)
    df['lag_48h'] = df['energy_kwh'].shift(48)   # 2 days ago

    # Then in engineer_features(), add:
    df['sub1_lag1'] = df['Sub_metering_1'].shift(1)
    df['sub2_lag1'] = df['Sub_metering_2'].shift(1)
    df['sub3_lag1'] = df['Sub_metering_3'].shift(1)       

# Richer rolling windows
    df['rolling_6h']  = df['energy_kwh'].rolling(6,  min_periods=1).mean()
    df['rolling_12h'] = df['energy_kwh'].rolling(12, min_periods=1).mean()

    # Rolling averages
    df['rolling_3h']  = df['energy_kwh'].rolling(3,  min_periods=1).mean()
    df['rolling_24h'] = df['energy_kwh'].rolling(24, min_periods=1).mean()

    # Drop NaN rows created by lag features
    required_cols = [
        'lag_1h',
        'lag_24h',
        'lag_168h',
        'lag_2h',
        'lag_3h',
        'lag_48h'
    ]

    df = df.dropna(subset=required_cols)
    return df

df_featured = engineer_features(df_hourly)

print(f"Features created: {list(df_featured.columns)}")
print(f"Final dataset shape: {df_featured.shape}")
print(df_featured.shape)
print(df_featured.isnull().sum())

# ── TRAIN / TEST SPLIT ───────────────────────────────────────
# CRITICAL: For time-series data, you MUST split by time, not randomly.
# Why? If you randomly split, future data leaks into your training set —
# your model "cheats" by seeing tomorrow's data while learning today's.

# Use last 20% of time as test set
split_idx = int(len(df_featured) * 0.80)
split_date = df_featured['timestamp'].iloc[split_idx]

train = df_featured.iloc[:split_idx]
test  = df_featured.iloc[split_idx:]

print(f"\nSplit date: {split_date.date()}")
print(f"Train: {len(train)} rows  ({train['timestamp'].min().date()} → {train['timestamp'].max().date()})")
print(f"Test:  {len(test)} rows   ({test['timestamp'].min().date()} → {test['timestamp'].max().date()})")

# Define which columns are features and which is the target
feature_cols = [
    'hour', 'day_of_week', 'month', 'is_weekend', 'is_peak_hour', 'is_night',
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos',
    'lag_1h', 'lag_24h', 'lag_168h', 'rolling_3h', 'rolling_24h'
]
target_col = 'energy_kwh'

X_train = train[feature_cols]
y_train = train[target_col]
X_test  = test[feature_cols]
y_test  = test[target_col]

print(f"\nX_train shape: {X_train.shape}")   # (rows, 15 features)
print(f"X_test shape:  {X_test.shape}")
# Optional sanity check — add this after the split
print(f"Train years: {train['timestamp'].dt.year.unique()}")
print(f"Test years:  {test['timestamp'].dt.year.unique()}")

# ── SAVE FOR PHASE 3 ────────────────────────────────────────
train.to_csv('train_data.csv', index=False)
test.to_csv('test_data.csv',   index=False)

print("\nSaved: train_data.csv and test_data.csv")
print("Phase 2 complete — ready to build the model!")