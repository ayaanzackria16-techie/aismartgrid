
# ============================================================
# PHASE 3: Train and Evaluate Models
# Smart Grid Energy Consumption Predictor
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')
import sys
sys.stdout.reconfigure(encoding='utf-8')

# ── STEP 1: LOAD YOUR PHASE 2 DATA ──────────────────────────

train = pd.read_csv('train_data.csv', parse_dates=['timestamp'])
test  = pd.read_csv('test_data.csv',  parse_dates=['timestamp'])

print("=== DATA LOADED ===")
print(f"Train: {len(train)} rows")
print(f"Test:  {len(test)} rows")

# Define features and target — same list from Phase 2
feature_cols = [
    'hour', 'day_of_week', 'month', 'is_weekend', 'is_peak_hour', 'is_night',
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos',
    'lag_1h', 'lag_2h', 'lag_3h',           # ← added
    'lag_24h', 'lag_48h', 'lag_168h',        # ← added lag_48h
    'rolling_3h', 'rolling_6h', 'rolling_12h', 'rolling_24h'  # ← added
]
target_col = 'energy_kwh'

X_train = train[feature_cols]
y_train = train[target_col]
X_test  = test[feature_cols]
y_test  = test[target_col]

print(f"Features: {len(feature_cols)}")
print(f"X_train shape: {X_train.shape}")


# ── STEP 2: SCALE FEATURES (needed for Linear Regression) ───
# Linear regression is sensitive to feature scale.
# lag_1h might be 0–5, hour might be 0–23 — very different ranges.
# StandardScaler makes every feature have mean=0, std=1.
# Random Forest doesn't need this, but it doesn't hurt.

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # learn scale from train only
X_test_scaled  = scaler.transform(X_test)        # apply same scale to test
# IMPORTANT: fit only on train — never on test. That would be data leakage.


# ── STEP 3: TRAIN MODEL A — LINEAR REGRESSION ───────────────

print("\n=== TRAINING LINEAR REGRESSION ===")
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)   # this is the entire training process

# Show what weights the model learned
weights = pd.DataFrame({
    'feature': feature_cols,
    'weight':  lr.coef_.round(4)
}).sort_values('weight', ascending=False)
print("\nTop positive weights (features that push energy UP):")
print(weights.head(5).to_string(index=False))
print("\nTop negative weights (features that push energy DOWN):")
print(weights.tail(5).to_string(index=False))


# ── STEP 4: TRAIN MODEL B — RANDOM FOREST ───────────────────

print("\n=== TRAINING RANDOM FOREST ===")
print("(This may take 30–60 seconds...)")

rf = RandomForestRegressor(
    n_estimators=200,    # was 100 — more trees = better accuracy
    max_depth=20,        # was 15 — allow deeper patterns
    min_samples_leaf=3,  # was 5 — tighter fit
    max_features=0.7,    # use 70% of features per split — reduces overfitting
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)   # Random Forest uses unscaled data
print("Training complete.")

# Show feature importance — which features the forest relied on most
importance = pd.DataFrame({
    'feature':    feature_cols,
    'importance': rf.feature_importances_.round(4)
}).sort_values('importance', ascending=False)
print("\nFeature importances (Random Forest):")
print(importance.to_string(index=False))


# ── STEP 5: MAKE PREDICTIONS ────────────────────────────────

y_pred_lr = lr.predict(X_test_scaled)    # Linear Regression predictions
y_pred_rf = rf.predict(X_test)           # Random Forest predictions

# Clip negative predictions — energy can't be negative
y_pred_lr = np.clip(y_pred_lr, 0, None)
y_pred_rf = np.clip(y_pred_rf, 0, None)


# ── STEP 6: EVALUATE BOTH MODELS ────────────────────────────
# Three metrics explain model quality from different angles

def evaluate(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    print(f"  MAE  (avg error in kW):      {mae:.4f}")
    print(f"  RMSE (penalises big errors): {rmse:.4f}")
    print(f"  R²   (variance explained):  {r2:.4f}")
    print(f"  Accuracy interpretation: on average off by {mae:.3f} kW")
    return {'mae': mae, 'rmse': rmse, 'r2': r2}

results_lr = evaluate("Linear Regression", y_test, y_pred_lr)
results_rf = evaluate("Random Forest",     y_test, y_pred_rf)

# Winner summary
print("\n=== WINNER ===")
if results_rf['r2'] > results_lr['r2']:
    improvement = ((results_lr['mae'] - results_rf['mae']) / results_lr['mae'] * 100)
    print(f"Random Forest wins with R²={results_rf['r2']:.4f}")
    print(f"MAE improved by {improvement:.1f}% over Linear Regression")
else:
    print(f"Linear Regression wins with R²={results_lr['r2']:.4f}")


# ── STEP 7: VISUALISE PREDICTIONS ───────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Phase 3 — Model Evaluation', fontsize=14)

# Chart 1: Predicted vs actual — first 7 days of test set
n = 24 * 7   # one week of hours
x_range = range(n)
axes[0, 0].plot(x_range, y_test.values[:n],   label='Actual',    color='steelblue', linewidth=1.5)
axes[0, 0].plot(x_range, y_pred_rf[:n],        label='RF Pred',   color='coral',     linewidth=1,   alpha=0.85)
axes[0, 0].plot(x_range, y_pred_lr[:n],        label='LR Pred',   color='purple',    linewidth=1,   alpha=0.7, linestyle='--')
axes[0, 0].set_title('Predictions vs actual — first test week')
axes[0, 0].set_xlabel('Hour')
axes[0, 0].set_ylabel('Energy (kW)')
axes[0, 0].legend(fontsize=9)
axes[0, 0].grid(True, alpha=0.3)

# Chart 2: Scatter — predicted vs actual (perfect model = diagonal line)
axes[0, 1].scatter(y_test[:500], y_pred_rf[:500],
                   alpha=0.3, s=10, color='mediumpurple', label='Random Forest')
axes[0, 1].scatter(y_test[:500], y_pred_lr[:500],
                   alpha=0.2, s=10, color='coral',        label='Linear Reg')
lims = [0, max(y_test.max(), y_pred_rf.max())]
axes[0, 1].plot(lims, lims, 'k--', linewidth=1, alpha=0.5, label='Perfect prediction')
axes[0, 1].set_title('Predicted vs actual (500 samples)')
axes[0, 1].set_xlabel('Actual energy (kW)')
axes[0, 1].set_ylabel('Predicted energy (kW)')
axes[0, 1].legend(fontsize=9)
axes[0, 1].grid(True, alpha=0.3)

# Chart 3: Residuals — errors over time (good model = random scatter around 0)
residuals_rf = y_test.values - y_pred_rf
axes[1, 0].scatter(range(len(residuals_rf[:500])), residuals_rf[:500],
                   alpha=0.3, s=8, color='teal')
axes[1, 0].axhline(0, color='red', linewidth=1, linestyle='--')
axes[1, 0].set_title('Residuals (errors) — Random Forest')
axes[1, 0].set_xlabel('Test sample')
axes[1, 0].set_ylabel('Error (kW)')
axes[1, 0].grid(True, alpha=0.3)

# Chart 4: Feature importance bar chart
top10 = importance.head(10)
axes[1, 1].barh(top10['feature'][::-1], top10['importance'][::-1],
                color='mediumpurple')
axes[1, 1].set_title('Top 10 feature importances (Random Forest)')
axes[1, 1].set_xlabel('Importance score')
axes[1, 1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('phase3_results.png', dpi=150, bbox_inches='tight')
plt.show()


# ── STEP 8: SAVE THE BEST MODEL ─────────────────────────────
import joblib

joblib.dump(rf,     'model_random_forest.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\nModels saved: model_random_forest.pkl, scaler.pkl")
print("Phase 3 complete — ready to build the demo in Phase 5!")