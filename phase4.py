# ============================================================
# PHASE 4: Visualisation and Evaluation
# Smart Grid Energy Consumption Predictor
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# ── LOAD DATA AND MODEL ─────────────────────────────────────

train = pd.read_csv('train_data.csv', parse_dates=['timestamp'])
test  = pd.read_csv('test_data.csv',  parse_dates=['timestamp'])
rf    = joblib.load('model_random_forest.pkl')

feature_cols = [
    'hour', 'day_of_week', 'month', 'is_weekend', 'is_peak_hour', 'is_night',
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos',
    'lag_1h', 'lag_2h', 'lag_3h',
    'lag_24h', 'lag_48h', 'lag_168h',
    'rolling_3h', 'rolling_6h', 'rolling_12h', 'rolling_24h'
]

X_test = test[feature_cols]
y_test = test['energy_kwh']
y_pred = rf.predict(X_test)
y_pred = np.clip(y_pred, 0, None)

# Core metrics
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)
residuals = y_test.values - y_pred


# ── MAIN DASHBOARD — 6 charts ───────────────────────────────

fig = plt.figure(figsize=(16, 12))
fig.suptitle('Smart Grid Energy Consumption Predictor — Results Dashboard',
             fontsize=15, fontweight='bold', y=0.98)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.35)

ax1 = fig.add_subplot(gs[0, :])   # full width — time series
ax2 = fig.add_subplot(gs[1, 0])
ax3 = fig.add_subplot(gs[1, 1])
ax4 = fig.add_subplot(gs[1, 2])
ax5 = fig.add_subplot(gs[2, 0])
ax6 = fig.add_subplot(gs[2, 1])
ax7 = fig.add_subplot(gs[2, 2])


# ── CHART 1: Predictions vs actual — one week ───────────────
n = 24 * 7
hrs = range(n)
ax1.fill_between(hrs, y_test.values[:n], alpha=0.25,
                 color='steelblue', label='Actual range')
ax1.plot(hrs, y_test.values[:n], color='steelblue',
         linewidth=1.5, label='Actual', alpha=0.9)
ax1.plot(hrs, y_pred[:n], color='coral',
         linewidth=1.3, label='Predicted', alpha=0.9, linestyle='--')
ax1.set_title('Predicted vs Actual Energy — First Test Week', fontsize=11)
ax1.set_xlabel('Hour of test set')
ax1.set_ylabel('Energy (kW)')
ax1.legend(loc='upper right', fontsize=9)
ax1.grid(True, alpha=0.25)

# Add day markers
for d in range(7):
    ax1.axvline(d * 24, color='gray', linewidth=0.5,
                linestyle=':', alpha=0.6)
    ax1.text(d * 24 + 1, ax1.get_ylim()[1] * 0.95,
             ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][d],
             fontsize=8, color='gray')


# ── CHART 2: Scatter — perfect prediction diagonal ──────────
sample = np.random.choice(len(y_test), 600, replace=False)
ax2.scatter(y_test.values[sample], y_pred[sample],
            alpha=0.35, s=12, color='mediumpurple')
lim = [0, max(y_test.max(), y_pred.max()) * 1.05]
ax2.plot(lim, lim, 'r--', linewidth=1.2, alpha=0.7, label='Perfect')
ax2.set_xlim(lim); ax2.set_ylim(lim)
ax2.set_title('Predicted vs Actual (scatter)', fontsize=10)
ax2.set_xlabel('Actual (kW)'); ax2.set_ylabel('Predicted (kW)')
ax2.legend(fontsize=8); ax2.grid(True, alpha=0.25)
# R² annotation on chart
ax2.text(0.05, 0.92, f'R² = {r2:.4f}',
         transform=ax2.transAxes, fontsize=10,
         color='mediumpurple', fontweight='bold')


# ── CHART 3: Residuals histogram ────────────────────────────
ax3.hist(residuals, bins=60, color='teal',
         edgecolor='white', linewidth=0.2, alpha=0.85)
ax3.axvline(0, color='red', linewidth=1.5, linestyle='--', label='Zero error')
ax3.axvline(mae, color='orange', linewidth=1.2,
            linestyle='--', label=f'MAE={mae:.3f}')
ax3.axvline(-mae, color='orange', linewidth=1.2, linestyle='--')
ax3.set_title('Distribution of Prediction Errors', fontsize=10)
ax3.set_xlabel('Error (kW)'); ax3.set_ylabel('Frequency')
ax3.legend(fontsize=8); ax3.grid(True, alpha=0.25)


# ── CHART 4: Feature importance ─────────────────────────────
importance = pd.DataFrame({
    'feature':    feature_cols,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=True).tail(10)

colors = ['#3B8BD4' if 'lag' in f or 'rolling' in f
          else '#9B59B6' for f in importance['feature']]
ax4.barh(importance['feature'], importance['importance'],
         color=colors, alpha=0.85)
ax4.set_title('Top 10 Feature Importances', fontsize=10)
ax4.set_xlabel('Importance score')
ax4.grid(True, alpha=0.25, axis='x')

# Legend for colours
from matplotlib.patches import Patch
ax4.legend(handles=[
    Patch(color='#3B8BD4', label='Lag/rolling features'),
    Patch(color='#9B59B6', label='Time features')
], fontsize=8)


# ── CHART 5: Avg error by hour — when does model struggle? ──
test_copy = test.copy()
test_copy['error'] = np.abs(residuals)
hourly_err = test_copy.groupby('hour')['error'].mean()

ax5.bar(hourly_err.index, hourly_err.values, color='coral', alpha=0.85)
ax5.set_title('Avg Absolute Error by Hour of Day', fontsize=10)
ax5.set_xlabel('Hour'); ax5.set_ylabel('Mean abs error (kW)')
ax5.axhline(mae, color='steelblue', linewidth=1.2,
            linestyle='--', label=f'Overall MAE={mae:.3f}')
ax5.legend(fontsize=8); ax5.grid(True, alpha=0.25, axis='y')


# ── CHART 6: Avg error by day of week ───────────────────────
test_copy['dow'] = test['day_of_week']
dow_err = test_copy.groupby('dow')['error'].mean()
day_names = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
bar_colors = ['#5B8DB8']*5 + ['#E07050','#E07050']
ax6.bar(day_names, dow_err.values, color=bar_colors, alpha=0.85)
ax6.set_title('Avg Absolute Error by Day of Week', fontsize=10)
ax6.set_xlabel('Day'); ax6.set_ylabel('Mean abs error (kW)')
ax6.axhline(mae, color='steelblue', linewidth=1.2, linestyle='--')
ax6.grid(True, alpha=0.25, axis='y')


# ── CHART 7: Metrics summary card ───────────────────────────
ax7.axis('off')
ax7.set_facecolor('#f8f9fa')

# Grade based on R²
grade = 'A' if r2 >= 0.92 else 'B' if r2 >= 0.85 else 'C' if r2 >= 0.75 else 'D'
grade_color = '#0F6E56' if grade == 'A' else '#185FA5' if grade == 'B' \
              else '#8B5E00' if grade == 'C' else '#8B0000'

metrics_text = [
    ('R² Score',  f'{r2:.4f}',   '#185FA5'),
    ('MAE',       f'{mae:.4f} kW', '#0F6E56'),
    ('RMSE',      f'{rmse:.4f} kW', '#8B5E00'),
    ('Test rows', f'{len(y_test):,}', '#444'),
    ('Grade',     grade,           grade_color),
]
ax7.text(0.5, 0.95, 'Model Report Card',
         ha='center', va='top', fontsize=11,
         fontweight='bold', transform=ax7.transAxes)
for i, (label, val, col) in enumerate(metrics_text):
    y_pos = 0.78 - i * 0.15
    ax7.text(0.15, y_pos, label + ':',
             ha='left', va='center', fontsize=10,
             transform=ax7.transAxes, color='gray')
    ax7.text(0.85, y_pos, val,
             ha='right', va='center', fontsize=11,
             fontweight='bold', transform=ax7.transAxes, color=col)

# Border around card
for spine in ['top','bottom','left','right']:
    ax7.spines[spine].set_visible(True)
    ax7.spines[spine].set_color('#ddd')


plt.savefig('phase4_dashboard.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.show()
print(f"\nDashboard saved: phase4_dashboard.png")
print(f"\nFinal scores — MAE: {mae:.4f} | RMSE: {rmse:.4f} | R²: {r2:.4f}")