import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

os.makedirs('plots', exist_ok=True)

df = pd.read_csv('india_house_price.csv')
df = df.drop(columns=['id', 'ID', 'Id', 'Price_per_SqFt'], errors='ignore')

print("Dataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nMissing values:")
print(df.isnull().sum())

TARGET_COLUMN = 'Price_in_Lakhs'

df = df.dropna(subset=[TARGET_COLUMN])

numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
for col in numerical_cols:
    df[col] = df[col].fillna(df[col].median())

categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

Q1 = df[TARGET_COLUMN].quantile(0.25)
Q3 = df[TARGET_COLUMN].quantile(0.75)
IQR = Q3 - Q1
df = df[
    (df[TARGET_COLUMN] >= Q1 - 1.5 * IQR) &
    (df[TARGET_COLUMN] <= Q3 + 1.5 * IQR)
]

print("\nShape after outlier removal:", df.shape)

le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col].astype(str))

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("\nTraining set size:", X_train.shape)
print("Test set size:", X_test.shape)

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_predictions = lr_model.predict(X_test)

dt_model = DecisionTreeRegressor(max_depth=10, random_state=42)
dt_model.fit(X_train, y_train)
dt_predictions = dt_model.predict(X_test)

rf_model = RandomForestRegressor(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

print("\nAll models trained.")

def evaluate_model(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f"\n{name}:")
    print(f"  RMSE : {rmse:,.2f}")
    print(f"  MAE  : {mae:,.2f}")
    print(f"  R\u00b2   : {r2:.4f}")
    return rmse, mae, r2

lr_rmse, lr_mae, lr_r2 = evaluate_model("Linear Regression", y_test, lr_predictions)
dt_rmse, dt_mae, dt_r2 = evaluate_model("Decision Tree",     y_test, dt_predictions)
rf_rmse, rf_mae, rf_r2 = evaluate_model("Random Forest",     y_test, rf_predictions)

cv_scores = cross_val_score(
    RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    X_scaled, y, cv=5, scoring='r2', n_jobs=-1
)
print(f"\nRandom Forest 5-Fold CV R\u00b2: {cv_scores.mean():.4f} \u00b1 {cv_scores.std():.4f}")

# GRAPH 1 - Price Distribution
plt.figure(figsize=(10, 6))
sns.histplot(y, bins=50, kde=True, color='steelblue')
plt.title('Distribution of House Prices', fontsize=14, fontweight='bold')
plt.xlabel('Price (Lakhs INR)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.tight_layout()
plt.savefig('plots/01_price_distribution.png', dpi=150)
plt.close()
print("\nSaved: 01_price_distribution.png")

# GRAPH 2 - Correlation Heatmap
plt.figure(figsize=(14, 10))
corr_matrix = df.select_dtypes(include=[np.number]).corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    center=0,
    square=True,
    linewidths=0.5,
    annot_kws={"size": 7}
)
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/02_correlation_heatmap.png', dpi=150)
plt.close()
print("Saved: 02_correlation_heatmap.png")

# GRAPH 3 - Feature Importance
feature_names = X.columns.tolist()
importances   = rf_model.feature_importances_
indices       = np.argsort(importances)[::-1][:10]

plt.figure(figsize=(10, 6))
colors = plt.cm.Blues(np.linspace(0.4, 0.9, 10))
plt.barh(
    range(10),
    importances[indices][::-1],
    color=colors
)
plt.yticks(
    range(10),
    [feature_names[i] for i in indices][::-1],
    fontsize=11
)
plt.xlabel('Importance Score', fontsize=12)
plt.title('Top 10 Feature Importances \u2014 Random Forest', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/03_feature_importance.png', dpi=150)
plt.close()
print("Saved: 03_feature_importance.png")

# GRAPH 4 - Model Comparison
models      = ['Linear\nRegression', 'Decision\nTree', 'Random\nForest']
rmse_scores = [lr_rmse, dt_rmse, rf_rmse]
mae_scores  = [lr_mae,  dt_mae,  rf_mae]
r2_scores   = [lr_r2,   dt_r2,   rf_r2]
bar_colors  = ['#e74c3c', '#f39c12', '#2ecc71']
x           = np.arange(len(models))

fig, axes = plt.subplots(1, 3, figsize=(15, 6))

for ax, scores, label in zip(
    axes,
    [rmse_scores, mae_scores, r2_scores],
    ['RMSE (Lakhs)', 'MAE (Lakhs)', 'R\u00b2 Score']
):
    bars = ax.bar(x, scores, width=0.5, color=bar_colors)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel(label, fontsize=11)
    ax.set_title(f'{label} Comparison', fontweight='bold')
    for bar, val in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.01,
            f'{val:.3f}',
            ha='center', va='bottom', fontsize=9
        )

plt.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/04_model_comparison.png', dpi=150)
plt.close()
print("Saved: 04_model_comparison.png")

# GRAPH 5 - Actual vs Predicted
plt.figure(figsize=(8, 8))
plt.scatter(y_test, rf_predictions, alpha=0.3, color='steelblue', s=10, label='Predictions')
min_val = min(y_test.min(), rf_predictions.min())
max_val = max(y_test.max(), rf_predictions.max())
plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    'r--', lw=2, label='Perfect Prediction Line'
)
plt.xlabel('Actual Price (Lakhs INR)', fontsize=12)
plt.ylabel('Predicted Price (Lakhs INR)', fontsize=12)
plt.title('Actual vs Predicted Prices \u2014 Random Forest', fontsize=14, fontweight='bold')
plt.legend()
plt.tight_layout()
plt.savefig('plots/05_actual_vs_predicted.png', dpi=150)
plt.close()
print("Saved: 05_actual_vs_predicted.png")

print("\nAll 5 plots saved in the plots/ folder.")
print("\nFinal Results Summary:")
print(f"Linear Regression \u2014 RMSE: {lr_rmse:,.2f} | MAE: {lr_mae:,.2f} | R\u00b2: {lr_r2:.4f}")
print(f"Decision Tree     \u2014 RMSE: {dt_rmse:,.2f} | MAE: {dt_mae:,.2f} | R\u00b2: {dt_r2:.4f}")
print(f"Random Forest     \u2014 RMSE: {rf_rmse:,.2f} | MAE: {rf_mae:,.2f} | R\u00b2: {rf_r2:.4f}")
print(f"RF Cross-Val R\u00b2   \u2014 Mean: {cv_scores.mean():.4f} | Std: {cv_scores.std():.4f}")
