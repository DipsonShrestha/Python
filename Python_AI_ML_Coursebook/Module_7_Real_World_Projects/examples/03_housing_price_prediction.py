# Module 7: Real-World Projects - Project 3
# Housing Price Prediction with Regression

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

print("=" * 60)
print("PROJECT 3: HOUSING PRICE PREDICTION")
print("=" * 60)

# ====================================================
# === 1. LOAD CALIFORNIA HOUSING DATASET ===
# ====================================================
print("\n1. LOADING DATA")
print("-" * 60)

housing = fetch_california_housing()
X = housing.data
y = housing.target
feature_names = housing.feature_names

df = pd.DataFrame(X, columns=feature_names)
df['Price'] = y

print(f"Dataset shape: {df.shape}")
print(f"\nFeature info:\n{df.describe()}")
print(f"\nTarget (Price) statistics:\n{df['Price'].describe()}")

# ====================================================
# === 2. EXPLORATORY DATA ANALYSIS ===
# ====================================================
print("\n2. EXPLORATORY DATA ANALYSIS")
print("-" * 60)

# Correlation analysis
corr = df.corr()['Price'].sort_values(ascending=False)
print(f"\nFeature correlations with Price:\n{corr}")

# Visualizations
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.ravel()

for idx, feature in enumerate(feature_names[:6]):
    axes[idx].scatter(df[feature], df['Price'], alpha=0.3, s=10)
    axes[idx].set_xlabel(feature)
    axes[idx].set_ylabel('Price')
    axes[idx].grid(True, alpha=0.3)

plt.suptitle('Feature vs Price Relationships', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ====================================================
# === 3. DATA PREPROCESSING ===
# ====================================================
print("\n3. DATA PREPROCESSING")
print("-" * 60)

# Check for missing values
print(f"Missing values: {df.isnull().sum().sum()}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set: {X_train_scaled.shape}")
print(f"Test set: {X_test_scaled.shape}")

# ====================================================
# === 4. BASELINE MODEL ===
# ====================================================
print("\n4. BASELINE MODEL")
print("-" * 60)

baseline_model = LinearRegression()
baseline_model.fit(X_train_scaled, y_train)

y_pred_baseline = baseline_model.predict(X_test_scaled)
baseline_r2 = r2_score(y_test, y_pred_baseline)
baseline_rmse = np.sqrt(mean_squared_error(y_test, y_pred_baseline))
baseline_mae = mean_absolute_error(y_test, y_pred_baseline)

print(f"Linear Regression Results:")
print(f"  R² Score: {baseline_r2:.4f}")
print(f"  RMSE: ${baseline_rmse:.4f}")
print(f"  MAE: ${baseline_mae:.4f}")

# ====================================================
# === 5. REGULARIZATION MODELS ===
# ====================================================
print("\n5. REGULARIZATION MODELS")
print("-" * 60)

# Ridge Regression
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train_scaled, y_train)
y_pred_ridge = ridge_model.predict(X_test_scaled)
ridge_r2 = r2_score(y_test, y_pred_ridge)
ridge_rmse = np.sqrt(mean_squared_error(y_test, y_pred_ridge))

print(f"Ridge Regression Results:")
print(f"  R² Score: {ridge_r2:.4f}")
print(f"  RMSE: ${ridge_rmse:.4f}")

# Lasso Regression
lasso_model = Lasso(alpha=0.1)
lasso_model.fit(X_train_scaled, y_train)
y_pred_lasso = lasso_model.predict(X_test_scaled)
lasso_r2 = r2_score(y_test, y_pred_lasso)
lasso_rmse = np.sqrt(mean_squared_error(y_test, y_pred_lasso))

print(f"Lasso Regression Results:")
print(f"  R² Score: {lasso_r2:.4f}")
print(f"  RMSE: ${lasso_rmse:.4f}")

# ====================================================
# === 6. ENSEMBLE MODELS ===
# ====================================================
print("\n6. ENSEMBLE MODELS")
print("-" * 60)

# Random Forest
rf_model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42)
rf_model.fit(X_train_scaled, y_train)
y_pred_rf = rf_model.predict(X_test_scaled)
rf_r2 = r2_score(y_test, y_pred_rf)
rf_rmse = np.sqrt(mean_squared_error(y_test, y_pred_rf))

print(f"Random Forest Results:")
print(f"  R² Score: {rf_r2:.4f}")
print(f"  RMSE: ${rf_rmse:.4f}")

# Gradient Boosting
gb_model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, 
                                    max_depth=5, random_state=42)
gb_model.fit(X_train_scaled, y_train)
y_pred_gb = gb_model.predict(X_test_scaled)
gb_r2 = r2_score(y_test, y_pred_gb)
gb_rmse = np.sqrt(mean_squared_error(y_test, y_pred_gb))

print(f"Gradient Boosting Results:")
print(f"  R² Score: {gb_r2:.4f}")
print(f"  RMSE: ${gb_rmse:.4f}")

# ====================================================
# === 7. MODEL COMPARISON ===
# ====================================================
print("\n7. MODEL COMPARISON")
print("-" * 60)

results = pd.DataFrame({
    'Model': ['Linear Regression', 'Ridge', 'Lasso', 'Random Forest', 'Gradient Boosting'],
    'R² Score': [baseline_r2, ridge_r2, lasso_r2, rf_r2, gb_r2],
    'RMSE': [baseline_rmse, ridge_rmse, lasso_rmse, rf_rmse, gb_rmse]
}).sort_values('R² Score', ascending=False)

print(results)

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].barh(results['Model'], results['R² Score'], alpha=0.7, color='skyblue')
axes[0].set_xlabel('R² Score')
axes[0].set_title('Model Comparison - R² Score', fontweight='bold')
axes[0].set_xlim(0, 1)
axes[0].grid(True, alpha=0.3, axis='x')

axes[1].barh(results['Model'], results['RMSE'], alpha=0.7, color='lightcoral')
axes[1].set_xlabel('RMSE')
axes[1].set_title('Model Comparison - RMSE', fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.show()

# ====================================================
# === 8. BEST MODEL FEATURE IMPORTANCE ===
# ====================================================
print("\n8. FEATURE IMPORTANCE")
print("-" * 60)

feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': gb_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(feature_importance)

plt.figure(figsize=(10, 6))
plt.barh(feature_importance['Feature'], feature_importance['Importance'], alpha=0.7)
plt.xlabel('Feature Importance')
plt.title('Gradient Boosting Feature Importance', fontweight='bold')
plt.gca().invert_yaxis()
plt.show()

# ====================================================
# === 9. RESIDUAL ANALYSIS ===
# ====================================================
print("\n9. RESIDUAL ANALYSIS")
print("-" * 60)

residuals = y_test - y_pred_gb

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Residual plot
axes[0].scatter(y_pred_gb, residuals, alpha=0.3, s=20)
axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
axes[0].set_xlabel('Predicted Price')
axes[0].set_ylabel('Residuals')
axes[0].set_title('Residual Plot', fontweight='bold')
axes[0].grid(True, alpha=0.3)

# Residual distribution
axes[1].hist(residuals, bins=50, alpha=0.7, edgecolor='black')
axes[1].set_xlabel('Residuals')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Residual Distribution', fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ====================================================
# === 10. SUMMARY ===
# ====================================================
print("\n10. PROJECT SUMMARY")
print("-" * 60)
print(f"✓ Dataset: {X.shape[0]} samples, {X.shape[1]} features")
print(f"✓ Best Model: Gradient Boosting")
print(f"✓ Test R² Score: {gb_r2:.4f}")
print(f"✓ Average Prediction Error (RMSE): ${gb_rmse:.2f}")
print(f"✓ Top Feature: {feature_importance['Feature'].iloc[0]}")

print("\n" + "=" * 60)
print("PROJECT 3 COMPLETE")
print("=" * 60)
