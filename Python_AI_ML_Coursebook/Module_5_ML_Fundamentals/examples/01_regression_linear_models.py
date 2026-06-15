"""
Module 5: Example 1 - Regression and Linear Models
=================================================
Master fundamental machine learning regression techniques.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt

print("=" * 70)
print("MODULE 5: MACHINE LEARNING - REGRESSION FUNDAMENTALS")
print("=" * 70)

# ============================================================================
# 1. SIMPLE LINEAR REGRESSION
# ============================================================================

print("\n" + "=" * 70)
print("1. SIMPLE LINEAR REGRESSION")
print("=" * 70)

# Generate synthetic data
np.random.seed(42)
X = np.random.rand(100, 1) * 10
y = 2.5 * X + 1 + np.random.randn(100, 1) * 2

# Create and train model
model = LinearRegression()
model.fit(X, y)

# Predictions
y_pred = model.predict(X)

# Metrics
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y, y_pred)
r2 = r2_score(y, y_pred)

print(f"Coefficients: {model.coef_[0][0]:.3f}")
print(f"Intercept: {model.intercept_[0]:.3f}")
print(f"MSE: {mse:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"MAE: {mae:.3f}")
print(f"R² Score: {r2:.3f}")

# Visualization
plt.figure(figsize=(10, 6))
plt.scatter(X, y, alpha=0.6, label='Actual')
plt.plot(X, y_pred, color='red', linewidth=2, label='Predicted')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Simple Linear Regression')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_5_ML_Fundamentals\\examples\\01_linear_regression.png')
plt.close()
print("✓ Linear regression plot saved")

# ============================================================================
# 2. MULTIPLE LINEAR REGRESSION
# ============================================================================

print("\n" + "=" * 70)
print("2. MULTIPLE LINEAR REGRESSION")
print("=" * 70)

# House price prediction
np.random.seed(42)
X = np.random.rand(200, 3) * [100, 5, 50]  # sqft, bedrooms, age
y = 150 * X[:, 0] + 50000 * X[:, 1] - 1000 * X[:, 2] + np.random.randn(200) * 20000

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# Metrics
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)

print(f"Coefficients: {model.coef_}")
print(f"Intercept: {model.intercept_:.2f}")
print(f"Training R²: {train_r2:.4f}")
print(f"Testing R²: {test_r2:.4f}")

# ============================================================================
# 3. RIDGE REGRESSION (L2 REGULARIZATION)
# ============================================================================

print("\n" + "=" * 70)
print("3. RIDGE REGRESSION (L2 Regularization)")
print("=" * 70)

# Generate data with multicollinearity
np.random.seed(42)
X = np.random.randn(100, 10)
# Create some multicollinearity
X[:, 1] = X[:, 0] + np.random.randn(100) * 0.1
y = np.sum(X * np.array([1, 0.5, 0.3, 0.2, 0.1, 0, 0, 0, 0, 0]), axis=1) + np.random.randn(100)

# Compare models
alphas = [0.01, 0.1, 1, 10, 100]
r2_scores = []

for alpha in alphas:
    ridge = Ridge(alpha=alpha)
    ridge.fit(X, y)
    r2 = r2_score(y, ridge.predict(X))
    r2_scores.append(r2)
    print(f"Alpha={alpha:5.2f}: R²={r2:.4f}")

# ============================================================================
# 4. LASSO REGRESSION (L1 REGULARIZATION)
# ============================================================================

print("\n" + "=" * 70)
print("4. LASSO REGRESSION (L1 Regularization)")
print("=" * 70)

alphas = [0.001, 0.01, 0.1, 1, 10]
non_zero_coefs = []

for alpha in alphas:
    lasso = Lasso(alpha=alpha)
    lasso.fit(X, y)
    non_zero = np.sum(lasso.coef_ != 0)
    non_zero_coefs.append(non_zero)
    print(f"Alpha={alpha:5.3f}: Non-zero coefficients={non_zero}")

print("✓ LASSO performs feature selection")

# ============================================================================
# 5. MODEL EVALUATION AND CROSS-VALIDATION
# ============================================================================

print("\n" + "=" * 70)
print("5. MODEL EVALUATION AND CROSS-VALIDATION")
print("=" * 70)

from sklearn.model_selection import cross_val_score

X = np.random.randn(200, 5)
y = np.sum(X * [1, 2, 0.5, 0.2, 0.1], axis=1) + np.random.randn(200) * 0.5

model = LinearRegression()
cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')

print(f"Cross-validation R² scores: {cv_scores}")
print(f"Mean CV R²: {cv_scores.mean():.4f}")
print(f"Std Dev: {cv_scores.std():.4f}")

# ============================================================================
# 6. POLYNOMIAL REGRESSION
# ============================================================================

print("\n" + "=" * 70)
print("6. POLYNOMIAL REGRESSION")
print("=" * 70)

from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline

# Generate non-linear data
np.random.seed(42)
X = np.linspace(0, 10, 100).reshape(-1, 1)
y = np.sin(X).ravel() * 10 + np.random.randn(100) * 2

# Create pipeline with polynomial features
degrees = [1, 2, 3, 5]
r2_scores = {}

for degree in degrees:
    poly_model = Pipeline([
        ('poly_features', PolynomialFeatures(degree=degree)),
        ('linear_regression', LinearRegression())
    ])
    poly_model.fit(X, y)
    r2 = r2_score(y, poly_model.predict(X))
    r2_scores[degree] = r2
    print(f"Degree {degree}: R²={r2:.4f}")

print("✓ Higher degree polynomials fit non-linear patterns")

# ============================================================================
# 7. FEATURE SCALING
# ============================================================================

print("\n" + "=" * 70)
print("7. FEATURE SCALING IMPORTANCE")
print("=" * 70)

# Data with different scales
X_unscaled = np.array([
    [10, 1000, 2.5],
    [20, 2000, 3.5],
    [15, 1500, 3.0]
])

print("\nOriginal features:")
print(X_unscaled)

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_unscaled)

print("\nAfter standardization:")
print(X_scaled)
print(f"Mean: {X_scaled.mean(axis=0)}")
print(f"Std: {X_scaled.std(axis=0)}")

# ============================================================================
# 8. PRACTICAL EXAMPLE: HOUSING PRICE PREDICTION
# ============================================================================

print("\n" + "=" * 70)
print("8. PRACTICAL EXAMPLE: HOUSING PRICE PREDICTION")
print("=" * 70)

# Generate housing data
np.random.seed(42)
n_samples = 300
features = pd.DataFrame({
    'SquareFootage': np.random.normal(2000, 500, n_samples),
    'Bedrooms': np.random.randint(1, 6, n_samples),
    'Age': np.random.randint(0, 100, n_samples),
    'GarageSpaces': np.random.randint(0, 4, n_samples)
})

# Price = 100*sqft + 50k*bedrooms - 500*age + 10k*garage + noise
target = (
    100 * features['SquareFootage'] +
    50000 * features['Bedrooms'] -
    500 * features['Age'] +
    10000 * features['GarageSpaces'] +
    np.random.normal(0, 50000, n_samples)
)

# Split and scale
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Evaluate
train_r2 = r2_score(y_train, model.predict(X_train_scaled))
test_r2 = r2_score(y_test, model.predict(X_test_scaled))

print(f"Training R²: {train_r2:.4f}")
print(f"Testing R²: {test_r2:.4f}")
print(f"Test RMSE: ${np.sqrt(mean_squared_error(y_test, model.predict(X_test_scaled))):,.2f}")

# Feature importance
feature_names = features.columns
coefficients = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': model.coef_
}).sort_values('Coefficient', key=abs, ascending=False)

print("\nFeature Importance:")
print(coefficients)

print("\n" + "=" * 70)
print("✓ Module 5 Example 1 Completed!")
print("=" * 70)
