# Module 5: Machine Learning - Example 4
# Feature Engineering and Model Selection

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression, load_diabetes
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import seaborn as sns

# ====================================================
# === 1. LOADING REAL-WORLD DATASET ===
# ====================================================
"""
The Diabetes dataset contains 442 samples with 10 features
predicting disease progression. Real features need careful engineering.
"""

diabetes = load_diabetes()
X = diabetes.data
y = diabetes.target
feature_names = diabetes.feature_names

df = pd.DataFrame(X, columns=feature_names)
df['Target'] = y

print("Dataset Information:")
print(df.head(10))
print(f"\nShape: {df.shape}")
print(f"\nFeature Correlations with Target:")
correlations = df.corr()['Target'].sort_values(ascending=False)
print(correlations)

# ====================================================
# === 2. EXPLORATORY DATA ANALYSIS ===
# ====================================================
"""
EDA helps identify patterns, outliers, and relationships
before building models.
"""

# Feature distributions
fig, axes = plt.subplots(2, 5, figsize=(15, 8))
axes = axes.ravel()

for idx, feature in enumerate(feature_names):
    axes[idx].hist(X[:, idx], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    axes[idx].set_title(f'{feature}')
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.suptitle('Feature Distributions', fontsize=14, fontweight='bold', y=1.001)
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(correlations.to_frame(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Feature Correlation with Target', fontsize=12, fontweight='bold')
plt.show()

# ====================================================
# === 3. FEATURE SCALING ===
# ====================================================
"""
Feature scaling is crucial for algorithms sensitive to magnitude
(e.g., distance-based, gradient-based algorithms).
"""

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Compare different scaling methods
scalers = {
    'No Scaling': None,
    'StandardScaler': StandardScaler(),
    'MinMaxScaler': MinMaxScaler()
}

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for idx, (name, scaler) in enumerate(scalers.items()):
    if scaler is None:
        X_scaled = X_train
    else:
        X_scaled = scaler.fit_transform(X_train)
    
    axes[idx].boxplot(X_scaled.T)
    axes[idx].set_title(name, fontweight='bold')
    axes[idx].set_ylabel('Feature Value')
    axes[idx].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

# ====================================================
# === 4. FEATURE SELECTION ===
# ====================================================
"""
Feature selection reduces dimensionality, improves interpretability,
and can improve model performance by removing noise.
"""

# Method 1: SelectKBest with f-score
selector_kbest = SelectKBest(f_regression, k=5)
X_kbest = selector_kbest.fit_transform(X_train, y_train)

selected_features_kbest = [feature_names[i] for i in selector_kbest.get_support(indices=True)]
scores_kbest = selector_kbest.scores_

print("\n=== Feature Selection: SelectKBest (f_regression) ===")
print(f"Selected Features: {selected_features_kbest}")

# Visualize feature scores
feature_scores = pd.DataFrame({
    'Feature': feature_names,
    'Score': scores_kbest
}).sort_values('Score', ascending=False)

plt.figure(figsize=(10, 6))
plt.barh(feature_scores['Feature'], feature_scores['Score'], alpha=0.7, color='skyblue')
plt.xlabel('F-Score')
plt.title('Feature Importance (f_regression)', fontweight='bold')
plt.gca().invert_yaxis()
plt.show()

# Method 2: Mutual Information
selector_mi = SelectKBest(mutual_info_regression, k=5)
X_mi = selector_mi.fit_transform(X_train, y_train)

selected_features_mi = [feature_names[i] for i in selector_mi.get_support(indices=True)]
scores_mi = selector_mi.scores_

print("\n=== Feature Selection: Mutual Information ===")
print(f"Selected Features: {selected_features_mi}")

# ====================================================
# === 5. FEATURE ENGINEERING: POLYNOMIAL FEATURES ===
# ====================================================
"""
Creating polynomial features can help capture non-linear relationships.
However, this increases dimensionality and risk of overfitting.
"""

# Create polynomial features
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly_train = poly.fit_transform(X_train)
X_poly_test = poly.transform(X_test)

print(f"\n=== Polynomial Features ===")
print(f"Original features: {X_train.shape[1]}")
print(f"Polynomial features (degree=2): {X_poly_train.shape[1]}")

# Train models with and without polynomial features
lr_original = LinearRegression()
lr_original.fit(X_train, y_train)
r2_original = r2_score(y_test, lr_original.predict(X_test))

lr_poly = LinearRegression()
lr_poly.fit(X_poly_train, y_train)
r2_poly = r2_score(y_test, lr_poly.predict(X_poly_test))

print(f"Linear Regression (original features) R²: {r2_original:.4f}")
print(f"Linear Regression (polynomial features) R²: {r2_poly:.4f}")

# ====================================================
# === 6. DIMENSIONALITY REDUCTION: PCA ===
# ====================================================
"""
Principal Component Analysis (PCA) reduces dimensionality while
retaining most of the variance in the data.
"""

pca = PCA()
pca.fit(X_train)

# Calculate cumulative explained variance
cumsum_variance = np.cumsum(pca.explained_variance_ratio_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, len(cumsum_variance) + 1), cumsum_variance, 'bo-', linewidth=2, markersize=6)
plt.axhline(y=0.95, color='r', linestyle='--', linewidth=2, label='95% Variance')
plt.axvline(x=5, color='g', linestyle='--', linewidth=2, label='5 Components')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('PCA: Cumulative Explained Variance', fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print(f"\n=== PCA Analysis ===")
print(f"Explained variance by first 3 components: {cumsum_variance[2]:.4f}")
print(f"Explained variance by first 5 components: {cumsum_variance[4]:.4f}")

# Use PCA for dimensionality reduction
pca_reduced = PCA(n_components=5)
X_pca_train = pca_reduced.fit_transform(X_train)
X_pca_test = pca_reduced.transform(X_test)

lr_pca = LinearRegression()
lr_pca.fit(X_pca_train, y_train)
r2_pca = r2_score(y_test, lr_pca.predict(X_pca_test))

print(f"Linear Regression (5 PCA components) R²: {r2_pca:.4f}")

# ====================================================
# === 7. REGULARIZATION: RIDGE VS LASSO ===
# ====================================================
"""
Regularization reduces model complexity and overfitting
by penalizing large coefficients.
"""

# Test different regularization strengths
alphas = np.logspace(-3, 3, 7)
ridge_scores = []
lasso_scores = []

for alpha in alphas:
    ridge = Ridge(alpha=alpha)
    lasso = Lasso(alpha=alpha, max_iter=10000)
    
    ridge.fit(X_train, y_train)
    lasso.fit(X_train, y_train)
    
    ridge_scores.append(ridge.score(X_test, y_test))
    lasso_scores.append(lasso.score(X_test, y_test))

plt.figure(figsize=(10, 6))
plt.semilogx(alphas, ridge_scores, 'o-', linewidth=2, markersize=8, label='Ridge')
plt.semilogx(alphas, lasso_scores, 's-', linewidth=2, markersize=8, label='Lasso')
plt.xlabel('Alpha (Regularization Strength)')
plt.ylabel('Test R² Score')
plt.title('Regularization: Ridge vs Lasso', fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# ====================================================
# === 8. HYPERPARAMETER TUNING WITH GRIDSEARCH ===
# ====================================================
"""
GridSearchCV exhaustively searches over specified hyperparameters
to find the best combination.
"""

# Define hyperparameter grid
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7, 10],
    'learning_rate': [0.01, 0.1, 0.5]
}

# Create model
gb_model = GradientBoostingRegressor(random_state=42)

# Perform grid search
grid_search = GridSearchCV(gb_model, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_search.fit(X_train, y_train)

print(f"\n=== GridSearchCV Results ===")
print(f"Best hyperparameters: {grid_search.best_params_}")
print(f"Best cross-validation R²: {grid_search.best_score_:.4f}")

# Evaluate on test set
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)
test_r2 = r2_score(y_test, y_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"Test R²: {test_r2:.4f}")
print(f"Test RMSE: {test_rmse:.4f}")

# ====================================================
# === 9. PIPELINES FOR REPRODUCIBILITY ===
# ====================================================
"""
Pipelines ensure consistent preprocessing and reduce data leakage
by preventing preprocessing on the entire dataset.
"""

# Create pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('feature_selection', SelectKBest(f_regression, k=7)),
    ('model', GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42))
])

# Train pipeline
pipeline.fit(X_train, y_train)

# Evaluate
train_score = pipeline.score(X_train, y_train)
test_score = pipeline.score(X_test, y_test)

print(f"\n=== Pipeline Results ===")
print(f"Train R²: {train_score:.4f}")
print(f"Test R²: {test_score:.4f}")

# ====================================================
# === 10. MODEL COMPARISON ===
# ====================================================
"""
Comparing multiple models helps identify the best approach
for the specific problem.
"""

models = {
    'Linear Regression': LinearRegression(),
    'Ridge': Ridge(alpha=1.0),
    'Lasso': Lasso(alpha=0.1),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

# Standardize features for all models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

results = []
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    results.append({'Model': name, 'R²': r2, 'RMSE': rmse, 'MAE': mae})

results_df = pd.DataFrame(results).sort_values('R²', ascending=False)

print("\n=== Model Comparison ===")
print(results_df.to_string(index=False))

# Visualize comparison
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].barh(results_df['Model'], results_df['R²'], alpha=0.7, color='skyblue')
axes[0].set_xlabel('R² Score')
axes[0].set_title('R² Score Comparison', fontweight='bold')
axes[0].grid(True, alpha=0.3, axis='x')

axes[1].barh(results_df['Model'], results_df['RMSE'], alpha=0.7, color='lightcoral')
axes[1].set_xlabel('RMSE')
axes[1].set_title('RMSE Comparison', fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='x')

axes[2].barh(results_df['Model'], results_df['MAE'], alpha=0.7, color='lightgreen')
axes[2].set_xlabel('MAE')
axes[2].set_title('MAE Comparison', fontweight='bold')
axes[2].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.show()

print("\n✓ Feature Engineering and Model Selection Complete")
