# Module 7: Real-World Projects - Project 2
# Iris Classification with Complete Pipeline

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                            f1_score, confusion_matrix, classification_report,
                            roc_curve, auc)

print("=" * 60)
print("PROJECT 2: IRIS CLASSIFICATION")
print("=" * 60)

# ====================================================
# === 1. LOAD AND EXPLORE DATA ===
# ====================================================
print("\n1. LOADING AND EXPLORING DATA")
print("-" * 60)

iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

df = pd.DataFrame(X, columns=feature_names)
df['target'] = y
df['target_name'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

print(f"Dataset shape: {df.shape}")
print(f"\nFeature info:\n{df.describe()}")
print(f"\nTarget distribution:\n{df['target'].value_counts()}")

# ====================================================
# === 2. EXPLORATORY DATA ANALYSIS ===
# ====================================================
print("\n2. EXPLORATORY DATA ANALYSIS")
print("-" * 60)

# Visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for idx, feature in enumerate(feature_names):
    ax = axes[idx // 2, idx % 2]
    for target in range(3):
        mask = df['target'] == target
        ax.hist(df[mask][feature], alpha=0.5, label=target_names[target])
    ax.set_xlabel(feature)
    ax.set_ylabel('Frequency')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.suptitle('Feature Distributions by Class', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ====================================================
# === 3. FEATURE ENGINEERING ===
# ====================================================
print("\n3. FEATURE ENGINEERING")
print("-" * 60)

# Create derived features
df['sepal_ratio'] = df['sepal length (cm)'] / (df['sepal width (cm)'] + 0.01)
df['petal_ratio'] = df['petal length (cm)'] / (df['petal width (cm)'] + 0.01)
df['size'] = df['sepal length (cm)'] + df['sepal width (cm)'] + \
             df['petal length (cm)'] + df['petal width (cm)']

X_engineered = df[list(feature_names) + ['sepal_ratio', 'petal_ratio', 'size']].values
y = df['target'].values

print(f"Original features: {X.shape[1]}")
print(f"Engineered features: {X_engineered.shape[1]}")

# ====================================================
# === 4. DATA PREPROCESSING ===
# ====================================================
print("\n4. DATA PREPROCESSING")
print("-" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X_engineered, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set size: {X_train_scaled.shape}")
print(f"Test set size: {X_test_scaled.shape}")

# ====================================================
# === 5. MODEL TRAINING ===
# ====================================================
print("\n5. MODEL TRAINING")
print("-" * 60)

# Train Decision Tree
dt_classifier = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_classifier.fit(X_train_scaled, y_train)
dt_cv_scores = cross_val_score(dt_classifier, X_train_scaled, y_train, cv=5)

print(f"Decision Tree CV Score: {dt_cv_scores.mean():.4f} (+/- {dt_cv_scores.std():.4f})")

# Train Random Forest
rf_classifier = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf_classifier.fit(X_train_scaled, y_train)
rf_cv_scores = cross_val_score(rf_classifier, X_train_scaled, y_train, cv=5)

print(f"Random Forest CV Score: {rf_cv_scores.mean():.4f} (+/- {rf_cv_scores.std():.4f})")

# ====================================================
# === 6. HYPERPARAMETER TUNING ===
# ====================================================
print("\n6. HYPERPARAMETER TUNING")
print("-" * 60)

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'min_samples_split': [2, 5]
}

grid_search = GridSearchCV(RandomForestClassifier(random_state=42),
                          param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train_scaled, y_train)

print(f"Best parameters: {grid_search.best_params_}")
print(f"Best CV score: {grid_search.best_score_:.4f}")

# ====================================================
# === 7. MODEL EVALUATION ===
# ====================================================
print("\n7. MODEL EVALUATION")
print("-" * 60)

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")

# ====================================================
# === 8. CONFUSION MATRIX ===
# ====================================================
print("\n8. CONFUSION MATRIX ANALYSIS")
print("-" * 60)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
           xticklabels=target_names, yticklabels=target_names)
plt.title('Confusion Matrix', fontsize=12, fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))

# ====================================================
# === 9. FEATURE IMPORTANCE ===
# ====================================================
print("\n9. FEATURE IMPORTANCE ANALYSIS")
print("-" * 60)

feature_importance = pd.DataFrame({
    'Feature': list(feature_names) + ['sepal_ratio', 'petal_ratio', 'size'],
    'Importance': best_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(feature_importance)

plt.figure(figsize=(10, 6))
plt.barh(feature_importance['Feature'], feature_importance['Importance'], alpha=0.7)
plt.xlabel('Importance')
plt.title('Feature Importance', fontweight='bold')
plt.gca().invert_yaxis()
plt.show()

# ====================================================
# === 10. FINAL SUMMARY ===
# ====================================================
print("\n10. PROJECT SUMMARY")
print("-" * 60)
print(f"✓ Trained Random Forest with {best_model.n_estimators} estimators")
print(f"✓ Test Accuracy: {accuracy:.2%}")
print(f"✓ Model successfully classifies iris flowers")
print(f"✓ Key features: {feature_importance['Feature'].iloc[0]}, " +
      f"{feature_importance['Feature'].iloc[1]}")

print("\n" + "=" * 60)
print("PROJECT 2 COMPLETE")
print("=" * 60)
