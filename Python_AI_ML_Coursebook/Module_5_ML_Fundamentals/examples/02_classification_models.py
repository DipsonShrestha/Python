# Module 5: Machine Learning - Example 2
# Classification Models and Techniques

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, confusion_matrix, roc_curve, auc, 
                            classification_report)
import seaborn as sns

# ====================================================
# === 1. LOADING AND EXPLORING THE IRIS DATASET ===
# ====================================================
"""
The Iris dataset is a classic dataset with 150 samples and 4 features.
It's ideal for learning classification techniques.
"""

iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# Convert to DataFrame for easier exploration
df = pd.DataFrame(X, columns=feature_names)
df['target'] = y
df['target_name'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

print("Dataset Info:")
print(df.head(10))
print(f"\nShape: {df.shape}")
print(f"\nTarget Distribution:\n{df['target'].value_counts()}")
print(f"\nFeature Statistics:\n{df[feature_names].describe()}")

# ====================================================
# === 2. DATA VISUALIZATION FOR CLASSIFICATION ===
# ====================================================
"""
Visualizing features helps understand class separation
and identify potential classification difficulty.
"""

# Pairplot for all features
sns.pairplot(df, hue='target_name', diag_kind='kde', 
            palette={'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'})
plt.suptitle('Iris Dataset: Feature Relationships', fontsize=14, fontweight='bold', y=1.001)
plt.show()

# ====================================================
# === 3. LOGISTIC REGRESSION ===
# ====================================================
"""
Logistic Regression is simple, interpretable, and works well
for binary and multi-class classification.
"""

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Standardize features (important for logistic regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Logistic Regression
log_reg = LogisticRegression(max_iter=200, random_state=42)
log_reg.fit(X_train_scaled, y_train)

# Predictions
y_pred_log = log_reg.predict(X_test_scaled)

# Evaluation
print("\n=== Logistic Regression ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred_log):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_log, average='weighted'):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_log, average='weighted'):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_log, average='weighted'):.4f}")

# ====================================================
# === 4. DECISION TREE CLASSIFIER ===
# ====================================================
"""
Decision Trees are interpretable and can capture non-linear patterns.
However, they tend to overfit on complex data.
"""

# Train Decision Tree
dt_classifier = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_classifier.fit(X_train, y_train)

# Predictions
y_pred_dt = dt_classifier.predict(X_test)

print("\n=== Decision Tree ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred_dt):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_dt, average='weighted'):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_dt, average='weighted'):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_dt, average='weighted'):.4f}")

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': dt_classifier.feature_importances_
}).sort_values('Importance', ascending=False)

print(f"\nFeature Importance:\n{feature_importance}")

# ====================================================
# === 5. RANDOM FOREST CLASSIFIER ===
# ====================================================
"""
Random Forests combine multiple decision trees, reducing overfitting
and typically improving prediction accuracy.
"""

# Train Random Forest
rf_classifier = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf_classifier.fit(X_train, y_train)

# Predictions
y_pred_rf = rf_classifier.predict(X_test)

print("\n=== Random Forest ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_rf, average='weighted'):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_rf, average='weighted'):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_rf, average='weighted'):.4f}")

# ====================================================
# === 6. SUPPORT VECTOR MACHINE (SVM) ===
# ====================================================
"""
SVMs find optimal decision boundaries and work well with high-dimensional data.
Kernel selection is crucial for non-linear problems.
"""

# Train SVM with RBF kernel
svm_classifier = SVC(kernel='rbf', random_state=42)
svm_classifier.fit(X_train_scaled, y_train)

# Predictions
y_pred_svm = svm_classifier.predict(X_test_scaled)

print("\n=== Support Vector Machine (RBF kernel) ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred_svm):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_svm, average='weighted'):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_svm, average='weighted'):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_svm, average='weighted'):.4f}")

# ====================================================
# === 7. CONFUSION MATRIX AND CLASSIFICATION REPORT ===
# ====================================================
"""
Confusion matrices show where the model makes mistakes.
Classification reports provide detailed performance metrics per class.
"""

# Confusion matrix for Random Forest
cm = confusion_matrix(y_test, y_pred_rf)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
           xticklabels=target_names, yticklabels=target_names)
plt.title('Confusion Matrix - Random Forest', fontsize=12, fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# Classification report
print("\n=== Classification Report (Random Forest) ===")
print(classification_report(y_test, y_pred_rf, target_names=target_names))

# ====================================================
# === 8. CROSS-VALIDATION ===
# ====================================================
"""
Cross-validation provides more reliable performance estimates
by testing on multiple data splits.
"""

models = {
    'Logistic Regression': LogisticRegression(max_iter=200),
    'Decision Tree': DecisionTreeClassifier(max_depth=5),
    'Random Forest': RandomForestClassifier(n_estimators=100),
    'SVM': SVC()
}

print("\n=== Cross-Validation Scores (5-fold) ===")
cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train_scaled if name == 'SVM' else X_train, 
                            y_train, cv=5, scoring='accuracy')
    cv_results[name] = scores
    print(f"{name}: {scores.mean():.4f} (+/- {scores.std():.4f})")

# ====================================================
# === 9. MODEL COMPARISON VISUALIZATION ===
# ====================================================
"""
Comparing model performance helps select the best approach
for the specific problem.
"""

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy comparison
model_names = list(cv_results.keys())
accuracies = [cv_results[name].mean() for name in model_names]
stds = [cv_results[name].std() for name in model_names]

axes[0].bar(model_names, accuracies, yerr=stds, capsize=5, alpha=0.7, 
           color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A'])
axes[0].set_ylabel('Cross-Validation Accuracy')
axes[0].set_title('Model Comparison (5-fold CV)', fontweight='bold')
axes[0].set_ylim(0, 1)
axes[0].grid(True, alpha=0.3, axis='y')
plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45, ha='right')

# Individual test accuracies
test_accuracies = [
    accuracy_score(y_test, log_reg.predict(X_test_scaled)),
    accuracy_score(y_test, y_pred_dt),
    accuracy_score(y_test, y_pred_rf),
    accuracy_score(y_test, y_pred_svm)
]

axes[1].bar(model_names, test_accuracies, alpha=0.7,
           color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A'])
axes[1].set_ylabel('Test Accuracy')
axes[1].set_title('Test Set Accuracy', fontweight='bold')
axes[1].set_ylim(0, 1)
axes[1].grid(True, alpha=0.3, axis='y')
plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.show()

# ====================================================
# === 10. HANDLING CLASS IMBALANCE ===
# ====================================================
"""
In real-world problems, classes are often imbalanced.
Different strategies can address this issue.
"""

# Create imbalanced dataset
X_imbalanced, y_imbalanced = make_classification(
    n_samples=1000, n_features=20, n_informative=15, n_redundant=5,
    weights=[0.9, 0.05, 0.05], random_state=42
)

X_train_im, X_test_im, y_train_im, y_test_im = train_test_split(
    X_imbalanced, y_imbalanced, test_size=0.3, random_state=42
)

print("\n=== Class Distribution ===")
print(f"Training set: {np.bincount(y_train_im)}")
print(f"Test set: {np.bincount(y_test_im)}")

# Strategy 1: Class weights
rf_weighted = RandomForestClassifier(class_weight='balanced', random_state=42)
rf_weighted.fit(X_train_im, y_train_im)
y_pred_weighted = rf_weighted.predict(X_test_im)

print(f"\nRandom Forest with Class Weights:")
print(f"  F1-Score: {f1_score(y_test_im, y_pred_weighted, average='weighted'):.4f}")

print("\n✓ Classification Models Complete")
