# Module 5: Machine Learning Fundamentals - Homework Solutions

## Solution Set 1: Regression Models

### Problem 1.1: Linear regression prediction
```python
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import numpy as np

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 6, 8, 10])

model = LinearRegression()
model.fit(X, y)
prediction = model.predict([[6]])
print(f"Prediction for X=6: {prediction[0]}")
print(f"Coefficient: {model.coef_[0]}")
print(f"Intercept: {model.intercept_}")
```

### Problem 1.2: Model evaluation metrics
```python
from sklearn.metrics import mean_squared_error, r2_score

y_true = np.array([3, -0.5, 2, 7])
y_pred = np.array([2.5, 0.0, 2, 8])

mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R² Score: {r2:.4f}")
```

### Problem 1.3: Train-test split
```python
X = np.random.randn(100, 5)
y = np.random.randn(100)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print(f"Train R²: {train_score:.4f}")
print(f"Test R²: {test_score:.4f}")
```

### Problem 1.4: Polynomial features
```python
from sklearn.preprocessing import PolynomialFeatures

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([1, 4, 9, 16, 25])

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)
r2 = model.score(X_poly, y)
print(f"R² Score (degree=2): {r2:.4f}")
```

### Problem 1.5: Regularization (Ridge)
```python
from sklearn.linear_model import Ridge

X = np.random.randn(100, 10)
y = np.random.randn(100)

ridge = Ridge(alpha=1.0)
ridge.fit(X, y)
score = ridge.score(X, y)
print(f"Ridge R² Score: {score:.4f}")
```

---

## Solution Set 2: Classification Models

### Problem 2.1: Logistic regression
```python
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)
score = model.score(X_test, y_test)
print(f"Accuracy: {score:.4f}")
```

### Problem 2.2: Decision tree
```python
from sklearn.tree import DecisionTreeClassifier

X = np.random.randn(100, 5)
y = np.random.randint(0, 2, 100)

tree = DecisionTreeClassifier(max_depth=3)
tree.fit(X, y)
train_acc = tree.score(X, y)
print(f"Train Accuracy: {train_acc:.4f}")
```

### Problem 2.3: Random forest
```python
from sklearn.ensemble import RandomForestClassifier

X = np.random.randn(200, 10)
y = np.random.randint(0, 2, 200)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

rf = RandomForestClassifier(n_estimators=10, random_state=42)
rf.fit(X_train, y_train)
test_acc = rf.score(X_test, y_test)
print(f"Test Accuracy: {test_acc:.4f}")
```

### Problem 2.4: Classification metrics
```python
from sklearn.metrics import precision_score, recall_score, f1_score

y_true = np.array([0, 0, 1, 1, 1, 0, 1])
y_pred = np.array([0, 1, 1, 1, 0, 0, 1])

precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
```

### Problem 2.5: Confusion matrix
```python
from sklearn.metrics import confusion_matrix, classification_report

y_true = np.array([0, 0, 1, 1, 1, 0, 1])
y_pred = np.array([0, 1, 1, 1, 0, 0, 1])

cm = confusion_matrix(y_true, y_pred)
print(f"Confusion Matrix:\n{cm}")

report = classification_report(y_true, y_pred)
print(f"Classification Report:\n{report}")
```

---

## Solution Set 3: Clustering

### Problem 3.1: K-means clustering
```python
from sklearn.cluster import KMeans

X = np.random.randn(100, 2)

kmeans = KMeans(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(X)
print(f"Cluster labels: {np.unique(labels)}")
print(f"Inertia: {kmeans.inertia_:.4f}")
```

### Problem 3.2: Elbow method
```python
inertias = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    inertias.append(kmeans.inertia_)

print(f"Inertias: {inertias}")
```

### Problem 3.3: Silhouette score
```python
from sklearn.metrics import silhouette_score

for k in range(2, 8):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X)
    score = silhouette_score(X, labels)
    print(f"k={k}, Silhouette Score: {score:.4f}")
```

### Problem 3.4: Hierarchical clustering
```python
from sklearn.cluster import AgglomerativeClustering

agg = AgglomerativeClustering(n_clusters=3)
labels = agg.fit_predict(X)
print(f"Cluster labels: {np.unique(labels)}")
```

### Problem 3.5: DBSCAN
```python
from sklearn.cluster import DBSCAN

dbscan = DBSCAN(eps=0.5, min_samples=5)
labels = dbscan.fit_predict(X)
print(f"Cluster labels: {np.unique(labels)}")
print(f"Number of clusters: {len(set(labels)) - (1 if -1 in labels else 0)}")
```

---

## Solution Set 4: Feature Engineering

### Problem 4.1: Feature scaling
```python
from sklearn.preprocessing import StandardScaler

X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"Mean: {X_scaled.mean(axis=0)}")
print(f"Std: {X_scaled.std(axis=0)}")
```

### Problem 4.2: One-hot encoding
```python
from sklearn.preprocessing import OneHotEncoder

X = np.array([['red'], ['blue'], ['red'], ['green']])

encoder = OneHotEncoder(sparse_output=False)
X_encoded = encoder.fit_transform(X)
print(f"Encoded shape: {X_encoded.shape}")
```

### Problem 4.3: Feature selection
```python
from sklearn.feature_selection import SelectKBest, f_classif

X = np.random.randn(100, 20)
y = np.random.randint(0, 2, 100)

selector = SelectKBest(f_classif, k=5)
X_selected = selector.fit_transform(X, y)
print(f"Selected features shape: {X_selected.shape}")
```

### Problem 4.4: Principal component analysis
```python
from sklearn.decomposition import PCA

X = np.random.randn(100, 10)

pca = PCA(n_components=3)
X_pca = pca.fit_transform(X)
print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
```

### Problem 4.5: Feature importance
```python
from sklearn.ensemble import RandomForestClassifier

X = np.random.randn(100, 5)
y = np.random.randint(0, 2, 100)

rf = RandomForestClassifier(n_estimators=10)
rf.fit(X, y)
print(f"Feature importance: {rf.feature_importances_}")
```

---

## Key Takeaways
✓ Supervised learning: regression & classification
✓ Unsupervised learning: clustering
✓ Feature engineering is critical
✓ Always split train/test data
✓ Use appropriate evaluation metrics
