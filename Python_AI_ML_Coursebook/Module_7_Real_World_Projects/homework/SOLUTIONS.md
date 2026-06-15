# Module 7: Real-World Projects - Homework Solutions

## Solution Set 1: Customer Segmentation Project

### Problem 1.1: Load and explore data
```python
import pandas as pd
import numpy as np

# Simulate customer data
df = pd.DataFrame({
    'CustomerID': range(1, 101),
    'Age': np.random.randint(20, 70, 100),
    'AnnualIncome': np.random.randint(30000, 150000, 100),
    'PurchaseFrequency': np.random.randint(1, 50, 100),
    'TotalSpent': np.random.randint(1000, 50000, 100)
})

print(df.head())
print(df.describe())
print(df.isnull().sum())
```

### Problem 1.2: Feature engineering
```python
df['IncomePerAge'] = df['AnnualIncome'] / df['Age']
df['SpendPerPurchase'] = df['TotalSpent'] / df['PurchaseFrequency']
print(df[['IncomePerAge', 'SpendPerPurchase']].head())
```

### Problem 1.3: Normalize features
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
features = ['Age', 'AnnualIncome', 'PurchaseFrequency', 'TotalSpent']
df_scaled = scaler.fit_transform(df[features])
print(f"Scaled data shape: {df_scaled.shape}")
```

### Problem 1.4: Clustering
```python
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=3, random_state=42)
df['Segment'] = kmeans.fit_predict(df_scaled)
print(df['Segment'].value_counts())
```

### Problem 1.5: Segment analysis
```python
for segment in df['Segment'].unique():
    segment_data = df[df['Segment'] == segment]
    print(f"\nSegment {segment}:")
    print(f"  Average Age: {segment_data['Age'].mean():.1f}")
    print(f"  Average Income: ${segment_data['AnnualIncome'].mean():.0f}")
    print(f"  Average Spent: ${segment_data['TotalSpent'].mean():.0f}")
```

---

## Solution Set 2: Sales Forecasting Project

### Problem 2.1: Time series data preparation
```python
dates = pd.date_range('2023-01-01', periods=365, freq='D')
sales = 1000 + 100*np.sin(np.arange(365)*2*np.pi/365) + np.random.randn(365)*50

df_sales = pd.DataFrame({'Date': dates, 'Sales': sales})
df_sales.set_index('Date', inplace=True)
print(df_sales.head())
```

### Problem 2.2: Feature engineering for time series
```python
df_sales['DayOfWeek'] = df_sales.index.dayofweek
df_sales['Month'] = df_sales.index.month
df_sales['SMA_7'] = df_sales['Sales'].rolling(7).mean()
df_sales['SMA_30'] = df_sales['Sales'].rolling(30).mean()
print(df_sales.head(10))
```

### Problem 2.3: Train-test split
```python
train_size = int(len(df_sales) * 0.8)
train = df_sales[:train_size]
test = df_sales[train_size:]

print(f"Train size: {len(train)}, Test size: {len(test)}")
```

### Problem 2.4: ARIMA forecasting
```python
from statsmodels.tsa.arima.model import ARIMA

model = ARIMA(train['Sales'], order=(1, 1, 1))
fitted_model = model.fit()
forecast = fitted_model.get_forecast(steps=len(test))
forecast_values = forecast.predicted_mean
```

### Problem 2.5: Evaluation
```python
from sklearn.metrics import mean_squared_error, mean_absolute_error

mse = mean_squared_error(test['Sales'], forecast_values)
mae = mean_absolute_error(test['Sales'], forecast_values)
rmse = np.sqrt(mse)

print(f"RMSE: ${rmse:.2f}")
print(f"MAE: ${mae:.2f}")
```

---

## Solution Set 3: Credit Risk Assessment

### Problem 3.1: Load credit data
```python
# Simulate credit risk data
df_credit = pd.DataFrame({
    'Age': np.random.randint(20, 70, 1000),
    'Income': np.random.randint(20000, 200000, 1000),
    'CreditScore': np.random.randint(300, 850, 1000),
    'LoanAmount': np.random.randint(5000, 500000, 1000),
    'PreviousDefaults': np.random.randint(0, 5, 1000),
    'EmploymentYears': np.random.randint(0, 50, 1000),
    'Default': np.random.randint(0, 2, 1000)
})

print(df_credit.head())
```

### Problem 3.2: Feature engineering
```python
df_credit['DebtToIncomeRatio'] = df_credit['LoanAmount'] / df_credit['Income']
df_credit['ScorePerAge'] = df_credit['CreditScore'] / df_credit['Age']
df_credit['DefaultRate'] = df_credit['PreviousDefaults'] / (df_credit['EmploymentYears'] + 1)
```

### Problem 3.3: Model training
```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X = df_credit.drop('Default', axis=1)
y = df_credit['Default']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)
```

### Problem 3.4: Model evaluation
```python
from sklearn.metrics import confusion_matrix, roc_auc_score

train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

print(f"Train Accuracy: {train_score:.4f}")
print(f"Test Accuracy: {test_score:.4f}")
print(f"AUC Score: {auc:.4f}")
```

### Problem 3.5: Feature importance
```python
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print(feature_importance)
```

---

## Solution Set 4: Sentiment Analysis

### Problem 4.1: Text preprocessing
```python
import re

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = ' '.join(text.split())
    return text

sample_texts = ['Great product!', 'Very bad experience.', 'I loved it!']
processed = [preprocess_text(t) for t in sample_texts]
```

### Problem 4.2: Vectorization
```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(max_features=100)
X_tfidf = vectorizer.fit_transform(processed)
print(f"TF-IDF shape: {X_tfidf.shape}")
```

### Problem 4.3: Simple sentiment classification
```python
from sklearn.naive_bayes import MultinomialNB

# Sample labeled data
texts = ['Great', 'Bad', 'Excellent', 'Poor', 'Love it', 'Hate it']
labels = [1, 0, 1, 0, 1, 0]

X = vectorizer.fit_transform(texts)
model = MultinomialNB()
model.fit(X, labels)
```

### Problem 4.4: Prediction
```python
new_text = ['Amazing product']
new_X = vectorizer.transform(new_text)
prediction = model.predict(new_X)
print(f"Prediction: {prediction[0]} (1=Positive, 0=Negative)")
```

### Problem 4.5: Evaluation
```python
from sklearn.metrics import accuracy_score

y_pred = model.predict(X)
accuracy = accuracy_score(labels, y_pred)
print(f"Accuracy: {accuracy:.2%}")
```

---

## Solution Set 5: Time Series Anomaly Detection

### Problem 5.1: Generate synthetic time series
```python
t = np.arange(365)
normal_data = 100 + 10*np.sin(t*2*np.pi/365) + np.random.randn(365)*5

# Inject anomalies
anomaly_indices = np.array([50, 100, 200, 300])
anomaly_data = normal_data.copy()
anomaly_data[anomaly_indices] = 200

df_ts = pd.DataFrame({'Value': anomaly_data})
```

### Problem 5.2: Isolation Forest
```python
from sklearn.ensemble import IsolationForest

iso_forest = IsolationForest(contamination=0.05)
df_ts['Anomaly'] = iso_forest.fit_predict(df_ts[['Value']])
anomalies = df_ts[df_ts['Anomaly'] == -1]
print(f"Detected {len(anomalies)} anomalies")
```

### Problem 5.3: Z-score method
```python
from scipy import stats

z_scores = np.abs(stats.zscore(df_ts['Value']))
df_ts['Anomaly_ZScore'] = z_scores > 3
print(f"Z-score anomalies: {df_ts['Anomaly_ZScore'].sum()}")
```

### Problem 5.4: Moving average method
```python
ma = df_ts['Value'].rolling(window=7).mean()
std = df_ts['Value'].rolling(window=7).std()
threshold = 3

df_ts['Anomaly_MA'] = (df_ts['Value'] > ma + threshold*std) | \
                      (df_ts['Value'] < ma - threshold*std)
print(f"MA anomalies: {df_ts['Anomaly_MA'].sum()}")
```

### Problem 5.5: Visualization
```python
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))
plt.plot(df_ts.index, df_ts['Value'], label='Data')
anomalies = df_ts[df_ts['Anomaly'] == -1]
plt.scatter(anomalies.index, anomalies['Value'], color='red', label='Anomalies')
plt.legend()
plt.show()
```

---

## Key Takeaways
✓ Real-world projects combine multiple techniques
✓ Feature engineering is crucial for success
✓ Model selection depends on the problem type
✓ Always validate on test data
✓ Interpretation matters as much as accuracy
