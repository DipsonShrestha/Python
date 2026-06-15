# Module 3: Pandas - Homework Solutions

## Solution Set 1: Series and DataFrames

### Problem 1.1: Create Series with index
```python
import pandas as pd
s = pd.Series([10, 20, 30, 40], index=['a', 'b', 'c', 'd'])
print(s)
```

### Problem 1.2: Access DataFrame elements
```python
df = pd.DataFrame({'A': [1, 2, 3], 'B': [4, 5, 6]})
print(df['A'])      # Column
print(df.iloc[0])   # Row by position
print(df.loc[0, 'A'])  # Single element
```

### Problem 1.3: DataFrame operations
```python
df = pd.DataFrame({'X': [1, 2, 3], 'Y': [4, 5, 6]})
df['Z'] = df['X'] + df['Y']
print(df)
```

### Problem 1.4: DataFrame from dictionary
```python
data = {'Name': ['Alice', 'Bob'], 'Age': [25, 30]}
df = pd.DataFrame(data)
print(df)
```

### Problem 1.5: Get first and last rows
```python
df = pd.DataFrame({'A': range(10), 'B': range(10, 20)})
print(df.head(3))
print(df.tail(3))
```

---

## Solution Set 2: Data Cleaning

### Problem 2.1: Handle missing values
```python
df = pd.DataFrame({'A': [1, 2, None, 4], 'B': [5, None, 7, 8]})
print(df.isnull())
df_filled = df.fillna(0)
df_dropped = df.dropna()
```

### Problem 2.2: Remove duplicates
```python
df = pd.DataFrame({'A': [1, 1, 2, 3], 'B': [4, 4, 5, 6]})
df_unique = df.drop_duplicates()
print(df_unique)
```

### Problem 2.3: Data type conversion
```python
df = pd.DataFrame({'A': ['1', '2', '3'], 'B': ['4.5', '5.5', '6.5']})
df['A'] = pd.to_numeric(df['A'])
df['B'] = pd.to_numeric(df['B'])
print(df.dtypes)
```

### Problem 2.4: Rename columns
```python
df = pd.DataFrame({'old_name': [1, 2], 'another_old': [3, 4]})
df = df.rename(columns={'old_name': 'new_name', 'another_old': 'new_name2'})
print(df)
```

### Problem 2.5: Handle outliers
```python
df = pd.DataFrame({'value': [1, 2, 3, 4, 100]})
Q1 = df['value'].quantile(0.25)
Q3 = df['value'].quantile(0.75)
IQR = Q3 - Q1
df_clean = df[(df['value'] >= Q1 - 1.5*IQR) & (df['value'] <= Q3 + 1.5*IQR)]
```

---

## Solution Set 3: GroupBy and Aggregation

### Problem 3.1: Group by and sum
```python
df = pd.DataFrame({'Category': ['A', 'B', 'A', 'B'], 'Value': [10, 20, 30, 40]})
grouped = df.groupby('Category')['Value'].sum()
print(grouped)
```

### Problem 3.2: Multiple aggregations
```python
result = df.groupby('Category')['Value'].agg(['sum', 'mean', 'count'])
print(result)
```

### Problem 3.3: Pivot table
```python
df = pd.DataFrame({
    'Month': ['Jan', 'Jan', 'Feb', 'Feb'],
    'Region': ['North', 'South', 'North', 'South'],
    'Sales': [100, 120, 140, 160]
})
pivot = df.pivot_table(values='Sales', index='Month', columns='Region')
print(pivot)
```

### Problem 3.4: Filter groups
```python
df = pd.DataFrame({'Group': ['A', 'A', 'B', 'B'], 'Value': [1, 2, 10, 20]})
filtered = df.groupby('Group').filter(lambda x: x['Value'].sum() > 5)
print(filtered)
```

### Problem 3.5: Count occurrences
```python
df = pd.DataFrame({'Category': ['A', 'B', 'A', 'C', 'B']})
counts = df['Category'].value_counts()
print(counts)
```

---

## Solution Set 4: Time Series

### Problem 4.1: Create date range
```python
dates = pd.date_range('2024-01-01', periods=10, freq='D')
print(dates)
```

### Problem 4.2: Extract date components
```python
df = pd.DataFrame({'Date': pd.date_range('2024-01-01', periods=5)})
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
```

### Problem 4.3: Resample time series
```python
ts = pd.Series(range(30), index=pd.date_range('2024-01-01', periods=30))
daily = ts.resample('W').sum()  # Weekly sum
print(daily)
```

### Problem 4.4: Rolling average
```python
ts = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
ma = ts.rolling(window=3).mean()
print(ma)
```

### Problem 4.5: Percentage change
```python
prices = pd.Series([100, 102, 101, 103, 105])
pct_change = prices.pct_change() * 100
print(pct_change)
```

---

## Solution Set 5: Practical Analysis

### Problem 5.1: Sales analysis
```python
df = pd.DataFrame({
    'Product': ['A', 'B', 'A', 'B'],
    'Quarter': ['Q1', 'Q1', 'Q2', 'Q2'],
    'Sales': [100, 150, 120, 180]
})
quarterly = df.groupby(['Quarter', 'Product'])['Sales'].sum()
print(quarterly)
```

### Problem 5.2: Customer segmentation
```python
df = pd.DataFrame({
    'Revenue': [100, 500, 1000, 200, 800],
    'Frequency': [1, 5, 10, 2, 8]
})
df['Segment'] = pd.cut(df['Revenue'], bins=2, labels=['Low', 'High'])
print(df)
```

### Problem 5.3: Data quality check
```python
print(f"Missing: {df.isnull().sum()}")
print(f"Duplicates: {df.duplicated().sum()}")
print(f"Data types: {df.dtypes}")
```

### Problem 5.4: Merge datasets
```python
df1 = pd.DataFrame({'ID': [1, 2], 'Name': ['Alice', 'Bob']})
df2 = pd.DataFrame({'ID': [1, 2], 'Score': [85, 92]})
merged = pd.merge(df1, df2, on='ID')
print(merged)
```

### Problem 5.5: Calculate metrics
```python
df = pd.DataFrame({
    'Month': ['Jan', 'Feb', 'Mar'],
    'Revenue': [1000, 1200, 1400]
})
df['MoM_Growth'] = df['Revenue'].pct_change() * 100
print(df)
```

---

## Key Takeaways
✓ Pandas simplifies data manipulation
✓ GroupBy is powerful for aggregations
✓ Time series operations are built-in
✓ Data cleaning is essential
✓ Merging/joining are crucial for combining data
