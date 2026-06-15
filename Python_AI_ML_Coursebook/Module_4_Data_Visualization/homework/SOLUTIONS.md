# Module 4: Data Visualization - Homework Solutions

## Solution Set 1: Matplotlib Basics

### Problem 1.1: Line plot with title and labels
```python
import matplotlib.pyplot as plt
import numpy as np

x = np.arange(0, 10, 0.1)
y = np.sin(x)

plt.figure(figsize=(10, 6))
plt.plot(x, y, linewidth=2, label='sin(x)')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Sine Function')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

### Problem 1.2: Scatter plot
```python
x = np.random.randn(100)
y = 2*x + np.random.randn(100)

plt.scatter(x, y, alpha=0.6, s=50)
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Scatter Plot')
plt.show()
```

### Problem 1.3: Bar chart
```python
categories = ['A', 'B', 'C', 'D']
values = [23, 45, 56, 78]

plt.bar(categories, values, color='skyblue', edgecolor='black')
plt.ylabel('Values')
plt.title('Bar Chart')
plt.show()
```

### Problem 1.4: Histogram
```python
data = np.random.normal(100, 15, 1000)
plt.hist(data, bins=30, color='lightblue', edgecolor='black')
plt.xlabel('Values')
plt.ylabel('Frequency')
plt.title('Distribution')
plt.show()
```

### Problem 1.5: Multiple subplots
```python
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].plot([1, 2, 3], [1, 4, 9])
axes[0, 1].bar(['A', 'B'], [10, 20])
axes[1, 0].scatter(np.random.rand(20), np.random.rand(20))
axes[1, 1].hist(np.random.randn(100), bins=20)
plt.tight_layout()
plt.show()
```

---

## Solution Set 2: Seaborn Visualizations

### Problem 2.1: Distribution plot
```python
import seaborn as sns
import pandas as pd

data = np.random.normal(100, 15, 1000)
sns.histplot(data, kde=True, color='skyblue')
plt.show()
```

### Problem 2.2: Box plot
```python
df = pd.DataFrame({
    'Group': ['A']*50 + ['B']*50,
    'Value': np.concatenate([np.random.normal(100, 15, 50), 
                            np.random.normal(110, 20, 50)])
})
sns.boxplot(data=df, x='Group', y='Value')
plt.show()
```

### Problem 2.3: Regression plot
```python
x = np.random.randn(100)
y = 2*x + np.random.randn(100)
df = pd.DataFrame({'X': x, 'Y': y})
sns.regplot(data=df, x='X', y='Y')
plt.show()
```

### Problem 2.4: Heatmap
```python
data = np.random.randn(5, 5)
sns.heatmap(data, annot=True, fmt='.2f', cmap='coolwarm')
plt.show()
```

### Problem 2.5: Violin plot
```python
df = pd.DataFrame({
    'Category': ['A']*50 + ['B']*50,
    'Value': np.concatenate([np.random.normal(100, 10, 50),
                            np.random.normal(105, 15, 50)])
})
sns.violinplot(data=df, x='Category', y='Value')
plt.show()
```

---

## Solution Set 3: Customization and Styling

### Problem 3.1: Custom colors and styles
```python
plt.figure(figsize=(10, 6))
plt.plot([1, 2, 3, 4, 5], [1, 4, 9, 16, 25], 
         color='#FF6B6B', linewidth=3, marker='o', markersize=8)
plt.xlabel('X', fontsize=12, fontweight='bold')
plt.ylabel('Y', fontsize=12, fontweight='bold')
plt.title('Custom Plot', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, linestyle='--')
plt.show()
```

### Problem 3.2: Change figure background
```python
fig, ax = plt.subplots(figsize=(10, 6))
ax.set_facecolor('#f0f0f0')
fig.patch.set_facecolor('white')
ax.plot([1, 2, 3], [1, 2, 3])
plt.show()
```

### Problem 3.3: Remove spines
```python
fig, ax = plt.subplots()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.plot([1, 2, 3], [1, 2, 3])
plt.show()
```

### Problem 3.4: Legend customization
```python
plt.plot([1, 2, 3], [1, 2, 3], label='Line 1')
plt.plot([1, 2, 3], [3, 2, 1], label='Line 2')
plt.legend(loc='upper right', fontsize=12, framealpha=0.9)
plt.show()
```

### Problem 3.5: Colormap usage
```python
data = np.random.rand(10, 10)
plt.imshow(data, cmap='viridis')
plt.colorbar(label='Value')
plt.show()
```

---

## Solution Set 4: Real-world Visualizations

### Problem 4.1: Time series plot
```python
dates = pd.date_range('2024-01-01', periods=100)
values = 100 * np.exp(np.cumsum(np.random.normal(0, 0.02, 100)))
plt.plot(dates, values, linewidth=2)
plt.xlabel('Date')
plt.ylabel('Value')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

### Problem 4.2: Comparison plot
```python
categories = ['Q1', 'Q2', 'Q3', 'Q4']
sales_2023 = [100, 120, 140, 160]
sales_2024 = [110, 130, 150, 170]

x = np.arange(len(categories))
plt.bar(x - 0.2, sales_2023, width=0.4, label='2023')
plt.bar(x + 0.2, sales_2024, width=0.4, label='2024')
plt.xticks(x, categories)
plt.legend()
plt.show()
```

### Problem 4.3: Correlation heatmap
```python
data = pd.DataFrame(np.random.randn(50, 4), 
                   columns=['A', 'B', 'C', 'D'])
corr = data.corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.show()
```

### Problem 4.4: Distribution comparison
```python
group1 = np.random.normal(100, 15, 500)
group2 = np.random.normal(105, 20, 500)

plt.hist(group1, bins=30, alpha=0.6, label='Group 1')
plt.hist(group2, bins=30, alpha=0.6, label='Group 2')
plt.legend()
plt.show()
```

### Problem 4.5: Dashboard-style visualization
```python
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Top left: Time series
axes[0, 0].plot(range(20), np.cumsum(np.random.randn(20)))
axes[0, 0].set_title('Trend')

# Top right: Distribution
axes[0, 1].hist(np.random.randn(100), bins=20)
axes[0, 1].set_title('Distribution')

# Bottom left: Scatter
axes[1, 0].scatter(np.random.rand(50), np.random.rand(50))
axes[1, 0].set_title('Relationship')

# Bottom right: Bar
axes[1, 1].bar(['A', 'B', 'C'], [10, 20, 15])
axes[1, 1].set_title('Comparison')

plt.tight_layout()
plt.show()
```

---

## Key Takeaways
✓ Matplotlib provides low-level control
✓ Seaborn simplifies statistical visualization
✓ Color and styling matter for readability
✓ Subplots enable dashboard-style layouts
✓ Always label axes and add titles
