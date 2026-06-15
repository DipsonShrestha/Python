# Module 4: Data Visualization - Example 4
# Statistical and Advanced Visualizations

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from scipy import stats

# ====================================================
# === 1. VIOLIN PLOT FOR DISTRIBUTION ANALYSIS ===
# ====================================================
"""
Violin plots combine features of box plots with density plots,
showing the full distribution shape while comparing groups.
"""

np.random.seed(42)
data = pd.DataFrame({
    'Group': ['A'] * 100 + ['B'] * 100 + ['C'] * 100,
    'Value': np.concatenate([
        np.random.normal(100, 15, 100),
        np.random.normal(110, 20, 100),
        np.random.normal(95, 10, 100)
    ])
})

plt.figure(figsize=(10, 6))
sns.violinplot(data=data, x='Group', y='Value', palette='Set2')
plt.title('Violin Plot: Distribution Comparison', fontsize=14, fontweight='bold')
plt.ylabel('Value')
plt.show()

# ====================================================
# === 2. STRIP PLOT WITH JITTER ===
# ====================================================
"""
Strip plots show individual data points, useful for small to medium datasets.
Jitter prevents overplotting in dense areas.
"""

plt.figure(figsize=(10, 6))
sns.stripplot(data=data, x='Group', y='Value', jitter=True, size=8, alpha=0.6)
plt.title('Strip Plot with Jitter: Individual Data Points', fontsize=14, fontweight='bold')
plt.show()

# ====================================================
# === 3. PAIR PLOT FOR MULTIVARIATE RELATIONSHIPS ===
# ====================================================
"""
Pair plots show relationships between all pairs of variables.
Diagonal shows univariate distributions, off-diagonal shows scatter plots.
"""

# Create multivariate data
df_multi = pd.DataFrame({
    'Feature_1': np.random.randn(100),
    'Feature_2': np.random.randn(100) + 1,
    'Feature_3': np.random.randn(100) - 0.5,
    'Feature_4': np.random.randn(100) + 2
})

sns.pairplot(df_multi, diag_kind='kde', plot_kws={'alpha': 0.6})
plt.suptitle('Pair Plot: Multivariate Relationships', y=1.001)
plt.show()

# ====================================================
# === 4. CORRELATION NETWORK VISUALIZATION ===
# ====================================================
"""
Heatmaps with annotations show correlation strength between variables.
Color intensity and values both communicate the relationship.
"""

# Calculate correlation
corr_matrix = df_multi.corr()

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
           center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix', fontsize=14, fontweight='bold')
plt.show()

# ====================================================
# === 5. CLUSTERMAP FOR HIERARCHICAL CLUSTERING ===
# ====================================================
"""
Clustermaps perform hierarchical clustering on both rows and columns,
revealing patterns and groupings in the data.
"""

# Create sample data with patterns
np.random.seed(42)
data_clustered = np.random.rand(10, 8)
# Add some correlation
for i in range(5):
    data_clustered[i, :] += 0.5

df_cluster = pd.DataFrame(data_clustered,
                         index=[f'Sample_{i}' for i in range(10)],
                         columns=[f'Feature_{i}' for i in range(8)])

g = sns.clustermap(df_cluster, cmap='viridis', figsize=(10, 8))
plt.suptitle('Hierarchical Clustering Heatmap', fontsize=14, fontweight='bold')
plt.show()

# ====================================================
# === 6. JOINT PLOT FOR BIVARIATE ANALYSIS ===
# ====================================================
"""
Joint plots combine scatter, histogram, and regression information
for detailed bivariate analysis.
"""

# Create correlated data
x = np.random.randn(200)
y = 2 * x + np.random.randn(200)

g = sns.jointplot(x=x, y=y, kind='hex', height=8)
g.fig.suptitle('Joint Plot: Bivariate Distribution', fontsize=14, fontweight='bold', y=1.00)
plt.show()

# ====================================================
# === 7. KDE PLOT FOR SMOOTH DISTRIBUTIONS ===
# ====================================================
"""
Kernel Density Estimation (KDE) shows smooth density estimates
instead of discrete histograms, useful for understanding distribution shape.
"""

plt.figure(figsize=(10, 6))
for group in ['A', 'B', 'C']:
    group_data = data[data['Group'] == group]['Value']
    sns.kdeplot(data=group_data, label=group, fill=True, alpha=0.3)

plt.title('KDE Plot: Smooth Density Estimation', fontsize=14, fontweight='bold')
plt.xlabel('Value')
plt.ylabel('Density')
plt.legend()
plt.show()

# ====================================================
# === 8. FACETED PLOTS FOR CATEGORICAL BREAKDOWN ===
# ====================================================
"""
Faceted (or small multiples) plots create separate subplots for each category,
making it easy to compare patterns across groups.
"""

# Create data with multiple categories
df_facet = pd.DataFrame({
    'Date': np.tile(pd.date_range('2024-01-01', periods=30), 3),
    'Category': np.repeat(['Category_A', 'Category_B', 'Category_C'], 30),
    'Value': np.concatenate([
        100 + np.cumsum(np.random.randn(30)) * 2,
        80 + np.cumsum(np.random.randn(30)) * 3,
        120 + np.cumsum(np.random.randn(30)) * 1.5
    ])
})

g = sns.relplot(data=df_facet, x='Date', y='Value', col='Category',
               kind='line', height=4, aspect=1.5)
g.fig.suptitle('Faceted Line Plots by Category', fontsize=14, fontweight='bold', y=1.00)
plt.show()

# ====================================================
# === 9. Q-Q PLOT FOR NORMALITY ASSESSMENT ===
# ====================================================
"""
Q-Q (Quantile-Quantile) plots compare data distribution to normal distribution,
useful for assessing whether data is normally distributed.
"""

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Normal data
normal_data = np.random.normal(0, 1, 1000)
stats.probplot(normal_data, dist="norm", plot=axes[0])
axes[0].set_title('Q-Q Plot: Normal Data', fontweight='bold')

# Non-normal data (exponential)
non_normal_data = np.random.exponential(2, 1000)
stats.probplot(non_normal_data, dist="norm", plot=axes[1])
axes[1].set_title('Q-Q Plot: Non-Normal Data', fontweight='bold')

plt.tight_layout()
plt.show()

# ====================================================
# === 10. REGRESSION CONFIDENCE INTERVAL PLOT ===
# ====================================================
"""
Regression plots with confidence intervals show both the fitted line
and the uncertainty around the prediction.
"""

# Create data with noise
x_data = np.linspace(0, 10, 100)
y_data = 2 * x_data + np.random.normal(0, 5, 100)

df_regression = pd.DataFrame({'X': x_data, 'Y': y_data})

plt.figure(figsize=(10, 6))
sns.regplot(data=df_regression, x='X', y='Y', scatter_kws={'alpha': 0.5},
           line_kws={'color': 'r', 'linewidth': 2})
plt.title('Regression with 95% Confidence Interval', fontsize=14, fontweight='bold')
plt.xlabel('Independent Variable (X)')
plt.ylabel('Dependent Variable (Y)')
plt.show()

# ====================================================
# === 11. COUNT PLOT FOR CATEGORICAL FREQUENCIES ===
# ====================================================
"""
Count plots show the frequency of categorical variables,
useful for understanding categorical data distributions.
"""

df_counts = pd.DataFrame({
    'Category': np.random.choice(['A', 'B', 'C', 'D'], 200),
    'Subcategory': np.random.choice(['X', 'Y', 'Z'], 200)
})

plt.figure(figsize=(10, 6))
sns.countplot(data=df_counts, x='Category', hue='Subcategory', palette='Set2')
plt.title('Count Plot: Categorical Frequencies', fontsize=14, fontweight='bold')
plt.ylabel('Count')
plt.show()

# ====================================================
# === 12. COMPARISON: DIFFERENT PLOT TYPES ===
# ====================================================
"""
Different plot types emphasize different aspects of the same data.
Choosing the right plot type depends on the story you want to tell.
"""

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
test_data = data[data['Group'] == 'A']['Value']

# Histogram
axes[0, 0].hist(test_data, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
axes[0, 0].set_title('Histogram')

# KDE
test_data.plot.kde(ax=axes[0, 1], color='r', linewidth=2)
axes[0, 1].set_title('KDE')

# Box plot
axes[0, 2].boxplot([test_data])
axes[0, 2].set_title('Box Plot')

# Violin
parts = axes[1, 0].violinplot([test_data])
axes[1, 0].set_title('Violin Plot')

# ECDF
sorted_data = np.sort(test_data)
y = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
axes[1, 1].plot(sorted_data, y, drawstyle='steps-post', linewidth=2)
axes[1, 1].set_title('ECDF')

# Rug plot
axes[1, 2].plot(test_data, np.zeros_like(test_data), '|', markersize=10)
axes[1, 2].set_ylim(-0.1, 0.1)
axes[1, 2].set_title('Rug Plot')

plt.tight_layout()
plt.suptitle('Distribution Visualization Comparison', fontsize=16, fontweight='bold', y=1.001)
plt.show()

print("\n✓ Statistical Visualizations Complete")
print("Key Techniques:")
print("  • Violin plots for distribution shapes")
print("  • Pair plots for multivariate relationships")
print("  • Correlation heatmaps for variable relationships")
print("  • Faceted plots for categorical comparisons")
print("  • Q-Q plots for normality assessment")
print("  • Different plot types emphasize different aspects")
