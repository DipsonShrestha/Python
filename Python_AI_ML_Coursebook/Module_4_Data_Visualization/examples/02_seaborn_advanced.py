"""
Module 4: Example 2 - Seaborn Advanced Visualizations
====================================================
Create beautiful statistical visualizations with Seaborn.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 70)
print("MODULE 4: DATA VISUALIZATION - SEABORN ADVANCED")
print("=" * 70)

# Set style
sns.set_style("whitegrid")
sns.set_palette("husl")

# ============================================================================
# 1. DISTRIBUTION PLOTS
# ============================================================================

print("\n--- Distribution Plots ---")
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

data = np.random.normal(100, 15, 1000)

# Histogram with KDE
sns.histplot(data, kde=True, ax=axes[0, 0], color='skyblue')
axes[0, 0].set_title('Histogram with KDE')

# KDE plot
sns.kdeplot(data, ax=axes[0, 1], fill=True, color='lightblue')
axes[0, 1].set_title('KDE Plot')

# Violin plot
violin_data = pd.DataFrame({
    'value': np.concatenate([np.random.normal(100, 15, 100) for _ in range(4)]),
    'group': ['A']*100 + ['B']*100 + ['C']*100 + ['D']*100
})
sns.violinplot(data=violin_data, x='group', y='value', ax=axes[1, 0])
axes[1, 0].set_title('Violin Plot')

# Rug plot
sns.rugplot(data[:200], ax=axes[1, 1], height=0.5)
axes[1, 1].set_title('Rug Plot')

plt.tight_layout()
plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\02_distribution_plots.png')
print("✓ Distribution plots saved")
plt.close()

# ============================================================================
# 2. CATEGORICAL PLOTS
# ============================================================================

print("\n--- Categorical Plots ---")

# Sample data
tips = pd.DataFrame({
    'day': ['Fri', 'Fri', 'Fri', 'Sat', 'Sat', 'Sat', 'Sun', 'Sun', 'Sun', 'Thu'] * 10,
    'time': ['Dinner', 'Lunch', 'Dinner'] * 33 + ['Lunch'],
    'total_bill': np.random.uniform(10, 50, 100),
    'tip': np.random.uniform(1, 10, 100),
    'sex': np.random.choice(['Male', 'Female'], 100)
})

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Count plot
sns.countplot(data=tips, x='day', ax=axes[0, 0], palette='Set2')
axes[0, 0].set_title('Count Plot - Days')

# Bar plot
sns.barplot(data=tips, x='day', y='total_bill', ax=axes[0, 1], palette='Set3')
axes[0, 1].set_title('Bar Plot - Average Bill by Day')

# Strip plot
sns.stripplot(data=tips, x='day', y='total_bill', ax=axes[1, 0], jitter=True, size=6)
axes[1, 0].set_title('Strip Plot - Bill by Day')

# Swarm plot
sns.swarmplot(data=tips, x='day', y='tip', ax=axes[1, 1], size=6)
axes[1, 1].set_title('Swarm Plot - Tip by Day')

plt.tight_layout()
plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\03_categorical_plots.png')
print("✓ Categorical plots saved")
plt.close()

# ============================================================================
# 3. RELATIONSHIP PLOTS
# ============================================================================

print("\n--- Relationship Plots ---")
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Generate regression data
x = np.random.randn(100)
y = 2 * x + np.random.randn(100)
group = np.random.choice(['A', 'B', 'C'], 100)
reg_data = pd.DataFrame({'x': x, 'y': y, 'group': group})

# Scatter plot with regression line
sns.regplot(data=reg_data, x='x', y='y', ax=axes[0, 0], scatter_kws={'alpha': 0.6})
axes[0, 0].set_title('Regression Plot')

# Regression plot by group
sns.lmplot(data=reg_data, x='x', y='y', hue='group', height=4, aspect=1)
plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\03b_lmplot.png')
print("✓ LM plot saved")
plt.close()

# Joint plot
fig = plt.figure(figsize=(8, 8))
sns.jointplot(data=reg_data, x='x', y='y', kind='hex', height=6)
plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\03c_jointplot.png')
print("✓ Joint plot saved")
plt.close()

# Pair plot
pair_data = pd.DataFrame({
    'A': np.random.normal(100, 15, 100),
    'B': np.random.normal(50, 10, 100),
    'C': np.random.normal(75, 20, 100),
    'D': np.random.choice(['X', 'Y', 'Z'], 100)
})
sns.pairplot(pair_data, hue='D', height=2)
plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\03d_pairplot.png')
print("✓ Pair plot saved")
plt.close()

# ============================================================================
# 4. HEATMAPS AND CORRELATIONS
# ============================================================================

print("\n--- Heatmaps and Correlations ---")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Correlation heatmap
data = pd.DataFrame({
    'A': np.random.randn(50),
    'B': np.random.randn(50),
    'C': np.random.randn(50),
    'D': np.random.randn(50)
})
corr = data.corr()

sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=axes[0],
            cbar_kws={'label': 'Correlation'})
axes[0].set_title('Correlation Heatmap')

# Clustered heatmap
data_matrix = np.random.randn(10, 8)
sns.clustermap(data_matrix, cmap='RdBu_r', figsize=(10, 8), center=0)
plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\04b_clustermap.png')
print("✓ Cluster map saved")
plt.close()

plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\04_heatmap.png')
print("✓ Heatmap saved")
plt.close()

# ============================================================================
# 5. FACETED PLOTS
# ============================================================================

print("\n--- Faceted Plots (FacetGrid) ---")

facet_data = pd.DataFrame({
    'X': np.random.randn(200),
    'Y': np.random.randn(200),
    'Category': np.random.choice(['A', 'B', 'C'], 200),
    'Group': np.random.choice(['Group1', 'Group2'], 200)
})

g = sns.FacetGrid(facet_data, col='Category', row='Group', height=4)
g.map(sns.scatterplot, 'X', 'Y', alpha=0.6)

plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\05_facetgrid.png')
print("✓ FacetGrid plot saved")
plt.close()

# ============================================================================
# 6. BOX PLOTS AND VIOLIN PLOTS
# ============================================================================

print("\n--- Advanced Box and Violin Plots ---")
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

cat_data = pd.DataFrame({
    'value': np.concatenate([np.random.normal(100 + i*10, 15, 100) for i in range(4)]),
    'category': ['A', 'B', 'C', 'D'] * 100
})

# Box plot
sns.boxplot(data=cat_data, x='category', y='value', ax=axes[0, 0], palette='Set2')
axes[0, 0].set_title('Box Plot')

# Violin plot
sns.violinplot(data=cat_data, x='category', y='value', ax=axes[0, 1], palette='Set1')
axes[0, 1].set_title('Violin Plot')

# Combined box and strip
sns.boxplot(data=cat_data, x='category', y='value', ax=axes[1, 0], palette='Set3')
sns.stripplot(data=cat_data, x='category', y='value', ax=axes[1, 0], color='black', alpha=0.3, size=3)
axes[1, 0].set_title('Box + Strip Plot')

# Violin with swarm
sns.violinplot(data=cat_data, x='category', y='value', ax=axes[1, 1], palette='Set2')
sns.swarmplot(data=cat_data, x='category', y='value', ax=axes[1, 1], color='black', alpha=0.5, size=3)
axes[1, 1].set_title('Violin + Swarm Plot')

plt.tight_layout()
plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\06_advanced_boxes.png')
print("✓ Advanced box plots saved")
plt.close()

# ============================================================================
# 7. STYLE AND PALETTE OPTIONS
# ============================================================================

print("\n--- Styling and Color Palettes ---")

styles = ['whitegrid', 'darkgrid', 'white', 'dark']
palettes = ['Set2', 'Set1', 'husl', 'coolwarm']

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

data = pd.DataFrame({
    'X': np.random.randn(50),
    'Y': np.random.randn(50),
    'Group': np.random.choice(['A', 'B'], 50)
})

for idx, (style, palette) in enumerate(zip(styles, palettes)):
    sns.set_style(style)
    sns.set_palette(palette)
    ax = axes[idx]
    
    sns.scatterplot(data=data, x='X', y='Y', hue='Group', ax=ax, s=100, alpha=0.6)
    ax.set_title(f'Style: {style}, Palette: {palette}')

plt.tight_layout()
plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\07_styles_palettes.png')
print("✓ Styles and palettes saved")
plt.close()

# ============================================================================
# 8. PRACTICAL BUSINESS VISUALIZATION
# ============================================================================

print("\n--- Practical Business Visualization ---")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Sales by region
sales_data = pd.DataFrame({
    'Region': ['North', 'South', 'East', 'West'] * 3,
    'Quarter': ['Q1']*4 + ['Q2']*4 + ['Q3']*4,
    'Sales': [100, 120, 90, 110, 130, 140, 120, 125, 150, 160, 145, 155]
})

sns.barplot(data=sales_data, x='Quarter', y='Sales', hue='Region', ax=axes[0, 0])
axes[0, 0].set_title('Sales by Region and Quarter')

# Distribution of prices
prices = pd.DataFrame({
    'Price': np.concatenate([
        np.random.gamma(2, 2, 100) * 50 + 100,  # Budget
        np.random.gamma(2, 2, 100) * 70 + 500   # Premium
    ]),
    'Category': ['Budget']*100 + ['Premium']*100
})

sns.violinplot(data=prices, x='Category', y='Price', ax=axes[0, 1], palette='Set2')
axes[0, 1].set_title('Price Distribution by Category')

# Time series with multiple groups
time_data = pd.DataFrame({
    'Date': pd.date_range('2024-01-01', periods=100),
    'Product': np.random.choice(['A', 'B', 'C'], 100),
    'Value': np.random.normal(100, 20, 100)
})

for product in ['A', 'B', 'C']:
    subset = time_data[time_data['Product'] == product]
    axes[1, 0].plot(subset['Date'], subset['Value'].rolling(5).mean(), marker='o', label=product)

axes[1, 0].set_title('Moving Average by Product')
axes[1, 0].set_xlabel('Date')
axes[1, 0].set_ylabel('Value')
axes[1, 0].legend()
axes[1, 0].tick_params(axis='x', rotation=45)

# Correlation matrix
corr_data = pd.DataFrame({
    'Revenue': np.random.randn(50),
    'Customers': np.random.randn(50),
    'Ads': np.random.randn(50),
    'Rating': np.random.randn(50)
})
corr_matrix = corr_data.corr()

sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=axes[1, 1],
            square=True, cbar_kws={'label': 'Correlation'})
axes[1, 1].set_title('Correlation Matrix')

plt.tight_layout()
plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\08_business_viz.png')
print("✓ Business visualization saved")
plt.close()

print("\n" + "=" * 70)
print("✓ Module 4 Example 2 Completed!")
print("✓ All advanced visualizations saved")
print("=" * 70)
