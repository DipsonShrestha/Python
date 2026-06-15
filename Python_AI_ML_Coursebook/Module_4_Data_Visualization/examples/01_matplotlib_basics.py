"""
Module 4: Example 1 - Matplotlib Basics and Plotting
===================================================
Master fundamental plotting with Matplotlib.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("=" * 70)
print("MODULE 4: DATA VISUALIZATION - MATPLOTLIB BASICS")
print("=" * 70)

# ============================================================================
# 1. BASIC LINE PLOT
# ============================================================================

print("\n--- Creating Line Plots ---")
fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(0, 10, 0.1)
y = np.sin(x)

ax.plot(x, y, label='sin(x)', linewidth=2)
ax.plot(x, np.cos(x), label='cos(x)', linewidth=2)

ax.set_xlabel('X Value')
ax.set_ylabel('Y Value')
ax.set_title('Trigonometric Functions')
ax.legend()
ax.grid(True, alpha=0.3)

plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\01_line_plot.png')
print("✓ Line plot saved")
plt.close()

# ============================================================================
# 2. SCATTER PLOT
# ============================================================================

print("\n--- Creating Scatter Plots ---")
np.random.seed(42)
fig, ax = plt.subplots(figsize=(10, 6))

x = np.random.randn(100)
y = 2 * x + np.random.randn(100)
colors = np.random.rand(100)

scatter = ax.scatter(x, y, c=colors, s=100, alpha=0.6, cmap='viridis')
ax.set_xlabel('X Values')
ax.set_ylabel('Y Values')
ax.set_title('Scatter Plot with Color Gradient')

cbar = plt.colorbar(scatter)
cbar.set_label('Color Value')

plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\02_scatter_plot.png')
print("✓ Scatter plot saved")
plt.close()

# ============================================================================
# 3. BAR CHART
# ============================================================================

print("\n--- Creating Bar Charts ---")
fig, ax = plt.subplots(figsize=(10, 6))

categories = ['Product A', 'Product B', 'Product C', 'Product D']
values = [23, 45, 56, 78]
colors_bar = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']

bars = ax.bar(categories, values, color=colors_bar, alpha=0.8, edgecolor='black')

ax.set_ylabel('Sales ($1000s)')
ax.set_title('Product Sales Comparison')
ax.set_ylim(0, 100)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}',
            ha='center', va='bottom')

plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\03_bar_chart.png')
print("✓ Bar chart saved")
plt.close()

# ============================================================================
# 4. HISTOGRAM
# ============================================================================

print("\n--- Creating Histograms ---")
fig, ax = plt.subplots(figsize=(10, 6))

data = np.random.normal(100, 15, 1000)

ax.hist(data, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
ax.axvline(data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {data.mean():.1f}')
ax.axvline(data.median(), color='green', linestyle='--', linewidth=2, label=f'Median: {data.median():.1f}')

ax.set_xlabel('Values')
ax.set_ylabel('Frequency')
ax.set_title('Distribution of Values')
ax.legend()

plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\04_histogram.png')
print("✓ Histogram saved")
plt.close()

# ============================================================================
# 5. BOX PLOT
# ============================================================================

print("\n--- Creating Box Plots ---")
fig, ax = plt.subplots(figsize=(10, 6))

data_groups = [
    np.random.normal(100, 15, 100),
    np.random.normal(110, 20, 100),
    np.random.normal(105, 10, 100),
    np.random.normal(120, 25, 100)
]

bp = ax.boxplot(data_groups, labels=['Group A', 'Group B', 'Group C', 'Group D'],
                patch_artist=True)

for patch, color in zip(bp['boxes'], ['lightblue', 'lightgreen', 'lightyellow', 'lightcoral']):
    patch.set_facecolor(color)

ax.set_ylabel('Values')
ax.set_title('Box Plot Comparison')
ax.grid(True, alpha=0.3, axis='y')

plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\05_box_plot.png')
print("✓ Box plot saved")
plt.close()

# ============================================================================
# 6. PIE CHART
# ============================================================================

print("\n--- Creating Pie Charts ---")
fig, ax = plt.subplots(figsize=(10, 6))

sizes = [30, 25, 20, 15, 10]
labels = ['Category A', 'Category B', 'Category C', 'Category D', 'Category E']
colors_pie = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
explode = (0.1, 0, 0, 0, 0)

ax.pie(sizes, labels=labels, colors=colors_pie, autopct='%1.1f%%',
       startangle=90, explode=explode, shadow=True)

ax.set_title('Market Share Distribution')

plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\06_pie_chart.png')
print("✓ Pie chart saved")
plt.close()

# ============================================================================
# 7. SUBPLOTS
# ============================================================================

print("\n--- Creating Subplots ---")
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Plot 1: Line
x = np.arange(0, 10, 0.1)
axes[0, 0].plot(x, np.sin(x), 'b-', linewidth=2)
axes[0, 0].set_title('Sine Wave')
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Scatter
axes[0, 1].scatter(np.random.rand(50), np.random.rand(50), alpha=0.6)
axes[0, 1].set_title('Random Scatter')

# Plot 3: Bar
categories = ['A', 'B', 'C', 'D']
axes[1, 0].bar(categories, [23, 45, 56, 78], color='skyblue')
axes[1, 0].set_title('Bar Chart')

# Plot 4: Histogram
axes[1, 1].hist(np.random.normal(0, 1, 1000), bins=30, color='lightgreen')
axes[1, 1].set_title('Histogram')

plt.tight_layout()
plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\07_subplots.png')
print("✓ Subplots saved")
plt.close()

# ============================================================================
# 8. TIME SERIES PLOT
# ============================================================================

print("\n--- Creating Time Series Plots ---")
fig, ax = plt.subplots(figsize=(12, 6))

dates = pd.date_range('2024-01-01', periods=100, freq='D')
prices = 100 * np.exp(np.cumsum(np.random.normal(0.001, 0.02, 100)))

ax.plot(dates, prices, linewidth=2, label='Stock Price')
ax.fill_between(dates, prices - 5, prices + 5, alpha=0.2, label='Range')

ax.set_xlabel('Date')
ax.set_ylabel('Price ($)')
ax.set_title('Stock Price Over Time')
ax.legend()
ax.grid(True, alpha=0.3)

plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\08_time_series.png')
print("✓ Time series plot saved")
plt.close()

# ============================================================================
# 9. HEATMAP
# ============================================================================

print("\n--- Creating Heatmaps ---")
fig, ax = plt.subplots(figsize=(10, 8))

# Generate correlation matrix
data = np.random.randn(100, 5)
corr_matrix = np.corrcoef(data.T)

im = ax.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)

ax.set_xticks(np.arange(5))
ax.set_yticks(np.arange(5))
ax.set_xticklabels(['Var1', 'Var2', 'Var3', 'Var4', 'Var5'])
ax.set_yticklabels(['Var1', 'Var2', 'Var3', 'Var4', 'Var5'])

# Add correlation values
for i in range(5):
    for j in range(5):
        text = ax.text(j, i, f'{corr_matrix[i, j]:.2f}',
                      ha="center", va="center", color="black")

ax.set_title('Correlation Matrix Heatmap')
plt.colorbar(im, ax=ax)

plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\09_heatmap.png')
print("✓ Heatmap saved")
plt.close()

# ============================================================================
# 10. STYLING AND CUSTOMIZATION
# ============================================================================

print("\n--- Styling and Customization ---")
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(0, 10, 0.1)
y1 = np.sin(x)
y2 = np.cos(x)

ax.plot(x, y1, 'o-', color='#FF6B6B', linewidth=2, markersize=4, label='sin(x)')
ax.plot(x, y2, 's--', color='#4ECDC4', linewidth=2, markersize=4, label='cos(x)')

ax.set_xlabel('X Value', fontsize=12, fontweight='bold')
ax.set_ylabel('Y Value', fontsize=12, fontweight='bold')
ax.set_title('Customized Plot', fontsize=14, fontweight='bold')
ax.legend(fontsize=10, loc='best')
ax.grid(True, alpha=0.3, linestyle='--')

# Customize spine colors
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_4_Data_Visualization\\examples\\10_custom_style.png')
print("✓ Customized plot saved")
plt.close()

print("\n" + "=" * 70)
print("✓ Module 4 Example 1 Completed!")
print("✓ All plots saved to examples folder")
print("=" * 70)
