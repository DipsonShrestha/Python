# Module 4: Data Visualization - Example 3
# Interactive Visualizations with Plotly

import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd

# ====================================================
# === 1. BASIC INTERACTIVE SCATTER PLOT ===
# ====================================================
"""
Plotly enables interactive visualizations with hover info,
zoom, and pan capabilities. Perfect for dashboards and web apps.
"""

# Create sample data
np.random.seed(42)
n_points = 100
df = pd.DataFrame({
    'X': np.random.randn(n_points),
    'Y': 2 * np.random.randn(n_points) + 3,
    'Size': np.random.randint(10, 50, n_points),
    'Category': np.random.choice(['A', 'B', 'C'], n_points)
})

# Create interactive scatter plot
fig = px.scatter(df, x='X', y='Y', color='Category', size='Size',
                hover_name='Category', title='Interactive Scatter Plot',
                labels={'X': 'Feature X', 'Y': 'Feature Y'})
fig.show()

# ====================================================
# === 2. INTERACTIVE LINE PLOT WITH MULTIPLE TRACES ===
# ====================================================
"""
Multiple traces allow comparison of different time series
or categories with interactive legend selection.
"""

dates = pd.date_range('2024-01-01', periods=100)
df_ts = pd.DataFrame({
    'Date': dates,
    'Series_A': 100 * np.exp(np.cumsum(np.random.normal(0, 0.01, 100))),
    'Series_B': 100 * np.exp(np.cumsum(np.random.normal(0, 0.015, 100))),
    'Series_C': 100 * np.exp(np.cumsum(np.random.normal(0, 0.008, 100)))
})

fig = go.Figure()
fig.add_trace(go.Scatter(x=df_ts['Date'], y=df_ts['Series_A'],
                        mode='lines', name='Series A'))
fig.add_trace(go.Scatter(x=df_ts['Date'], y=df_ts['Series_B'],
                        mode='lines', name='Series B'))
fig.add_trace(go.Scatter(x=df_ts['Date'], y=df_ts['Series_C'],
                        mode='lines', name='Series C'))

fig.update_layout(title='Interactive Time Series Comparison',
                 xaxis_title='Date', yaxis_title='Value',
                 hovermode='x unified')
fig.show()

# ====================================================
# === 3. INTERACTIVE 3D SCATTER PLOT ===
# ====================================================
"""
3D visualizations help explore relationships in 3+ dimensions.
Plotly enables rotation and interactive exploration.
"""

df_3d = pd.DataFrame({
    'X': np.random.randn(100),
    'Y': np.random.randn(100),
    'Z': np.random.randn(100),
    'Color': np.random.randint(0, 10, 100)
})

fig = px.scatter_3d(df_3d, x='X', y='Y', z='Z', color='Color',
                   title='3D Scatter Plot')
fig.show()

# ====================================================
# === 4. ANIMATED BAR CHART ===
# ====================================================
"""
Animations show changes over time or categories dynamically.
Great for presentations and storytelling with data.
"""

# Create sample data for animation
categories = ['A', 'B', 'C', 'D']
frames_data = []
for frame in range(5):
    frames_data.append({
        'frame': frame,
        'Category': categories,
        'Value': [10 + frame*5, 20 + frame*3, 15 + frame*7, 25 + frame*2]
    })

df_animated = pd.concat([pd.DataFrame(f) for f in frames_data], ignore_index=True)

fig = px.bar(df_animated, x='Category', y='Value', animation_frame='frame',
            title='Animated Bar Chart', range_y=[0, 50])
fig.show()

# ====================================================
# === 5. SUNBURST CHART FOR HIERARCHICAL DATA ===
# ====================================================
"""
Sunburst charts show hierarchical relationships in a radial layout.
Perfect for organizational structures or product hierarchies.
"""

df_hierarchy = pd.DataFrame({
    'labels': ['Total', 'Region A', 'Region B', 'Product 1', 'Product 2', 'Product 3', 'Product 4'],
    'parents': ['', 'Total', 'Total', 'Region A', 'Region A', 'Region B', 'Region B'],
    'values': [100, 60, 40, 30, 30, 20, 20]
})

fig = px.sunburst(df_hierarchy, labels='labels', parents='parents', values='values',
                 title='Hierarchical Structure')
fig.show()

# ====================================================
# === 6. HEATMAP WITH COLOR SCALE ===
# ====================================================
"""
Interactive heatmaps allow exploration of 2D data patterns.
Hover shows exact values with customizable color scales.
"""

correlation_matrix = np.random.rand(8, 8)
correlation_matrix = (correlation_matrix + correlation_matrix.T) / 2

fig = go.Figure(data=go.Heatmap(
    z=correlation_matrix,
    colorscale='RdBu',
    zmid=0
))

fig.update_layout(title='Correlation Heatmap')
fig.show()

# ====================================================
# === 7. DASHBOARD-STYLE SUBPLOTS ===
# ====================================================
"""
Multiple subplots create comprehensive dashboards
showing different aspects of data in one view.
"""

from plotly.subplots import make_subplots

fig = make_subplots(rows=2, cols=2, subplot_titles=('Time Series', 'Distribution', 'Scatter', 'Bar'))

# Subplot 1: Line chart
fig.add_trace(go.Scatter(y=np.cumsum(np.random.randn(50)), mode='lines', name='Time Series'),
             row=1, col=1)

# Subplot 2: Histogram
fig.add_trace(go.Histogram(x=np.random.randn(500), name='Distribution', nbinsx=20),
             row=1, col=2)

# Subplot 3: Scatter
fig.add_trace(go.Scatter(x=np.random.rand(50), y=np.random.rand(50),
                        mode='markers', name='Scatter'),
             row=2, col=1)

# Subplot 4: Bar
fig.add_trace(go.Bar(x=['A', 'B', 'C'], y=[10, 20, 15], name='Categories'),
             row=2, col=2)

fig.update_layout(height=600, showlegend=True, title_text='Interactive Dashboard')
fig.show()

# ====================================================
# === 8. DROPDOWN MENU FOR INTERACTIVITY ===
# ====================================================
"""
Dropdown menus allow users to switch between different views
or data filters interactively.
"""

# Create data
df_dropdown = pd.DataFrame({
    'Month': ['Jan', 'Feb', 'Mar', 'Apr', 'May'],
    'Product_A': [100, 120, 140, 160, 180],
    'Product_B': [80, 90, 100, 110, 120],
    'Product_C': [60, 70, 80, 90, 100]
})

fig = go.Figure()

# Add traces
fig.add_trace(go.Scatter(x=df_dropdown['Month'], y=df_dropdown['Product_A'],
                        name='Product A', mode='lines+markers'))
fig.add_trace(go.Scatter(x=df_dropdown['Month'], y=df_dropdown['Product_B'],
                        name='Product B', mode='lines+markers', visible=False))
fig.add_trace(go.Scatter(x=df_dropdown['Month'], y=df_dropdown['Product_C'],
                        name='Product C', mode='lines+markers', visible=False))

# Add dropdown
buttons = [
    dict(label='Product A', method='update',
         args=[{'visible': [True, False, False]},
               {'title': 'Product A Sales'}]),
    dict(label='Product B', method='update',
         args=[{'visible': [False, True, False]},
               {'title': 'Product B Sales'}]),
    dict(label='Product C', method='update',
         args=[{'visible': [False, False, True]},
               {'title': 'Product C Sales'}])
]

fig.update_layout(updatemenus=[dict(active=0, buttons=buttons)])
fig.show()

# ====================================================
# === 9. BOX PLOT FOR DISTRIBUTION COMPARISON ===
# ====================================================
"""
Box plots efficiently compare distributions across groups.
Interactive version shows quartiles and outliers on hover.
"""

df_box = pd.DataFrame({
    'Group': np.repeat(['Group A', 'Group B', 'Group C'], 50),
    'Value': np.concatenate([
        np.random.normal(100, 15, 50),
        np.random.normal(105, 20, 50),
        np.random.normal(95, 10, 50)
    ])
})

fig = px.box(df_box, x='Group', y='Value', title='Distribution by Group')
fig.show()

# ====================================================
# === 10. TREEMAP FOR HIERARCHICAL COMPARISON ===
# ====================================================
"""
Treemaps show hierarchical data with rectangles sized by values.
Useful for portfolio analysis or budget allocation visualization.
"""

df_treemap = pd.DataFrame({
    'labels': ['Sales', 'Product A', 'Product B', 'Region 1', 'Region 2', 'East', 'West'],
    'parents': ['', 'Sales', 'Sales', 'Product A', 'Product A', 'Product B', 'Product B'],
    'values': [100, 40, 60, 20, 20, 30, 30]
})

fig = px.treemap(df_treemap, labels='labels', parents='parents', values='values',
                title='Hierarchical Sales Distribution')
fig.show()

print("\n✓ Interactive Visualizations Complete")
print("Key Features:")
print("  • Hover information for data exploration")
print("  • Zoom and pan capabilities")
print("  • Animations for temporal changes")
print("  • 3D visualizations for complex data")
print("  • Hierarchical visualization options")
print("  • Dashboard layouts and dropdowns")
