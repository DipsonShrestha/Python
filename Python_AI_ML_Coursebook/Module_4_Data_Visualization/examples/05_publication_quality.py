# Module 4: Data Visualization - Example 5
# Publication-Quality Visualizations

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
import matplotlib.patches as mpatches

# ====================================================
# === 1. PROFESSIONAL PUBLICATION-QUALITY PLOT ===
# ====================================================
"""
Publication-quality plots follow scientific standards:
- High DPI, serif fonts, appropriate colors
- Clear legends, proper axis labels, consistent styling
"""

# Set professional style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

# Generate data
x = np.linspace(0, 10, 100)
y1 = np.sin(x) + np.random.normal(0, 0.1, 100)
y2 = np.cos(x) + np.random.normal(0, 0.1, 100)

# Plot with style
ax.plot(x, y1, 'o-', linewidth=2.5, markersize=4, alpha=0.8, label='sin(x)')
ax.plot(x, y2, 's-', linewidth=2.5, markersize=4, alpha=0.8, label='cos(x)')

# Formatting
ax.set_xlabel('X Axis (units)', fontsize=12, fontweight='bold')
ax.set_ylabel('Y Axis (units)', fontsize=12, fontweight='bold')
ax.set_title('Publication-Quality Plot', fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='upper right', framealpha=0.95, fontsize=11)
ax.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('publication_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================================================
# === 2. MULTI-PANEL FIGURE WITH CONSISTENT STYLING ===
# ====================================================
"""
Multi-panel figures (A, B, C, D style) are common in scientific publications.
Consistent styling across panels improves readability.
"""

fig = plt.figure(figsize=(12, 10), dpi=200)

# Define grid
gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

# Panel A: Line plot
ax_a = fig.add_subplot(gs[0, 0])
x = np.linspace(0, 10, 100)
for i, label in enumerate(['A', 'B', 'C']):
    y = np.sin(x + i) + np.random.normal(0, 0.05, 100)
    ax_a.plot(x, y, label=label, linewidth=2)
ax_a.set_title('A', fontsize=14, fontweight='bold', loc='left')
ax_a.set_xlabel('Time (s)')
ax_a.set_ylabel('Amplitude')
ax_a.legend()
ax_a.grid(True, alpha=0.3)

# Panel B: Scatter plot
ax_b = fig.add_subplot(gs[0, 1])
n = 200
x = np.random.randn(n)
y = 2*x + np.random.randn(n)
c = np.random.rand(n)
scatter = ax_b.scatter(x, y, c=c, s=100, alpha=0.6, cmap='viridis', edgecolors='k', linewidth=0.5)
ax_b.set_title('B', fontsize=14, fontweight='bold', loc='left')
ax_b.set_xlabel('Variable X')
ax_b.set_ylabel('Variable Y')
cbar = plt.colorbar(scatter, ax=ax_b)
cbar.set_label('Color Scale', fontsize=10)
ax_b.grid(True, alpha=0.3)

# Panel C: Bar plot
ax_c = fig.add_subplot(gs[1, 0])
categories = ['Group 1', 'Group 2', 'Group 3', 'Group 4']
values = [23, 45, 56, 78]
errors = [2, 3, 4, 5]
bars = ax_c.bar(categories, values, yerr=errors, capsize=5, 
               color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A'],
               edgecolor='black', linewidth=1.5, alpha=0.8)
ax_c.set_title('C', fontsize=14, fontweight='bold', loc='left')
ax_c.set_ylabel('Mean ± SEM')
ax_c.set_ylim(0, 100)
ax_c.grid(True, alpha=0.3, axis='y')

# Panel D: Heatmap
ax_d = fig.add_subplot(gs[1, 1])
data = np.random.randn(6, 8)
im = ax_d.imshow(data, cmap='RdBu_r', aspect='auto', vmin=-3, vmax=3)
ax_d.set_title('D', fontsize=14, fontweight='bold', loc='left')
ax_d.set_xlabel('Features')
ax_d.set_ylabel('Samples')
cbar_d = plt.colorbar(im, ax=ax_d)
cbar_d.set_label('Value', fontsize=10)

plt.suptitle('Multi-Panel Figure Example', fontsize=16, fontweight='bold', y=0.995)
plt.savefig('multi_panel_figure.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================================================
# === 3. FIGURE WITH INSETS ===
# ====================================================
"""
Insets (zoomed-in detail plots) highlight specific regions of interest
without losing the full picture context.
"""

fig, ax_main = plt.subplots(figsize=(10, 6), dpi=200)

# Main plot: full data
x = np.linspace(0, 20, 500)
y = np.sin(x) * np.exp(-x/20) + np.random.normal(0, 0.02, 500)
ax_main.plot(x, y, 'b-', linewidth=2, label='Data')
ax_main.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
ax_main.set_ylabel('Amplitude', fontsize=12, fontweight='bold')
ax_main.set_title('Main Plot with Inset', fontsize=14, fontweight='bold')
ax_main.grid(True, alpha=0.3)

# Add inset showing zoomed region
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
ax_inset = inset_axes(ax_main, width="30%", height="30%", loc='upper right')
inset_mask = (x >= 2) & (x <= 4)
ax_inset.plot(x[inset_mask], y[inset_mask], 'r-', linewidth=2)
ax_inset.set_xlim(2, 4)
ax_inset.set_title('Zoomed Detail', fontsize=10, fontweight='bold')
ax_inset.grid(True, alpha=0.3)

# Draw box showing inset region
from matplotlib.patches import Rectangle
rect = Rectangle((2, -0.2), 2, 0.4, linewidth=2, edgecolor='r', facecolor='none', linestyle='--')
ax_main.add_patch(rect)

plt.tight_layout()
plt.savefig('figure_with_inset.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================================================
# === 4. COLORBLIND-FRIENDLY PALETTE ===
# ====================================================
"""
Approximately 8% of males are colorblind. Using colorblind-friendly
palettes ensures your visualizations are accessible to everyone.
"""

# Colorblind-friendly palettes
palettes = {
    'Viridis': 'viridis',
    'Cividis': 'cividis',
    'Colorblind': ['#0173B2', '#029E73', '#D55E00', '#CC78BC', '#CA9161', '#949494']
}

fig, axes = plt.subplots(1, 3, figsize=(14, 5), dpi=200)

for idx, (name, palette) in enumerate(palettes.items()):
    ax = axes[idx]
    
    # Create sample data
    df = pd.DataFrame({
        'Category': np.repeat(['A', 'B', 'C', 'D', 'E', 'F'], 10),
        'Value': np.random.randn(60)
    })
    
    if isinstance(palette, str):
        sns.boxplot(data=df, x='Category', y='Value', ax=ax, palette=palette)
    else:
        sns.boxplot(data=df, x='Category', y='Value', ax=ax, palette=palette)
    
    ax.set_title(f'{name} Palette', fontweight='bold')
    ax.set_ylim(-3, 3)

plt.tight_layout()
plt.savefig('colorblind_friendly.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================================================
# === 5. FIGURE WITH CUSTOM ANNOTATIONS ===
# ====================================================
"""
Annotations (arrows, text, circles) highlight important features
and guide reader attention to key findings.
"""

fig, ax = plt.subplots(figsize=(10, 6), dpi=200)

# Generate data with interesting features
x = np.linspace(0, 10, 200)
y = np.sin(2*x) * np.exp(-x/10) + 0.1*x

ax.plot(x, y, 'b-', linewidth=2.5)
ax.fill_between(x, y, alpha=0.3)

# Highlight key features
# Peak
peak_idx = np.argmax(y)
ax.scatter(x[peak_idx], y[peak_idx], s=300, color='red', zorder=5, edgecolors='darkred', linewidth=2)
ax.annotate('Peak',
           xy=(x[peak_idx], y[peak_idx]),
           xytext=(x[peak_idx]-1, y[peak_idx]+0.3),
           fontsize=11, fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.3', lw=2))

# Inflection point
inflection_idx = np.argmax(np.diff(np.diff(y)))
ax.scatter(x[inflection_idx], y[inflection_idx], s=200, color='green', marker='^', 
          zorder=5, edgecolors='darkgreen', linewidth=2)
ax.annotate('Inflection',
           xy=(x[inflection_idx], y[inflection_idx]),
           xytext=(x[inflection_idx]+1, y[inflection_idx]-0.3),
           fontsize=11, fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.7),
           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=-0.3', lw=2))

ax.set_xlabel('X (units)', fontsize=12, fontweight='bold')
ax.set_ylabel('Y (units)', fontsize=12, fontweight='bold')
ax.set_title('Figure with Custom Annotations', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('annotated_figure.png', dpi=300, bbox_inches='tight')
plt.show()

# ====================================================
# === 6. SCIENTIFIC STYLE WITH DIFFERENT FONTS ===
# ====================================================
"""
Choosing appropriate fonts (serif for body, sans-serif for labels)
enhances professional appearance of visualizations.
"""

# Set font properties
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['mathtext.fontset'] = 'stix'

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=200)

x = np.linspace(0, 10, 100)

# Plot 1: Regular notation
ax1.plot(x, np.sin(x), 'b-', linewidth=2, label='Data')
ax1.set_title('Regular Font', fontsize=12, fontweight='bold')
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.grid(True, alpha=0.3)

# Plot 2: LaTeX notation
ax2.plot(x, np.sin(x), 'r-', linewidth=2)
ax2.set_title(r'$\sin(x)$ Plot with LaTeX', fontsize=12, fontweight='bold')
ax2.set_xlabel(r'$x$ (radians)', fontsize=11)
ax2.set_ylabel(r'$\sin(x)$', fontsize=11)
ax2.text(5, 0.5, r'$y = \sin(x)$', fontsize=14,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('scientific_fonts.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ Publication-Quality Visualizations Complete")
print("Best Practices:")
print("  • Use high DPI (300+) for print quality")
print("  • Maintain consistent styling across panels")
print("  • Use colorblind-friendly palettes")
print("  • Add clear annotations for key findings")
print("  • Include appropriate fonts and LaTeX notation")
print("  • Save as vector format (PDF) when possible")
print("  • Ensure figures are self-explanatory")
