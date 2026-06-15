# Module 5: Machine Learning - Example 3
# Clustering and Unsupervised Learning

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage
import seaborn as sns

# ====================================================
# === 1. GENERATING SYNTHETIC CLUSTERING DATA ===
# ====================================================
"""
Synthetic datasets help us understand clustering algorithms
with known ground truth for comparison.
"""

# Create blob dataset
n_samples = 300
np.random.seed(42)
X_blobs, y_blobs = make_blobs(n_samples=n_samples, centers=4, 
                             cluster_std=0.6, random_state=42)

# Create moon dataset (non-convex clusters)
X_moons, y_moons = make_moons(n_samples=n_samples, noise=0.1, random_state=42)

# Visualize datasets
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(X_blobs[:, 0], X_blobs[:, 1], c=y_blobs, cmap='viridis', s=50, alpha=0.6)
axes[0].set_title('Blob Dataset (Well-separated)', fontweight='bold')
axes[0].set_xlabel('Feature 1')
axes[0].set_ylabel('Feature 2')

axes[1].scatter(X_moons[:, 0], X_moons[:, 1], c=y_moons, cmap='viridis', s=50, alpha=0.6)
axes[1].set_title('Moon Dataset (Non-convex)', fontweight='bold')
axes[1].set_xlabel('Feature 1')
axes[1].set_ylabel('Feature 2')

plt.tight_layout()
plt.show()

# ====================================================
# === 2. K-MEANS CLUSTERING ===
# ====================================================
"""
K-Means partitions data into k clusters by minimizing
within-cluster variance. Fast but requires knowing k beforehand.
"""

# Train K-Means with k=4
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_blobs)

# Visualize results
plt.figure(figsize=(10, 6))
plt.scatter(X_blobs[:, 0], X_blobs[:, 1], c=cluster_labels, cmap='viridis', s=50, alpha=0.6)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
           c='red', marker='X', s=300, edgecolors='black', linewidths=2, label='Centroids')
plt.title('K-Means Clustering (k=4)', fontsize=12, fontweight='bold')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.show()

print(f"K-Means Inertia: {kmeans.inertia_:.4f}")
print(f"K-Means Silhouette Score: {silhouette_score(X_blobs, cluster_labels):.4f}")

# ====================================================
# === 3. ELBOW METHOD FOR OPTIMAL k ===
# ====================================================
"""
The elbow method helps determine the optimal number of clusters
by looking for the 'elbow' in the inertia curve.
"""

inertias = []
silhouette_scores = []
K_range = range(1, 11)

for k in K_range:
    kmeans_k = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans_k.fit(X_blobs)
    inertias.append(kmeans_k.inertia_)
    
    if k > 1:
        silhouette_scores.append(silhouette_score(X_blobs, kmeans_k.labels_))
    else:
        silhouette_scores.append(0)

# Plot elbow curve
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
axes[0].axvline(x=4, color='red', linestyle='--', linewidth=2, label='Elbow (k=4)')
axes[0].set_xlabel('Number of Clusters (k)')
axes[0].set_ylabel('Inertia')
axes[0].set_title('Elbow Method', fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(K_range[1:], silhouette_scores[1:], 'go-', linewidth=2, markersize=8)
axes[1].set_xlabel('Number of Clusters (k)')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_title('Silhouette Score vs k', fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ====================================================
# === 4. DBSCAN (Density-Based Clustering) ===
# ====================================================
"""
DBSCAN finds clusters of arbitrary shape based on density.
Excellent for non-convex clusters and outlier detection.
"""

# Apply DBSCAN
dbscan = DBSCAN(eps=0.3, min_samples=5)
dbscan_labels = dbscan.fit_predict(X_moons)

# Visualize
plt.figure(figsize=(10, 6))
scatter = plt.scatter(X_moons[:, 0], X_moons[:, 1], c=dbscan_labels, 
                     cmap='viridis', s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
# Highlight noise points (label -1)
noise_mask = dbscan_labels == -1
plt.scatter(X_moons[noise_mask, 0], X_moons[noise_mask, 1], 
           c='red', marker='X', s=200, label='Noise Points')
plt.title('DBSCAN Clustering', fontsize=12, fontweight='bold')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.colorbar(scatter, label='Cluster')
plt.legend()
plt.show()

print(f"DBSCAN - Number of clusters: {len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)}")
print(f"DBSCAN - Number of noise points: {sum(dbscan_labels == -1)}")

# ====================================================
# === 5. HIERARCHICAL CLUSTERING ===
# ====================================================
"""
Hierarchical clustering builds a dendrogram showing how clusters merge.
Useful for understanding cluster relationships at different scales.
"""

# Perform hierarchical clustering
linkage_matrix = linkage(X_blobs, method='ward')

# Create dendrogram
plt.figure(figsize=(12, 6))
dendrogram(linkage_matrix, leaf_font_size=10)
plt.title('Hierarchical Clustering Dendrogram', fontsize=12, fontweight='bold')
plt.xlabel('Sample Index')
plt.ylabel('Distance')
plt.axhline(y=15, color='r', linestyle='--', label='Cut threshold')
plt.legend()
plt.show()

# Apply hierarchical clustering with specified number of clusters
hierarchical = AgglomerativeClustering(n_clusters=4, linkage='ward')
hierarchical_labels = hierarchical.fit_predict(X_blobs)

plt.figure(figsize=(10, 6))
plt.scatter(X_blobs[:, 0], X_blobs[:, 1], c=hierarchical_labels, 
           cmap='viridis', s=50, alpha=0.6)
plt.title('Hierarchical Clustering (n_clusters=4)', fontsize=12, fontweight='bold')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()

print(f"Hierarchical Clustering Silhouette Score: {silhouette_score(X_blobs, hierarchical_labels):.4f}")

# ====================================================
# === 6. CLUSTERING EVALUATION METRICS ===
# ====================================================
"""
Different metrics evaluate clustering quality from various perspectives.
Choose metrics appropriate for your problem and data characteristics.
"""

# Test different algorithms on the same data
algorithms = {
    'K-Means (k=4)': KMeans(n_clusters=4, random_state=42),
    'DBSCAN': DBSCAN(eps=0.5, min_samples=5),
    'Hierarchical': AgglomerativeClustering(n_clusters=4)
}

results = []

for name, model in algorithms.items():
    labels = model.fit_predict(X_blobs)
    
    # Count clusters (excluding noise if present)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = sum(labels == -1)
    
    # Calculate metrics
    if len(set(labels)) > 1 and n_clusters > 1:
        silhouette = silhouette_score(X_blobs, labels)
        davies_bouldin = davies_bouldin_score(X_blobs, labels)
    else:
        silhouette = np.nan
        davies_bouldin = np.nan
    
    results.append({
        'Algorithm': name,
        'n_clusters': n_clusters,
        'n_noise': n_noise,
        'Silhouette': silhouette,
        'Davies-Bouldin': davies_bouldin
    })

results_df = pd.DataFrame(results)
print("\n=== Clustering Evaluation Metrics ===")
print(results_df.to_string(index=False))

# ====================================================
# === 7. COMPARING ALGORITHMS ON DIFFERENT DATA ===
# ====================================================
"""
Different algorithms work better on different data distributions.
This example shows how to choose the right algorithm.
"""

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Test on blob data
datasets = [('Blobs', X_blobs), ('Moons', X_moons)]
algorithms_viz = [
    ('K-Means (k=4)', KMeans(n_clusters=4, random_state=42)),
    ('DBSCAN', DBSCAN(eps=0.3, min_samples=5)),
    ('Hierarchical', AgglomerativeClustering(n_clusters=4))
]

for i, (data_name, X) in enumerate(datasets):
    for j, (algo_name, model) in enumerate(algorithms_viz):
        labels = model.fit_predict(X)
        
        ax = axes[i, j]
        scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=30, alpha=0.6)
        
        # Highlight centroids for K-Means
        if hasattr(model, 'cluster_centers_'):
            ax.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
                      c='red', marker='X', s=200, edgecolors='black', linewidths=2)
        
        ax.set_title(f'{data_name} - {algo_name}', fontweight='bold')
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')

plt.tight_layout()
plt.show()

# ====================================================
# === 8. REAL-WORLD EXAMPLE: CUSTOMER SEGMENTATION ===
# ====================================================
"""
Clustering is widely used for customer segmentation in business.
This example demonstrates segmenting customers based on spending patterns.
"""

# Create synthetic customer data
np.random.seed(42)
n_customers = 500

customer_data = pd.DataFrame({
    'Annual_Income': np.random.normal(50000, 20000, n_customers),
    'Spending_Score': np.random.normal(50, 25, n_customers),
})

# Ensure no negative values
customer_data = customer_data.abs()

# Normalize features
scaler = StandardScaler()
customer_scaled = scaler.fit_transform(customer_data)

# Perform K-Means
kmeans_customers = KMeans(n_clusters=5, random_state=42, n_init=10)
customer_data['Segment'] = kmeans_customers.fit_predict(customer_scaled)

# Visualize segments
plt.figure(figsize=(10, 6))
scatter = plt.scatter(customer_data['Annual_Income'], customer_data['Spending_Score'],
                     c=customer_data['Segment'], cmap='viridis', s=50, alpha=0.6)
plt.scatter(scaler.inverse_transform(kmeans_customers.cluster_centers_)[:, 0],
           scaler.inverse_transform(kmeans_customers.cluster_centers_)[:, 1],
           c='red', marker='X', s=300, edgecolors='black', linewidths=2, label='Centroids')
plt.xlabel('Annual Income ($)')
plt.ylabel('Spending Score')
plt.title('Customer Segmentation', fontsize=12, fontweight='bold')
plt.colorbar(scatter, label='Segment')
plt.legend()
plt.show()

# Segment analysis
print("\n=== Customer Segment Analysis ===")
for segment in range(5):
    segment_data = customer_data[customer_data['Segment'] == segment]
    print(f"\nSegment {segment}:")
    print(f"  Size: {len(segment_data)}")
    print(f"  Avg Income: ${segment_data['Annual_Income'].mean():.0f}")
    print(f"  Avg Spending: {segment_data['Spending_Score'].mean():.1f}")

print("\n✓ Clustering and Unsupervised Learning Complete")
