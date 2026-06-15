"""
Module 7: Example 1 - Project Implementation: Customer Segmentation
===================================================================
Complete end-to-end customer segmentation project implementation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("MODULE 7: REAL-WORLD PROJECT - CUSTOMER SEGMENTATION")
print("=" * 70)

# ============================================================================
# 1. DATA GENERATION AND EXPLORATION
# ============================================================================

print("\n" + "=" * 70)
print("1. DATA GENERATION AND EXPLORATION")
print("=" * 70)

# Generate synthetic customer data
np.random.seed(42)
n_customers = 500

customers = pd.DataFrame({
    'CustomerID': range(1, n_customers + 1),
    'Age': np.random.normal(40, 15, n_customers).clip(18, 80).astype(int),
    'Annual_Income': np.random.normal(75000, 30000, n_customers).clip(20000, 200000),
    'Purchase_Frequency': np.random.poisson(5, n_customers),
    'Avg_Purchase_Value': np.random.normal(150, 80, n_customers).clip(10, 500),
    'Customer_Lifetime_Value': np.random.normal(5000, 3000, n_customers).clip(500, 20000),
    'Days_Since_Last_Purchase': np.random.randint(1, 365, n_customers),
    'Website_Visits': np.random.poisson(20, n_customers)
})

# Add some correlation between features
customers['Customer_Lifetime_Value'] = (
    customers['Purchase_Frequency'] * customers['Avg_Purchase_Value'] * 1.5 +
    np.random.normal(0, 500, n_customers)
)

print("\n--- Customer Data Summary ---")
print(customers.head(10))
print(f"\nShape: {customers.shape}")
print(f"\nData Types:\n{customers.dtypes}")
print(f"\nStatistics:\n{customers.describe()}")

print(f"\nMissing Values:\n{customers.isnull().sum()}")

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================

print("\n" + "=" * 70)
print("2. DATA PREPROCESSING")
print("=" * 70)

# Select features for clustering (exclude CustomerID)
features_to_cluster = customers.drop('CustomerID', axis=1)

print(f"Features for clustering: {features_to_cluster.columns.tolist()}")

# Standardize features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features_to_cluster)

print("✓ Features scaled using StandardScaler")
print(f"Scaled data shape: {features_scaled.shape}")

# ============================================================================
# 3. DETERMINING OPTIMAL NUMBER OF CLUSTERS
# ============================================================================

print("\n" + "=" * 70)
print("3. DETERMINING OPTIMAL NUMBER OF CLUSTERS")
print("=" * 70)

# Elbow method and silhouette score
inertias = []
silhouette_scores = []
davies_bouldin_scores = []
k_values = range(2, 11)

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(features_scaled)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(features_scaled, kmeans.labels_))
    davies_bouldin_scores.append(davies_bouldin_score(features_scaled, kmeans.labels_))
    
    print(f"k={k}: Inertia={kmeans.inertia_:.2f}, "
          f"Silhouette={silhouette_scores[-1]:.3f}, "
          f"Davies-Bouldin={davies_bouldin_scores[-1]:.3f}")

optimal_k = list(k_values)[np.argmax(silhouette_scores)]
print(f"\n✓ Optimal number of clusters: {optimal_k} (based on silhouette score)")

# ============================================================================
# 4. PERFORM CLUSTERING
# ============================================================================

print("\n" + "=" * 70)
print("4. PERFORM K-MEANS CLUSTERING")
print("=" * 70)

kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
customers['Cluster'] = kmeans.fit_predict(features_scaled)

print(f"\n--- Cluster Distribution ---")
cluster_dist = customers['Cluster'].value_counts().sort_index()
print(cluster_dist)
print(f"Percentages:\n{(cluster_dist / len(customers) * 100).round(2)}")

# ============================================================================
# 5. CLUSTER ANALYSIS
# ============================================================================

print("\n" + "=" * 70)
print("5. CLUSTER ANALYSIS")
print("=" * 70)

print("\n--- Cluster Characteristics ---")
cluster_analysis = customers.groupby('Cluster').agg({
    'Age': ['mean', 'min', 'max'],
    'Annual_Income': ['mean', 'min', 'max'],
    'Purchase_Frequency': 'mean',
    'Avg_Purchase_Value': 'mean',
    'Customer_Lifetime_Value': 'mean',
    'Days_Since_Last_Purchase': 'mean',
    'Website_Visits': 'mean'
})

print(cluster_analysis.round(2))

# Cluster profiling
print("\n--- Cluster Profiles ---")
for cluster in range(optimal_k):
    cluster_data = customers[customers['Cluster'] == cluster]
    print(f"\nCluster {cluster} (n={len(cluster_data)}):")
    print(f"  Avg Age: {cluster_data['Age'].mean():.1f} years")
    print(f"  Avg Income: ${cluster_data['Annual_Income'].mean():,.0f}")
    print(f"  Avg CLV: ${cluster_data['Customer_Lifetime_Value'].mean():,.0f}")
    print(f"  Purchase Frequency: {cluster_data['Purchase_Frequency'].mean():.1f}")
    print(f"  Days Since Purchase: {cluster_data['Days_Since_Last_Purchase'].mean():.1f}")

# ============================================================================
# 6. VISUALIZATIONS
# ============================================================================

print("\n" + "=" * 70)
print("6. VISUALIZATIONS")
print("=" * 70)

# PCA for 2D visualization
pca = PCA(n_components=2)
features_pca = pca.fit_transform(features_scaled)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Plot 1: Cluster scatter
ax = axes[0, 0]
scatter = ax.scatter(features_pca[:, 0], features_pca[:, 1], 
                    c=customers['Cluster'], cmap='viridis', s=50, alpha=0.6)
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
ax.set_title('Customer Clusters (PCA)')
plt.colorbar(scatter, ax=ax, label='Cluster')

# Plot 2: CLV by cluster
ax = axes[0, 1]
customers.boxplot(column='Customer_Lifetime_Value', by='Cluster', ax=ax)
ax.set_title('CLV Distribution by Cluster')
ax.set_xlabel('Cluster')
ax.set_ylabel('Customer Lifetime Value ($)')
plt.sca(ax)
plt.xticks(range(1, optimal_k + 1), range(optimal_k))

# Plot 3: Income vs Purchase Frequency
ax = axes[1, 0]
for cluster in range(optimal_k):
    cluster_data = customers[customers['Cluster'] == cluster]
    ax.scatter(cluster_data['Annual_Income'], cluster_data['Purchase_Frequency'],
              label=f'Cluster {cluster}', s=80, alpha=0.6)
ax.set_xlabel('Annual Income ($)')
ax.set_ylabel('Purchase Frequency')
ax.set_title('Income vs Purchase Frequency')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 4: Cluster size
ax = axes[1, 1]
cluster_sizes = customers['Cluster'].value_counts().sort_index()
ax.bar(cluster_sizes.index, cluster_sizes.values, color='skyblue', edgecolor='black')
ax.set_xlabel('Cluster')
ax.set_ylabel('Number of Customers')
ax.set_title('Cluster Sizes')
ax.set_xticks(range(optimal_k))

plt.tight_layout()
plt.savefig('d:\\Python\\Python_AI_ML_Coursebook\\Module_7_Real_World_Projects\\examples\\01_clustering_analysis.png', dpi=100)
print("✓ Cluster visualization saved")
plt.close()

# ============================================================================
# 7. ACTIONABLE INSIGHTS AND RECOMMENDATIONS
# ============================================================================

print("\n" + "=" * 70)
print("7. ACTIONABLE INSIGHTS AND RECOMMENDATIONS")
print("=" * 70)

recommendations = {}

for cluster in range(optimal_k):
    cluster_data = customers[customers['Cluster'] == cluster]
    avg_clv = cluster_data['Customer_Lifetime_Value'].mean()
    avg_freq = cluster_data['Purchase_Frequency'].mean()
    avg_recency = cluster_data['Days_Since_Last_Purchase'].mean()
    
    recommendation = {
        'size': len(cluster_data),
        'avg_clv': avg_clv,
        'avg_frequency': avg_freq,
        'avg_recency': avg_recency
    }
    
    # Generate business recommendations
    if avg_clv > customers['Customer_Lifetime_Value'].quantile(0.75):
        recommendation['strategy'] = "VIP Program - Premium service, exclusive offers"
    elif avg_freq > customers['Purchase_Frequency'].quantile(0.75):
        recommendation['strategy'] = "Loyalty Program - Reward frequent purchases"
    elif avg_recency < customers['Days_Since_Last_Purchase'].quantile(0.25):
        recommendation['strategy'] = "Win-back Campaign - Re-engagement offers"
    else:
        recommendation['strategy'] = "Growth Program - Convert to regular customers"
    
    recommendations[cluster] = recommendation

print("\n--- Marketing Recommendations by Cluster ---")
for cluster, rec in recommendations.items():
    print(f"\nCluster {cluster}:")
    print(f"  Size: {rec['size']} customers")
    print(f"  Avg CLV: ${rec['avg_clv']:,.0f}")
    print(f"  Avg Purchase Frequency: {rec['avg_frequency']:.1f}")
    print(f"  Avg Days Since Purchase: {rec['avg_recency']:.1f}")
    print(f"  → Strategy: {rec['strategy']}")

# ============================================================================
# 8. CUSTOMER ASSIGNMENT AND EXPORT
# ============================================================================

print("\n" + "=" * 70)
print("8. CUSTOMER SEGMENTATION RESULTS")
print("=" * 70)

# Create segmentation results
segmentation_results = customers[['CustomerID', 'Annual_Income', 'Purchase_Frequency', 
                                 'Customer_Lifetime_Value', 'Cluster']].copy()
segmentation_results['Cluster_Name'] = segmentation_results['Cluster'].map({
    0: 'Standard',
    1: 'Premium',
    2: 'At-Risk'
}[:optimal_k])

print("\n--- Sample Segmentation Results ---")
print(segmentation_results.head(20))

print("\n--- Cluster Assignment Summary ---")
print(f"Total customers segmented: {len(segmentation_results)}")
print(f"Number of segments: {optimal_k}")
print(f"Silhouette Score: {silhouette_score(features_scaled, customers['Cluster']):.3f}")

# ============================================================================
# 9. KEY METRICS AND MODEL EVALUATION
# ============================================================================

print("\n" + "=" * 70)
print("9. MODEL EVALUATION METRICS")
print("=" * 70)

ss = silhouette_score(features_scaled, customers['Cluster'])
db = davies_bouldin_score(features_scaled, customers['Cluster'])
inertia = kmeans.inertia_

print(f"Silhouette Score: {ss:.3f}")
print(f"  → Range: [-1, 1], Higher is better")
print(f"  → Interpretation: {ss:.1%} separation between clusters")

print(f"\nDavies-Bouldin Score: {db:.3f}")
print(f"  → Lower is better")
print(f"  → Measures cluster compactness and separation")

print(f"\nInertia: {inertia:.2f}")
print(f"  → Sum of squared distances to nearest cluster center")

# ============================================================================
# 10. NEXT STEPS AND IMPLEMENTATION
# ============================================================================

print("\n" + "=" * 70)
print("10. IMPLEMENTATION NEXT STEPS")
print("=" * 70)

print("""
✓ COMPLETED STEPS:
  1. Data collection and exploration
  2. Feature engineering and preprocessing
  3. Optimal cluster determination
  4. Customer segmentation
  5. Cluster analysis and profiling
  6. Visualization and insights

→ NEXT STEPS FOR PRODUCTION:
  1. Implement targeting campaigns per segment
  2. Set up automated segment assignment for new customers
  3. Monitor segment quality over time
  4. A/B test strategies per segment
  5. Measure ROI of segment-specific campaigns
  6. Refine segments based on campaign results
  
→ BUSINESS APPLICATIONS:
  • Personalized marketing campaigns
  • Targeted pricing strategies
  • Resource allocation optimization
  • Customer retention programs
  • Product recommendations
  • Customer service prioritization
""")

print("\n" + "=" * 70)
print("✓ Module 7 Example 1 Completed!")
print("=" * 70)
