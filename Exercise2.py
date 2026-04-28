# Install (run in terminal / command prompt, not inside Python file)
# pip install pandas
# pip install scikit-learn
# pip install matplotlib

# Import necessary libraries
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import numpy as np

# Load the Iris dataset
iris = load_iris()

# Features (X) - using all four features
X = iris.data

# Apply K-Means clustering (3 clusters)
kmeans = KMeans(n_clusters=3, random_state=42)

# Fit the model
kmeans.fit(X)

# Get cluster labels
cluster_labels = kmeans.labels_

# Get cluster centers
cluster_centers = kmeans.cluster_centers_

# Output cluster labels
print("Cluster Labels for each sample:")
print(cluster_labels)

# Output cluster centers
print("\nCluster Centers (centroids of the clusters):")
print(cluster_centers)

# Visualization (using first two features)
plt.figure(figsize=(8, 6))

# Plot data points
plt.scatter(
    X[:, 0], X[:, 1],
    c=cluster_labels,
    cmap='viridis',
    marker='o',
    edgecolors='black',
    s=100
)

# Plot centroids
plt.scatter(
    cluster_centers[:, 0],
    cluster_centers[:, 1],
    c='red',
    marker='X',
    s=200,
    label="Centroids"
)

# Labels and title
plt.title("K-Means Clustering of Iris Data")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.legend()

# Show plot
plt.show()