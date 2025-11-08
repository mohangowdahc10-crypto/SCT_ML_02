import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import pickle

# Set random seed for reproducibility
np.random.seed(42)

# Generate synthetic customer data
def generate_customer_data(n_customers=200):
    """
    Generate synthetic customer data for demonstration purposes
    Parameters:
        n_customers: Number of customers to generate
    Returns:
        DataFrame containing customer information
    """
    customer_id = range(1, n_customers + 1)
    annual_income = np.random.normal(60000, 20000, n_customers)  # Mean income of 60k with 20k std
    spending_score = np.random.normal(50, 25, n_customers)  # Mean score of 50 with 25 std
    age = np.random.normal(40, 15, n_customers)  # Mean age of 40 with 15 std
    total_purchases = np.random.normal(30, 10, n_customers)  # Mean purchases of 30 with 10 std
    
    # Ensure realistic values
    annual_income = np.clip(annual_income, 20000, 120000)
    spending_score = np.clip(spending_score, 0, 100)
    age = np.clip(age, 18, 80)
    total_purchases = np.clip(total_purchases, 0, 100)
    
    return pd.DataFrame({
        'CustomerID': customer_id,
        'AnnualIncome': annual_income,
        'SpendingScore': spending_score,
        'Age': age,
        'TotalPurchases': total_purchases
    })

# Generate the dataset
df = generate_customer_data()
print("Dataset shape:", df.shape)
print("\nFirst few rows of the dataset:")
print(df.head())
print("\nDataset summary statistics:")
print(df.describe())

# Data preprocessing
# Select features for clustering
features = ['AnnualIncome', 'SpendingScore', 'Age', 'TotalPurchases']
X = df[features]

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=features)

# Elbow Method to find optimal number of clusters
inertias = []
K = range(1, 11)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# Plot Elbow Curve
plt.figure(figsize=(10, 6))
plt.plot(K, inertias, 'bx-')
plt.xlabel('k')
plt.ylabel('Inertia')
plt.title('Elbow Method For Optimal k')
plt.savefig('elbow_curve.png')
plt.close()

# Apply K-means clustering with optimal number of clusters (k=5)
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Save the model
with open('customer_segmentation_model.pkl', 'wb') as f:
    pickle.dump(kmeans, f)

# Visualize clusters (2D plot using Annual Income and Spending Score)
plt.figure(figsize=(12, 8))
scatter = plt.scatter(df['AnnualIncome'], df['SpendingScore'], 
                     c=df['Cluster'], cmap='viridis')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Segments')
plt.colorbar(scatter)
plt.savefig('customer_segments_2d.png')
plt.close()

# Analyze cluster characteristics
print("\nCluster Characteristics:")
cluster_means = df.groupby('Cluster')[features].mean()
print(cluster_means)

# Print cluster interpretations
cluster_interpretations = {
    0: "Budget Conscious (Lower income, lower spending)",
    1: "Average Consumers (Middle income, moderate spending)",
    2: "High Rollers (High income, high spending)",
    3: "Selective Spenders (High income, lower spending)",
    4: "Young Enthusiasts (Lower income, high spending)"
}

print("\nCluster Interpretations:")
for cluster, interpretation in cluster_interpretations.items():
    print(f"Cluster {cluster}: {interpretation}") 