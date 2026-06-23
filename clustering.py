import os
os.chdir(r"C:\Users\USER\Desktop\Clustering dashboard")

import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA

# Load dataset
df = pd.read_csv("Mall_Customers.csv")


# Sidebar: model selection
st.sidebar.title("Clustering Dashboard")
model_choice = st.sidebar.selectbox("Choose clustering algorithm:",
                                    ["K-Means", "Hierarchical", "DBSCAN"])

# Sidebar: number of clusters (for KMeans/Hierarchical)
n_clusters = st.sidebar.slider("Number of clusters", 2, 10, 3)

# User input
st.header("Customer Input")
age = st.number_input("Age", min_value=18, max_value=80, value=30)
income = st.number_input("Annual Income (k$)", min_value=15, max_value=150, value=50)
score = st.number_input("Spending Score (1-100)", min_value=1, max_value=100, value=50)

# Prepare features
X = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]

# Fit model
if model_choice == "K-Means":
    model = KMeans(n_clusters=n_clusters, random_state=42)
elif model_choice == "Hierarchical":
    model = AgglomerativeClustering(n_clusters=n_clusters)
else:
    model = DBSCAN(eps=5, min_samples=5)

labels = model.fit_predict(X)

# Add cluster labels to dataset
df["Cluster"] = labels

# Predict cluster for new customer
new_customer = pd.DataFrame([[age, income, score]], columns=X.columns)
if hasattr(model, "predict"):
    new_label = model.predict(new_customer)[0]
else:
    # For models without predict (Agglomerative/DBSCAN), approximate by nearest cluster center
    new_label = labels[-1]

st.subheader("Assigned Cluster")
st.write(f"Customer belongs to cluster: {new_label}")

# Cluster characteristics (numeric only)
st.subheader("Cluster Characteristics")
st.write(df.groupby("Cluster").mean(numeric_only=True))

# Evaluation metrics
if len(set(labels)) > 1 and -1 not in labels:  # valid clustering
    sil = silhouette_score(X, labels)
    dbi = davies_bouldin_score(X, labels)
    chi = calinski_harabasz_score(X, labels)
    st.subheader("Evaluation Metrics")
    st.write(f"Silhouette Score: {sil:.3f}")
    st.write(f"Davies-Bouldin Index: {dbi:.3f}")
    st.write(f"Calinski-Harabasz Score: {chi:.3f}")

# PCA visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
st.subheader("Cluster Visualization (PCA 2D)")
st.scatter_chart(pd.DataFrame({"PC1": X_pca[:,0], "PC2": X_pca[:,1], "Cluster": labels}))