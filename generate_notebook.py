import json

notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.x"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

def add_markdown(source):
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.split("\n")]
    })

def add_code(source):
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.split("\n")]
    })

add_markdown("# Unsupervised Learning for Customer Segmentation\n## Phase 1 to Phase 6 End-to-End Pipeline\n\nThis notebook orchestrates the customer segmentation pipeline. It covers:\n1. **Data Preprocessing**: Imputation, Outlier Handling, and Scaling\n2. **Dimensionality Reduction**: PCA to handle the curse of dimensionality\n3. **Diagnostics**: Finding optimal K via Elbow Method and Silhouette Score\n4. **Clustering**: K-Means++ clustering\n5. **Persona Translation**: Reverse-engineering abstract PCA centroids back to business metrics")

add_code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nimport warnings\nwarnings.filterwarnings('ignore')\n\nfrom src.preprocessing import DataPreprocessor\nfrom src.dimensionality_reduction import DimensionalityReducer\nfrom src.clustering import ClusterAnalyzer\nfrom src.persona_translation import PersonaTranslator\n\n# Set plotting style\nplt.style.use('seaborn-v0_8-whitegrid')")

add_markdown("## 1. Load Data\nWe load the synthetic dataset generated which simulates an enterprise database with 20+ features.")
add_code("df = pd.read_csv('synthetic_customer_data.csv')\nprint(f'Data shape: {df.shape}')\ndf.head()")

add_markdown("## 2. Phase 1: Data Preprocessing\n- Missing Value Detection & Imputation\n- Outlier treatment using IQR boundaries\n- Categorical encoding (One-Hot)\n- **Feature Scaling**: StandardScaler to normalize all continuous features (Mean=0, Std=1)")
add_code("# We drop customer_id and hidden_true_label for the unsupervised pipeline\nX_raw = df.drop(columns=['customer_id', 'hidden_true_label'])\n\npreprocessor = DataPreprocessor()\nX_processed = preprocessor.fit_transform(X_raw)\n\nprint(f'Processed shape: {X_processed.shape}')\nX_processed.head()")

add_markdown("## 3. Phase 2: Dimensionality Reduction via PCA\nWe compress the ~20 features into Principal Components, maintaining 95% of the explained variance to defeat the *curse of dimensionality*.")
add_code("reducer = DimensionalityReducer(variance_threshold=0.95)\nX_pca = reducer.fit_transform(X_processed)\n\nreducer.plot_explained_variance()")

add_markdown("Let's look at the first 3 components in a 3D space to see if there are natural groupings.")
add_code("X_3d = reducer.get_3d_components(X_processed)\n\nfig = plt.figure(figsize=(10, 8))\nax = fig.add_subplot(111, projection='3d')\nax.scatter(X_3d['PC1'], X_3d['PC2'], X_3d['PC3'], alpha=0.5, s=20, c='gray')\nax.set_title('First 3 Principal Components')\nax.set_xlabel('PC 1')\nax.set_ylabel('PC 2')\nax.set_zlabel('PC 3')\nplt.show()")

add_markdown("## 4. Phase 3: Determining the Optimal Number of Clusters (K)\nWe use two mathematical diagnostic gatekeepers:\n1. **The Elbow Method (WCSS)**\n2. **The Silhouette Score**")
add_code("clusterer = ClusterAnalyzer()\nwcss, silhouette_scores = clusterer.find_optimal_k(X_pca, max_k=10)")

add_markdown("## 5. Phase 4: K-Means Clustering Execution\nBased on the diagnostics above, we select the optimal K (e.g., 4) and run K-Means++.")
add_code("OPTIMAL_K = 4\ncluster_labels = clusterer.fit_predict(X_pca, n_clusters=OPTIMAL_K)\n\n# Let's plot the clusters in our 3D PCA view\nfig = plt.figure(figsize=(10, 8))\nax = fig.add_subplot(111, projection='3d')\n\nscatter = ax.scatter(X_3d['PC1'], X_3d['PC2'], X_3d['PC3'], c=cluster_labels, cmap='viridis', alpha=0.6, s=30)\nlegend = ax.legend(*scatter.legend_elements(), title='Clusters')\nax.add_artist(legend)\n\nax.set_title(f'K-Means Clustering (K={OPTIMAL_K}) in 3D PCA Space')\nax.set_xlabel('PC 1')\nax.set_ylabel('PC 2')\nax.set_zlabel('PC 3')\nplt.show()")

add_markdown("## 6. Phase 5 & 6: Persona Translation & Strategic Matrix\nCentroids in PCA-space have no business meaning. We must:\n1. Inverse PCA transform\n2. Inverse StandardScaler transform\n3. Profile each cluster to find distinguishing features vs the global mean")
add_code("centroids_pca = clusterer.get_centroids()\n\ntranslator = PersonaTranslator(\n    pca_model=reducer.pca,\n    scaler_model=preprocessor.get_scaler_params(),\n    continuous_columns=preprocessor.get_continuous_columns(),\n    ohe_columns=preprocessor.ohe_columns\n)\n\n# 1. Reverse Engineer Centroids\ncentroids_business_metrics = translator.reverse_engineer_centroids(centroids_pca)\n\n# 2. Profile Clusters\nprofile_results = translator.profile_clusters(X_raw, cluster_labels)\n\n# Print Summary\nprint('--- Cluster Sizes ---')\nprint(profile_results['percentages'].round(2).astype(str) + '%')\nprint('\\n--- Distinguishing Features per Cluster (|Z| > 1) ---')\nfor cluster, features in profile_results['distinguishing_features'].items():\n    print(f'\\n{cluster}:')\n    for f in features:\n        z_val = profile_results['z_scores'].loc[cluster, f]\n        actual_val = centroids_business_metrics.loc[cluster, f]\n        print(f'  - {f}: {actual_val:.2f} (Z-score: {z_val:.2f})')")

add_markdown("### Full Centroid Profile Matrix")
add_code("# Display transposed for easier reading\ncentroids_business_metrics.T.round(2)")

add_markdown("### Validation against Hidden Labels\nSince we generated synthetic data with known hidden labels, we can check how well our unsupervised pipeline discovered the truth.")
add_code("comparison = pd.crosstab(df['hidden_true_label'], cluster_labels, margins=True)\ncomparison")

with open('segmentation_analysis.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)

print("segmentation_analysis.ipynb created successfully.")
