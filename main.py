import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from src.preprocessing import DataPreprocessor
from src.dimensionality_reduction import DimensionalityReducer
from src.clustering import ClusterAnalyzer
from src.persona_translation import PersonaTranslator

def main():
    print("Loading synthetic customer data...")
    try:
        df = pd.read_csv('synthetic_customer_data.csv')
    except FileNotFoundError:
        print("Data not found. Please run src/data_generator.py first.")
        return
        
    print(f"Data shape: {df.shape}")
    
    # Phase 1: Preprocessing
    print("\n--- Phase 1: Preprocessing ---")
    X_raw = df.drop(columns=['customer_id', 'hidden_true_label'])
    preprocessor = DataPreprocessor()
    X_processed = preprocessor.fit_transform(X_raw)
    print(f"Processed shape (after encoding/scaling): {X_processed.shape}")
    
    # Phase 2: Dimensionality Reduction
    print("\n--- Phase 2: PCA Dimensionality Reduction ---")
    reducer = DimensionalityReducer(variance_threshold=0.95)
    X_pca = reducer.fit_transform(X_processed)
    
    # Phase 3 & 4: Clustering
    print("\n--- Phase 3 & 4: K-Means Clustering ---")
    clusterer = ClusterAnalyzer(random_state=42)
    # Using the known optimal K for the synthetic data (4)
    OPTIMAL_K = 4
    print(f"Executing K-Means++ with K={OPTIMAL_K}...")
    cluster_labels = clusterer.fit_predict(X_pca, n_clusters=OPTIMAL_K)
    
    # Phase 5 & 6: Persona Translation
    print("\n--- Phase 5 & 6: Persona Translation ---")
    centroids_pca = clusterer.get_centroids()
    translator = PersonaTranslator(
        pca_model=reducer.pca,
        scaler_model=preprocessor.get_scaler_params(),
        continuous_columns=preprocessor.get_continuous_columns(),
        ohe_columns=preprocessor.ohe_columns
    )
    
    centroids_business_metrics = translator.reverse_engineer_centroids(centroids_pca)
    profile_results = translator.profile_clusters(X_raw, cluster_labels)
    
    # Print Results
    print("\n=======================================================")
    print("                 FINAL SEGMENTATION RESULTS            ")
    print("=======================================================")
    
    print("\n--- Cluster Sizes ---")
    sizes = profile_results['percentages'].round(2).astype(str) + '%'
    print(sizes)
    
    print("\n--- Distinguishing Features per Persona (|Z| > 1) ---")
    for cluster_name, features in profile_results['distinguishing_features'].items():
        cluster_idx = int(cluster_name.split('_')[1])
        print(f"\n{cluster_name.upper()}:")
        for f in features:
            z_val = profile_results['z_scores'].loc[cluster_idx, f]
            actual_val = centroids_business_metrics.loc[cluster_name, f]
            print(f"  - {f}: {actual_val:.2f} (Z-score: {z_val:.2f})")
            
    print("\nValidation against Hidden True Labels:")
    comparison = pd.crosstab(df['hidden_true_label'], cluster_labels, margins=True)
    print(comparison)
    print("=======================================================\n")

if __name__ == "__main__":
    main()
