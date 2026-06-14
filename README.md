# Unsupervised Learning for Customer Segmentation

This project transforms raw retail customer data into actionable marketing personas using unsupervised learning techniques. The core challenge addressed here is discovering hidden behavioral patterns without human bias, then translating those statistical groupings into strategic business personas that drive marketing decisions.

## Project Structure

- `src/data_generator.py`: Generates synthetic customer data with 20+ features and 4 hidden segments.
- `src/preprocessing.py`: Handles Phase 1: Data Inventory, Assessment, Outlier Handling, and Feature Scaling.
- `src/dimensionality_reduction.py`: Handles Phase 2: Principal Component Analysis (PCA) with 95% variance threshold.
- `src/clustering.py`: Handles Phase 3 & 4: K-Means++ clustering, Silhouette Score, and Elbow method validations.
- `src/persona_translation.py`: Handles Phase 5 & 6: Reverse-engineering centroids from PCA space back to original business metrics and generating the Persona matrices.
- `segmentation_analysis.ipynb`: The Jupyter Notebook orchestrating the entire pipeline, with rich visualizations (3D PCA scatter plots, Elbow/Silhouette charts) and business persona summaries.

## Getting Started

1. Set up a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   # Activate venv (Windows)
   .\venv\Scripts\activate
   # Activate venv (Mac/Linux)
   source venv/bin/activate
   
   pip install -r requirements.txt
   ```

2. Generate the mock dataset:
   ```bash
   python src/data_generator.py
   ```

3. Launch Jupyter and open the analysis notebook:
   ```bash
   jupyter notebook segmentation_analysis.ipynb
   ```
