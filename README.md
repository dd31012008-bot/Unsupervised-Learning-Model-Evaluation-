# Week 3: Unsupervised Learning & Model Evaluation

A reproducible Python/Scikit-learn project covering clustering, dimensionality reduction, and model evaluation.

## Contents
- `data/clustering_sample.csv`: 900 synthetic observations, six numeric features, and a reference segment used only for external evaluation.
- `data/classification_sample.csv`: 1,000 synthetic observations for demonstrating classification evaluation, cross-validation, and hyperparameter tuning.
- `src/week3_analysis.py`: complete workflow.
- `outputs/`: generated clustering comparison, cluster assignments, PCA summary, and classification evaluation results.

## Methods
**Clustering:** K-Means and Agglomerative (Hierarchical) Clustering. Missing numeric values are median-imputed and features are standardized before clustering. The `reference_segment` column is never used as an input to clustering; it is only used afterward to calculate Adjusted Rand Index and Normalized Mutual Information.

**Clustering metrics:** Silhouette score (higher is better), Davies-Bouldin index (lower is better), Calinski-Harabasz score (higher is generally better), plus external ARI/NMI because the synthetic data includes known reference groups.

**Dimensionality reduction:** PCA projects standardized features into two principal components. The explained variance ratio is saved to `outputs/pca_summary.json`.

**Model evaluation demonstration:** A separate binary classification dataset is used to demonstrate a stratified 5-fold cross-validation, GridSearchCV hyperparameter tuning, confusion matrix, precision, recall, F1-score, and ROC-AUC. This makes the requested classification metrics concrete without misapplying them directly to unlabeled clusters.

## Setup and run
Python 3.10+ recommended:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/week3_analysis.py
```

All included data is synthetic and for educational use only. Results may vary if the random seeds or model settings are changed.
