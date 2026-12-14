"""Week 3: Unsupervised learning and model evaluation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
    calinski_harabasz_score, adjusted_rand_score, normalized_mutual_info_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix)
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def clustering_analysis():
    df = pd.read_csv(DATA / "clustering_sample.csv")
    features = [c for c in df.columns if c.startswith("feature_")]
    X = SimpleImputer(strategy="median").fit_transform(df[features])
    Xs = StandardScaler().fit_transform(X)
    models = {
        "K-Means": KMeans(n_clusters=4, random_state=42, n_init=20),
        "Hierarchical (Agglomerative)": AgglomerativeClustering(n_clusters=4, linkage="ward")
    }
    rows, assignments = [], df.copy()
    # reference_segment is excluded from fitting and used only for external validation
    reference = df["reference_segment"].to_numpy()
    for name, model in models.items():
        labels = model.fit_predict(Xs)
        rows.append({
            "model": name,
            "silhouette": silhouette_score(Xs, labels),
            "davies_bouldin": davies_bouldin_score(Xs, labels),
            "calinski_harabasz": calinski_harabasz_score(Xs, labels),
            "adjusted_rand_vs_reference": adjusted_rand_score(reference, labels),
            "normalized_mutual_info_vs_reference": normalized_mutual_info_score(reference, labels)
        })
        assignments[name.lower().replace(" ", "_").replace("(", "").replace(")", "") + "_cluster"] = labels
    pd.DataFrame(rows).to_csv(OUT / "clustering_model_comparison.csv", index=False)
    assignments.to_csv(OUT / "cluster_assignments.csv", index=False)
    pca = PCA(n_components=2, random_state=42)
    pca.fit_transform(Xs)
    (OUT / "pca_summary.json").write_text(json.dumps({
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "total_variance_explained": float(pca.explained_variance_ratio_.sum())
    }, indent=2))

def classification_evaluation():
    df = pd.read_csv(DATA / "classification_sample.csv")
    X, y = df.drop(columns="target_class"), df["target_class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(random_state=42))
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(pipe, {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 8],
        "classifier__min_samples_split": [2, 5]
    }, scoring="f1", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)
    model = search.best_estimator_
    pred, probability = model.predict(X_test), model.predict_proba(X_test)[:, 1]
    result = {
        "best_parameters": search.best_params_,
        "best_mean_cv_f1": float(search.best_score_),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probability)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist()
    }
    (OUT / "classification_evaluation.json").write_text(json.dumps(result, indent=2))

if __name__ == "__main__":
    clustering_analysis()
    classification_evaluation()
    print("Analysis complete. Check the outputs/ folder.")
