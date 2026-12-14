"""Unsupervised culinary pattern discovery via K-Means clustering and PCA projection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from indian_food_rec.recommender import IndianFoodRecommender


@dataclass
class ClusteringSummary:
    """Summary of optimal K-Means clustering and silhouette curve."""

    best_k: int
    best_silhouette: float
    k_scores: dict[int, float]
    cluster_profiles: pd.DataFrame
    clustered_df: pd.DataFrame


def analyze_culinary_clusters(
    recommender: IndianFoodRecommender,
    k_range: range = range(4, 10),
    random_state: int = 42,
) -> ClusteringSummary:
    """Cluster Indian dishes in hybrid TF-IDF + nutrition space and compute 2D PCA."""
    if recommender.df is None or recommender.tfidf_matrix is None or recommender.numeric_matrix is None:
        raise RuntimeError("Recommender must be fitted before clustering.")

    df = recommender.df.copy()
    tfidf_dense = recommender.tfidf_matrix.toarray()
    # Combine L2-weighted TF-IDF features with scaled numerical taste features
    combined_features = np.hstack([tfidf_dense * 1.6, recommender.numeric_matrix * 0.45])

    k_scores: dict[int, float] = {}
    models: dict[int, KMeans] = {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = km.fit_predict(combined_features)
        score = float(silhouette_score(combined_features, labels))
        k_scores[k] = round(score, 4)
        models[k] = km

    best_k = max(k_scores, key=lambda k: k_scores[k])
    best_model = models[best_k]
    labels = best_model.labels_

    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(combined_features)

    df["cluster_id"] = labels
    df["pca_x"] = coords[:, 0].round(4)
    df["pca_y"] = coords[:, 1].round(4)

    feature_names = np.array(recommender.vectorizer.get_feature_names_out())
    profiles = []
    cluster_name_map: dict[int, str] = {}

    for cid in range(best_k):
        mask = df["cluster_id"] == cid
        sub = df.loc[mask]
        mean_tfidf = np.asarray(recommender.tfidf_matrix[mask.to_numpy()].mean(axis=0)).ravel()
        top_idx = mean_tfidf.argsort()[-5:][::-1]
        top_terms = [feature_names[i] for i in top_idx]

        top_course = sub["course"].mode().iloc[0].title()
        top_region = sub["region"].mode().iloc[0]
        top_flavor = sub["flavor_profile"].mode().iloc[0].title()
        label = f"Cluster {cid + 1}: {top_region} {top_flavor} ({top_course})"
        cluster_name_map[cid] = label

        profiles.append(
            {
                "cluster_id": cid,
                "cluster_label": label,
                "dish_count": int(len(sub)),
                "dominant_region": top_region,
                "dominant_course": top_course,
                "dominant_flavor": top_flavor,
                "avg_spice": round(float(sub["spice_level"].mean()), 2),
                "vegetarian_pct": round(float(sub["is_vegetarian"].mean() * 100), 1),
                "top_keywords": ", ".join(top_terms),
            }
        )

    df["cluster_label"] = df["cluster_id"].map(cluster_name_map)
    profiles_df = pd.DataFrame(profiles).sort_values("dish_count", ascending=False).reset_index(drop=True)

    return ClusteringSummary(
        best_k=best_k,
        best_silhouette=k_scores[best_k],
        k_scores=k_scores,
        cluster_profiles=profiles_df,
        clustered_df=df,
    )
