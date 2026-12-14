"""Export trained Scikit-learn recommender artifacts and analytics for the static web app."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np

from indian_food_rec.clustering import ClusteringSummary
from indian_food_rec.data import compute_regional_summary
from indian_food_rec.evaluation import EvaluationReport
from indian_food_rec.recommender import IndianFoodRecommender


def export_web_bundle(
    recommender: IndianFoodRecommender,
    clustering: ClusteringSummary,
    evaluation: EvaluationReport,
    output_path: Path,
) -> Path:
    """Serialize dishes, Scikit-learn TF-IDF weights, clusters, and analytics to JSON."""
    if recommender.df is None or recommender.tfidf_matrix is None or recommender.hybrid_similarity_matrix is None:
        raise RuntimeError("Recommender must be fitted before exporting web bundle.")

    df = clustering.clustered_df.copy()
    tfidf = recommender.tfidf_matrix
    sim_matrix = recommender.hybrid_similarity_matrix

    dishes_payload = []
    for idx, row in df.iterrows():
        vec = tfidf[idx]
        coo = vec.tocoo()
        sparse_vec = {str(int(c)): round(float(v), 5) for c, v in zip(coo.col, coo.data)}

        scores = sim_matrix[idx].copy()
        scores[idx] = -1.0
        top_neighbors = np.argsort(scores)[::-1][:8]
        similar = [
            {
                "id": str(df.iloc[n_idx]["dish_id"]),
                "score": round(float(scores[n_idx]), 4),
            }
            for n_idx in top_neighbors
        ]

        dishes_payload.append(
            {
                "id": str(row["dish_id"]),
                "name": str(row["name"]),
                "region": str(row["region"]),
                "state": str(row["state"]),
                "course": str(row["course"]),
                "diet": str(row["diet"]),
                "flavor": str(row["flavor_profile"]),
                "spice": int(row["spice_level"]),
                "prep_min": int(row["prep_time_min"]),
                "cook_min": int(row["cook_time_min"]),
                "total_min": int(row["total_time_min"]),
                "calories": int(row["calories_kcal"]),
                "protein": int(row["protein_g"]),
                "carbs": int(row["carbs_g"]),
                "fat": int(row["fat_g"]),
                "method": str(row["cooking_method"]),
                "allergens": row["allergen_list"],
                "popularity": float(row["popularity_score"]),
                "ingredients": row["ingredient_list"],
                "description": str(row["description"]),
                "cluster_id": int(row["cluster_id"]),
                "cluster_label": str(row["cluster_label"]),
                "pca_x": float(row["pca_x"]),
                "pca_y": float(row["pca_y"]),
                "tfidf": sparse_vec,
                "similar": similar,
            }
        )

    vocab = {str(term): int(idx) for term, idx in recommender.vectorizer.vocabulary_.items()}
    idf = [round(float(val), 5) for val in recommender.vectorizer.idf_]

    regional_summary = compute_regional_summary(df).to_dict(orient="records")
    all_ingredients = [ing for items in df["ingredient_list"] for ing in items]
    top_ingredients = [
        {"ingredient": name, "count": int(cnt)}
        for name, cnt in Counter(all_ingredients).most_common(20)
    ]

    bundle = {
        "metadata": {
            "total_dishes": int(len(df)),
            "total_states": int(df["state"].nunique()),
            "regions": sorted(df["region"].unique().tolist()),
            "courses": sorted(df["course"].unique().tolist()),
            "diets": sorted(df["diet"].unique().tolist()),
            "flavors": sorted(df["flavor_profile"].unique().tolist()),
            "allergens": sorted({a for items in df["allergen_list"] for a in items}),
            "vocab_size": len(vocab),
        },
        "tfidf": {
            "vocab": vocab,
            "idf": idf,
        },
        "analytics": {
            "regional_summary": regional_summary,
            "top_ingredients": top_ingredients,
            "cluster_profiles": clustering.cluster_profiles.to_dict(orient="records"),
            "silhouette_curve": [
                {"k": int(k), "score": float(s)} for k, s in clustering.k_scores.items()
            ],
            "best_k": int(clustering.best_k),
            "best_silhouette": float(clustering.best_silhouette),
            "evaluation_by_k": evaluation.metrics_by_k.to_dict(orient="records"),
            "evaluation_summary": evaluation.overall_summary,
        },
        "dishes": dishes_payload,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return output_path
