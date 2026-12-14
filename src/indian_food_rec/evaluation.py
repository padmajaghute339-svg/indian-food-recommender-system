"""Quantitative offline evaluation of the Indian food recommendation engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from indian_food_rec.recommender import IndianFoodRecommender


@dataclass
class EvaluationReport:
    """Offline quality metrics evaluated across all dishes at multiple K cutoffs."""

    catalog_size: int
    metrics_by_k: pd.DataFrame
    overall_summary: dict[str, float]


def evaluate_recommender(
    recommender: IndianFoodRecommender,
    k_values: tuple[int, ...] = (3, 5, 8, 10),
) -> EvaluationReport:
    """Evaluate recommendation consistency, diversity, and coverage across top-K cutoffs."""
    if recommender.df is None or recommender.hybrid_similarity_matrix is None:
        raise RuntimeError("Recommender must be fitted before evaluation.")

    df = recommender.df
    sim_matrix = recommender.hybrid_similarity_matrix
    n = len(df)
    rows = []

    for k in k_values:
        course_precisions = []
        region_precisions = []
        flavor_precisions = []
        diet_consistencies = []
        diversities = []
        mean_sims = []
        covered_items: set[int] = set()

        for idx in range(n):
            ref = df.iloc[idx]
            scores = sim_matrix[idx].copy()
            scores[idx] = -1.0  # exclude self
            top_indices = np.argsort(scores)[::-1][:k]
            covered_items.update(top_indices.tolist())

            recs = df.iloc[top_indices]
            course_precisions.append(float((recs["course"] == ref["course"]).mean()))
            region_precisions.append(float((recs["region"] == ref["region"]).mean()))
            flavor_precisions.append(float((recs["flavor_profile"] == ref["flavor_profile"]).mean()))
            if ref["is_vegetarian"]:
                diet_consistencies.append(float(recs["is_vegetarian"].mean()))
            else:
                diet_consistencies.append(float((recs["diet"] == ref["diet"]).mean()))

            mean_sims.append(float(scores[top_indices].mean()))

            if k > 1:
                sub_sim = sim_matrix[np.ix_(top_indices, top_indices)]
                triu_idx = np.triu_indices(k, k=1)
                intra_sim = float(sub_sim[triu_idx].mean())
                diversities.append(1.0 - intra_sim)
            else:
                diversities.append(0.0)

        rows.append(
            {
                "k": k,
                "course_precision_at_k": round(float(np.mean(course_precisions)), 4),
                "region_precision_at_k": round(float(np.mean(region_precisions)), 4),
                "flavor_precision_at_k": round(float(np.mean(flavor_precisions)), 4),
                "diet_consistency_at_k": round(float(np.mean(diet_consistencies)), 4),
                "intra_list_diversity": round(float(np.mean(diversities)), 4),
                "catalog_coverage_pct": round(100.0 * len(covered_items) / n, 2),
                "avg_top_k_similarity": round(float(np.mean(mean_sims)), 4),
            }
        )

    metrics_df = pd.DataFrame(rows)
    row_5 = metrics_df.loc[metrics_df["k"] == 5].iloc[0] if 5 in k_values else metrics_df.iloc[0]

    summary = {
        "catalog_size": float(n),
        "course_precision_at_5": float(row_5["course_precision_at_k"]),
        "region_precision_at_5": float(row_5["region_precision_at_k"]),
        "flavor_precision_at_5": float(row_5["flavor_precision_at_k"]),
        "diet_consistency_at_5": float(row_5["diet_consistency_at_k"]),
        "diversity_at_5": float(row_5["intra_list_diversity"]),
        "coverage_at_5_pct": float(row_5["catalog_coverage_pct"]),
    }

    return EvaluationReport(
        catalog_size=n,
        metrics_by_k=metrics_df,
        overall_summary=summary,
    )
