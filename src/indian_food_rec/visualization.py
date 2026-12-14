"""Publication-grade data visualizations for Indian culinary patterns and recommender analytics."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from indian_food_rec.clustering import ClusteringSummary
from indian_food_rec.evaluation import EvaluationReport

sns.set_theme(style="whitegrid", context="notebook")

PALETTE_REGIONS = {
    "North": "#E05A47",
    "South": "#0F766E",
    "West": "#D97706",
    "East": "#2563EB",
    "North East": "#7C3AED",
    "Central": "#059669",
}


def generate_all_figures(
    df: pd.DataFrame,
    clustering: ClusteringSummary,
    evaluation: EvaluationReport,
    output_dir: Path,
) -> list[Path]:
    """Create 6 high-resolution (300 DPI) analytical figures and return saved paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1. Regional Distribution & Dietary Breakdown
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    region_order = df["region"].value_counts().index.tolist()
    diet_ct = pd.crosstab(df["region"], df["diet"]).reindex(region_order)
    diet_colors = {
        "vegetarian": "#16A34A",
        "vegan": "#0EA5E9",
        "non-vegetarian": "#DC2626",
        "eggetarian": "#F59E0B",
    }
    cols = [c for c in ["vegetarian", "vegan", "eggetarian", "non-vegetarian"] if c in diet_ct.columns]
    diet_ct[cols].plot(
        kind="bar",
        stacked=True,
        ax=axes[0],
        color=[diet_colors[c] for c in cols],
        edgecolor="white",
        linewidth=0.7,
    )
    axes[0].set_title("Dish Count & Dietary Mix by Indian Region", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Region")
    axes[0].set_ylabel("Number of Dishes")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(title="Diet", frameon=True)

    course_counts = df["course"].value_counts()
    sns.barplot(
        x=course_counts.values,
        y=course_counts.index.str.title(),
        hue=course_counts.index.str.title(),
        palette="viridis",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Catalog Coverage Across Meal Courses", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Number of Dishes")
    axes[1].set_ylabel("Course")
    for i, val in enumerate(course_counts.values):
        axes[1].text(val + 0.5, i, str(val), va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    p1 = output_dir / "01_regional_diet_distribution.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Flavor Profile & Average Spice Intensity Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    flavor_ct = pd.crosstab(df["region"], df["flavor_profile"]).reindex(region_order)
    sns.heatmap(
        flavor_ct,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        linewidths=0.6,
        ax=axes[0],
        cbar_kws={"label": "Dish Count"},
    )
    axes[0].set_title("Regional Flavor Profile Matrix", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Flavor Profile")
    axes[0].set_ylabel("Region")

    spice_pivot = (
        df.pivot_table(index="region", columns="course", values="spice_level", aggfunc="mean")
        .reindex(region_order)
    )
    sns.heatmap(
        spice_pivot,
        annot=True,
        fmt=".1f",
        cmap="OrRd",
        vmin=1,
        vmax=5,
        linewidths=0.6,
        ax=axes[1],
        cbar_kws={"label": "Mean Spice (1–5)"},
    )
    axes[1].set_title("Mean Spice Intensity (1–5) by Region & Course", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Course")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    p2 = output_dir / "02_flavor_spice_heatmap.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Top Signature Ingredients & Regional Spice Usage
    all_ingredients = [ing for items in df["ingredient_list"] for ing in items]
    top_ing = Counter(all_ingredients).most_common(18)
    ing_names, ing_counts = zip(*top_ing)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    y_pos = np.arange(len(ing_names))
    axes[0].barh(y_pos, ing_counts, color="#D97706", edgecolor="white")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([n.title() for n in ing_names])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Dish Occurrences")
    axes[0].set_title("Top 18 Core Ingredients Across Catalog", fontsize=12, fontweight="bold")
    for i, v in enumerate(ing_counts):
        axes[0].text(v + 0.6, i, str(v), va="center", fontsize=8.5)

    signature_items = ["ghee", "coconut", "mustard oil", "curry leaves", "yogurt", "tamarind", "saffron", "bamboo shoot"]
    reg_share = {}
    for reg in region_order:
        sub = df[df["region"] == reg]
        reg_share[reg] = [
            round(100.0 * sub["ingredient_list"].apply(lambda lst: item in lst).mean(), 1)
            for item in signature_items
        ]
    sig_df = pd.DataFrame(reg_share, index=[s.title() for s in signature_items]).T
    sns.heatmap(
        sig_df,
        annot=True,
        fmt=".1f",
        cmap="BuGn",
        linewidths=0.6,
        ax=axes[1],
        cbar_kws={"label": "% of Regional Dishes"},
    )
    axes[1].set_title("Signature Ingredient Prevalence by Region (%)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Signature Ingredient")
    axes[1].set_ylabel("Region")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    p3 = output_dir / "03_top_ingredients_analysis.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Nutrition & Cooking Time Patterns
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.scatterplot(
        data=df,
        x="calories_kcal",
        y="protein_g",
        hue="diet",
        palette=diet_colors,
        alpha=0.82,
        s=65,
        ax=axes[0],
    )
    axes[0].set_title("Nutritional Profile: Calories vs. Protein by Diet", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Calories (kcal)")
    axes[0].set_ylabel("Protein (g)")
    axes[0].legend(title="Diet", frameon=True)

    method_time = (
        df.groupby("cooking_method", as_index=False)["total_time_min"]
        .median()
        .sort_values("total_time_min", ascending=False)
    )
    sns.barplot(
        data=method_time,
        x="total_time_min",
        y="cooking_method",
        hue="cooking_method",
        palette="magma",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Median Total Prep + Cook Time by Cooking Method", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Median Time (minutes)")
    axes[1].set_ylabel("Cooking Method")

    plt.tight_layout()
    p4 = output_dir / "04_nutrition_and_prep_time.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Culinary Clustering (PCA + Silhouette Curve)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    clustered = clustering.clustered_df
    sns.scatterplot(
        data=clustered,
        x="pca_x",
        y="pca_y",
        hue="cluster_label",
        palette="tab10",
        s=70,
        alpha=0.88,
        ax=axes[0],
    )
    axes[0].set_title(
        f"2D PCA Projection of K-Means Culinary Clusters (k={clustering.best_k})",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_xlabel("Principal Component 1")
    axes[0].set_ylabel("Principal Component 2")
    axes[0].legend(title="Discovered Cluster", fontsize=7.5, title_fontsize=8.5, loc="best")

    ks = list(clustering.k_scores.keys())
    scores = list(clustering.k_scores.values())
    axes[1].plot(ks, scores, marker="o", linewidth=2.3, color="#0F766E")
    axes[1].scatter([clustering.best_k], [clustering.best_silhouette], color="#DC2626", s=110, zorder=5)
    axes[1].annotate(
        f"Optimal k={clustering.best_k}\n({clustering.best_silhouette:.3f})",
        xy=(clustering.best_k, clustering.best_silhouette),
        xytext=(clustering.best_k + 0.25, clustering.best_silhouette - 0.004),
        fontsize=9,
        fontweight="bold",
        color="#DC2626",
    )
    axes[1].set_title("K-Means Silhouette Score Across k", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(ks)

    plt.tight_layout()
    p5 = output_dir / "05_culinary_clusters_pca.png"
    fig.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    # 6. Offline Recommender Evaluation Curves
    m_df = evaluation.metrics_by_k
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    axes[0].plot(m_df["k"], m_df["diet_consistency_at_k"], marker="o", linewidth=2.2, label="Diet Consistency@K")
    axes[0].plot(m_df["k"], m_df["course_precision_at_k"], marker="s", linewidth=2.2, label="Course Precision@K")
    axes[0].plot(m_df["k"], m_df["flavor_precision_at_k"], marker="^", linewidth=2.2, label="Flavor Precision@K")
    axes[0].plot(m_df["k"], m_df["region_precision_at_k"], marker="D", linewidth=2.2, label="Region Precision@K")
    axes[0].set_title("Recommendation Relevance Consistency Across K", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Top-K Cutoff")
    axes[0].set_ylabel("Alignment Score (0–1)")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xticks(m_df["k"])
    axes[0].legend(frameon=True)

    ax2 = axes[1].twinx()
    l1 = axes[1].plot(
        m_df["k"],
        m_df["catalog_coverage_pct"],
        marker="o",
        linewidth=2.3,
        color="#2563EB",
        label="Catalog Coverage (%)",
    )
    l2 = ax2.plot(
        m_df["k"],
        m_df["intra_list_diversity"],
        marker="s",
        linewidth=2.3,
        color="#D97706",
        label="Intra-List Diversity",
    )
    axes[1].set_title("Catalog Coverage & Recommendation Diversity", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Top-K Cutoff")
    axes[1].set_ylabel("Catalog Coverage (%)", color="#2563EB")
    ax2.set_ylabel("Intra-List Diversity (1 - Sim)", color="#D97706")
    axes[1].set_xticks(m_df["k"])
    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    axes[1].legend(lines, labels, loc="lower right", frameon=True)

    plt.tight_layout()
    p6 = output_dir / "06_recommender_evaluation.png"
    fig.savefig(p6, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p6)

    return saved_paths
