"""Command-line interface for building artifacts, evaluating, and querying recommendations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from indian_food_rec.catalog import build_dataset
from indian_food_rec.clustering import analyze_culinary_clusters
from indian_food_rec.data import compute_regional_summary, load_and_validate_dishes
from indian_food_rec.evaluation import evaluate_recommender
from indian_food_rec.export_web import export_web_bundle
from indian_food_rec.recommender import IndianFoodRecommender
from indian_food_rec.visualization import generate_all_figures

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_full_pipeline() -> dict:
    """Build dataset, fit recommender, cluster, evaluate, generate figures, and export web JSON."""
    data_path = PROJECT_ROOT / "data" / "indian_food.csv"
    build_dataset(data_path)
    df = load_and_validate_dishes(data_path)

    rec = IndianFoodRecommender().fit(df)
    clustering = analyze_culinary_clusters(rec)
    evaluation = evaluate_recommender(rec)

    figures = generate_all_figures(
        df=df,
        clustering=clustering,
        evaluation=evaluation,
        output_dir=PROJECT_ROOT / "reports" / "figures",
    )

    bundle_path = export_web_bundle(
        recommender=rec,
        clustering=clustering,
        evaluation=evaluation,
        output_path=PROJECT_ROOT / "docs" / "data" / "recommender_bundle.json",
    )

    regional_df = compute_regional_summary(df)
    summary_payload = {
        "total_dishes": len(df),
        "states_covered": int(df["state"].nunique()),
        "regional_summary": regional_df.to_dict(orient="records"),
        "best_k": clustering.best_k,
        "best_silhouette": clustering.best_silhouette,
        "evaluation_summary": evaluation.overall_summary,
        "figures": [str(p.relative_to(PROJECT_ROOT)) for p in figures],
        "web_bundle": str(bundle_path.relative_to(PROJECT_ROOT)),
    }

    summary_path = PROJECT_ROOT / "reports" / "analytics_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Indian Food Recommender System CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("build-all", help="Generate dataset, figures, evaluation report, and web bundle")
    sub.add_parser("verify-bundle", help="Verify web recommender bundle exists and is valid JSON")

    sim_p = sub.add_parser("similar", help="Find dishes similar to a given dish")
    sim_p.add_argument("dish", help="Dish name")
    sim_p.add_argument("--top-k", type=int, default=5)
    sim_p.add_argument("--diet", default="all")

    pref_p = sub.add_parser("recommend", help="Recommend dishes by ingredients and preferences")
    pref_p.add_argument("--ingredients", default="")
    pref_p.add_argument("--diet", default="all")
    pref_p.add_argument("--region", default="All")
    pref_p.add_argument("--spice", type=int, default=3)
    pref_p.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()

    if args.command == "build-all":
        summary = run_full_pipeline()
        print(json.dumps(summary, indent=2))
    elif args.command == "verify-bundle":
        bundle_path = PROJECT_ROOT / "docs" / "data" / "recommender_bundle.json"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Missing web bundle: {bundle_path}")
        payload = json.loads(bundle_path.read_text(encoding="utf-8"))
        assert payload["metadata"]["total_dishes"] >= 100
        assert len(payload["dishes"]) == payload["metadata"]["total_dishes"]
        print(f"Verified web bundle with {len(payload['dishes'])} dishes.")
    elif args.command == "similar":
        df = load_and_validate_dishes()
        rec = IndianFoodRecommender().fit(df)
        recs = rec.recommend_similar(args.dish, top_k=args.top_k, diet=args.diet)
        for item in recs:
            print(f"- {item.name} ({item.region} | {item.diet} | {item.match_pct}% match) -> {'; '.join(item.reasons)}")
    elif args.command == "recommend":
        df = load_and_validate_dishes()
        rec = IndianFoodRecommender().fit(df)
        regions = None if args.region == "All" else [args.region]
        recs = rec.recommend_by_preferences(
            ingredients_query=args.ingredients,
            diet=args.diet,
            regions=regions,
            target_spice=args.spice,
            top_k=args.top_k,
        )
        for item in recs:
            print(f"- {item.name} ({item.region} | {item.diet} | {item.match_pct}% match) -> {'; '.join(item.reasons)}")


if __name__ == "__main__":
    main()
