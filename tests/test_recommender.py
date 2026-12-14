"""Unit and integration tests for the Indian Food Recommender System."""

from __future__ import annotations

import unittest

from indian_food_rec.clustering import analyze_culinary_clusters
from indian_food_rec.data import compute_regional_summary, filter_dishes, load_and_validate_dishes
from indian_food_rec.evaluation import evaluate_recommender
from indian_food_rec.recommender import IndianFoodRecommender


class TestIndianFoodRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_and_validate_dishes()
        cls.rec = IndianFoodRecommender().fit(cls.df)

    def test_dataset_coverage_and_schema(self) -> None:
        self.assertGreaterEqual(len(self.df), 120)
        self.assertEqual(self.df["dish_id"].nunique(), len(self.df))
        self.assertEqual(self.df["name"].nunique(), len(self.df))
        self.assertGreaterEqual(self.df["region"].nunique(), 6)
        self.assertGreaterEqual(self.df["state"].nunique(), 18)
        self.assertTrue(self.df["spice_level"].between(1, 5).all())

    def test_dietary_and_allergen_filtering(self) -> None:
        vegan_df = filter_dishes(self.df, diet="vegan")
        self.assertGreater(len(vegan_df), 20)
        self.assertTrue((vegan_df["diet"] == "vegan").all())

        nut_dairy_free = filter_dishes(self.df, exclude_allergens=["dairy", "nuts"])
        self.assertTrue(nut_dairy_free["is_dairy_free"].all())
        self.assertTrue(nut_dairy_free["is_nut_free"].all())

    def test_similar_dish_recommendations(self) -> None:
        recs = self.rec.recommend_similar("Butter Chicken", top_k=5)
        self.assertEqual(len(recs), 5)
        names = [r.name for r in recs]
        self.assertNotIn("Butter Chicken", names)
        self.assertTrue(all(0.0 <= r.similarity_score <= 1.0 for r in recs))
        # Expect Paneer Butter Masala or Chicken Tikka Masala among top neighbors
        self.assertTrue(
            any(n in names for n in ("Chicken Tikka Masala", "Paneer Butter Masala")),
            f"Expected similar rich tomato-cream curry in {names}",
        )

    def test_similar_respects_vegetarian_filter(self) -> None:
        recs = self.rec.recommend_similar("Butter Chicken", top_k=5, diet="vegetarian")
        self.assertEqual(len(recs), 5)
        self.assertTrue(all(r.diet in ("vegetarian", "vegan") for r in recs))

    def test_preference_recommendations_with_ingredients(self) -> None:
        recs = self.rec.recommend_by_preferences(
            ingredients_query="coconut, curry leaves, fish",
            regions=["South", "West"],
            diet="non-vegetarian",
            target_spice=3,
            top_k=5,
        )
        self.assertGreaterEqual(len(recs), 3)
        self.assertTrue(all(r.region in ("South", "West") for r in recs))
        self.assertTrue(all(r.diet == "non-vegetarian" for r in recs))
        self.assertTrue(any("coconut" in r.ingredients for r in recs))

    def test_clustering_and_evaluation(self) -> None:
        clustering = analyze_culinary_clusters(self.rec)
        self.assertGreaterEqual(clustering.best_k, 4)
        self.assertGreater(clustering.best_silhouette, 0.0)
        self.assertEqual(len(clustering.clustered_df), len(self.df))

        evaluation = evaluate_recommender(self.rec, k_values=(3, 5))
        self.assertEqual(evaluation.catalog_size, len(self.df))
        self.assertGreater(evaluation.overall_summary["diet_consistency_at_5"], 0.65)
        self.assertGreater(evaluation.overall_summary["coverage_at_5_pct"], 50.0)

    def test_regional_summary(self) -> None:
        summary = compute_regional_summary(self.df)
        self.assertEqual(set(summary["region"]), set(self.df["region"].unique()))
        self.assertEqual(int(summary["dish_count"].sum()), len(self.df))


if __name__ == "__main__":
    unittest.main()
