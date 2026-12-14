"""Hybrid content-based and preference-driven Indian food recommendation engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from indian_food_rec.data import filter_dishes, parse_csv_tokens

NUMERICAL_FEATURES = [
    "spice_level",
    "total_time_min",
    "calories_kcal",
    "protein_g",
    "popularity_score",
]


@dataclass
class RecommendationResult:
    """Structured recommendation entry with similarity and culinary explanation."""

    dish_id: str
    name: str
    region: str
    state: str
    course: str
    diet: str
    flavor_profile: str
    spice_level: int
    total_time_min: int
    calories_kcal: int
    protein_g: int
    cooking_method: str
    allergens: str
    popularity_score: float
    ingredients: str
    description: str
    similarity_score: float
    match_pct: int
    shared_ingredients: list[str]
    reasons: list[str]


class IndianFoodRecommender:
    """Hybrid TF-IDF + numerical feature cosine-similarity recommender for Indian cuisine."""

    def __init__(
        self,
        text_weight: float = 0.78,
        numeric_weight: float = 0.22,
        max_features: int = 1200,
    ) -> None:
        if not np.isclose(text_weight + numeric_weight, 1.0):
            raise ValueError("text_weight + numeric_weight must equal 1.0")
        self.text_weight = float(text_weight)
        self.numeric_weight = float(numeric_weight)
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_features,
            stop_words="english",
            sublinear_tf=True,
        )
        self.scaler = StandardScaler()
        self.df: pd.DataFrame | None = None
        self.tfidf_matrix = None
        self.numeric_matrix: np.ndarray | None = None
        self.text_similarity_matrix: np.ndarray | None = None
        self.hybrid_similarity_matrix: np.ndarray | None = None
        self._name_to_idx: dict[str, int] = {}

    @staticmethod
    def _build_weighted_document(row: pd.Series) -> str:
        """Construct a weighted culinary text representation for TF-IDF indexing."""
        ingredients_clean = str(row["ingredients"]).replace(",", " ")
        flavor = str(row["flavor_profile"])
        region = str(row["region"])
        state = str(row["state"])
        course = str(row["course"])
        method = str(row["cooking_method"])
        diet = str(row["diet"])
        desc = str(row["description"])
        # Repeat core culinary facets to reflect higher semantic salience
        return (
            f"{ingredients_clean} {ingredients_clean} "
            f"{flavor} {flavor} {course} {course} "
            f"{region} {state} {method} {diet} {desc}"
        ).lower()

    def fit(self, df: pd.DataFrame) -> "IndianFoodRecommender":
        """Fit TF-IDF and numerical scalers and precompute pairwise similarity matrices."""
        self.df = df.reset_index(drop=True).copy()
        corpus = self.df.apply(self._build_weighted_document, axis=1)
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

        num_values = self.df[NUMERICAL_FEATURES].to_numpy(dtype=float)
        self.numeric_matrix = self.scaler.fit_transform(num_values)

        self.text_similarity_matrix = cosine_similarity(self.tfidf_matrix)
        num_sim = cosine_similarity(self.numeric_matrix)
        # Map numeric cosine similarity [-1, 1] -> [0, 1] for stable combination
        num_sim_norm = np.clip((num_sim + 1.0) / 2.0, 0.0, 1.0)

        self.hybrid_similarity_matrix = (
            self.text_weight * self.text_similarity_matrix
            + self.numeric_weight * num_sim_norm
        )
        self._name_to_idx = {
            name.lower(): idx for idx, name in enumerate(self.df["name"].tolist())
        }
        return self

    def _ensure_fitted(self) -> None:
        if self.df is None or self.hybrid_similarity_matrix is None:
            raise RuntimeError("Recommender must be fitted before querying.")

    def get_dish_names(self) -> list[str]:
        """Return sorted list of dish names in the catalog."""
        self._ensure_fitted()
        assert self.df is not None
        return sorted(self.df["name"].tolist())

    def _format_results(
        self,
        candidate_indices: list[int],
        scores: np.ndarray,
        query_ingredients: set[str],
        reference_row: pd.Series | None = None,
        preferred_region: str | None = None,
        preferred_course: str | None = None,
        preferred_flavor: str | None = None,
    ) -> list[RecommendationResult]:
        assert self.df is not None
        results: list[RecommendationResult] = []
        for idx in candidate_indices:
            row = self.df.iloc[idx]
            dish_ing = set(row["ingredient_list"])
            shared = sorted(dish_ing & query_ingredients)
            reasons: list[str] = []
            if shared:
                reasons.append(f"Shared ingredients: {', '.join(shared[:4])}")
            if reference_row is not None:
                if row["region"] == reference_row["region"]:
                    reasons.append(f"Same culinary region ({row['region']})")
                if row["flavor_profile"] == reference_row["flavor_profile"]:
                    reasons.append(f"Matching {row['flavor_profile']} flavor")
                if row["course"] == reference_row["course"]:
                    reasons.append(f"Same course ({row['course']})")
            else:
                if preferred_region and preferred_region != "All" and row["region"] == preferred_region:
                    reasons.append(f"Matches {row['region']} India cuisine")
                if preferred_flavor and preferred_flavor != "All" and row["flavor_profile"] == preferred_flavor.lower():
                    reasons.append(f"Matches {row['flavor_profile']} flavor profile")
                if preferred_course and preferred_course != "All" and row["course"] == preferred_course.lower():
                    reasons.append(f"Fits {row['course']} course")
            if not reasons:
                reasons.append(
                    f"{row['cooking_method'].title()} {row['state']} specialty ({row['diet']})"
                )

            sim = float(np.clip(scores[idx], 0.0, 1.0))
            results.append(
                RecommendationResult(
                    dish_id=str(row["dish_id"]),
                    name=str(row["name"]),
                    region=str(row["region"]),
                    state=str(row["state"]),
                    course=str(row["course"]),
                    diet=str(row["diet"]),
                    flavor_profile=str(row["flavor_profile"]),
                    spice_level=int(row["spice_level"]),
                    total_time_min=int(row["total_time_min"]),
                    calories_kcal=int(row["calories_kcal"]),
                    protein_g=int(row["protein_g"]),
                    cooking_method=str(row["cooking_method"]),
                    allergens=str(row["allergens"]),
                    popularity_score=float(row["popularity_score"]),
                    ingredients=str(row["ingredients"]),
                    description=str(row["description"]),
                    similarity_score=round(sim, 4),
                    match_pct=int(round(sim * 100)),
                    shared_ingredients=shared,
                    reasons=reasons,
                )
            )
        return results

    def recommend_similar(
        self,
        dish_name: str,
        top_k: int = 6,
        *,
        diet: str | None = None,
        exclude_allergens: Iterable[str] | None = None,
        same_region_only: bool = False,
        same_course_only: bool = False,
    ) -> list[RecommendationResult]:
        """Recommend dishes most similar to a chosen reference dish."""
        self._ensure_fitted()
        assert self.df is not None and self.hybrid_similarity_matrix is not None

        key = dish_name.strip().lower()
        if key not in self._name_to_idx:
            raise ValueError(f"Unknown dish name: '{dish_name}'")

        ref_idx = self._name_to_idx[key]
        ref_row = self.df.iloc[ref_idx]
        scores = self.hybrid_similarity_matrix[ref_idx].copy()

        filtered = filter_dishes(
            self.df,
            diet=diet,
            regions=[ref_row["region"]] if same_region_only else None,
            courses=[ref_row["course"]] if same_course_only else None,
            exclude_allergens=exclude_allergens,
        )
        candidate_indices = [idx for idx in filtered.index.tolist() if idx != ref_idx]
        ranked = sorted(candidate_indices, key=lambda i: scores[i], reverse=True)[:top_k]

        return self._format_results(
            ranked,
            scores=scores,
            query_ingredients=set(ref_row["ingredient_list"]),
            reference_row=ref_row,
        )

    def recommend_by_preferences(
        self,
        *,
        ingredients_query: str = "",
        diet: str = "all",
        regions: Iterable[str] | None = None,
        courses: Iterable[str] | None = None,
        flavors: Iterable[str] | None = None,
        target_spice: int = 3,
        max_spice: int | None = None,
        max_total_time: int | None = None,
        exclude_allergens: Iterable[str] | None = None,
        exclude_ingredients: Iterable[str] | None = None,
        top_k: int = 8,
    ) -> list[RecommendationResult]:
        """Recommend personalized dishes matching user ingredients, region, diet, and taste."""
        self._ensure_fitted()
        assert self.df is not None and self.tfidf_matrix is not None and self.numeric_matrix is not None

        filtered = filter_dishes(
            self.df,
            diet=diet,
            regions=regions,
            courses=courses,
            flavors=flavors,
            max_spice=max_spice,
            max_total_time=max_total_time,
            exclude_allergens=exclude_allergens,
            exclude_ingredients=exclude_ingredients,
        )
        if filtered.empty:
            return []

        region_tokens = " ".join(r for r in (regions or []) if r and r.lower() != "all")
        course_tokens = " ".join(c for c in (courses or []) if c and c.lower() != "all")
        flavor_tokens = " ".join(f for f in (flavors or []) if f and f.lower() != "all")
        ing_tokens = " ".join(parse_csv_tokens(ingredients_query))
        diet_token = "" if diet.lower() == "all" else diet.lower()

        query_text = (
            f"{ing_tokens} {ing_tokens} {flavor_tokens} {flavor_tokens} "
            f"{course_tokens} {region_tokens} {diet_token}"
        ).strip()

        if query_text:
            q_vec = self.vectorizer.transform([query_text])
            text_sim = cosine_similarity(q_vec, self.tfidf_matrix).ravel()
        else:
            # Neutral baseline when user relies solely on numeric/diet filters
            text_sim = np.full(len(self.df), 0.5, dtype=float)

        # Target spice proximity score in [0, 1]
        spice_diff = np.abs(self.df["spice_level"].to_numpy(dtype=float) - float(target_spice))
        spice_sim = np.clip(1.0 - (spice_diff / 4.0), 0.0, 1.0)

        # Normalized popularity signal in [0, 1]
        pop = self.df["popularity_score"].to_numpy(dtype=float)
        pop_norm = np.clip((pop - 3.5) / 1.5, 0.0, 1.0)

        if query_text:
            combined = 0.65 * text_sim + 0.22 * spice_sim + 0.13 * pop_norm
        else:
            combined = 0.60 * spice_sim + 0.40 * pop_norm

        candidate_indices = filtered.index.tolist()
        ranked = sorted(candidate_indices, key=lambda i: combined[i], reverse=True)[:top_k]

        pref_region = next(iter(regions), None) if regions else None
        pref_course = next(iter(courses), None) if courses else None
        pref_flavor = next(iter(flavors), None) if flavors else None

        return self._format_results(
            ranked,
            scores=combined,
            query_ingredients=set(parse_csv_tokens(ingredients_query)),
            preferred_region=pref_region,
            preferred_course=pref_course,
            preferred_flavor=pref_flavor,
        )
