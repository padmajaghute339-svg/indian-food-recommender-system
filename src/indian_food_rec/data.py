"""Dataset loading, validation, and culinary feature extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
import pandas as pd

from indian_food_rec.catalog import COLUMNS, build_dataset

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "indian_food.csv"

REQUIRED_DIETS = {"vegetarian", "non-vegetarian", "vegan", "eggetarian"}
REQUIRED_REGIONS = {"North", "South", "East", "West", "North East", "Central"}


def parse_csv_tokens(value: str | float | None) -> list[str]:
    """Split comma-separated string values into normalized lowercase tokens."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    return [tok.strip().lower() for tok in str(value).split(",") if tok.strip()]


def load_and_validate_dishes(data_path: Path | str | None = None) -> pd.DataFrame:
    """Load the Indian food dataset, validate schema, and enrich dietary flags."""
    path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    if not path.exists():
        df = build_dataset(path)
    else:
        df = pd.read_csv(path)

    missing = [col for col in COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    df = df.copy()
    df["name"] = df["name"].astype(str).str.strip()
    df["region"] = df["region"].astype(str).str.strip()
    df["state"] = df["state"].astype(str).str.strip()
    df["course"] = df["course"].astype(str).str.strip().str.lower()
    df["diet"] = df["diet"].astype(str).str.strip().str.lower()
    df["flavor_profile"] = df["flavor_profile"].astype(str).str.strip().str.lower()
    df["cooking_method"] = df["cooking_method"].astype(str).str.strip().str.lower()
    df["allergens"] = df["allergens"].fillna("none").astype(str).str.strip().str.lower()
    df["ingredients"] = df["ingredients"].fillna("").astype(str).str.strip()
    df["description"] = df["description"].fillna("").astype(str).str.strip()

    numeric_cols = [
        "spice_level",
        "prep_time_min",
        "cook_time_min",
        "total_time_min",
        "calories_kcal",
        "protein_g",
        "carbs_g",
        "fat_g",
        "popularity_score",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if not df["spice_level"].between(1, 5).all():
        raise ValueError("spice_level values must be between 1 and 5.")

    # Derived structured features
    df["ingredient_list"] = df["ingredients"].apply(parse_csv_tokens)
    df["ingredient_count"] = df["ingredient_list"].apply(len)
    df["allergen_list"] = df["allergens"].apply(
        lambda val: [tok for tok in parse_csv_tokens(val) if tok != "none"]
    )
    df["is_vegan"] = df["diet"] == "vegan"
    df["is_vegetarian"] = df["diet"].isin(["vegetarian", "vegan"])
    df["is_dairy_free"] = ~df["allergen_list"].apply(lambda items: "dairy" in items)
    df["is_nut_free"] = ~df["allergen_list"].apply(lambda items: "nuts" in items)
    df["is_gluten_free"] = ~df["allergen_list"].apply(lambda items: "gluten" in items)
    df["is_seafood_free"] = ~df["allergen_list"].apply(lambda items: "seafood" in items)

    return df.reset_index(drop=True)


def filter_dishes(
    df: pd.DataFrame,
    *,
    diet: str | None = None,
    regions: Iterable[str] | None = None,
    courses: Iterable[str] | None = None,
    flavors: Iterable[str] | None = None,
    max_spice: int | None = None,
    min_spice: int | None = None,
    max_total_time: int | None = None,
    exclude_allergens: Iterable[str] | None = None,
    exclude_ingredients: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Filter dishes based on dietary, regional, allergen, spice, and time constraints."""
    mask = pd.Series(True, index=df.index)

    if diet and diet.lower() != "all":
        target_diet = diet.lower().strip()
        if target_diet == "vegan":
            mask &= df["is_vegan"]
        elif target_diet == "vegetarian":
            mask &= df["is_vegetarian"]
        elif target_diet == "eggetarian":
            mask &= df["diet"].isin(["vegetarian", "vegan", "eggetarian"])
        elif target_diet == "non-vegetarian":
            mask &= df["diet"] == "non-vegetarian"

    if regions:
        region_set = {r.strip() for r in regions if r and r.lower() != "all"}
        if region_set:
            mask &= df["region"].isin(region_set)

    if courses:
        course_set = {c.strip().lower() for c in courses if c and c.lower() != "all"}
        if course_set:
            mask &= df["course"].isin(course_set)

    if flavors:
        flavor_set = {f.strip().lower() for f in flavors if f and f.lower() != "all"}
        if flavor_set:
            mask &= df["flavor_profile"].isin(flavor_set)

    if min_spice is not None:
        mask &= df["spice_level"] >= int(min_spice)
    if max_spice is not None:
        mask &= df["spice_level"] <= int(max_spice)
    if max_total_time is not None:
        mask &= df["total_time_min"] <= int(max_total_time)

    if exclude_allergens:
        blocked_allergens = {a.strip().lower() for a in exclude_allergens if a.strip()}
        if blocked_allergens:
            mask &= ~df["allergen_list"].apply(lambda items: bool(set(items) & blocked_allergens))

    if exclude_ingredients:
        blocked_ing = [i.strip().lower() for i in exclude_ingredients if i.strip()]
        if blocked_ing:
            mask &= ~df["ingredients"].str.lower().apply(
                lambda txt: any(b in txt for b in blocked_ing)
            )

    return df.loc[mask].copy()


def compute_regional_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute regional culinary diversity, diet share, spice, and nutrition metrics."""
    summary = (
        df.groupby("region", as_index=False)
        .agg(
            dish_count=("dish_id", "count"),
            states_covered=("state", "nunique"),
            avg_spice_level=("spice_level", "mean"),
            avg_calories=("calories_kcal", "mean"),
            avg_total_time_min=("total_time_min", "mean"),
            vegetarian_share=("is_vegetarian", "mean"),
            vegan_share=("is_vegan", "mean"),
            avg_popularity=("popularity_score", "mean"),
        )
        .sort_values("dish_count", ascending=False)
    )
    summary["vegetarian_pct"] = (summary["vegetarian_share"] * 100).round(1)
    summary["vegan_pct"] = (summary["vegan_share"] * 100).round(1)
    return summary.round(2).reset_index(drop=True)
