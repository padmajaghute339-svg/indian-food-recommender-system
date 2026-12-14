"""Interactive Streamlit studio for the Indian Food Recommender System."""

from __future__ import annotations

from collections import Counter

import pandas as pd
import streamlit as st

from indian_food_rec.clustering import analyze_culinary_clusters
from indian_food_rec.data import compute_regional_summary, load_and_validate_dishes
from indian_food_rec.evaluation import evaluate_recommender
from indian_food_rec.recommender import IndianFoodRecommender, RecommendationResult

st.set_page_config(
    page_title="RasoiAI — Indian food recommender system",
    page_icon=":material/restaurant:",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def get_dishes_df() -> pd.DataFrame:
    return load_and_validate_dishes()


@st.cache_resource(show_spinner=False)
def get_recommender() -> IndianFoodRecommender:
    df = get_dishes_df()
    return IndianFoodRecommender().fit(df)


@st.cache_data(show_spinner=False)
def get_analytics_artifacts():
    rec = get_recommender()
    df = get_dishes_df()
    clustering = analyze_culinary_clusters(rec)
    evaluation = evaluate_recommender(rec)
    regional_df = compute_regional_summary(df)
    return clustering, evaluation, regional_df


def render_recommendation_cards(results: list[RecommendationResult]) -> None:
    """Render recommendation cards in a clean two-column grid using native containers."""
    if not results:
        st.info(
            "No dishes matched every selected filter. Try broadening the cooking time, region, or allergen exclusions.",
            title="No matching dishes",
            icon=":material/filter_alt_off:",
        )
        return

    for start in range(0, len(results), 2):
        cols = st.columns(2, gap="medium")
        for col, item in zip(cols, results[start : start + 2]):
            with col:
                with st.container(border=True):
                    top_left, top_right = st.columns([3, 1], vertical_alignment="top")
                    with top_left:
                        st.markdown(f"### {item.name}")
                        st.caption(
                            f"{item.region} India · {item.state} · {item.course.title()} · {item.diet.title()}"
                        )
                    with top_right:
                        st.badge(f"{item.match_pct}% match", color="green")

                    st.write(item.description)

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Spice", f"{item.spice_level}/5")
                    m2.metric("Total time", f"{item.total_time_min} min")
                    m3.metric("Calories", f"{item.calories_kcal} kcal")

                    st.caption(f"Ingredients: {item.ingredients}")
                    if item.reasons:
                        st.success(" • ".join(item.reasons[:2]), icon=":material/auto_awesome:")


df = get_dishes_df()
recommender = get_recommender()
clustering, evaluation, regional_df = get_analytics_artifacts()

st.title("Indian food recommender system")
st.caption(
    "Personalized dish discovery powered by Pandas, NumPy, and Scikit-learn hybrid TF-IDF cosine similarity."
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Curated Indian dishes", len(df))
k2.metric("States & UTs", int(df["state"].nunique()))
k3.metric("Diet consistency @5", f"{evaluation.overall_summary['diet_consistency_at_5']:.1%}")
k4.metric("Catalog coverage @5", f"{evaluation.overall_summary['coverage_at_5_pct']:.1f}%")

view = st.segmented_control(
    "Workspace view",
    options=[
        "Personalized finder",
        "Similar dish finder",
        "Regional & ML analytics",
        "Dish catalog",
    ],
    default="Personalized finder",
    key="active_view",
    label_visibility="collapsed",
)

if view == "Personalized finder":
    left, right = st.columns([1, 2.2], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Taste & dietary profile")
            ingredients_query = st.text_input(
                "Ingredients or cravings",
                placeholder="e.g., paneer, butter, tomato or coconut, curry leaves",
                key="pref_ingredients",
            )
            diet_choice = st.segmented_control(
                "Dietary requirement",
                options=["All", "Vegetarian", "Vegan", "Eggetarian", "Non-Vegetarian"],
                default="All",
                key="pref_diet",
            )
            selected_regions = st.multiselect(
                "Regional cuisines",
                options=sorted(df["region"].unique().tolist()),
                default=[],
                placeholder="All regions",
                key="pref_regions",
            )
            c1, c2 = st.columns(2)
            with c1:
                selected_course = st.selectbox(
                    "Course",
                    options=["All"] + sorted(df["course"].unique().tolist()),
                    key="pref_course",
                )
            with c2:
                selected_flavor = st.selectbox(
                    "Flavor profile",
                    options=["All"] + sorted(df["flavor_profile"].unique().tolist()),
                    key="pref_flavor",
                )

            target_spice = st.slider(
                "Target spice level (1 mild – 5 fiery)",
                min_value=1,
                max_value=5,
                value=3,
                key="pref_spice",
            )
            max_time = st.slider(
                "Max total time (minutes)",
                min_value=15,
                max_value=600,
                value=600,
                step=15,
                key="pref_time",
            )
            allergen_options = sorted({a for items in df["allergen_list"] for a in items})
            excluded_allergens = st.pills(
                "Exclude allergens",
                options=allergen_options,
                selection_mode="multi",
                key="pref_allergens",
            )
            top_k = st.slider("Number of recommendations", 4, 12, 6, key="pref_topk")

    with right:
        recs = recommender.recommend_by_preferences(
            ingredients_query=ingredients_query,
            diet=(diet_choice or "All").lower(),
            regions=selected_regions or None,
            courses=None if selected_course == "All" else [selected_course],
            flavors=None if selected_flavor == "All" else [selected_flavor],
            target_spice=target_spice,
            max_total_time=None if max_time >= 600 else max_time,
            exclude_allergens=excluded_allergens,
            top_k=top_k,
        )
        st.subheader(f"Top {len(recs)} personalized recommendations")
        render_recommendation_cards(recs)

elif view == "Similar dish finder":
    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 1.3, 1], vertical_alignment="bottom")
        with c1:
            dish_names = recommender.get_dish_names()
            default_idx = dish_names.index("Butter Chicken") if "Butter Chicken" in dish_names else 0
            selected_dish = st.selectbox(
                "Select a reference dish",
                options=dish_names,
                index=default_idx,
                key="sim_dish_select",
            )
        with c2:
            sim_diet = st.selectbox(
                "Diet filter",
                options=["All", "Vegetarian", "Vegan", "Non-Vegetarian"],
                key="sim_diet",
            )
        with c3:
            same_region = st.toggle("Same region only", value=False, key="sim_same_region")

    ref_row = df.loc[df["name"] == selected_dish].iloc[0]
    with st.container(border=True):
        st.markdown(f"### Reference dish: {ref_row['name']}")
        st.caption(
            f"{ref_row['region']} India · {ref_row['state']} · {ref_row['course'].title()} · "
            f"{ref_row['diet'].title()} · Spice {ref_row['spice_level']}/5 · {ref_row['calories_kcal']} kcal"
        )
        st.write(ref_row["description"])
        st.caption(f"Ingredients: {ref_row['ingredients']}")

    similar_recs = recommender.recommend_similar(
        selected_dish,
        top_k=6,
        diet=None if sim_diet == "All" else sim_diet.lower(),
        same_region_only=same_region,
    )
    st.subheader("Most similar dishes")
    render_recommendation_cards(similar_recs)

elif view == "Regional & ML analytics":
    st.subheader("Regional culinary patterns")
    c_left, c_right = st.columns(2, gap="large")

    with c_left:
        diet_ct = pd.crosstab(df["region"], df["diet"]).reset_index()
        diet_cols = [c for c in ["vegetarian", "vegan", "eggetarian", "non-vegetarian"] if c in diet_ct.columns]
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": diet_ct},
                "xAxis": {"type": "category"},
                "yAxis": {"name": "Dishes"},
                "series": [
                    {
                        "type": "bar",
                        "name": col.title(),
                        "stack": "diet",
                        "encode": {"x": "region", "y": col},
                    }
                    for col in diet_cols
                ],
            },
            alt="Stacked bar chart of regional dish counts broken down by diet",
        )

    with c_right:
        top_ing = Counter([i for items in df["ingredient_list"] for i in items]).most_common(12)
        ing_df = pd.DataFrame(top_ing, columns=["ingredient", "count"]).iloc[::-1].reset_index(drop=True)
        ing_df["ingredient"] = ing_df["ingredient"].str.title()
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": ing_df},
                "xAxis": {"type": "value", "name": "Dishes"},
                "yAxis": {"type": "category"},
                "grid": {"left": 120},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "count", "y": "ingredient"},
                    }
                ],
            },
            height=360,
            alt="Top 12 core Indian ingredients by dish frequency",
        )

    st.subheader(f"K-means culinary clusters (k={clustering.best_k}, silhouette={clustering.best_silhouette:.3f})")
    clustered_df = clustering.clustered_df[["name", "region", "state", "diet", "cluster_label", "pca_x", "pca_y"]].copy()
    cluster_labels = sorted(clustered_df["cluster_label"].unique().tolist())
    st.echarts_chart(
        {
            "legend": {"type": "scroll"},
            "tooltip": {"trigger": "item"},
            "dataset": [
                {"source": clustered_df},
                *[
                    {
                        "transform": {
                            "type": "filter",
                            "config": {"dimension": "cluster_label", "=": label},
                        }
                    }
                    for label in cluster_labels
                ],
            ],
            "xAxis": {"type": "value", "name": "PCA 1"},
            "yAxis": {"type": "value", "name": "PCA 2"},
            "series": [
                {
                    "type": "scatter",
                    "name": label,
                    "datasetIndex": idx + 1,
                    "symbolSize": 10,
                    "encode": {
                        "x": "pca_x",
                        "y": "pca_y",
                        "tooltip": ["name", "region", "state", "diet"],
                    },
                }
                for idx, label in enumerate(cluster_labels)
            ],
        },
        height=420,
        alt="2D PCA scatter projection of Indian dishes grouped into K-Means culinary clusters",
    )

    t1, t2 = st.columns(2, gap="large")
    with t1:
        st.subheader("Regional summary")
        st.dataframe(
            regional_df[["region", "dish_count", "states_covered", "avg_spice_level", "vegetarian_pct", "avg_calories"]],
            hide_index=True,
            alt="Regional culinary summary metrics table",
        )
    with t2:
        st.subheader("Offline recommender evaluation")
        st.dataframe(
            evaluation.metrics_by_k,
            hide_index=True,
            alt="Recommender precision, diet consistency, diversity, and coverage across K",
        )

else:
    st.subheader("Indian cuisine catalog")
    f1, f2, f3 = st.columns([2, 1, 1])
    with f1:
        search_q = st.text_input(
            "Search dishes, states, or ingredients",
            placeholder="Search e.g. Kerala, biryani, saffron...",
            key="cat_search",
        )
    with f2:
        cat_region = st.selectbox(
            "Region",
            options=["All"] + sorted(df["region"].unique().tolist()),
            key="cat_region",
        )
    with f3:
        cat_diet = st.selectbox(
            "Diet",
            options=["All", "vegetarian", "vegan", "eggetarian", "non-vegetarian"],
            key="cat_diet",
        )

    view_df = df.copy()
    if cat_region != "All":
        view_df = view_df[view_df["region"] == cat_region]
    if cat_diet != "All":
        view_df = view_df[view_df["diet"] == cat_diet]
    if search_q.strip():
        q = search_q.strip().lower()
        view_df = view_df[
            view_df["name"].str.lower().str.contains(q)
            | view_df["state"].str.lower().str.contains(q)
            | view_df["ingredients"].str.lower().str.contains(q)
        ]

    st.dataframe(
        view_df[
            [
                "dish_id",
                "name",
                "region",
                "state",
                "course",
                "diet",
                "flavor_profile",
                "spice_level",
                "total_time_min",
                "calories_kcal",
                "ingredients",
            ]
        ],
        hide_index=True,
        alt="Filtered table of Indian dishes with regional, dietary, spice, and nutrition attributes",
    )
