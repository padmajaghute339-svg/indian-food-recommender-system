# Indian Food Recommender System

![Python](https://img.shields.io/badge/Python-3.11%2B-1B365D?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-TF--IDF_%26_K--Means-2C7BB6?style=flat-square&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive_Studio-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-0F766E?style=flat-square)
![CI](https://github.com/padmajaghute339-svg/indian-food-recommender-system/actions/workflows/ci.yml/badge.svg)

**Live Interactive Website:** [https://padmajaghute339-svg.github.io/indian-food-recommender-system/](https://padmajaghute339-svg.github.io/indian-food-recommender-system/)

An end-to-end data science and machine learning recommendation system that suggests authentic Indian dishes based on user cravings, available ingredients, regional cuisines, flavor profiles, spice tolerance, cooking time, and dietary/allergen requirements.

---

## Project Outcomes & Key Metrics

- **Personalized Dish Discovery:** Combines weighted unigram/bigram `TfidfVectorizer` culinary representations with `StandardScaler`-normalized taste and nutrition profiles via hybrid cosine similarity (`0.78` text + `0.22` numeric) and hard constraint filtering (`vegetarian`, `vegan`, `eggetarian`, `non-vegetarian`, plus allergen exclusions for `dairy`, `nuts`, `gluten`, and `seafood`).
- **Regional Cuisine & Pattern Exploration:** Curated **196 authentic Indian dishes** spanning **26 states & UTs** across all **6 regions** (`North`, `South`, `West`, `East`, `North East`, `Central`) and **8 meal courses**.
- **Unsupervised Culinary Clustering:** `KMeans` + 2D `PCA` discovers natural Indian flavor/course families (`k=4`, silhouette `0.0854`).
- **Offline Recommender Performance (@5):**
  - **Diet Consistency@5:** `89.4%` (`0.8939`)
  - **Course Precision@5:** `64.2%` (`0.6418`)
  - **Flavor Precision@5:** `59.1%` (`0.5908`)
  - **Region Precision@5:** `52.8%` (`0.5276`)
  - **Intra-List Diversity@5:** `0.6730`
  - **Catalog Coverage@5:** `98.47%`

---

## System Architecture

```mermaid
flowchart LR
    A["Curated Culinary Catalog\n(196 Dishes, 26 States, 6 Regions)"] --> B["Schema & Dietary Validator\n(src/indian_food_rec/data.py)"]
    B --> C["Weighted TF-IDF + StandardScaler\n(src/indian_food_rec/recommender.py)"]
    C --> D["Hybrid Cosine Similarity\n& Constraint Filtering"]
    C --> E["K-Means + 2D PCA Clustering\n(src/indian_food_rec/clustering.py)"]
    D --> F["Offline Evaluation @K\n(src/indian_food_rec/evaluation.py)"]
    D --> G["Streamlit Studio (app.py)"]
    E --> H["Static Web Bundle (docs/)\nLive GitHub Pages App"]
```

---

## Visual Analytics

### 1. Regional Distribution & Dietary Breakdown
![Regional Dish Count and Dietary Breakdown](reports/figures/01_regional_diet_distribution.png)

### 2. Regional Flavor & Spice Intensity Heatmaps
![Flavor Profile and Mean Spice Intensity Heatmap](reports/figures/02_flavor_spice_heatmap.png)

### 3. Signature Indian Ingredients & Regional Prevalence
![Top Signature Ingredients and Regional Prevalence](reports/figures/03_top_ingredients_analysis.png)

### 4. Nutritional Profile & Cooking Method Duration
![Calories vs Protein and Cooking Method Duration](reports/figures/04_nutrition_and_prep_time.png)

### 5. K-Means Culinary Clusters & Silhouette Optimization
![2D PCA Projection of Culinary Clusters](reports/figures/05_culinary_clusters_pca.png)

### 6. Offline Recommender Evaluation Curves
![Recommender Consistency Diversity and Coverage Across K](reports/figures/06_recommender_evaluation.png)

---

## Quick Start

### 1. Install dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2. Run the ML pipeline, visualizations, and tests
```bash
python -m indian_food_rec.cli build-all
python -m pytest tests -v
```

### 3. Launch the Streamlit studio
```bash
streamlit run app.py
```

### 4. Query from the CLI
```bash
python -m indian_food_rec.cli similar "Butter Chicken" --top-k 5 --diet vegetarian
python -m indian_food_rec.cli recommend --ingredients "coconut, curry leaves, fish" --region South --spice 3
```

---

## Repository Structure

```text
indian-food-recommender-system/
├── .github/workflows/ci.yml        # Automated CI testing & bundle verification
├── .streamlit/config.toml          # Warm editorial dual-mode Streamlit theme
├── app.py                          # Interactive Streamlit studio
├── data/indian_food.csv            # Validated 196-dish Indian cuisine dataset
├── docs/                           # Live GitHub Pages web application
│   ├── index.html
│   ├── styles.css
│   ├── app.js                      # Client-side TF-IDF + hybrid cosine recommender
│   └── data/recommender_bundle.json
├── reports/
│   ├── analytics_summary.json      # Exported summary metrics
│   └── figures/                    # Six 300-DPI Matplotlib/Seaborn figures
├── src/indian_food_rec/
│   ├── catalog.py                  # Curated dish catalog builder
│   ├── data.py                     # Validation, dietary flags, and filtering
│   ├── recommender.py              # TF-IDF + StandardScaler hybrid recommender
│   ├── clustering.py               # K-Means & 2D PCA culinary pattern discovery
│   ├── evaluation.py               # Precision@K, diversity, and coverage metrics
│   ├── visualization.py            # 300-DPI figure generation
│   ├── export_web.py               # Scikit-learn artifact exporter for GitHub Pages
│   └── cli.py                      # Pipeline & inference CLI
└── tests/test_recommender.py       # Unit & integration test suite
```
