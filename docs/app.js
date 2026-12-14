let BUNDLE = null;

const SPICE_LABELS = {
  1: "1 — Mild & Gentle",
  2: "2 — Lightly Spiced",
  3: "3 — Medium Spicy",
  4: "4 — Bold & Spicy",
  5: "5 — Fiery Hot",
};

const STOP_WORDS = new Set([
  "and", "or", "the", "a", "an", "of", "in", "with", "to", "for", "on", "is", "by", "from",
]);

function spicePips(level) {
  return "🌶️".repeat(level) + "○".repeat(Math.max(0, 5 - level));
}

function titleCase(str) {
  return String(str || "")
    .split(" ")
    .map((w) => (w ? w[0].toUpperCase() + w.slice(1) : ""))
    .join(" ");
}

function tokenizeQuery(text) {
  const words = (text.toLowerCase().match(/\b[a-z0-9]+\b/g) || []).filter(
    (w) => w.length > 1 && !STOP_WORDS.has(w)
  );
  const tokens = [...words];
  for (let i = 0; i < words.length - 1; i++) {
    tokens.push(`${words[i]} ${words[i + 1]}`);
  }
  return tokens;
}

function buildTfidfQueryVector(queryText) {
  const vocab = BUNDLE.tfidf.vocab;
  const idf = BUNDLE.tfidf.idf;
  const tokens = tokenizeQuery(queryText);
  const counts = new Map();

  for (const tok of tokens) {
    if (Object.prototype.hasOwnProperty.call(vocab, tok)) {
      const idx = vocab[tok];
      counts.set(idx, (counts.get(idx) || 0) + 1);
    }
  }

  if (counts.size === 0) return null;

  const vec = new Map();
  let normSq = 0;
  for (const [idx, tf] of counts.entries()) {
    // Sublinear TF matching Scikit-learn sublinear_tf=True
    const weight = (1 + Math.log(tf)) * idf[idx];
    vec.set(idx, weight);
    normSq += weight * weight;
  }

  const norm = Math.sqrt(normSq);
  if (norm === 0) return null;

  for (const [idx, val] of vec.entries()) {
    vec.set(idx, val / norm);
  }
  return vec;
}

function sparseDot(queryVec, dishTfidf) {
  if (!queryVec) return 0;
  let sum = 0;
  for (const [idx, qVal] of queryVec.entries()) {
    const dVal = dishTfidf[String(idx)];
    if (dVal) sum += qVal * dVal;
  }
  return sum;
}

function dishMatchesDiet(dish, dietFilter) {
  if (!dietFilter || dietFilter === "all") return true;
  if (dietFilter === "vegan") return dish.diet === "vegan";
  if (dietFilter === "vegetarian") return dish.diet === "vegetarian" || dish.diet === "vegan";
  if (dietFilter === "eggetarian") {
    return dish.diet === "vegetarian" || dish.diet === "vegan" || dish.diet === "eggetarian";
  }
  return dish.diet === dietFilter;
}

function dishMatchesAllergens(dish, excludedAllergens) {
  if (!excludedAllergens.length) return true;
  return !dish.allergens.some((a) => excludedAllergens.includes(a));
}

function recommendByPreferences() {
  if (!BUNDLE) return;

  const ingredientsRaw = document.getElementById("ingredientsInput").value.trim();
  const diet = document.getElementById("dietSelect").value;
  const region = document.getElementById("regionSelect").value;
  const course = document.getElementById("courseSelect").value;
  const flavor = document.getElementById("flavorSelect").value;
  const targetSpice = Number(document.getElementById("spiceRange").value);
  const maxTime = Number(document.getElementById("timeRange").value);
  const topK = Number(document.getElementById("topKSelect").value);
  const excludedAllergens = Array.from(
    document.querySelectorAll(".allergen-cb:checked")
  ).map((cb) => cb.value);

  const candidates = BUNDLE.dishes.filter((d) => {
    if (!dishMatchesDiet(d, diet)) return false;
    if (region !== "All" && d.region !== region) return false;
    if (course !== "All" && d.course !== course) return false;
    if (flavor !== "All" && d.flavor !== flavor) return false;
    if (maxTime < 600 && d.total_min > maxTime) return false;
    if (!dishMatchesAllergens(d, excludedAllergens)) return false;
    return true;
  });

  const ingTokens = ingredientsRaw
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean);

  const queryParts = [
    ...ingTokens,
    ...ingTokens,
    flavor !== "All" ? `${flavor} ${flavor}` : "",
    course !== "All" ? course : "",
    region !== "All" ? region : "",
    diet !== "all" ? diet : "",
  ]
    .filter(Boolean)
    .join(" ");

  const queryVec = queryParts ? buildTfidfQueryVector(queryParts) : null;

  const scored = candidates.map((dish) => {
    const textSim = queryVec ? sparseDot(queryVec, dish.tfidf) : 0.5;
    const spiceSim = Math.max(0, 1 - Math.abs(dish.spice - targetSpice) / 4);
    const popNorm = Math.min(1, Math.max(0, (dish.popularity - 3.5) / 1.5));

    const combined = queryVec
      ? 0.65 * textSim + 0.22 * spiceSim + 0.13 * popNorm
      : 0.60 * spiceSim + 0.40 * popNorm;

    const shared = ingTokens.length
      ? dish.ingredients.filter((ing) => ingTokens.some((q) => ing.includes(q) || q.includes(ing)))
      : [];

    const reasons = [];
    if (shared.length) reasons.push(`Matches ingredients: ${shared.slice(0, 4).join(", ")}`);
    if (region !== "All" && dish.region === region) reasons.push(`${dish.region} India specialty`);
    if (flavor !== "All" && dish.flavor === flavor) reasons.push(`Matches ${dish.flavor} flavor`);
    if (Math.abs(dish.spice - targetSpice) <= 1) reasons.push(`Fits your spice level (${dish.spice}/5)`);
    if (!reasons.length) reasons.push(`${titleCase(dish.method)} ${dish.state} favorite`);

    return {
      dish,
      score: Math.min(1, Math.max(0, combined)),
      shared,
      reasons,
    };
  });

  scored.sort((a, b) => b.score - a.score);
  const top = scored.slice(0, topK);

  const statusEl = document.getElementById("recommendStatus");
  statusEl.textContent = `Found ${candidates.length} matching dishes — displaying top ${top.length} ranked by Scikit-learn TF-IDF & taste alignment.`;

  renderDishCards("recommendResults", top, ingTokens);
}

function renderDishCards(containerId, items, highlightTokens = []) {
  const container = document.getElementById(containerId);
  if (!items.length) {
    container.innerHTML = `<div class="empty-state"><strong>No dishes matched all selected constraints.</strong><br/>Try relaxing the cooking time, allergen filters, or regional filter.</div>`;
    return;
  }

  container.innerHTML = items
    .map(({ dish, score, reasons }) => {
      const matchPct = Math.round(score * 100);
      const ingHtml = dish.ingredients
        .slice(0, 7)
        .map((ing) => {
          const isMatch = highlightTokens.some((t) => ing.includes(t) || t.includes(ing));
          return `<span class="ing-tag ${isMatch ? "matched" : ""}">${ing}</span>`;
        })
        .join("");

      return `
        <article class="dish-card">
          <div>
            <div class="dish-top">
              <h3 class="dish-title">${dish.name}</h3>
              ${score !== null ? `<span class="match-badge">${matchPct}% match</span>` : ""}
            </div>
            <div class="badge-row">
              <span class="pill diet-${dish.diet}">${titleCase(dish.diet)}</span>
              <span class="pill">${dish.region} • ${dish.state}</span>
              <span class="pill">${titleCase(dish.course)}</span>
            </div>
          </div>

          <p class="dish-desc">${dish.description}</p>

          <div class="dish-meta">
            <div><span class="muted">Spice</span><strong>${spicePips(dish.spice)}</strong></div>
            <div><span class="muted">Total Time</span><strong>${dish.total_min} min</strong></div>
            <div><span class="muted">Nutrition</span><strong>${dish.calories} kcal • ${dish.protein}g P</strong></div>
          </div>

          <div class="ing-list">${ingHtml}</div>

          ${reasons && reasons.length ? `<div class="reason-box">${reasons.slice(0, 2).join(" • ")}</div>` : ""}

          <button type="button" class="card-footer-btn" onclick="openSimilarityFor('${dish.name.replace(/'/g, "\\'")}')">
            Find Similar Dishes →
          </button>
        </article>
      `;
    })
    .join("");
}

function updateSimilarityView() {
  if (!BUNDLE) return;
  const refName = document.getElementById("referenceDishSelect").value;
  const dietFilter = document.getElementById("simDietSelect").value;
  const sameRegion = document.getElementById("sameRegionOnly").checked;

  const refDish = BUNDLE.dishes.find((d) => d.name === refName) || BUNDLE.dishes[0];
  const dishMap = new Map(BUNDLE.dishes.map((d) => [d.id, d]));

  document.getElementById("referenceDishBanner").innerHTML = `
    <div class="dish-top">
      <div>
        <span class="eyebrow">Reference Dish • ${refDish.region} (${refDish.state})</span>
        <h2 style="margin:0 0 0.3rem; font-family:'Fraunces',serif;">${refDish.name}</h2>
        <p class="muted" style="margin:0 0 0.5rem;">${refDish.description}</p>
        <div class="badge-row">
          <span class="pill diet-${refDish.diet}">${titleCase(refDish.diet)}</span>
          <span class="pill">${titleCase(refDish.course)}</span>
          <span class="pill">Flavor: ${titleCase(refDish.flavor)}</span>
          <span class="pill">Spice: ${spicePips(refDish.spice)}</span>
          <span class="pill">${refDish.calories} kcal</span>
        </div>
      </div>
    </div>
  `;

  // Use precomputed Scikit-learn hybrid similarity scores and apply optional filters
  const candidates = [];
  for (const neighbor of refDish.similar) {
    const d = dishMap.get(neighbor.id);
    if (!d) continue;
    if (!dishMatchesDiet(d, dietFilter)) continue;
    if (sameRegion && d.region !== refDish.region) continue;
    const shared = d.ingredients.filter((ing) => refDish.ingredients.includes(ing));
    const reasons = [];
    if (shared.length) reasons.push(`Shared: ${shared.slice(0, 4).join(", ")}`);
    if (d.region === refDish.region) reasons.push(`Same region (${d.region})`);
    if (d.flavor === refDish.flavor) reasons.push(`Matching ${d.flavor} flavor`);
    candidates.push({ dish: d, score: neighbor.score, reasons });
  }

  // Fallback scan if strict filter reduced precomputed top-8
  if (candidates.length < 6) {
    const seen = new Set(candidates.map((c) => c.dish.id));
    for (const d of BUNDLE.dishes) {
      if (d.id === refDish.id || seen.has(d.id)) continue;
      if (!dishMatchesDiet(d, dietFilter)) continue;
      if (sameRegion && d.region !== refDish.region) continue;
      const shared = d.ingredients.filter((ing) => refDish.ingredients.includes(ing));
      const unionSize = new Set([...d.ingredients, ...refDish.ingredients]).size || 1;
      const jacc = shared.length / unionSize;
      const bonus = (d.flavor === refDish.flavor ? 0.18 : 0) + (d.course === refDish.course ? 0.15 : 0);
      candidates.push({
        dish: d,
        score: Math.min(0.95, 0.32 + jacc * 0.6 + bonus),
        reasons: shared.length ? [`Shared: ${shared.slice(0, 4).join(", ")}`] : [`${d.region} ${d.course}`],
      });
    }
    candidates.sort((a, b) => b.score - a.score);
  }

  renderDishCards("similarResults", candidates.slice(0, 6), refDish.ingredients);
}

window.openSimilarityFor = function (dishName) {
  document.getElementById("referenceDishSelect").value = dishName;
  switchTab("similar");
  updateSimilarityView();
};

function renderAnalyticsCharts() {
  if (!BUNDLE || typeof Plotly === "undefined") return;

  const regSummary = BUNDLE.analytics.regional_summary;
  const regions = regSummary.map((r) => r.region);
  const vegCounts = regions.map((reg) =>
    BUNDLE.dishes.filter((d) => d.region === reg && (d.diet === "vegetarian" || d.diet === "vegan")).length
  );
  const nonVegCounts = regions.map((reg) =>
    BUNDLE.dishes.filter((d) => d.region === reg && (d.diet === "non-vegetarian" || d.diet === "eggetarian")).length
  );

  Plotly.newPlot(
    "chartRegionDiet",
    [
      { x: regions, y: vegCounts, name: "Vegetarian / Vegan", type: "bar", marker: { color: "#15803d" } },
      { x: regions, y: nonVegCounts, name: "Non-Veg / Eggetarian", type: "bar", marker: { color: "#dc2626" } },
    ],
    {
      barmode: "stack",
      margin: { t: 20, r: 15, l: 40, b: 45 },
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent",
      legend: { orientation: "h", y: 1.12 },
    },
    { responsive: true, displayModeBar: false }
  );

  const topIng = BUNDLE.analytics.top_ingredients.slice(0, 15).reverse();
  Plotly.newPlot(
    "chartTopIngredients",
    [
      {
        x: topIng.map((i) => i.count),
        y: topIng.map((i) => titleCase(i.ingredient)),
        type: "bar",
        orientation: "h",
        marker: { color: "#d97706" },
      },
    ],
    {
      margin: { t: 15, r: 20, l: 115, b: 38 },
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent",
      xaxis: { title: "Dish Occurrences" },
    },
    { responsive: true, displayModeBar: false }
  );

  const clusterSub = document.getElementById("clusterSubtitle");
  clusterSub.textContent = `Optimal K-Means discovered ${BUNDLE.analytics.best_k} culinary clusters (Silhouette Score: ${BUNDLE.analytics.best_silhouette}). Hover any point to inspect dish details.`;

  const clusterIds = [...new Set(BUNDLE.dishes.map((d) => d.cluster_id))].sort((a, b) => a - b);
  const clusterTraces = clusterIds.map((cid) => {
    const pts = BUNDLE.dishes.filter((d) => d.cluster_id === cid);
    return {
      x: pts.map((p) => p.pca_x),
      y: pts.map((p) => p.pca_y),
      text: pts.map((p) => `<b>${p.name}</b><br>${p.region} (${p.state})<br>${titleCase(p.diet)} • Spice ${p.spice}/5`),
      hoverinfo: "text",
      mode: "markers",
      type: "scatter",
      name: pts[0].cluster_label,
      marker: { size: 9, opacity: 0.85 },
    };
  });

  Plotly.newPlot(
    "chartClustersPca",
    clusterTraces,
    {
      margin: { t: 15, r: 15, l: 45, b: 45 },
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent",
      xaxis: { title: "PCA Component 1" },
      yaxis: { title: "PCA Component 2" },
      legend: { font: { size: 10 } },
    },
    { responsive: true, displayModeBar: false }
  );

  const evalRows = BUNDLE.analytics.evaluation_by_k;
  const ks = evalRows.map((r) => `K=${r.k}`);
  Plotly.newPlot(
    "chartEvalMetrics",
    [
      { x: ks, y: evalRows.map((r) => r.diet_consistency_at_k), name: "Diet Consistency", mode: "lines+markers", line: { width: 3 } },
      { x: ks, y: evalRows.map((r) => r.course_precision_at_k), name: "Course Precision", mode: "lines+markers", line: { width: 3 } },
      { x: ks, y: evalRows.map((r) => r.flavor_precision_at_k), name: "Flavor Precision", mode: "lines+markers", line: { width: 3 } },
      { x: ks, y: evalRows.map((r) => r.intra_list_diversity), name: "Diversity", mode: "lines+markers", line: { width: 3, dash: "dot" } },
    ],
    {
      margin: { t: 20, r: 15, l: 45, b: 40 },
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent",
      yaxis: { range: [0, 1.05], title: "Score (0–1)" },
      legend: { orientation: "h", y: 1.15 },
    },
    { responsive: true, displayModeBar: false }
  );

  const tableHtml = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Region</th><th>Dishes</th><th>States</th><th>Avg Spice</th><th>Veg %</th><th>Avg kcal</th>
        </tr>
      </thead>
      <tbody>
        ${regSummary
          .map(
            (r) => `
          <tr>
            <td><strong>${r.region}</strong></td>
            <td>${r.dish_count}</td>
            <td>${r.states_covered}</td>
            <td>${r.avg_spice_level} / 5</td>
            <td>${r.vegetarian_pct}%</td>
            <td>${Math.round(r.avg_calories)}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
  document.getElementById("regionalSummaryTable").innerHTML = tableHtml;
}

function renderCatalog() {
  if (!BUNDLE) return;
  const search = document.getElementById("catalogSearch").value.trim().toLowerCase();
  const reg = document.getElementById("catalogRegionFilter").value;
  const diet = document.getElementById("catalogDietFilter").value;

  const filtered = BUNDLE.dishes.filter((d) => {
    if (reg !== "All" && d.region !== reg) return false;
    if (!dishMatchesDiet(d, diet)) return false;
    if (search) {
      const hay = `${d.name} ${d.state} ${d.region} ${d.ingredients.join(" ")}`.toLowerCase();
      if (!hay.includes(search)) return false;
    }
    return true;
  });

  document.getElementById("catalogCount").textContent = `${filtered.length} dishes`;
  renderDishCards(
    "catalogGrid",
    filtered.map((d) => ({ dish: d, score: null, reasons: [] })),
    search ? [search] : []
  );
}

function switchTab(tabName) {
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
  if (tabName === "analytics") {
    setTimeout(renderAnalyticsCharts, 60);
  }
}

async function init() {
  try {
    const resp = await fetch("./data/recommender_bundle.json");
    BUNDLE = await resp.json();
  } catch (err) {
    document.getElementById("recommendResults").innerHTML =
      `<div class="empty-state">Unable to load recommender_bundle.json. Please serve this folder via HTTP or visit the GitHub Pages site.</div>`;
    return;
  }

  // Populate hero KPIs
  document.getElementById("kpiDishes").textContent = BUNDLE.metadata.total_dishes;
  document.getElementById("kpiStates").textContent = BUNDLE.metadata.total_states;
  document.getElementById("kpiVocab").textContent = BUNDLE.metadata.vocab_size;
  document.getElementById("kpiConsistency").textContent =
    `${Math.round(BUNDLE.analytics.evaluation_summary.diet_consistency_at_5 * 100)}%`;

  // Populate dropdowns
  const fillSelect = (id, values, labelFn = (x) => x) => {
    const el = document.getElementById(id);
    for (const v of values) {
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = labelFn(v);
      el.appendChild(opt);
    }
  };

  fillSelect("regionSelect", BUNDLE.metadata.regions);
  fillSelect("catalogRegionFilter", BUNDLE.metadata.regions);
  fillSelect("courseSelect", BUNDLE.metadata.courses, titleCase);
  fillSelect("flavorSelect", BUNDLE.metadata.flavors, titleCase);

  const sortedDishes = [...BUNDLE.dishes].sort((a, b) => a.name.localeCompare(b.name));
  const refSel = document.getElementById("referenceDishSelect");
  for (const d of sortedDishes) {
    const opt = document.createElement("option");
    opt.value = d.name;
    opt.textContent = `${d.name} (${d.region} • ${d.state})`;
    refSel.appendChild(opt);
  }
  refSel.value = "Butter Chicken";

  // Event listeners
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  document.getElementById("jumpRecommender").addEventListener("click", () => switchTab("recommender"));
  document.getElementById("jumpAnalytics").addEventListener("click", () => switchTab("analytics"));

  document.getElementById("spiceRange").addEventListener("input", (e) => {
    document.getElementById("spiceValue").textContent = SPICE_LABELS[e.target.value];
  });
  document.getElementById("timeRange").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    document.getElementById("timeValue").textContent = v >= 600 ? "Any time" : `Up to ${v} min`;
  });

  document.querySelectorAll("#quickIngredientChips .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("ingredientsInput").value = chip.dataset.ing;
      recommendByPreferences();
    });
  });

  document.getElementById("runRecommendBtn").addEventListener("click", recommendByPreferences);
  document.getElementById("topKSelect").addEventListener("change", recommendByPreferences);
  document.getElementById("ingredientsInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") recommendByPreferences();
  });

  document.getElementById("resetFiltersBtn").addEventListener("click", () => {
    document.getElementById("ingredientsInput").value = "";
    document.getElementById("dietSelect").value = "all";
    document.getElementById("regionSelect").value = "All";
    document.getElementById("courseSelect").value = "All";
    document.getElementById("flavorSelect").value = "All";
    document.getElementById("spiceRange").value = "3";
    document.getElementById("spiceValue").textContent = SPICE_LABELS[3];
    document.getElementById("timeRange").value = "600";
    document.getElementById("timeValue").textContent = "Any time";
    document.querySelectorAll(".allergen-cb").forEach((cb) => (cb.checked = false));
    recommendByPreferences();
  });

  refSel.addEventListener("change", updateSimilarityView);
  document.getElementById("simDietSelect").addEventListener("change", updateSimilarityView);
  document.getElementById("sameRegionOnly").addEventListener("change", updateSimilarityView);

  document.getElementById("catalogSearch").addEventListener("input", renderCatalog);
  document.getElementById("catalogRegionFilter").addEventListener("change", renderCatalog);
  document.getElementById("catalogDietFilter").addEventListener("change", renderCatalog);

  recommendByPreferences();
  updateSimilarityView();
  renderCatalog();
}

init();
