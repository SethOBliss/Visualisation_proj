# Chennai Swiggy Food Delivery Intelligence & Spatial Visualisation Dashboard

An interactive spatial and econometric data visualization dashboard created for the CMI (Chennai Mathematical Institute) Data Visualisation project, analyzing **916,157 menu items** across **9,889 unique outlets** in **38 Chennai sub-districts**.

---

## 🚀 How to Launch the Application

### Method 1: Local HTTP Server (Recommended)
As noted in the project guidelines, serving via `http://localhost` prevents CDN and tile security blocks that some browsers enforce on `file://` protocols:
```powershell
python run_dashboard.py
```
This boots the server and automatically opens your web browser at:
`http://localhost:8000`

### Method 2: Direct Browser Open
You can also directly view the dashboard by opening:
[**`app/index.html`**](file:///c:/Users/dell/Desktop/CMI/Projects/VISU_proj/app/index.html)

---

## 🌟 Key Updates & Architectural Features

### 1. 🏠 Home Page & Data Description
- **Project Problem Statement**: Explores how online delivery algorithms determine restaurant visibility, pricing, and ratings across Chennai.
- **Data Architecture & Cleaning**:
  - **Granularity**: Explaining the shift from the scraped menu-item level (917,187 rows) to the clean outlet-level table (9,889 unique outlets defined by `restaurant × subcity`).
  - **Placeholder Rating Trap**: 5,050 outlets (51.1%) with `0.0` ratings labeled *"Too Few Ratings"* recoded to `NA` to avoid massive negative distortion.
  - **Pricing Landscape**: Cost for two has a right-skewed median of ₹250 (IQR ₹200–₹300) with a long premium tail.
  - **Dietary Breakdown**: 58.7% of outlets categorized as Veg-dominant (≥50% vegetarian menu dishes).
- **Variable Dictionary Table**: Full schema breakdown covering variable types, coverage, and cleaning rules.

---

### 2. 🥄 The "Spoon Score" (0–10 Rating Metric)
Solves the two classic empirical distortions in online food delivery datasets:
1. **The Volume Trap**: A 5.0★ rating with 20 reviews is uninformative compared to an acclaimed 4.6★ restaurant with 5,000+ reviews.
2. **The "Everything Menu" Trap**: Outlets claiming 6+ disconnected cuisines often produce mediocre food across bloated menus.

#### Mathematical Formulation:
1. **Confidence-Adjusted Quality (Empirical Bayes Shrinkage)**:
   $$R_{bayes} = \frac{v \cdot R + m \cdot C}{v + m}$$
   - $R$: Outlet's raw average rating.
   - $C = 4.03\star$: City-wide mean rating across all rated outlets.
   - $v$: Proxy volume derived from Swiggy's ordinal bins (`20+` $\to 30$, `50+` $\to 70$, `100+` $\to 220$, `500+` $\to 700$, `1K+` $\to 2200$, `5K+` $\to 6500$).
   - $m$: Prior weight (phantom ratings). Baseline $m = 100$, with sensitivity toggles at $m=50$ and $m=250$.
   - *Unrated outlets (51.1%)* are left unrated / not enough data.
2. **Menu Focus Index**:
   - **Cuisine Tag Concentration**: Outlets with 1–2 tags receive high focus; outlets with 6+ tags are penalized.
   - **Menu Section Herfindahl Index (HHI)**: $HHI = \sum p_s^2$ across dishes per section. Outlets with specialized sections score higher than those with items scattered across 20+ disparate sections.
3. **Combined Blend**:
   $$\text{Spoon Score} = 10 \times \left(0.80 \cdot \text{Quality PctRank} + 0.20 \cdot \text{Focus PctRank}\right)$$

#### Validation & Empirical Findings:
- **"Who Drops Out of the Top 10"**: Compare side-by-side rankings per sub-district or citywide. Spurious 5.0★ outlets with 20 reviews drop out, while established leaders with thousands of ratings climb into the top spots.
- **Empirical Check on Focus**: Focus shows a modest positive correlation ($r \approx 0.05 - 0.12$) with ratings within volume tiers. Maintaining focus as a 20% modifier is justified as a **normative culinary design choice** (rewarding specialist kitchens over catch-all kitchens).

---

### 3. 🗺️ Chennai Map & Sub-districts
- **OpenStreetMap Standard Basemap**: Free, open-access tile layer loaded by default with mandatory attribution: `© OpenStreetMap contributors`.
- **Layer Switcher**: Seamlessly toggle between:
  - 🗺️ OpenStreetMap Standard
  - 🌙 CartoDB Dark Matter
  - ☀️ CartoDB Positron
- **Boundary Approximation Notice**: Polygons represent Voronoi spatial catchment approximations centered on the 38 sub-districts.
- **Dynamic Metric Selector**:
  - 🥄 Average Spoon Score (0–10)
  - 🏪 Outlet Supply Density
  - ⭐ Raw Average Rating
  - 💵 Mean Cost for Two
  - 🥗 % Vegetarian Outlets
- **Sub-district Command Deck (Sidebar)**: Click any neighborhood to inspect local KPIs, volume tier distributions, top cuisines, and top-rated restaurants with Spoon badges.

---

### 4. 🍲 Cuisine Intelligence & Best Spots
- Select any cuisine (Biryani, South Indian, North Indian, Chinese, Fast Food, Bakery, etc.).
- Recommends the top locality hotspot based on highest density and average Spoon Score (e.g. *Biryani in Vadapalani*, *South Indian in Mylapore*).
- Dual-axis chart comparing outlet supply vs. Spoon Score.
- Chennai-wide restaurant leaderboard for that cuisine.

---

### 5. 📈 Market Trends & Econometric Findings
- **The Pricing Paradox (LOESS curve)**: Rating rises with price up to ~₹300–₹400, then flattens completely. Beyond ₹400, price is a weak predictor of customer rating.
- **Cost by Veg Dominance**: Boxplot distributions showing vegetarian outlets are slightly cheaper on average, though with heavy overlap.
- **Top Sub-cities Ranking**: Ranking localities with ≥ 80 rated outlets by average Spoon Score.

---

### 6. 🔬 Multivariate Patterns & Locality × Cuisine Cost Matrix
- **Volume over Menu Type**: Rating rises across popularity tiers, and the Veg vs. Non-Veg gap narrows in the highest volume tiers (`1K+` and `5K+`).
- **Heatmap Table**: 12 high-density sub-districts × 8 core cuisines color-coded by average cost for two.

---

### 7. 🔍 Interactive Restaurant Explorer
- Live keyword search across restaurants and dishes.
- Filter by sub-district, cuisine, and veg dominance.
- Sort by Spoon Score (0–10), raw rating, or cost for two.

---

## 📁 File Structure

```
VISU_proj/
│
├── app/
│   ├── index.html            # Main single-page application dashboard
│   ├── styles.css            # Custom stylesheet with Spoon Score styling & responsive grid
│   ├── app.js                # Core controller, Leaflet, OSM tiles, Chart.js & rankings
│   ├── dashboard_data.js     # Bundled dataset with Bayesian metrics & HHI scores
│   ├── dashboard_data.json   # JSON formatted analytics
│   └── chennai_geojson.js    # GeoJSON Voronoi polygons for 38 Chennai sub-districts
│
├── swiggy_chennai_data.csv   # Raw dataset (917,187 rows)
├── prepare_dashboard_data.py # Data pipeline script computing Bayesian ratings & HHI
├── build_geojson.py          # Voronoi spatial boundaries generation script
├── run_dashboard.py          # Local server launcher with OpenStreetMap support
└── README.md                 # Project documentation
```
