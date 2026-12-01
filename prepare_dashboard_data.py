import json
import numpy as np
import pandas as pd

print("Loading CSV for Spoon Score and Dashboard data...")
df = pd.read_csv("swiggy_chennai_data.csv")
print(f"Loaded {len(df):,} rows.")

# 1. Clean rating & filter missing subcity
df["rating_clean"] = np.where(
    df["rating count"] == "Too Few Ratings",
    np.nan,
    pd.to_numeric(df["rating"], errors="coerce")
)
df = df[df["subcity"].notna() & (df["subcity"].str.strip() != "")]

# 2. Compute Menu Section Concentration (HHI and Entropy) per outlet
# HHI = sum(p_i^2) across menu sections for each outlet
section_counts = df.groupby(["restaurant", "subcity", "menu"]).size().reset_index(name="sec_items")
outlet_totals = df.groupby(["restaurant", "subcity"]).size().reset_index(name="tot_items")
sec_merged = section_counts.merge(outlet_totals, on=["restaurant", "subcity"])
sec_merged["p"] = sec_merged["sec_items"] / sec_merged["tot_items"]
sec_merged["p_sq"] = sec_merged["p"] ** 2

# Also compute entropy: -sum(p * log2(p))
sec_merged["p_log_p"] = sec_merged["p"] * np.log2(sec_merged["p"] + 1e-9)

hhi_df = sec_merged.groupby(["restaurant", "subcity"]).agg(
    section_hhi=("p_sq", "sum"),
    n_sections=("menu", "nunique"),
    entropy=("p_log_p", lambda s: float(-s.sum()))
).reset_index()

# Normalize entropy: 1 - (entropy / log2(max(2, n_sections)))
hhi_df["entropy_concentration"] = np.where(
    hhi_df["n_sections"] > 1,
    1.0 - (hhi_df["entropy"] / np.log2(hhi_df["n_sections"])),
    1.0
).clip(0.0, 1.0)

# 3. Collapse to outlet level
outlets = df.groupby(["restaurant", "subcity"], as_index=False).agg(
    cuisine=("cuisine", "first"),
    rating=("rating_clean", "first"),
    rating_count=("rating count", "first"),
    cost=("cost", "first"),
    n_items=("item", "count"),
    pct_veg=("veg_or_non_veg", lambda s: float((s == "Veg").mean()))
).merge(hhi_df, on=["restaurant", "subcity"], how="left")

outlets["cost"] = pd.to_numeric(outlets["cost"], errors="coerce").fillna(0)
outlets["veg_type"] = np.where(outlets["pct_veg"] >= 0.5, "Veg-dominant", "Non-veg-dominant")

# Parse cuisines
def extract_primary(c):
    if pd.isna(c):
        return "Unknown"
    return str(c).split(",")[0].strip()

outlets["primary_cuisine"] = outlets["cuisine"].apply(extract_primary)
outlets["num_cuisines"] = outlets["cuisine"].fillna("").apply(
    lambda c: len([x for x in str(c).split(",") if x.strip()])
)

# 4. Volume Proxy for Bucketed Rating Counts
vol_map = {
    "Too Few Ratings": 0,
    "20+ ratings": 30,
    "50+ ratings": 70,
    "100+ ratings": 220,
    "500+ ratings": 700,
    "1K+ ratings": 2200,
    "5K+ ratings": 6500
}
outlets["vol_proxy"] = outlets["rating_count"].map(vol_map).fillna(0)

# 5. Bayesian Confidence-Adjusted Quality & Menu Focus Index
rated_mask = outlets["rating"].notna()
city_mean_rating = round(float(outlets.loc[rated_mask, "rating"].mean()), 3) # approx 4.026

# Cuisine focus: 1 tag -> 1.0, 6+ tags -> 0.0
outlets["cui_focus"] = np.maximum(0.0, 1.0 - (outlets["num_cuisines"] - 1) / 5.0)

# Combined focus score (50% cuisine tag focus + 50% menu section HHI concentration)
outlets["focus_score"] = (0.5 * outlets["cui_focus"] + 0.5 * outlets["section_hhi"].fillna(0.5)).clip(0.0, 1.0)

# Precompute Spoon Scores for multiple prior weights: m = 50, m = 100 (baseline), m = 250
for m in [50, 100, 250]:
    col_bayes = f"bayes_{m}"
    col_spoon = f"spoon_{m}"
    
    # Bayesian shrinkage formula: (v*R + m*C) / (v + m)
    outlets[col_bayes] = np.where(
        rated_mask,
        (outlets["vol_proxy"] * outlets["rating"] + m * city_mean_rating) / (outlets["vol_proxy"] + m),
        np.nan
    )
    
    # Percentile ranks among rated outlets for robustness against skew
    q_pct = outlets.loc[rated_mask, col_bayes].rank(pct=True)
    f_pct = outlets.loc[rated_mask, "focus_score"].rank(pct=True)
    
    # Weighted blend: 80% Quality + 20% Focus, scaled to 0 - 10
    blend = 0.80 * q_pct + 0.20 * f_pct
    outlets.loc[rated_mask, col_spoon] = (blend * 10.0).round(1)

# Default Spoon Score is spoon_100
outlets["spoon_score"] = outlets["spoon_100"]

# Accurate coordinates for 38 Chennai subcities
coords_map = {
    "Adyar": [13.0012, 80.2565],
    "Alwarpet": [13.0336, 80.2520],
    "Ambattur": [13.1143, 80.1548],
    "Annanagar": [13.0850, 80.2101],
    "Arumbakkam": [13.0645, 80.2100],
    "Avadi": [13.1147, 80.1006],
    "Chrompet": [12.9516, 80.1462],
    "ECR-Kottivakkam": [12.9698, 80.2588],
    "Egmore": [13.0784, 80.2608],
    "George Town": [13.0978, 80.2872],
    "Guindy": [13.0067, 80.2025],
    "Iyyapanthangal": [13.0425, 80.1388],
    "KK Nagar": [13.0382, 80.1972],
    "Karappakam": [12.9090, 80.2274],
    "Kilpauk": [13.0792, 80.2394],
    "Madipakkam": [12.9647, 80.1961],
    "Mahindra World City": [12.7483, 80.0075],
    "Medavakkam": [12.9171, 80.1924],
    "Mogappair": [13.0837, 80.1754],
    "Mylapore": [13.0368, 80.2676],
    "Nungambakkam": [13.0569, 80.2425],
    "OMR Navalur": [12.8465, 80.2268],
    "OMR Perungudi": [12.9654, 80.2461],
    "Padur": [12.8123, 80.2260],
    "Perambur": [13.1110, 80.2425],
    "Perumbakkam": [12.9023, 80.1947],
    "Poonamallee": [13.0473, 80.0945],
    "Porur": [13.0382, 80.1565],
    "Purasawalkam": [13.0906, 80.2568],
    "Ramapuram": [13.0322, 80.1770],
    "Royapettah": [13.0562, 80.2610],
    "Royapuram": [13.1137, 80.2954],
    "T Nagar": [13.0418, 80.2341],
    "Tambaram": [12.9249, 80.1000],
    "Urapakkam": [12.8674, 80.0699],
    "Vadapalani": [13.0500, 80.2121],
    "Velachery": [12.9759, 80.2212],
    "Villivakkam": [13.1075, 80.2056]
}

rc_order = [
    "Too Few Ratings",
    "20+ ratings",
    "50+ ratings",
    "100+ ratings",
    "500+ ratings",
    "1K+ ratings",
    "5K+ ratings"
]

subcities_data = {}
all_subcities = sorted(outlets["subcity"].unique())

for sc in all_subcities:
    sc_df = outlets[outlets["subcity"] == sc]
    tot = len(sc_df)
    rated_df = sc_df[sc_df["rating"].notna()]
    num_rated = len(rated_df)
    mean_r = round(float(rated_df["rating"].mean()), 2) if num_rated > 0 else None
    mean_spoon = round(float(rated_df["spoon_score"].mean()), 1) if num_rated > 0 else None
    med_cost = round(float(sc_df["cost"].median()), 1)
    mean_cost = round(float(sc_df["cost"].mean()), 1)
    veg_ratio = round(float((sc_df["veg_type"] == "Veg-dominant").mean()) * 100, 1)
    
    # Top cuisines in subcity
    cui_counts = sc_df["primary_cuisine"].value_counts().head(6)
    top_cuis = []
    for cname, ccount in cui_counts.items():
        c_rated = sc_df[(sc_df["primary_cuisine"] == cname) & sc_df["rating"].notna()]
        top_cuis.append({
            "cuisine": cname,
            "count": int(ccount),
            "avg_rating": round(float(c_rated["rating"].mean()), 2) if len(c_rated) > 0 else None,
            "avg_spoon": round(float(c_rated["spoon_score"].mean()), 1) if len(c_rated) > 0 else None,
            "avg_cost": round(float(sc_df[sc_df["primary_cuisine"] == cname]["cost"].mean()), 0)
        })
    
    # Top restaurants in this subcity by Spoon Score
    top_rests_spoon = []
    if num_rated > 0:
        rated_sorted = rated_df.sort_values(by=["spoon_score", "vol_proxy", "rating"], ascending=[False, False, False]).head(10)
        for _, r in rated_sorted.iterrows():
            top_rests_spoon.append({
                "restaurant": r["restaurant"],
                "spoon_score": float(r["spoon_score"]) if pd.notna(r["spoon_score"]) else None,
                "rating": float(r["rating"]),
                "rating_count": str(r["rating_count"]),
                "cost": float(r["cost"]),
                "cuisine": str(r["cuisine"]),
                "primary_cuisine": str(r["primary_cuisine"]),
                "num_cuisines": int(r["num_cuisines"]),
                "focus_score": round(float(r["focus_score"]), 2),
                "veg_type": str(r["veg_type"]),
                "pct_veg": round(float(r["pct_veg"]) * 100, 0)
            })

    # Rating count tiers distribution
    rc_dist = sc_df["rating_count"].value_counts().to_dict()
    rc_counts = {k: int(rc_dist.get(k, 0)) for k in rc_order}

    coords = coords_map.get(sc, [13.0827, 80.2707])

    subcities_data[sc] = {
        "name": sc,
        "lat": coords[0],
        "lng": coords[1],
        "total_outlets": tot,
        "rated_outlets": num_rated,
        "mean_rating": mean_r,
        "mean_spoon": mean_spoon,
        "median_cost": med_cost,
        "mean_cost": mean_cost,
        "pct_veg": veg_ratio,
        "top_cuisines": top_cuis,
        "top_restaurants": top_rests_spoon,
        "rating_tiers": rc_counts
    }

# 6. City-wide rankings & overview stats
rated_all = outlets[outlets["rating"].notna()].copy()
city_overview = {
    "total_outlets": len(outlets),
    "distinct_restaurants": int(outlets["restaurant"].nunique()),
    "total_menu_items": len(df),
    "total_subcities": len(all_subcities),
    "city_median_cost": round(float(outlets["cost"].median()), 1),
    "city_mean_cost": round(float(outlets["cost"].mean()), 1),
    "city_mean_rating": city_mean_rating,
    "city_mean_spoon": round(float(rated_all["spoon_score"].mean()), 1),
    "pct_veg_dominant": round(float((outlets["veg_type"] == "Veg-dominant").mean()) * 100, 1),
    "pct_rated": round(float(len(rated_all) / len(outlets)) * 100, 1),
    "rating_tiers_city": {k: int((outlets["rating_count"] == k).sum()) for k in rc_order}
}

# Cost distribution
bins = [0, 100, 200, 300, 400, 500, 700, 1000, 1500, 3500]
bin_labels = ["0-100", "101-200", "201-300", "301-400", "401-500", "501-700", "701-1000", "1001-1500", "1500+"]
outlets["cost_bin"] = pd.cut(outlets["cost"], bins=bins, labels=bin_labels, include_lowest=True)
cost_hist = outlets["cost_bin"].value_counts()[bin_labels].to_dict()
city_overview["cost_distribution"] = {k: int(v) for k, v in cost_hist.items()}

# Subcity rankings summary
subcity_summary_list = []
for sc, d in subcities_data.items():
    subcity_summary_list.append({
        "name": sc,
        "outlets": d["total_outlets"],
        "mean_rating": d["mean_rating"],
        "mean_spoon": d["mean_spoon"],
        "mean_cost": d["mean_cost"],
        "median_cost": d["median_cost"],
        "pct_veg": d["pct_veg"]
    })

city_overview["subcities_ranking"] = subcity_summary_list

# 7. "Who Drops Out" Validation Comparison per Subcity & Citywide
# Compare Top 10 by Raw Rating vs Top 10 by Spoon Score
rankings_comparison = {}

def get_comparison(subset_df):
    # Top 10 by raw rating (break ties with cost asc)
    raw_top = subset_df.sort_values(by=["rating", "cost"], ascending=[False, True]).head(10).copy()
    raw_top["raw_rank"] = range(1, len(raw_top) + 1)
    
    # Top 10 by spoon score
    spoon_top = subset_df.sort_values(by=["spoon_score", "vol_proxy", "rating"], ascending=[False, False, False]).head(10).copy()
    spoon_top["spoon_rank"] = range(1, len(spoon_top) + 1)
    
    # Identify who dropped out from raw top 10
    raw_names = set(raw_top["restaurant"])
    spoon_names = set(spoon_top["restaurant"])
    dropped_out = raw_top[~raw_top["restaurant"].isin(spoon_names)].to_dict(orient="records")
    new_entrants = spoon_top[~spoon_top["restaurant"].isin(raw_names)].to_dict(orient="records")
    
    return {
        "raw_top": raw_top[["restaurant", "rating", "rating_count", "cost", "primary_cuisine", "num_cuisines", "spoon_score", "raw_rank"]].to_dict(orient="records"),
        "spoon_top": spoon_top[["restaurant", "spoon_score", "rating", "rating_count", "cost", "primary_cuisine", "num_cuisines", "spoon_rank"]].to_dict(orient="records"),
        "dropped_out": dropped_out,
        "new_entrants": new_entrants
    }

rankings_comparison["Citywide"] = get_comparison(rated_all)
for sc in all_subcities:
    sub_rated = rated_all[rated_all["subcity"] == sc]
    if len(sub_rated) >= 10:
        rankings_comparison[sc] = get_comparison(sub_rated)

# 8. Focus Score Correlation Check across Popularity Tiers
# Check if focus predicts higher ratings within each popularity tier
focus_analysis = []
for tier in rc_order[1:]:
    t_df = rated_all[rated_all["rating_count"] == tier]
    if len(t_df) >= 20:
        corr = t_df["focus_score"].corr(t_df["rating"])
        focus_analysis.append({
            "tier": tier,
            "outlets_count": len(t_df),
            "correlation": round(float(corr), 3) if pd.notna(corr) else 0.0,
            "mean_rating_high_focus": round(float(t_df[t_df["focus_score"] >= 0.7]["rating"].mean()), 2),
            "mean_rating_low_focus": round(float(t_df[t_df["focus_score"] < 0.5]["rating"].mean()), 2)
        })

# 9. Cuisines Analysis
top_cuisines_names = outlets["primary_cuisine"].value_counts().head(20).index.tolist()
cuisines_data = {}

for cui in top_cuisines_names:
    c_df = outlets[outlets["primary_cuisine"] == cui]
    c_rated = c_df[c_df["rating"].notna()]
    
    subcity_cui = []
    for sc, grp in c_df.groupby("subcity"):
        grp_rated = grp[grp["rating"].notna()]
        subcity_cui.append({
            "subcity": sc,
            "count": len(grp),
            "avg_rating": round(float(grp_rated["rating"].mean()), 2) if len(grp_rated) >= 3 else None,
            "avg_spoon": round(float(grp_rated["spoon_score"].mean()), 1) if len(grp_rated) >= 3 else None,
            "avg_cost": round(float(grp["cost"].mean()), 0)
        })
    
    top_rests_cui = []
    if len(c_rated) > 0:
        c_sorted = c_rated.sort_values(by=["spoon_score", "vol_proxy", "rating"], ascending=[False, False, False]).head(8)
        for _, r in c_sorted.iterrows():
            top_rests_cui.append({
                "restaurant": r["restaurant"],
                "subcity": r["subcity"],
                "spoon_score": float(r["spoon_score"]),
                "rating": float(r["rating"]),
                "rating_count": str(r["rating_count"]),
                "cost": float(r["cost"]),
                "veg_type": str(r["veg_type"])
            })
    
    valid_sc = [x for x in subcity_cui if x["count"] >= 4 and x["avg_spoon"] is not None]
    valid_sc.sort(key=lambda x: (x["avg_spoon"], x["count"]), reverse=True)
    best_hotspot = valid_sc[0]["subcity"] if valid_sc else (c_df["subcity"].mode()[0] if len(c_df) > 0 else "N/A")

    cuisines_data[cui] = {
        "name": cui,
        "total_outlets": len(c_df),
        "avg_rating": round(float(c_rated["rating"].mean()), 2) if len(c_rated) > 0 else None,
        "avg_spoon": round(float(c_rated["spoon_score"].mean()), 1) if len(c_rated) > 0 else None,
        "avg_cost": round(float(c_df["cost"].mean()), 1),
        "median_cost": round(float(c_df["cost"].median()), 1),
        "best_hotspot": best_hotspot,
        "top_subcities_by_count": sorted(subcity_cui, key=lambda x: x["count"], reverse=True)[:6],
        "top_subcities_by_spoon": sorted([x for x in subcity_cui if x["avg_spoon"] is not None], key=lambda x: x["avg_spoon"], reverse=True)[:6],
        "top_restaurants": top_rests_cui
    }

# 10. Bivariate & Multivariate
def get_box_stats(vals):
    s = pd.Series(vals).dropna()
    return {
        "min": float(s.min()),
        "q1": float(s.quantile(0.25)),
        "median": float(s.median()),
        "q3": float(s.quantile(0.75)),
        "max": float(s.quantile(0.95)),
        "mean": round(float(s.mean()), 1)
    }

veg_costs = outlets[outlets["veg_type"] == "Veg-dominant"]["cost"].tolist()
non_veg_costs = outlets[outlets["veg_type"] == "Non-veg-dominant"]["cost"].tolist()
cost_by_veg = {
    "Veg-dominant": get_box_stats(veg_costs),
    "Non-veg-dominant": get_box_stats(non_veg_costs)
}

# Rating vs Cost trend
bins_cost = list(range(50, 1550, 50))
rated_all["cost_cut"] = pd.cut(rated_all["cost"], bins=bins_cost)
trend = rated_all.groupby("cost_cut", observed=False)["rating"].agg(["mean", "count"]).dropna().reset_index()
trend_points = []
for _, row in trend.iterrows():
    if row["count"] >= 5:
        midpoint = (row["cost_cut"].left + row["cost_cut"].right) / 2
        trend_points.append({
            "cost": float(midpoint),
            "mean_rating": round(float(row["mean"]), 2),
            "count": int(row["count"])
        })

scatter_sample = rated_all[["restaurant", "subcity", "cost", "rating", "spoon_score", "veg_type", "primary_cuisine"]].sample(n=min(500, len(rated_all)), random_state=42).to_dict(orient="records")

# Rating by Popularity Tier & Veg Type
tier_veg_data = []
for tier in rc_order[1:]:
    for vtype in ["Veg-dominant", "Non-veg-dominant"]:
        sub = rated_all[(rated_all["rating_count"] == tier) & (rated_all["veg_type"] == vtype)]["rating"]
        if len(sub) > 0:
            tier_veg_data.append({
                "tier": tier,
                "veg_type": vtype,
                "stats": get_box_stats(sub),
                "count": len(sub)
            })

# Heatmap
top_12_sub = outlets["subcity"].value_counts().head(12).index.tolist()
top_8_cui = outlets["primary_cuisine"].value_counts().head(8).index.tolist()
heatmap_matrix = []
for sc in top_12_sub:
    row_data = {"subcity": sc, "cuisines": {}}
    for c in top_8_cui:
        sub = outlets[(outlets["subcity"] == sc) & (outlets["primary_cuisine"] == c)]["cost"]
        if len(sub) >= 3:
            row_data["cuisines"][c] = round(float(sub.mean()), 0)
        else:
            row_data["cuisines"][c] = None
    heatmap_matrix.append(row_data)

# Explorer catalog (~1200 outlets)
explorer_outlets = rated_all.sort_values(by=["spoon_score", "vol_proxy", "rating"], ascending=[False, False, False]).head(1200)[
    ["restaurant", "subcity", "rating", "rating_count", "vol_proxy", "spoon_score", "spoon_50", "spoon_250", "focus_score", "cost", "cuisine", "primary_cuisine", "num_cuisines", "veg_type", "pct_veg"]
].copy()
explorer_outlets["pct_veg"] = (explorer_outlets["pct_veg"] * 100).round(0).astype(int)
explorer_outlets_list = explorer_outlets.to_dict(orient="records")

final_payload = {
    "city_overview": city_overview,
    "subcities": subcities_data,
    "cuisines": cuisines_data,
    "top_cuisines_list": top_cuisines_names,
    "rankings_comparison": rankings_comparison,
    "focus_analysis": focus_analysis,
    "bivariate": {
        "cost_by_veg": cost_by_veg,
        "rating_vs_cost_trend": trend_points,
        "rating_vs_cost_sample": scatter_sample,
        "tier_veg_stats": tier_veg_data,
        "heatmap": {
            "subcities": top_12_sub,
            "cuisines": top_8_cui,
            "matrix": heatmap_matrix
        }
    },
    "explorer_outlets": explorer_outlets_list
}

print("Saving enhanced dataset to app/dashboard_data.js and dashboard_data.json...")
import os
os.makedirs("app", exist_ok=True)

with open("app/dashboard_data.json", "w", encoding="utf-8") as f:
    json.dump(final_payload, f, indent=2)

with open("app/dashboard_data.js", "w", encoding="utf-8") as f:
    f.write("window.DASHBOARD_DATA = " + json.dumps(final_payload) + ";\n")

print("Data processing with Spoon Scores complete!")
