import json
import numpy as np
from scipy.spatial import Voronoi

with open("app/dashboard_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

subcities = data["subcities"]

# Bounding box for Chennai Metropolitan Area
# min_lat: 12.70, max_lat: 13.25, min_lng: 79.98, max_lng: 80.35
points = []
names = []
for name, d in subcities.items():
    names.append(name)
    points.append([d["lng"], d["lat"]])

pts = np.array(points)

# Add dummy boundary points outside Chennai to bound the outer Voronoi cells neatly
min_lng, max_lng = 79.90, 80.40
min_lat, max_lat = 12.65, 13.30

# Outer bounding dummy points
dummy_pts = [
    [min_lng - 0.5, min_lat - 0.5],
    [min_lng - 0.5, max_lat + 0.5],
    [max_lng + 0.5, min_lat - 0.5],
    [max_lng + 0.5, max_lat + 0.5],
    [min_lng - 0.5, (min_lat + max_lat) / 2],
    [max_lng + 0.5, (min_lat + max_lat) / 2],
    [(min_lng + max_lng) / 2, min_lat - 0.5],
    [(min_lng + max_lng) / 2, max_lat + 0.5],
]

all_pts = np.vstack([pts, dummy_pts])
vor = Voronoi(all_pts)

def clip_polygon(poly_coords):
    # Clip coordinates to roughly the land/sea envelope of Chennai
    # Lng between 79.95 and 80.35, Lat between 12.70 and 13.25
    clipped = []
    for pt in poly_coords:
        lng = float(np.clip(pt[0], 79.95, 80.34))
        lat = float(np.clip(pt[1], 12.70, 13.25))
        clipped.append([lng, lat])
    if len(clipped) > 2 and (clipped[0] != clipped[-1]):
        clipped.append(clipped[0])
    return clipped

features = []
for i, name in enumerate(names):
    region_idx = vor.point_region[i]
    region = vor.regions[region_idx]
    
    if -1 not in region and len(region) > 2:
        poly_coords = [vor.vertices[v].tolist() for v in region]
    else:
        # Fallback to a hexagon around the point if infinite or open
        c_lng, c_lat = pts[i]
        delta = 0.025
        poly_coords = [
            [c_lng + delta * np.cos(a), c_lat + delta * 0.9 * np.sin(a)]
            for a in np.linspace(0, 2*np.pi, 7)
        ]
        
    clipped_poly = clip_polygon(poly_coords)
    info = subcities[name]

    features.append({
        "type": "Feature",
        "properties": {
            "name": name,
            "total_outlets": info["total_outlets"],
            "rated_outlets": info["rated_outlets"],
            "mean_rating": info["mean_rating"],
            "mean_cost": info["mean_cost"],
            "median_cost": info["median_cost"],
            "pct_veg": info["pct_veg"],
            "lat": info["lat"],
            "lng": info["lng"]
        },
        "geometry": {
            "type": "Polygon",
            "coordinates": [clipped_poly]
        }
    })

geojson_obj = {
    "type": "FeatureCollection",
    "features": features
}

with open("app/chennai_geojson.js", "w", encoding="utf-8") as f:
    f.write("window.CHENNAI_GEOJSON = " + json.dumps(geojson_obj) + ";\n")

print("Generated chennai_geojson.js successfully with", len(features), "district polygons.")
