"""
Command-line interface for the satellite analysis pipeline.
Kept in sync with the Streamlit UI (app.py) — both use the same modules.

Usage:
    python main.py --red B4.TIF --green B3.TIF --nir B5.TIF [--swir B6.TIF]
"""
import argparse

from modules.loader import load_band
from modules.indices import compute_ndvi, compute_ndwi, compute_ndbi
from modules.classifier import classify
from modules.stats import compute_stats
from modules.visualization import save_image, show_results

# -------- CLI --------
parser = argparse.ArgumentParser(description="Satellite Image Analysis (CLI)")
parser.add_argument("--red",   required=True,  help="Path to RED band TIF (Landsat B4)")
parser.add_argument("--green", required=True,  help="Path to GREEN band TIF (Landsat B3)")
parser.add_argument("--nir",   required=True,  help="Path to NIR band TIF (Landsat B5)")
parser.add_argument("--swir",  required=False, help="Path to SWIR band TIF (Landsat B6) — optional")

args = parser.parse_args()

# -------- Load Bands --------
red   = load_band(args.red)
green = load_band(args.green)
nir   = load_band(args.nir)
swir  = load_band(args.swir) if args.swir else None

# -------- Compute Indices --------
ndvi = compute_ndvi(nir, red)
ndwi = compute_ndwi(green, nir)
ndbi = compute_ndbi(swir, nir) if swir is not None else None

# -------- Classification --------
# classify() returns (classified_array, confidence_map) — unpack both
classified, confidence = classify(ndvi, ndwi=ndwi, ndbi=ndbi)

# -------- Stats --------
# compute_stats() requires both the classified array AND ndvi for valid-pixel masking
stats = compute_stats(classified, ndvi)

print("\n--- Statistics ---")
for k, v in stats.items():
    if isinstance(v, float):
        print(f"  {k}: {v:.2f}%")
    else:
        print(f"  {k}: {v}")

# -------- Save Outputs --------
save_image(ndvi,       "data/output/ndvi.png",       cmap='RdYlGn')
save_image(ndwi,       "data/output/ndwi.png",       cmap='Blues')
save_image(classified, "data/output/classified.png", cmap='viridis')

# -------- Display --------
show_results(ndvi, ndwi, classified)