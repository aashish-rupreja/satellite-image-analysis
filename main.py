import argparse
from modules.loader import load_band
from modules.indices import compute_ndvi, compute_ndwi, compute_mndwi
from modules.classifier import classify
from modules.stats import compute_stats
from modules.visualization import save_image, show_results

# -------- CLI --------
parser = argparse.ArgumentParser(description="Satellite Image Analysis")
parser.add_argument("--red", required=True)
parser.add_argument("--green", required=True)
parser.add_argument("--nir", required=True)
parser.add_argument("--swir", required=False)

args = parser.parse_args()

# -------- Load Bands --------
red = load_band(args.red)
green = load_band(args.green)
nir = load_band(args.nir)

swir = load_band(args.swir) if args.swir else None

# -------- Compute Indices --------
ndvi = compute_ndvi(nir, red)
ndwi = compute_ndwi(green, nir)

mndwi = compute_mndwi(green, swir) if swir is not None else None

# -------- Classification --------
classified = classify(ndvi, ndwi, mndwi)

# -------- Stats --------
stats = compute_stats(classified)

print("\n--- Statistics ---")
for k, v in stats.items():
    print(f"{k}: {v:.2f}%")

# -------- Save Outputs --------
save_image(ndvi, "data/output/ndvi.png", cmap='RdYlGn')
save_image(ndwi, "data/output/ndwi.png", cmap='Blues')
save_image(classified, "data/output/classified.png", cmap='viridis')

# -------- Display --------
show_results(ndvi, ndwi, classified)