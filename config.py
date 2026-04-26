# --- Classification Thresholds (single source of truth) ---
NDVI_THRESH  = 0.2    # Vegetation threshold (standard Landsat default)
NDWI_THRESH  = 0.25   # Water threshold (standard NDWI default)
NDBI_THRESH  = 0.05   # Urban/built-up threshold
MNDWI_THRESH = 0.1    # Modified NDWI (used in Phase 3 with SWIR)

# --- Numeric stability ---
EPSILON = 1e-10       # Prevents division-by-zero in index computation