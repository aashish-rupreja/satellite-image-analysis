# --- Classification Thresholds (single source of truth) ---
NDVI_THRESH  = 0.25   # Vegetation threshold 
NDWI_THRESH  = 0.0    # Water threshold (0.0 is robust for coastal/turbid water)
NDBI_THRESH  = 0.05   # Urban/built-up threshold
MNDWI_THRESH = 0.1    # Modified NDWI (used in Phase 3 with SWIR)

# --- Numeric stability ---
EPSILON = 1e-10       # Prevents division-by-zero in index computation