import numpy as np
from scipy.ndimage import median_filter, binary_dilation, label


def classify(ndvi, ndwi=None, ndbi=None, custom_ndvi=0.2, custom_ndwi=0.25,
             custom_ndbi=0.05, confidence_margin=0.05, true_ndwi=None):
    """
    Multi-class land cover classifier using spectral indices.

    Priority order: Water > Vegetation > Urban > Barren > Other

    Parameters
    ----------
    ndvi, ndwi, ndbi : np.ndarray
        Spectral index arrays (float32, may contain NaN for no-data pixels).
    custom_ndvi/ndwi/ndbi : float
        Classification thresholds.
    confidence_margin : float
        Half-width (in index units) of the low-confidence zone around each
        threshold. Pixels within this margin of ANY threshold boundary are
        flagged as uncertain in the returned confidence map.

    Returns
    -------
    classified : np.ndarray (int)
        Class labels: 0=Other, 1=Vegetation, 2=Water, 3=Urban, 4=Barren
    confidence_map : np.ndarray (float, 0–1)
        Per-pixel confidence. 0 = right on a threshold boundary (uncertain).
        1 = far from all boundaries (confident).
    """
    classified = np.zeros(ndvi.shape, dtype=np.int8)
    valid = ~np.isnan(ndvi)

    # ------------------------------------------------------------------
    # 1. Water detection (primary + secondary conditions)
    # ------------------------------------------------------------------
    if ndwi is not None:
        primary_water   = (ndwi > custom_ndwi) & valid
        secondary_water = (ndwi > 0.1) & (ndvi < 0.1) & valid
        
        tertiary_water = np.zeros(ndvi.shape, dtype=bool)
        if true_ndwi is not None:
            tertiary_water = (true_ndwi > 0.0) & (ndvi < 0.1) & valid

        water_mask = primary_water | secondary_water | tertiary_water

        # Morphological dilation: connect narrow rivers / coastline segments
        water_mask = binary_dilation(water_mask, iterations=1)

        # Remove tiny isolated noise clusters (< 5 pixels)
        labeled_array, num_features = label(water_mask)
        if num_features > 0:
            component_sizes = np.bincount(labeled_array.ravel())
            too_small_mask  = (component_sizes < 5)[labeled_array]
            water_mask[too_small_mask] = False
    else:
        water_mask = np.zeros(ndvi.shape, dtype=bool)

    # ------------------------------------------------------------------
    # 2. Vegetation (standard + low-density)
    # ------------------------------------------------------------------
    is_veg     = (ndvi > custom_ndvi) & valid
    is_low_veg = (ndvi > 0.1) & (ndvi <= 0.2) & valid

    # ------------------------------------------------------------------
    # 3. Urban / built-up
    # ------------------------------------------------------------------
    # Deep water can have artificially high NDBI. Urban rarely has NDVI < -0.1.
    is_urban = (
        (ndbi > custom_ndbi) & (ndvi > -0.1) & valid
        if ndbi is not None
        else np.zeros(ndvi.shape, dtype=bool)
    )

    # ------------------------------------------------------------------
    # 4. Barren land
    # ------------------------------------------------------------------
    is_barren = (
        (ndvi < 0.1) & (ndwi < 0.1) & valid
        if ndwi is not None
        else np.zeros(ndvi.shape, dtype=bool)
    )

    # ------------------------------------------------------------------
    # 5. Apply priority (Water overrides all, Other is default)
    # ------------------------------------------------------------------
    classified[is_barren]   = 4
    classified[is_urban]    = 3
    classified[is_low_veg]  = 1
    classified[is_veg]      = 1
    classified[water_mask]  = 2

    # Safety net: if no vegetation detected but mean NDVI suggests green cover,
    # relax threshold slightly to avoid fully blank vegetation class.
    if np.sum(classified == 1) == 0 and np.mean(ndvi[valid]) > 0.15:
        classified[(ndvi > 0.05) & (classified == 0)] = 1

    # ------------------------------------------------------------------
    # 6. Global noise reduction via median filter
    # ------------------------------------------------------------------
    try:
        classified = median_filter(classified.astype(np.float32), size=3).astype(np.int8)
    except Exception as e:
        # Non-critical: log and continue with unfiltered classification
        import warnings
        warnings.warn(f"median_filter failed (continuing without smoothing): {e}")

    # ------------------------------------------------------------------
    # 7. Confidence map — per-pixel distance from nearest threshold boundary
    # ------------------------------------------------------------------
    # A pixel right on a threshold boundary has confidence 0.
    # A pixel far from all boundaries has confidence approaching 1.
    # confidence_margin defines the "uncertain zone" width around each boundary.
    with np.errstate(invalid='ignore'):
        dists = [np.abs(ndvi - custom_ndvi)]
        if ndwi is not None:
            dists.append(np.abs(ndwi - custom_ndwi))
        if ndbi is not None:
            dists.append(np.abs(ndbi - custom_ndbi))

        min_boundary_dist = np.minimum.reduce(dists)

    confidence_map = np.zeros(ndvi.shape, dtype=np.float32)
    confidence_map[valid] = np.clip(
        min_boundary_dist[valid] / (confidence_margin + 1e-10),
        0.0, 1.0
    )
    confidence_map[~valid] = np.nan   # No-data pixels have no confidence

    return classified, confidence_map