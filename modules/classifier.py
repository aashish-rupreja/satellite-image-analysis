import numpy as np
from scipy.ndimage import median_filter, binary_dilation, label


def classify(ndvi, ndwi=None, ndbi=None, custom_ndvi=0.2, custom_ndwi=0.25, custom_ndbi=0.05, confidence_margin=0.05):
    """
    Enhanced classification with better generalization for Coastal/Barren areas.
    Priority: Water > Vegetation > Urban > Barren > Other
    """
    classified = np.zeros(ndvi.shape) # 0: Other
    confidence_map = np.ones(ndvi.shape)
    valid = ~np.isnan(ndvi)

    # 1. Improved Water Detection for Coastal Areas
    if ndwi is not None:
        primary_water = (ndwi > custom_ndwi) & valid
        secondary_water = (ndwi > 0.1) & (ndvi < 0.1) & valid
        water_mask = primary_water | secondary_water
        
        # Morphological Dilate for rivers/coastline continuity
        water_mask = binary_dilation(water_mask, iterations=1)
        
        # Connected Component Filter
        labeled_array, num_features = label(water_mask)
        if num_features > 0:
            component_sizes = np.bincount(labeled_array.ravel())
            too_small = component_sizes < 5
            too_small_mask = too_small[labeled_array]
            water_mask[too_small_mask] = False
    else:
        water_mask = np.zeros(ndvi.shape, dtype=bool)

    # 2. Vegetation Detection (Relaxed)
    is_veg = (ndvi > custom_ndvi) & valid
    is_low_veg = (ndvi > 0.1) & (ndvi <= 0.2) & valid
    
    # 3. Urban Detection (Relaxed)
    is_urban = (ndbi > custom_ndbi) & valid if ndbi is not None else np.zeros(ndvi.shape, dtype=bool)

    # 4. Barren Land Detection
    is_barren = (ndvi < 0.1) & (ndwi < 0.1) & valid if ndwi is not None else np.zeros(ndvi.shape, dtype=bool)

    # 5. Priority Application (Water > Veg > Urban > Barren > Other)
    classified[is_barren] = 4
    classified[is_urban] = 3
    classified[is_low_veg] = 1 # Group low veg with main veg for simplicity
    classified[is_veg] = 1
    classified[water_mask] = 2

    # 6. Safety Check: Ensure vegetation doesn't collapse if area is actually vegetated
    if np.sum(classified == 1) == 0 and np.mean(ndvi[valid]) > 0.15:
         classified[(ndvi > 0.05) & (classified == 0)] = 1

    # Global noise reduction
    try:
        classified = median_filter(classified, size=3)
    except:
        pass

    return classified, confidence_map