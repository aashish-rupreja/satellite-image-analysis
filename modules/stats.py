import numpy as np

def compute_stats(classified, ndvi):
    """
    Objective 4: Generate accurate statistics by ignoring No-Data areas (NaNs).
    """
    # Create a mask of valid pixels (where the sensor actually captured Earth data)
    valid_mask = ~np.isnan(ndvi)
    valid_total = np.sum(valid_mask)
    
    if valid_total == 0:
        return {"Vegetation %": 0, "Water %": 0, "Other %": 0}

    # Calculation logic: Only count pixels that are valid AND match the class
    veg = np.sum((classified == 1) & valid_mask)
    water = np.sum((classified == 2) & valid_mask)
    other = np.sum((classified == 0) & valid_mask)

    return {
        "Vegetation %": (veg / valid_total) * 100,
        "Water %": (water / valid_total) * 100,
        "Other %": (other / valid_total) * 100
    }