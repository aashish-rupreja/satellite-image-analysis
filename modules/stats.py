import numpy as np

def compute_stats(classified, ndvi):
    """
    Objective 4: Generate accurate statistics by ignoring No-Data areas (NaNs).
    Extended to include Urban (Class 3) and Environmental Score.
    """
    valid_mask = ~np.isnan(ndvi)
    valid_total = np.sum(valid_mask)
    
    if valid_total == 0:
        return {"Vegetation %": 0, "Water %": 0, "Urban %": 0, "Other %": 0, "Environmental Score": 0}

    veg = np.sum((classified == 1) & valid_mask)
    water = np.sum((classified == 2) & valid_mask)
    urban = np.sum((classified == 3) & valid_mask)
    barren = np.sum((classified == 4) & valid_mask)
    other = np.sum((classified == 0) & valid_mask)

    veg_pct = (veg / valid_total) * 100
    water_pct = (water / valid_total) * 100
    urban_pct = (urban / valid_total) * 100
    barren_pct = (barren / valid_total) * 100
    other_pct = (other / valid_total) * 100
    
    # Environmental Score = Vegetation % - Urban %
    env_score = veg_pct - urban_pct

    return {
        "Vegetation %": veg_pct,
        "Water %": water_pct,
        "Urban %": urban_pct,
        "Barren %": barren_pct,
        "Other %": other_pct,
        "Environmental Score": env_score
    }