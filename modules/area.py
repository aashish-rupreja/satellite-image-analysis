import numpy as np

def calculate_areas(classified, ndvi, pixel_size=30):
    """
    Calculate area for each class in km2.
    Pixel size is 30m x 30m by default (Landsat).
    """
    valid_mask = ~np.isnan(ndvi)
    
    # Area of one pixel in km2
    pixel_area_km2 = (pixel_size * pixel_size) / 1_000_000.0
    
    veg_pixels = np.sum((classified == 1) & valid_mask)
    water_pixels = np.sum((classified == 2) & valid_mask)
    urban_pixels = np.sum((classified == 3) & valid_mask)
    
    return {
        "Vegetation km2": veg_pixels * pixel_area_km2,
        "Water km2": water_pixels * pixel_area_km2,
        "Urban km2": urban_pixels * pixel_area_km2
    }
