import os
import tempfile
import rasterio

import numpy as np

def export_to_geotiff(classified_array, transform, crs):
    """
    Exports a 2D classified numpy array to an in-memory GeoTIFF file 
    and returns the byte content, so it can be downloaded via Streamlit.
    """
    fd, path = tempfile.mkstemp(suffix=".tif")
    os.close(fd)
    
    # Cast to uint8 to safely support 255 as nodata
    classified_array = classified_array.astype(np.uint8)
    height, width = classified_array.shape
    
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=1,
        dtype=rasterio.uint8,
        crs=crs,
        transform=transform,
        nodata=255
    ) as dst:
        dst.write(classified_array, 1)
        
        # Embed a colormap so it renders with colors in GIS software
        cmap = {
            1: (44, 160, 44, 255),   # Green - Vegetation
            2: (31, 119, 180, 255),  # Blue - Water
            3: (214, 39, 40, 255),   # Red - Urban
            4: (140, 86, 75, 255),   # Brown - Barren
            255: (0, 0, 0, 0)        # Transparent - NoData
        }
        dst.write_colormap(1, cmap)
        
    with open(path, "rb") as f:
        data = f.read()
        
    os.remove(path)
    return data
