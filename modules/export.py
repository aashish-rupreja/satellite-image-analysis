import os
import tempfile
import rasterio

def export_to_geotiff(classified_array, transform, crs):
    """
    Exports a 2D classified numpy array to an in-memory GeoTIFF file 
    and returns the byte content, so it can be downloaded via Streamlit.
    """
    fd, path = tempfile.mkstemp(suffix=".tif")
    os.close(fd)
    
    height, width = classified_array.shape
    
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=1,
        dtype=classified_array.dtype,
        crs=crs,
        transform=transform,
        nodata=255
    ) as dst:
        dst.write(classified_array, 1)
        
    with open(path, "rb") as f:
        data = f.read()
        
    os.remove(path)
    return data
