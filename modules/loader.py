import rasterio
import numpy as np

def load_band(path):
    with rasterio.open(path) as src:
        band = src.read(1).astype(float)

        # Get no-data value from metadata
        nodata = src.nodata

        if nodata is not None:
            band[band == nodata] = np.nan

        # Also remove obvious invalid zeros (very common in Landsat edges)
        band[band == 0] = np.nan

    return band