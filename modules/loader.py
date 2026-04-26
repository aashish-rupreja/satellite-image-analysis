import rasterio
import numpy as np

def load_band(path):
    with rasterio.open(path) as src:
        # Using float32 instead of float64 to save 50% memory
        band = src.read(1).astype(np.float32)

        # Landsat Collection 2 Level 2 Scaling (Reflectance = DN * 0.0000275 - 0.2)
        # Apply only to valid data (non-zero assuming 0 is collar/no-data)
        valid_data = (band != 0)
        band[valid_data] = band[valid_data] * 2.75e-5 - 0.2

        # Get no-data value from metadata
        nodata = src.nodata


        if nodata is not None:
            band[band == nodata] = np.nan

        # Also remove obvious invalid zeros (common in Landsat edges as a collar),
        # but ONLY if a large portion of the image is 0. Otherwise, we might
        # be masking out legitimate dark water pixels in Level 1 data.
        if np.sum(band == 0) > (band.size * 0.5):
            band[band == 0] = np.nan

    return band