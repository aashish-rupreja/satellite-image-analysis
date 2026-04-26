import rasterio
import numpy as np


def load_band(path):
    """
    Load a single raster band, mask no-data and collar pixels,
    then apply Landsat Collection 2 Level-2 surface reflectance scaling.

    IMPORTANT: no-data masking must happen BEFORE scaling.
    Applying the L2 formula to a raw no-data DN (e.g. 0 or 65535)
    produces a fake reflectance value that will never match the
    original no-data constant, so the mask would silently miss it.
    """
    with rasterio.open(path) as src:
        # Read as float32 (saves 50% RAM vs float64)
        band = src.read(1).astype(np.float32)
        nodata = src.nodata

        # --- Step 1: Mask no-data BEFORE scaling ---
        if nodata is not None:
            band[band == nodata] = np.nan

        # --- Step 2: Mask image collar (edge zeros common in Landsat) ---
        # Only treat zeros as collar if they dominate the image (>50%).
        # This avoids masking legitimate dark-water pixels in dense scenes.
        zero_fraction = np.sum(band == 0) / band.size
        if zero_fraction > 0.5:
            band[band == 0] = np.nan

        # --- Step 3: Apply Landsat C2 L2 Surface Reflectance scaling ---
        # Formula: SR = DN × 0.0000275 − 0.2  (valid for L2SP products only)
        valid = ~np.isnan(band)
        band[valid] = band[valid] * 2.75e-5 - 0.2

    return band