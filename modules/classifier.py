import numpy as np
from config import NDVI_THRESH, NDWI_THRESH

def classify(ndvi, ndwi=None, custom_ndvi=None, custom_ndwi=None):
    """
    Objective 3: Highlight regions without ML using simple threshold logic.
    """
    # Use UI sliders if provided, else fallback to config defaults
    t_ndvi = custom_ndvi if custom_ndvi is not None else NDVI_THRESH
    t_ndwi = custom_ndwi if custom_ndwi is not None else NDWI_THRESH

    classified = np.zeros(ndvi.shape)
    valid = ~np.isnan(ndvi)

    # Core Logic: Spectral Thresholding
    vegetation = (ndvi > t_ndvi) & valid
    water = (ndwi > t_ndwi) & valid if ndwi is not None else np.zeros(ndvi.shape, dtype=bool)

    # Mapping: 1=Veg, 2=Water, 0=Other
    classified[vegetation] = 1
    classified[water] = 2

    return classified