import numpy as np
from config import NDVI_THRESH, NDWI_THRESH, MNDWI_THRESH

def classify(ndvi, ndwi=None, mndwi=None, custom_ndvi=None, custom_ndwi=None):
    # Use custom thresholds if provided (from sliders), otherwise use config defaults
    t_ndvi = custom_ndvi if custom_ndvi is not None else NDVI_THRESH
    t_ndwi = custom_ndwi if custom_ndwi is not None else NDWI_THRESH
    t_mndwi = custom_ndwi if custom_ndwi is not None else MNDWI_THRESH

    classified = np.zeros(ndvi.shape)
    valid = ~np.isnan(ndvi)

    vegetation = (ndvi > t_ndvi) & valid

    if mndwi is not None:
        water = (mndwi > t_mndwi) & valid
    elif ndwi is not None:
        water = (ndwi > t_ndwi) & valid
    else:
        water = np.zeros(ndvi.shape, dtype=bool)

    classified[vegetation] = 1
    classified[water] = 2

    return classified