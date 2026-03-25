import numpy as np
from config import NDVI_THRESH, NDWI_THRESH, MNDWI_THRESH

def classify(ndvi, ndwi=None, mndwi=None):
    classified = np.zeros(ndvi.shape)

    # Ignore NaNs
    valid = ~np.isnan(ndvi)

    vegetation = (ndvi > NDVI_THRESH) & valid

    if mndwi is not None:
        water = (mndwi > MNDWI_THRESH) & valid
    elif ndwi is not None:
        water = (ndwi > NDWI_THRESH) & valid
    else:
        water = np.zeros(ndvi.shape, dtype=bool)

    classified[vegetation] = 1
    classified[water] = 2

    return classified