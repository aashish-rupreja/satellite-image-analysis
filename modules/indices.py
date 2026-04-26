import numpy as np
from config import EPSILON

def compute_ndvi(nir, red):
    return np.clip((nir - red) / (nir + red + EPSILON), -1.0, 1.0)

def compute_ndwi(green, nir):
    return np.clip((green - nir) / (green + nir + EPSILON), -1.0, 1.0)

def compute_mndwi(green, swir):
    return np.clip((green - swir) / (green + swir + EPSILON), -1.0, 1.0)

def compute_ndbi(swir, nir):
    """
    NDBI = (SWIR - NIR) / (SWIR + NIR)
    """
    return np.clip((swir - nir) / (swir + nir + EPSILON), -1.0, 1.0)