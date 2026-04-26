import numpy as np
from config import EPSILON

def compute_ndvi(nir, red):
    return np.clip((nir - red) / (np.abs(nir + red) + EPSILON), -1.0, 1.0)

def compute_evi(nir, red, blue):
    """
    EVI = 2.5 * ((NIR - Red) / (NIR + 6 * Red - 7.5 * Blue + 1))
    """
    denominator = (nir + 6.0 * red - 7.5 * blue + 1.0)
    denominator = np.where(denominator == 0, EPSILON, denominator)
    evi = 2.5 * (nir - red) / denominator
    return np.clip(evi, -1.0, 1.0)

def compute_ndwi(green, nir):
    return np.clip((green - nir) / (np.abs(green + nir) + EPSILON), -1.0, 1.0)

def compute_mndwi(green, swir):
    return np.clip((green - swir) / (np.abs(green + swir) + EPSILON), -1.0, 1.0)

def compute_ndbi(swir, nir):
    """
    NDBI = (SWIR - NIR) / (SWIR + NIR)
    """
    return np.clip((swir - nir) / (np.abs(swir + nir) + EPSILON), -1.0, 1.0)