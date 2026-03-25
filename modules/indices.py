import numpy as np
from config import EPSILON

def compute_ndvi(nir, red):
    return (nir - red) / (nir + red + EPSILON)

def compute_ndwi(green, nir):
    return (green - nir) / (green + nir + EPSILON)

def compute_mndwi(green, swir):
    return (green - swir) / (green + swir + EPSILON)