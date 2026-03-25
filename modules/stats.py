import numpy as np

def compute_stats(classified):
    total = classified.size
    veg = np.sum(classified == 1)
    water = np.sum(classified == 2)

    return {
        "Vegetation %": (veg / total) * 100,
        "Water %": (water / total) * 100
    }