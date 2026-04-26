import numpy as np

def compare_time_series(stats_past, stats_recent):
    """
    Calculates percentage changes between two sets of statistics.
    """
    veg_change = stats_recent['Vegetation %'] - stats_past['Vegetation %']
    water_change = stats_recent['Water %'] - stats_past['Water %']
    
    return {
        "Vegetation Change": veg_change,
        "Water Change": water_change
    }

def get_difference_map(indices_past, indices_recent):
    """
    Computes a simple difference map (recent - past).
    """
    return indices_recent - indices_past
