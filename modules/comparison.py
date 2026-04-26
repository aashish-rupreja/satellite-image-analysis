import pandas as pd
from modules.stats import compute_stats
from modules.classifier import classify
from modules.adaptive import compute_adaptive_threshold
from modules.ml_model import train_refinement_model, predict_refined

import numpy as np

def compare_classification_methods(ndvi, ndwi, ndbi, ndvi_thresh, ndwi_thresh, ndbi_thresh):
    """
    Compares Fixed, Adaptive, and ML methods using a statistically significant subset
    to ensure performance on massive images.
    """
    valid_mask = ~np.isnan(ndvi) & ~np.isnan(ndwi) & ~np.isnan(ndbi)
    
    # Subsampling for comparison (500k pixels is >99.9% accurate for stats)
    max_pts = 500_000
    if np.sum(valid_mask) > max_pts:
        subset_indices = np.random.choice(np.where(valid_mask.flatten())[0], max_pts, replace=False)
        s_ndvi = ndvi.flatten()[subset_indices]
        s_ndwi = ndwi.flatten()[subset_indices]
        s_ndbi = ndbi.flatten()[subset_indices]
        # For ML training, still need a 'fixed' base on the subset
        s_fixed, _ = classify(s_ndvi, s_ndwi, s_ndbi, ndvi_thresh, ndwi_thresh, ndbi_thresh)
    else:
        s_ndvi, s_ndwi, s_ndbi = ndvi[valid_mask], ndwi[valid_mask], ndbi[valid_mask]
        s_fixed, _ = classify(s_ndvi, s_ndwi, s_ndbi, ndvi_thresh, ndwi_thresh, ndbi_thresh)

    results = []
    
    # 1. Fixed (on subset)
    fixed_stats = compute_stats(s_fixed, s_ndvi)
    results.append({
        "Method": "Fixed Threshold",
        "Vegetation %": fixed_stats["Vegetation %"],
        "Water %": fixed_stats["Water %"],
        "Urban %": fixed_stats["Urban %"]
    })
    
    # 2. Adaptive (on subset)
    a_ndvi = compute_adaptive_threshold(s_ndvi, default_threshold=ndvi_thresh)
    a_ndwi = compute_adaptive_threshold(s_ndwi, default_threshold=ndwi_thresh)
    a_ndbi = compute_adaptive_threshold(s_ndbi, default_threshold=ndbi_thresh)
    
    adaptive_class, _ = classify(s_ndvi, s_ndwi, s_ndbi, a_ndvi, a_ndwi, a_ndbi)
    adaptive_stats = compute_stats(adaptive_class, s_ndvi)
    results.append({
        "Method": "Adaptive Threshold",
        "Vegetation %": adaptive_stats["Vegetation %"],
        "Water %": adaptive_stats["Water %"],
        "Urban %": adaptive_stats["Urban %"]
    })
    
    # 3. ML Refinement (on subset)
    model = train_refinement_model(s_ndvi, s_ndwi, s_ndbi, s_fixed)
    ml_class = predict_refined(s_ndvi, s_ndwi, s_ndbi, model)
    ml_stats = compute_stats(ml_class, s_ndvi)
    results.append({
        "Method": "ML Refinement",
        "Vegetation %": ml_stats["Vegetation %"],
        "Water %": ml_stats["Water %"],
        "Urban %": ml_stats["Urban %"]
    })
    
    return pd.DataFrame(results)


