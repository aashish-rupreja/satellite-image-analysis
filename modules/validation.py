import rasterio
from rasterio.warp import reproject, Resampling
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

# --- ESRI 10m Land Cover Mapping (9-class system) ---
# 1 = Water, 2 = Trees, 4 = Flooded Vegetation, 5 = Crops, 
# 7 = Built Area, 8 = Bare Ground, 9 = Snow/Ice, 10 = Clouds, 11 = Rangeland

# Our Project Classes:
# 0 = Other/Unknown, 1 = Vegetation, 2 = Water, 3 = Urban, 4 = Barren

ESRI_TO_PROJECT_MAP = {
    1: 2,   # Water -> Water
    2: 1,   # Trees -> Vegetation
    4: 1,   # Flooded Vegetation -> Vegetation
    5: 1,   # Crops -> Vegetation
    7: 3,   # Built Area -> Urban
    8: 4,   # Bare Ground -> Barren
    9: 0,   # Snow/Ice -> Other (Ignore)
    10: 0,  # Clouds -> Other (Ignore)
    11: 1   # Rangeland -> Vegetation
}

def load_and_align_ground_truth(gt_path, ref_shape, ref_transform, ref_crs):
    """
    Load ground truth raster (e.g. 10m ESRI) and resample/align it 
    perfectly to the reference (30m Landsat) raster grid.
    """
    # Initialize an empty array matching the Landsat shape
    aligned_gt = np.zeros(ref_shape, dtype=np.uint8)
        
    with rasterio.open(gt_path) as gt_src:
        # Reproject ground truth directly into the Landsat array shape/CRS
        reproject(
            source=rasterio.band(gt_src, 1),
            destination=aligned_gt,
            src_transform=gt_src.transform,
            src_crs=gt_src.crs,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            resampling=Resampling.nearest  # MUST be nearest for categorical labels!
        )
        
    return aligned_gt

def map_esri_to_project(gt_array):
    """Translate ESRI class values into our 0-4 class scale."""
    mapped = np.zeros_like(gt_array, dtype=np.int8)
    for esri_val, our_val in ESRI_TO_PROJECT_MAP.items():
        mapped[gt_array == esri_val] = our_val
    return mapped

def compute_accuracy_metrics(classified_arr, gt_arr, ndvi_arr):
    """
    Compare our classified output against the mapped ground truth.
    Returns Overall Accuracy, Kappa, and Confusion Matrix.
    """
    # Evaluate pixels where Ground Truth has valid data (1, 2, 3, 4)
    # AND where the Landsat image actually has data (not NaN)
    valid_mask = (gt_arr > 0) & ~np.isnan(ndvi_arr)
    
    y_true = gt_arr[valid_mask].flatten()
    y_pred = classified_arr[valid_mask].flatten()
    
    if len(y_true) == 0:
        return None
        
    oa = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[1, 2, 3, 4])
    
    return {
        "Overall Accuracy": oa * 100.0,
        "Kappa Coefficient": kappa,
        "Confusion Matrix": cm,
        "Valid Pixels Evaluated": len(y_true)
    }
