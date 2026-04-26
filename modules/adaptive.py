import numpy as np
from skimage.filters import threshold_otsu

def compute_adaptive_threshold(data, default_threshold=0.3, min_val=None, max_val=None):
    """
    Computes a robust adaptive threshold using Otsu's method with science-based constraints.
    """
    valid_data = data[~np.isnan(data)]
    
    if valid_data.size == 0:
        return default_threshold
    
    try:
        thresh = threshold_otsu(valid_data)
        
        # Apply constraints for realistic classification
        if min_val is not None:
            thresh = max(thresh, min_val)
        if max_val is not None:
            thresh = min(thresh, max_val)
            
        return thresh
    except ValueError:
        return default_threshold


