import numpy as np
from sklearn.ensemble import RandomForestClassifier

def train_refinement_model(ndvi, ndwi, ndbi, labels):
    """
    Trains a lightweight Random Forest model using pseudo-labels from thresholding.
    Self-training approach to refine the classification.
    """
    # Create feature matrix (pixels as samples)
    # Features: NDVI, NDWI, NDBI
    valid_mask = ~np.isnan(ndvi) & ~np.isnan(ndwi) & ~np.isnan(ndbi)
    
    X = np.stack([ndvi[valid_mask], ndwi[valid_mask], ndbi[valid_mask]], axis=1)
    y = labels[valid_mask]
    
    # Subsampling to prevent MemoryError on large images
    # 100,000 samples is usually more than enough for threshold refinement
    max_samples = 100_000
    if X.shape[0] > max_samples:
        indices = np.random.choice(X.shape[0], max_samples, replace=False)
        X = X[indices]
        y = y[indices]

    # Simple Random Forest for pixel-wise refinement
    model = RandomForestClassifier(n_estimators=30, max_depth=8, random_state=42, n_jobs=-1)
    model.fit(X, y)

    
    return model

def predict_refined(ndvi, ndwi, ndbi, model):
    """
    Predicts refined labels using the trained ML model.
    """
    valid_mask = ~np.isnan(ndvi) & ~np.isnan(ndwi) & ~np.isnan(ndbi)
    
    X = np.stack([ndvi[valid_mask], ndwi[valid_mask], ndbi[valid_mask]], axis=1)
    
    refined_labels = np.zeros(ndvi.shape)
    predictions = model.predict(X)
    
    refined_labels[valid_mask] = predictions
    return refined_labels
