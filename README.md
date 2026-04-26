# 🛰️ Advanced Satellite Image Analysis Pipeline

An intelligent, research-oriented satellite image processing system designed specifically for **Landsat 8/9 Collection 2 Level-2** data. This tool provides automated spectral index calculation, multi-class land cover classification, and environmental monitoring features.

## 🚀 Key Features

*   **Spectral Indices**: Automatic computation of NDVI (Vegetation), NDWI (Water), and NDBI (Urban/Built-up).
*   **Intelligent Classification**: 5-class detection system (Water, Vegetation, Urban, Barren Land, Other) with a strict priority hierarchy.
*   **Advanced Water Detection**: Specialized logic for narrow rivers using morphological dilation and connected-component filtering.
*   **Adaptive Thresholding**: Runtime Otsu-based thresholding that adapts to specific scene characteristics (Forest, Urban, or Coastal).
*   **ML Refinement**: Lightweight Random Forest pipeline that uses threshold results as pseudo-labels to refine classification boundaries.
*   **Environmental Monitoring**:
    *   **Time-Series Detection**: Compare two scenes to generate change heatmaps and loss/gain metrics.
    *   **Area Calculation**: Physical area computation in km² based on 30m resolution.
    *   **Environmental Score**: Qualitative health metrics based on vegetation vs. urban density.
*   **Scientific Reporting**: Generate and download professional PDF reports of the analysis results.

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- [Landsat 8/9 Level-2 (C2 L2)](https://www.usgs.gov/landsat-missions/landsat-collection-2-level-2-science-products) data files (.TIF).

### Install Dependencies
Run the following command to install the required libraries:
```bash
pip install streamlit rasterio numpy pandas matplotlib scikit-learn scipy
```

## 💻 How to Run

1. Clone or download this repository.
2. Navigate to the project directory:
   ```bash
   cd satellite-image-analysis-main
   ```
3. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```
4. Open the provided Local URL (usually `http://localhost:8501`) in your web browser.

## 📁 Data Requirements
This system is optimized for **Landsat 8/9 Surface Reflectance** data. You must upload 4 bands for full functionality:
*   **RED (Band 4)**
*   **NIR (Band 5)**
*   **GREEN (Band 3)**
*   **SWIR (Band 6)**

The system automatically applies the required scaling factors ($SR = DN \times 0.0000275 - 0.2$) during the loading phase.

## 🧠 Memory Optimization
This tool is built to handle high-resolution satellite imagery (60MP+) on standard hardware:
*   Uses `float32` precision to reduce RAM usage by 50%.
*   Implements manual garbage collection after spectral index calculation.
*   Uses spatial subsampling for ML training and method comparisons to ensure speed.

## 🗺️ Legend
*   🟩 **Green**: Vegetation
*   🟦 **Blue**: Water Bodies
*   🟥 **Red**: Urban / Built-up
*   🟫 **Brown**: Barren Land / Bare Soil
*   ⬛ **Black**: Other / Unknown
*   🌫️ **Grey Overlay**: Low confidence areas (near-threshold)

---
*Created for advanced environmental monitoring and satellite research.*
