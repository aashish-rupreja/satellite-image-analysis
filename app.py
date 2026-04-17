import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import os
from modules.loader import load_band
from modules.indices import compute_ndvi, compute_ndwi
from modules.classifier import classify
from modules.stats import compute_stats

# --- PAGE CONFIG ---
st.set_page_config(page_title="Satellite Image Analysis", layout="wide")

st.title("Vegetation and Water Mapping using Spectral Indices")
st.markdown("Automated classification using spectral indices for environmental monitoring.")
st.markdown("---")

# --- SIDEBAR: Configuration & Thresholds ---
st.sidebar.header("🛠️ Analysis Settings")
ndvi_val = st.sidebar.slider("Vegetation Sensitivity (NDVI)", 0.0, 1.0, 0.3)
ndwi_val = st.sidebar.slider("Water Sensitivity (NDWI)", 0.0, 1.0, 0.1)

st.sidebar.markdown("---")
st.sidebar.markdown("""
### 🗺️ Legend
- 🟨 **Yellow/Green**: Vegetation
- 🟦 **Blue**: Water Bodies
- 🟪 **Dark Purple**: Other
""")

# --- STEP 1: UPLOAD ---
st.header("1. Data Input")
col1, col2, col3 = st.columns(3)
with col1:
    red_f = st.file_uploader("Upload RED (B4) Band", type=['tif', 'tiff'])
with col2:
    nir_f = st.file_uploader("Upload NIR (B8/B5) Band", type=['tif', 'tiff'])
with col3:
    green_f = st.file_uploader("Upload GREEN (B3) Band", type=['tif', 'tiff'])

# --- STEP 2: PROCESSING ---
if red_f and nir_f and green_f:
    # Save briefly to disk for rasterio compatibility
    temp_paths = {"red": "temp_red.tif", "nir": "temp_nir.tif", "green": "temp_green.tif"}
    
    with open(temp_paths["red"], "wb") as f: f.write(red_f.getbuffer())
    with open(temp_paths["nir"], "wb") as f: f.write(nir_f.getbuffer())
    with open(temp_paths["green"], "wb") as f: f.write(green_f.getbuffer())

    # Processing Pipeline
    with st.spinner("Processing spectral data..."):
        red = load_band(temp_paths["red"])
        nir = load_band(temp_paths["nir"])
        green = load_band(temp_paths["green"])
        
        ndvi = compute_ndvi(nir, red)
        ndwi = compute_ndwi(green, nir)
        
        # FIXED: Passing slider values (ndvi_val, ndwi_val) to the classifier
        classified = classify(ndvi, ndwi=ndwi, custom_ndvi=ndvi_val, custom_ndwi=ndwi_val)
        stats = compute_stats(classified, ndvi)

    # --- STEP 3: RESULTS ---
    st.header("2. Analysis Results")
    res1, res2 = st.columns([1, 2])
    
    with res1:
        st.subheader("📊 Statistics")
        st.write(f"**Vegetation Cover:** {stats['Vegetation %']:.2f}%")
        st.write(f"**Water Bodies:** {stats['Water %']:.2f}%")
        
        # Pie Chart
        fig_pie, ax_pie = plt.subplots(figsize=(4, 4))
        labels = ['Vegetation', 'Water', 'Other']
        values = [stats['Vegetation %'], stats['Water %'], 100 - (stats['Vegetation %'] + stats['Water %'])]
        colors = ['#2ca02c', '#1f77b4', '#440154'] # Matched to Viridis colors
        
        ax_pie.pie(values, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors, textprops={'color':"w"})
        fig_pie.patch.set_facecolor('#0e1117') # Match Streamlit dark theme if applicable
        ax_pie.axis('equal')
        st.pyplot(fig_pie)

    with res2:
        st.subheader("🖼️ Classified Map")
        fig, ax = plt.subplots(figsize=(10, 7))
        im = ax.imshow(classified, cmap='viridis')
        ax.axis('off')
        # Add a colorbar for professional look
        plt.colorbar(im, ax=ax, ticks=[0, 1, 2], label="0: Other | 1: Vegetation | 2: Water")
        st.pyplot(fig)

    # --- STEP 4: INDEX COMPARISON (Major Project Requirement) ---
    st.markdown("---")
    st.header("3. Spectral Index Visualization")
    idx1, idx2 = st.columns(2)
    with idx1:
        st.subheader("NDVI (Vegetation)")
        fig_nv, ax_nv = plt.subplots()
        ax_nv.imshow(ndvi, cmap='RdYlGn')
        ax_nv.axis('off')
        st.pyplot(fig_nv)
    with idx2:
        st.subheader("NDWI (Water)")
        fig_nw, ax_nw = plt.subplots()
        ax_nw.imshow(ndwi, cmap='Blues')
        ax_nw.axis('off')
        st.pyplot(fig_nw)

    # Cleanup temp files
    for path in temp_paths.values():
        if os.path.exists(path):
            os.remove(path)
else:
    st.info("👋 Welcome! Please upload your satellite bands to begin the analysis.")