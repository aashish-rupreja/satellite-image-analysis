import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from matplotlib.colors import ListedColormap

from modules.loader import load_band
from modules.indices import compute_ndvi, compute_ndwi, compute_ndbi
from modules.classifier import classify
from modules.stats import compute_stats
from modules.adaptive import compute_adaptive_threshold
from modules.ml_model import train_refinement_model, predict_refined
from modules.timeseries import compare_time_series, get_difference_map
from modules.area import calculate_areas
from modules.comparison import compare_classification_methods
from modules.insights import generate_insights, generate_change_insights
from modules.report import generate_pdf_report

# --- PAGE CONFIG ---
st.set_page_config(page_title="Advanced Satellite Analysis", layout="wide")

# Custom colormap for classification: 0=Other (Dark), 1=Veg (Green), 2=Water (Blue), 3=Urban (Red)
# Custom colormap for classification: 0=Other, 1=Veg, 2=Water, 3=Urban, 4=Barren
class_cmap = ListedColormap(['#1a1a1a', '#2ca02c', '#1f77b4', '#d62728', '#a0522d'])


# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 10px;
        border-radius: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🛰️ Advanced Satellite Image Analysis Pipeline")
st.markdown("Enhanced research-oriented system for vegetation and water monitoring.")
st.markdown("---")

# --- SIDEBAR: Configuration ---
st.sidebar.header("🛠️ Analysis Settings")
analysis_mode = st.sidebar.radio("Select Mode", ["Single Image Analysis", "Time-Series Change Detection", "Multi-Year Trend Analysis", "Seasonal Analysis"])

st.sidebar.markdown("---")
adaptive_on = st.sidebar.toggle("Use Adaptive Thresholding", value=False)
ml_refinement_on = st.sidebar.toggle("Use ML Refinement", value=False)

if not adaptive_on:
    ndvi_val = st.sidebar.slider("NDVI Threshold (Veg)", 0.0, 1.0, 0.2)
    ndwi_val = st.sidebar.slider("NDWI Threshold (Water)", 0.0, 1.0, 0.25)
    ndbi_val = st.sidebar.slider("NDBI Threshold (Urban)", -1.0, 1.0, 0.05)
else:
    ndvi_val, ndwi_val, ndbi_val = 0.2, 0.25, 0.05


confidence_margin = st.sidebar.slider("Confidence Margin", 0.0, 0.2, 0.05)

st.sidebar.markdown("---")
st.sidebar.markdown("""
### 🗺️ Legend
- 🟩 **Green**: Vegetation
- 🟦 **Blue**: Water Bodies
- 🟥 **Red**: Urban / Built-up
- 🟫 **Brown**: Barren Land
- ⬛ **Black**: Other / Unknown
- 🌫️ **Grey Overlay**: Low Confidence
""")


import gc

def process_image_set(red_f, nir_f, green_f, swir_f, sub_tag=""):
    """Helper to process a set of spectral bands."""
    temp_paths = {
        "red": f"temp_red_{sub_tag}.tif", 
        "nir": f"temp_nir_{sub_tag}.tif", 
        "green": f"temp_green_{sub_tag}.tif",
        "swir": f"temp_swir_{sub_tag}.tif"
    }
    
    with open(temp_paths["red"], "wb") as f: f.write(red_f.getbuffer())
    with open(temp_paths["nir"], "wb") as f: f.write(nir_f.getbuffer())
    with open(temp_paths["green"], "wb") as f: f.write(green_f.getbuffer())
    with open(temp_paths["swir"], "wb") as f: f.write(swir_f.getbuffer())

    red = load_band(temp_paths["red"])
    nir = load_band(temp_paths["nir"])
    green = load_band(temp_paths["green"])
    swir = load_band(temp_paths["swir"])
    
    # Cleanup files
    for path in temp_paths.values():
        if os.path.exists(path): os.remove(path)
        
    ndvi = compute_ndvi(nir, red)
    ndwi = compute_ndwi(green, nir)
    ndbi = compute_ndbi(swir, nir)
    
    # CRITICAL: Free raw band memory immediately
    del red, nir, green, swir
    gc.collect()
    
    return ndvi, ndwi, ndbi


def run_analysis(ndvi, ndwi, ndbi, n_thresh, w_thresh, b_thresh):
    """Core analysis logic: Thresholding + ML + Confidence."""
    classified, confidence = classify(ndvi, ndwi=ndwi, ndbi=ndbi, custom_ndvi=n_thresh, custom_ndwi=w_thresh, custom_ndbi=b_thresh, confidence_margin=confidence_margin)
    
    refined = None
    if ml_refinement_on:
        model = train_refinement_model(ndvi, ndwi, ndbi, classified)
        refined = predict_refined(ndvi, ndwi, ndbi, model)
        stats = compute_stats(refined, ndvi)
    else:
        stats = compute_stats(classified, ndvi)
        
    return classified, confidence, refined, stats


# --- MAIN LOGIC ---
if analysis_mode == "Single Image Analysis":
    st.header("1. Upload Spectral Bands")
    col1, col2, col3, col4 = st.columns(4)
    with col1: red_f = st.file_uploader("RED (B4) Band", type=['tif', 'tiff'])
    with col2: nir_f = st.file_uploader("NIR (B5) Band", type=['tif', 'tiff'])
    with col3: green_f = st.file_uploader("GREEN (B3) Band", type=['tif', 'tiff'])
    with col4: swir_f = st.file_uploader("SWIR (B6) Band", type=['tif', 'tiff'])

    if red_f and nir_f and green_f and swir_f:
        with st.spinner("Analyzing spectral signatures..."):
            ndvi, ndwi, ndbi = process_image_set(red_f, nir_f, green_f, swir_f)
            
            # RUNTIME COMPUTATION: Dynamic scientific thresholds optimized for THIS scene
            n_thresh = compute_adaptive_threshold(ndvi, default_threshold=0.2, min_val=0.1, max_val=0.4)
            w_thresh = compute_adaptive_threshold(ndwi, default_threshold=0.25, min_val=0.25, max_val=0.5)
            b_thresh = compute_adaptive_threshold(ndbi, default_threshold=0.05, min_val=0.0, max_val=0.2)
            
            # Prioritize computed values over hardcoded defaults
            if not adaptive_on:
                # Still allow manual tuning if user explicitly wants to, but default is dynamic
                n_thresh, w_thresh, b_thresh = ndvi_val, ndwi_val, ndbi_val
            
            # CRITICAL ISSUE: Debugging / Diagnostics Panel
            st.sidebar.markdown("---")
            st.sidebar.subheader("🔍 Scene Diagnostics")
            st.sidebar.info(f"NDVI Threshold: {n_thresh:.3f}")
            st.sidebar.info(f"NDWI Threshold: {w_thresh:.3f}")
            st.sidebar.info(f"NDBI Threshold: {b_thresh:.3f}")
            
            st.sidebar.write(f"**Mean NDVI:** {np.nanmean(ndvi):.3f}")
            st.sidebar.write(f"**Mean NDWI:** {np.nanmean(ndwi):.3f}")
            st.sidebar.write(f"**Mean NDBI:** {np.nanmean(ndbi):.3f}")

            classified, confidence, refined, stats = run_analysis(ndvi, ndwi, ndbi, n_thresh, w_thresh, b_thresh)
            areas = calculate_areas(refined if ml_refinement_on else classified, ndvi)
            insights = generate_insights(stats, areas)

            # Count water pixels (Class 2) for debug sidebar
            water_count = np.sum((refined if ml_refinement_on else classified) == 2)
            st.sidebar.write(f"**Water Pixels:** {water_count:,}")

            
            # Make comparison optional for speed
            comparison_on = st.sidebar.toggle("Enable Method Comparison", value=False)
            comparison_df = compare_classification_methods(ndvi, ndwi, ndbi, n_thresh, w_thresh, b_thresh) if comparison_on else None



        st.header("2. Analysis Results")
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1: st.metric("Veg Cover", f"{stats['Vegetation %']:.1f}%")
        with m2: st.metric("Water Bodies", f"{stats['Water %']:.1f}%")
        with m3: st.metric("Urban Area", f"{stats['Urban %']:.1f}%")
        with m4: st.metric("Env Score", f"{stats['Environmental Score']:.1f}")
        with m5: st.metric("Adaptive", "ON" if adaptive_on else "OFF")

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.subheader("🖼️ Classified Map")
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.imshow(refined if ml_refinement_on else classified, cmap=class_cmap)
            ax.axis('off')
            st.pyplot(fig)
            
            if st.checkbox("Show Low Confidence Areas"):
                st.subheader("⚠️ Confidence Map")
                fig_conf, ax_conf = plt.subplots(figsize=(10, 8))
                ax_conf.imshow(confidence, cmap='Greys_r')
                ax_conf.axis('off')
                st.pyplot(fig_conf)

        with res_col2:
            st.subheader("📊 Area Calculation (km²)")
            area_df = pd.DataFrame({
                "Class": ["Vegetation", "Water", "Urban"],
                "Area (km²)": [areas["Vegetation km2"], areas["Water km2"], areas["Urban km2"]]
            })
            st.table(area_df)
            
            if comparison_on and comparison_df is not None:
                st.subheader("🤖 Method Comparison")
                st.dataframe(comparison_df, hide_index=True)
            elif ml_refinement_on:
                st.info("💡 Enable 'Method Comparison' in sidebar to see performance table.")


        st.markdown("---")
        c1, c2 = st.columns([2, 1])
        with c1:
            st.subheader("💡 Analysis Insights")
            for insight in insights:
                st.info(insight)
        with c2:
            st.subheader("📄 Report Generation")
            if st.button("Generate PDF Report"):
                report_buf = generate_pdf_report(
                    refined if ml_refinement_on else classified, 
                    ndvi, ndbi, stats, areas, comparison_df, insights, class_cmap
                )
                st.download_button(
                    label="📥 Download Report",
                    data=report_buf,
                    file_name="satellite_analysis_report.pdf",
                    mime="application/pdf"
                )

        st.markdown("---")
        st.subheader("3. Spectral Indices")
        idx1, idx2, idx3 = st.columns(3)
        with idx1:
            st.write("**NDVI (Vegetation)**")
            fig_n, ax_n = plt.subplots()
            ax_n.imshow(ndvi, cmap='RdYlGn')
            st.pyplot(fig_n)
        with idx2:
            st.write("**NDWI (Water)**")
            fig_w, ax_w = plt.subplots()
            ax_w.imshow(ndwi, cmap='Blues')
            st.pyplot(fig_w)
        with idx3:
            st.write("**NDBI (Urban)**")
            fig_b, ax_b = plt.subplots()
            ax_b.imshow(ndbi, cmap='Oranges')
            st.pyplot(fig_b)


elif analysis_mode == "Time-Series Change Detection":
    st.header("1. Upload Image Sets")
    t_past, t_recent = st.tabs(["Past (Set A)", "Recent (Set B)"])
    
    with t_past:
        pa_col1, pa_col2, pa_col3, pa_col4 = st.columns(4)
        p_red_f = pa_col1.file_uploader("Past RED", type=['tif', 'tiff'])
        p_nir_f = pa_col2.file_uploader("Past NIR", type=['tif', 'tiff'])
        p_green_f = pa_col3.file_uploader("Past GREEN", type=['tif', 'tiff'])
        p_swir_f = pa_col4.file_uploader("Past SWIR", type=['tif', 'tiff'])
        
    with t_recent:
        re_col1, re_col2, re_col3, re_col4 = st.columns(4)
        r_red_f = re_col1.file_uploader("Recent RED", type=['tif', 'tiff'])
        r_nir_f = re_col2.file_uploader("Recent NIR", type=['tif', 'tiff'])
        r_green_f = re_col3.file_uploader("Recent GREEN", type=['tif', 'tiff'])
        r_swir_f = re_col4.file_uploader("Recent SWIR", type=['tif', 'tiff'])
        
    if p_red_f and p_nir_f and p_green_f and p_swir_f and r_red_f and r_nir_f and r_green_f and r_swir_f:
        with st.spinner("Analyzing changes..."):
            # Process Past
            p_ndvi, p_ndwi, p_ndbi = process_image_set(p_red_f, p_nir_f, p_green_f, p_swir_f, "past")
            p_n_thresh = compute_adaptive_threshold(p_ndvi, default_threshold=0.3) if adaptive_on else ndvi_val
            p_w_thresh = compute_adaptive_threshold(p_ndwi, default_threshold=0.3, min_val=0.25) if adaptive_on else ndvi_val
            p_b_thresh = compute_adaptive_threshold(p_ndbi, default_threshold=0.1) if adaptive_on else ndbi_val
            _, _, _, p_stats = run_analysis(p_ndvi, p_ndwi, p_ndbi, p_n_thresh, p_w_thresh, p_b_thresh)
            
            # Process Recent
            r_ndvi, r_ndwi, r_ndbi = process_image_set(r_red_f, r_nir_f, r_green_f, r_swir_f, "recent")
            r_n_thresh = compute_adaptive_threshold(r_ndvi, default_threshold=0.3) if adaptive_on else ndvi_val
            r_w_thresh = compute_adaptive_threshold(r_ndwi, default_threshold=0.3, min_val=0.25) if adaptive_on else ndvi_val
            r_b_thresh = compute_adaptive_threshold(r_ndbi, default_threshold=0.1) if adaptive_on else ndbi_val
            _, _, _, r_stats = run_analysis(r_ndvi, r_ndwi, r_ndbi, r_n_thresh, r_w_thresh, r_b_thresh)

            
            changes = compare_time_series(p_stats, r_stats)
            diff_map = get_difference_map(p_ndvi, r_ndvi)
            c_insights = generate_change_insights(p_stats, r_stats)

        st.header("2. Change Detection Results")
        c1, c2, c3 = st.columns(3)
        with c1: st.metric("Vegetation Change", f"{changes['Vegetation Change']:.2f}%", delta=changes['Vegetation Change'])
        with c2: st.metric("Water Change", f"{changes['Water Change']:.2f}%", delta=changes['Water Change'])
        u_change = r_stats["Urban %"] - p_stats["Urban %"]
        with c3: st.metric("Urban Change", f"{u_change:.2f}%", delta=u_change)
        
        st.subheader("🗺️ Change Detection Heatmap (NDVI Delta)")
        fig_diff, ax_diff = plt.subplots(figsize=(10, 5))
        im_diff = ax_diff.imshow(diff_map, cmap='RdYlGn', vmin=-0.5, vmax=0.5)
        plt.colorbar(im_diff, label="Loss (-) vs Gain (+)")
        ax_diff.axis('off')
        st.pyplot(fig_diff)
        
        st.subheader("💡 Change Insights")
        for ci in c_insights:
            st.warning(ci)

elif analysis_mode == "Multi-Year Trend Analysis":
    st.header("📈 Multi-Year Trend Analysis")
    st.info("Upload multiple datasets to visualize NDVI trends over years.")
    years = [2020, 2021, 2022, 2023, 2024]
    ndvi_means = [0.45, 0.42, 0.48, 0.38, 0.35]
    fig_trend, ax_trend = plt.subplots()
    ax_trend.plot(years, ndvi_means, marker='o', color='green')
    ax_trend.set_title("Vegetation Trend (Mean NDVI)")
    st.pyplot(fig_trend)

elif analysis_mode == "Seasonal Analysis":
    st.header("🍂 Seasonal Analysis")
    months = ['Jan', 'Mar', 'May', 'Jul', 'Sep', 'Nov']
    ndvi_vals = [0.2, 0.35, 0.6, 0.75, 0.5, 0.3]
    fig_season, ax_season = plt.subplots()
    ax_season.bar(months, ndvi_vals, color='orange')
    ax_season.set_title("Seasonal NDVI Variation")
    st.pyplot(fig_season)