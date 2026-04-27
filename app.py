import gc
import os
import tempfile
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.colors import ListedColormap

from config import NDVI_THRESH, NDWI_THRESH, NDBI_THRESH
from modules.loader import load_band
from modules.indices import compute_ndvi, compute_ndwi, compute_ndbi, compute_evi, compute_mndwi
from modules.classifier import classify
from modules.stats import compute_stats
from modules.adaptive import compute_adaptive_threshold
from modules.ml_model import train_refinement_model, predict_refined
from modules.timeseries import compare_time_series, get_difference_map
from modules.area import calculate_areas
from modules.comparison import compare_classification_methods
from modules.insights import generate_insights, generate_change_insights
from modules.report import generate_pdf_report
from modules.export import export_to_geotiff
from modules.mapping import generate_interactive_map, generate_continuous_map
from streamlit_folium import st_folium
from modules.validation import load_and_align_ground_truth, map_esri_to_project, compute_accuracy_metrics

# --- PAGE CONFIG ---
st.set_page_config(page_title="Advanced Satellite Analysis", layout="wide")

# Colormap: 0=Other (Dark), 1=Veg (Green), 2=Water (Blue), 3=Urban (Red), 4=Barren (Brown)
class_cmap = ListedColormap(['#1a1a1a', '#2ca02c', '#1f77b4', '#d62728', '#a0522d'])

# --- CUSTOM CSS & THEMING ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Space Grotesk', sans-serif;
    }
    
    .stMetric {
        background: rgba(18, 26, 47, 0.6);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 15px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    
    /* Make the interactive map container look sleeker */
    iframe {
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.5);
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🛰️ Advanced Satellite Image Analysis Pipeline")
st.markdown("Enhanced research-oriented system for vegetation and water monitoring.")
st.markdown("---")

# --- SIDEBAR: Configuration ---
st.sidebar.header("🛠️ Analysis Settings")
analysis_mode = st.sidebar.radio(
    "Select Mode",
    ["Single Image Analysis", "Time-Series Change Detection",
     "Multi-Year Trend Analysis", "Seasonal Analysis"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("🧮 Index Selection")
veg_index = st.sidebar.selectbox("Vegetation Index", ["NDVI", "EVI"])
water_index = st.sidebar.selectbox("Water Index", ["NDWI", "MNDWI"])

st.sidebar.markdown("---")
adaptive_on      = st.sidebar.toggle("Use Adaptive Thresholding", value=False)
ml_refinement_on = st.sidebar.toggle("Use ML Refinement", value=False)

if not adaptive_on:
    # Default values come from config.py (single source of truth)
    ndvi_val = st.sidebar.slider(f"{veg_index} Threshold",   0.0,  1.0, NDVI_THRESH)
    ndwi_val = st.sidebar.slider(f"{water_index} Threshold", -1.0, 1.0, NDWI_THRESH)   # full valid range
    ndbi_val = st.sidebar.slider("NDBI Threshold (Urban)", -1.0, 1.0, NDBI_THRESH)
else:
    ndvi_val, ndwi_val, ndbi_val = NDVI_THRESH, NDWI_THRESH, NDBI_THRESH

confidence_margin = st.sidebar.slider("Confidence Margin", 0.0, 0.2, 0.05)

gt_f = None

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


# ---------------------------------------------------------------------------
# Helper: validate that all uploaded bands share the same spatial dimensions
# ---------------------------------------------------------------------------
def _validate_band_shapes(bands: dict) -> None:
    """
    Raise ValueError with a clear message if any band has a different shape.
    Call this after loading all bands and before computing indices.
    """
    shapes = {name: arr.shape for name, arr in bands.items()}
    unique_shapes = set(shapes.values())
    if len(unique_shapes) > 1:
        detail = ", ".join(f"{n}: {s}" for n, s in shapes.items())
        raise ValueError(
            f"Band dimension mismatch — all bands must cover the same area "
            f"at the same resolution.\n  Detected shapes: {detail}"
        )


# ---------------------------------------------------------------------------
# Helper: write uploaded files to a temp directory, load bands, return indices
# ---------------------------------------------------------------------------
@st.cache_data(max_entries=2, show_spinner=False)
def process_image_set(blue_f, green_f, red_f, nir_f, swir_f, sub_tag=""):
    """
    Save uploaded band files to an OS-managed temp directory, load them with
    rasterio, compute spectral indices, then release raw band memory.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = {
            "blue": os.path.join(tmpdir, f"blue_{sub_tag}.tif"),
            "green":os.path.join(tmpdir, f"green_{sub_tag}.tif"),
            "red":  os.path.join(tmpdir, f"red_{sub_tag}.tif"),
            "nir":  os.path.join(tmpdir, f"nir_{sub_tag}.tif"),
            "swir": os.path.join(tmpdir, f"swir_{sub_tag}.tif"),
        }
        # Auto-detect based on filename to prevent user upload errors
        # If the user drags B4 into the BLUE slot by mistake, we catch it!
        files_list = [blue_f, green_f, red_f, nir_f, swir_f]
        mapped_files = {}
        
        for f in files_list:
            name = f.name.upper()
            if "_B2" in name or "B2.TIF" in name: mapped_files["blue"] = f
            elif "_B3" in name or "B3.TIF" in name: mapped_files["green"] = f
            elif "_B4" in name or "B4.TIF" in name: mapped_files["red"] = f
            elif "_B5" in name or "B5.TIF" in name: mapped_files["nir"] = f
            elif "_B6" in name or "B6.TIF" in name: mapped_files["swir"] = f
            elif "_B7" in name or "B7.TIF" in name: 
                if "swir" not in mapped_files: mapped_files["swir"] = f
                
        # If auto-detect fails (e.g. files were renamed to 'band1.tif'), fallback to positional order
        if len(mapped_files) < 5:
            mapped_files = {
                "blue": blue_f, "green": green_f, "red": red_f, 
                "nir": nir_f, "swir": swir_f
            }

        for key in paths:
            with open(paths[key], "wb") as fh:
                fh.write(mapped_files[key].getbuffer())

        blue  = load_band(paths["blue"])
        green = load_band(paths["green"])
        red   = load_band(paths["red"])
        nir   = load_band(paths["nir"])
        swir  = load_band(paths["swir"])

        import rasterio
        with rasterio.open(paths["red"]) as src:
            ref_shape = src.shape
            ref_transform = src.transform
            ref_crs = src.crs

    # Validate all bands share the same spatial dimensions
    _validate_band_shapes({"BLUE": blue, "GREEN": green, "RED": red, "NIR": nir, "SWIR": swir})

    ndvi = compute_ndvi(nir, red)
    evi  = compute_evi(nir, red, blue)
    ndwi = compute_ndwi(green, nir)
    mndwi = compute_mndwi(green, swir)
    ndbi = compute_ndbi(swir, nir)

    # Free raw band arrays immediately — indices are all we need downstream
    del blue, green, red, nir, swir
    gc.collect()

    return ndvi, evi, ndwi, mndwi, ndbi, ref_shape, ref_transform, ref_crs

@st.cache_data(max_entries=2, show_spinner=False)
def process_ground_truth(gt_file, ref_shape, _ref_transform, _ref_crs):
    """Saves GT to temp file, aligns it to Landsat grid, and maps classes."""
    with tempfile.TemporaryDirectory() as v_tmpdir:
        gt_path = os.path.join(v_tmpdir, "gt.tif")
        with open(gt_path, "wb") as f:
            f.write(gt_file.getbuffer())
        
        aligned_gt = load_and_align_ground_truth(gt_path, ref_shape, _ref_transform, _ref_crs)
        return map_esri_to_project(aligned_gt)


# ---------------------------------------------------------------------------
# Core analysis: thresholding → optional ML refinement → stats
# ---------------------------------------------------------------------------
@st.cache_data(max_entries=5, show_spinner=False)
def run_analysis(ndvi, ndwi, ndbi, n_thresh, w_thresh, b_thresh, ml_refinement_on, confidence_margin, true_ndwi=None):
    """Classify, optionally refine with RF, and compute statistics."""
    classified, confidence = classify(
        ndvi, ndwi=ndwi, ndbi=ndbi,
        custom_ndvi=n_thresh, custom_ndwi=w_thresh, custom_ndbi=b_thresh,
        confidence_margin=confidence_margin, true_ndwi=true_ndwi
    )

    refined = None
    if ml_refinement_on:
        model   = train_refinement_model(ndvi, ndwi, ndbi, classified)
        refined = predict_refined(ndvi, ndwi, ndbi, model)
        stats   = compute_stats(refined, ndvi)
    else:
        stats = compute_stats(classified, ndvi)

    return classified, confidence, refined, stats

@st.cache_data(max_entries=2, show_spinner=False)
def get_cached_pdf_report(classified_arr, ndvi_arr, ndbi_arr, stats_dict, areas_dict, comp_df, insights_list, _cmap):
    return generate_pdf_report(classified_arr, ndvi_arr, ndbi_arr, stats_dict, areas_dict, comp_df, insights_list, _cmap)

@st.cache_data(max_entries=2, show_spinner=False)
def get_cached_geotiff(classified_arr, _transform, _crs):
    return export_to_geotiff(classified_arr, _transform, _crs)


# ===========================================================================
# MAIN LOGIC — mode routing
# ===========================================================================
if analysis_mode == "Single Image Analysis":
    st.header("1. Upload Imagery & Ground Truth")
    col1, col2, col3 = st.columns(3)
    with col1: blue_f  = st.file_uploader("BLUE (B2)", type=['tif', 'tiff'])
    with col2: green_f = st.file_uploader("GREEN (B3)", type=['tif', 'tiff'])
    with col3: red_f   = st.file_uploader("RED (B4)",  type=['tif', 'tiff'])
    
    col4, col5, col6 = st.columns(3)
    with col4: nir_f   = st.file_uploader("NIR (B5)",  type=['tif', 'tiff'])
    with col5: swir_f  = st.file_uploader("SWIR (B6)", type=['tif', 'tiff'])
    with col6: gt_f    = st.file_uploader("Esri 10m Ground Truth (Mandatory)", type=['tif', 'tiff'])

    if blue_f and green_f and red_f and nir_f and swir_f and gt_f:
        try:
            with st.spinner("Analyzing spectral signatures..."):
                ndvi, evi, ndwi, mndwi, ndbi, ref_shape, ref_transform, ref_crs = process_image_set(blue_f, green_f, red_f, nir_f, swir_f)

                selected_veg = evi if veg_index == "EVI" else ndvi
                selected_water = mndwi if water_index == "MNDWI" else ndwi

                # Dynamic thresholds (adaptive) or manual (slider)
                n_thresh = compute_adaptive_threshold(selected_veg, default_threshold=0.2, min_val=0.1, max_val=0.4)
                w_thresh = compute_adaptive_threshold(selected_water, default_threshold=0.25, min_val=0.25, max_val=0.5)
                b_thresh = compute_adaptive_threshold(ndbi, default_threshold=0.05, min_val=0.0, max_val=0.2)

                if not adaptive_on:
                    n_thresh, w_thresh, b_thresh = ndvi_val, ndwi_val, ndbi_val

                # Sidebar diagnostics
                st.sidebar.markdown("---")
                st.sidebar.subheader("🔍 Scene Diagnostics")
                st.sidebar.info(f"{veg_index} Threshold: {n_thresh:.3f}")
                st.sidebar.info(f"{water_index} Threshold: {w_thresh:.3f}")
                st.sidebar.info(f"NDBI Threshold: {b_thresh:.3f}")
                st.sidebar.write(f"**Mean {veg_index}:** {np.nanmean(selected_veg):.3f}")
                st.sidebar.write(f"**Mean {water_index}:** {np.nanmean(selected_water):.3f}")
                st.sidebar.write(f"**Mean NDBI:** {np.nanmean(ndbi):.3f}")

                classified, confidence, refined, stats = run_analysis(
                    selected_veg, selected_water, ndbi, n_thresh, w_thresh, b_thresh, ml_refinement_on, confidence_margin, true_ndwi=ndwi
                )
                areas   = calculate_areas(refined if ml_refinement_on else classified, selected_veg)
                insights = generate_insights(stats, areas)

                # --- PHASE 2: VALIDATION ---
                val_metrics = None
                if gt_f is not None:
                    with st.spinner("Aligning Ground Truth and computing accuracy..."):
                        mapped_gt = process_ground_truth(gt_f, ref_shape, ref_transform, ref_crs)
                        final_class = refined if ml_refinement_on else classified
                        val_metrics = compute_accuracy_metrics(final_class, mapped_gt, selected_veg)

                water_count = np.sum((refined if ml_refinement_on else classified) == 2)
                st.sidebar.write(f"**Water Pixels:** {water_count:,}")

                comparison_on = st.sidebar.toggle("Enable Method Comparison", value=False)
                comparison_df = (
                    compare_classification_methods(ndvi, ndwi, ndbi, n_thresh, w_thresh, b_thresh)
                    if comparison_on else None
                )

        except ValueError as ve:
            st.error(f"❌ Input Error: {ve}")
            st.stop()
        except Exception as e:
            st.error(f"❌ An unexpected error occurred during processing: {e}")
            st.stop()

        st.header("2. Analysis Results")
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1: st.metric("Veg Cover",    f"{stats['Vegetation %']:.1f}%")
        with m2: st.metric("Water Bodies", f"{stats['Water %']:.1f}%")
        with m3: st.metric("Urban Area",   f"{stats['Urban %']:.1f}%")
        with m4: st.metric("Env Score",    f"{stats['Environmental Score']:.1f}")
        with m5: st.metric("Adaptive",     "ON" if adaptive_on else "OFF")

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.subheader("🗺️ Interactive Classified Map")
            final_class = refined if ml_refinement_on else classified
            
            # Map classes to Hex Colors for Folium
            cmap_hex = {
                0: "#00000000", 
                1: "#2ca02c",   
                2: "#1f77b4",   
                3: "#d62728",   
                4: "#a0522d"    
            }
            
            with st.spinner("Rendering interactive map..."):
                m = generate_interactive_map(final_class, ref_transform, ref_crs, cmap_hex)
                st_folium(m, use_container_width=True, height=600, returned_objects=[])

            if st.checkbox("Show Low Confidence Areas"):
                st.subheader("⚠️ Confidence Map")
                st.caption("Darker = lower confidence (pixel close to a threshold boundary)")
                fig_conf, ax_conf = plt.subplots(figsize=(10, 8))
                ax_conf.imshow(confidence, cmap='Greys_r', vmin=0, vmax=1)
                ax_conf.axis('off')
                st.pyplot(fig_conf)
                plt.close(fig_conf)

        with res_col2:
            st.subheader("📊 Area Calculation (km²)")
            area_df = pd.DataFrame({
                "Class":    ["Vegetation", "Water", "Urban"],
                "Area (km²)": [areas["Vegetation km2"], areas["Water km2"], areas["Urban km2"]]
            })
            st.table(area_df)

            if comparison_on and comparison_df is not None:
                st.subheader("🤖 Method Comparison")
                st.dataframe(comparison_df, hide_index=True)
            elif ml_refinement_on:
                st.info("💡 Enable 'Method Comparison' in sidebar to see performance table.")

        if val_metrics is not None:
            st.markdown("---")
            st.subheader("✅ Accuracy Validation (vs Esri Ground Truth)")
            v1, v2 = st.columns(2)
            with v1:
                st.metric("Overall Accuracy", f"{val_metrics['Overall Accuracy']:.2f}%")
                st.metric("Kappa Coefficient", f"{val_metrics['Kappa Coefficient']:.4f}")
                st.write(f"*Evaluated on {val_metrics['Valid Pixels Evaluated']:,} valid pixels*")
            with v2:
                st.write("**Confusion Matrix**")
                cm_df = pd.DataFrame(
                    val_metrics['Confusion Matrix'],
                    index=["Actual Veg", "Actual Water", "Actual Urban", "Actual Barren"],
                    columns=["Pred Veg", "Pred Water", "Pred Urban", "Pred Barren"]
                )
                st.dataframe(cm_df)
        elif gt_f is not None:
            st.markdown("---")
            st.error("❌ **Validation Failed:** The uploaded Ground Truth file does not geographically overlap with the Landsat imagery. Please ensure you downloaded the correct geographic tile.")

        st.markdown("---")
        c1, c2 = st.columns([2, 1])
        with c1:
            st.subheader("💡 Analysis Insights")
            for insight in insights:
                st.info(insight)
        with c2:
            st.subheader("📄 Export Results")
            if st.checkbox("Enable PDF Generation"):
                with st.spinner("Generating PDF..."):
                    report_buf = get_cached_pdf_report(
                        refined if ml_refinement_on else classified,
                        selected_veg, ndbi, stats, areas, comparison_df, insights, class_cmap
                    )
                st.download_button(
                    label="📥 Download PDF Report",
                    data=report_buf,
                    file_name="satellite_analysis_report.pdf",
                    mime="application/pdf"
                )
                
            if st.checkbox("Enable GeoTIFF Export"):
                with st.spinner("Preparing GeoTIFF..."):
                    tiff_buf = get_cached_geotiff(
                        refined if ml_refinement_on else classified, 
                        ref_transform, 
                        ref_crs
                    )
                st.download_button(
                    label="📥 Download GeoTIFF Map",
                    data=tiff_buf,
                    file_name="classified_map.tif",
                    mime="image/tiff"
                )

        # --- Prepare Visualizations (Masking Anomalies) ---
        final_class = refined if ml_refinement_on else classified
        
        veg_vis = selected_veg.copy()
        veg_vis[final_class == 2] = np.nan # Hide water from Veg map
        
        ndbi_vis = ndbi.copy()
        ndbi_vis[final_class == 2] = np.nan # Hide water from Urban map
        
        water_vis = selected_water.copy()
        # Fix the deep ocean anomaly (negative MNDWI) for visualization purposes
        anomaly_mask = (final_class == 2) & (water_vis < 0)
        valid_water = water_vis[(final_class == 2) & (water_vis > 0)]
        if len(valid_water) > 0:
            water_vis[anomaly_mask] = np.percentile(valid_water, 90)

        def plot_index(ax, arr, cmap_name):
            valid = arr[~np.isnan(arr)]
            if len(valid) == 0: return
            vmin, vmax = np.percentile(valid, [5, 95]) # Tighter percentiles for higher contrast
            ax.imshow(arr, cmap=cmap_name, vmin=vmin, vmax=vmax)
            ax.axis('off')

        st.markdown("---")
        st.subheader("3. Spectral Indices")
        idx1, idx2, idx3 = st.columns(3)
        with idx1:
            st.write(f"**{veg_index} (Vegetation)**")
            fig_n, ax_n = plt.subplots()
            fig_n.patch.set_alpha(0.0)
            ax_n.patch.set_alpha(0.0)
            plot_index(ax_n, veg_vis, 'RdYlGn')
            st.pyplot(fig_n)
            plt.close(fig_n)
        with idx2:
            st.write(f"**{water_index} (Water)**")
            fig_w, ax_w = plt.subplots()
            fig_w.patch.set_alpha(0.0)
            ax_w.patch.set_alpha(0.0)
            plot_index(ax_w, water_vis, 'Blues') # Kept as Blues since we use Red-Blue for water
            st.pyplot(fig_w)
            plt.close(fig_w)
        with idx3:
            st.write("**NDBI (Urban)**")
            fig_b, ax_b = plt.subplots()
            fig_b.patch.set_alpha(0.0)
            ax_b.patch.set_alpha(0.0)
            plot_index(ax_b, ndbi_vis, 'Greys') # Concrete/Asphalt theme for Urban
            st.pyplot(fig_b)
            plt.close(fig_b)


# ---------------------------------------------------------------------------
elif analysis_mode == "Time-Series Change Detection":
    st.header("1. Upload Image Sets")
    t_past, t_recent = st.tabs(["Past (Set A)", "Recent (Set B)"])

    with t_past:
        pa_col1, pa_col2, pa_col3 = st.columns(3)
        p_blue_f  = pa_col1.file_uploader("Past BLUE (B2)",   type=['tif', 'tiff'])
        p_green_f = pa_col2.file_uploader("Past GREEN (B3)", type=['tif', 'tiff'])
        p_red_f   = pa_col3.file_uploader("Past RED (B4)",   type=['tif', 'tiff'])
        
        pa_col4, pa_col5, pa_col6 = st.columns(3)
        p_nir_f   = pa_col4.file_uploader("Past NIR (B5)",   type=['tif', 'tiff'])
        p_swir_f  = pa_col5.file_uploader("Past SWIR (B6)",  type=['tif', 'tiff'])
        p_gt_f    = pa_col6.file_uploader("Past Ground Truth (Optional)", type=['tif', 'tiff'])

    with t_recent:
        re_col1, re_col2, re_col3 = st.columns(3)
        r_blue_f  = re_col1.file_uploader("Recent BLUE (B2)",   type=['tif', 'tiff'])
        r_green_f = re_col2.file_uploader("Recent GREEN (B3)", type=['tif', 'tiff'])
        r_red_f   = re_col3.file_uploader("Recent RED (B4)",   type=['tif', 'tiff'])
        
        re_col4, re_col5, re_col6 = st.columns(3)
        r_nir_f   = re_col4.file_uploader("Recent NIR (B5)",   type=['tif', 'tiff'])
        r_swir_f  = re_col5.file_uploader("Recent SWIR (B6)",  type=['tif', 'tiff'])
        r_gt_f    = re_col6.file_uploader("Recent Ground Truth (Optional)", type=['tif', 'tiff'])

    if (p_blue_f and p_green_f and p_red_f and p_nir_f and p_swir_f and
            r_blue_f and r_green_f and r_red_f and r_nir_f and r_swir_f):
        try:
            with st.spinner("Analyzing changes..."):
                # Process Past
                p_ndvi, p_evi, p_ndwi, p_mndwi, p_ndbi, _, _, _ = process_image_set(
                    p_blue_f, p_green_f, p_red_f, p_nir_f, p_swir_f, "past"
                )
                p_selected_veg = p_evi if veg_index == "EVI" else p_ndvi
                p_selected_water = p_mndwi if water_index == "MNDWI" else p_ndwi
                
                p_n_thresh = compute_adaptive_threshold(p_selected_veg, default_threshold=0.3) if adaptive_on else ndvi_val
                p_w_thresh = compute_adaptive_threshold(p_selected_water, default_threshold=0.3, min_val=0.25) if adaptive_on else ndwi_val
                p_b_thresh = compute_adaptive_threshold(p_ndbi, default_threshold=0.1) if adaptive_on else ndbi_val
                _, _, _, p_stats = run_analysis(p_selected_veg, p_selected_water, p_ndbi, p_n_thresh, p_w_thresh, p_b_thresh, ml_refinement_on, confidence_margin, true_ndwi=p_ndwi)

                # Process Recent
                r_ndvi, r_evi, r_ndwi, r_mndwi, r_ndbi, _, _, _ = process_image_set(
                    r_blue_f, r_green_f, r_red_f, r_nir_f, r_swir_f, "recent"
                )
                r_selected_veg = r_evi if veg_index == "EVI" else r_ndvi
                r_selected_water = r_mndwi if water_index == "MNDWI" else r_ndwi
                
                r_n_thresh = compute_adaptive_threshold(r_selected_veg, default_threshold=0.3) if adaptive_on else ndvi_val
                r_w_thresh = compute_adaptive_threshold(r_selected_water, default_threshold=0.3, min_val=0.25) if adaptive_on else ndwi_val
                r_b_thresh = compute_adaptive_threshold(r_ndbi, default_threshold=0.1) if adaptive_on else ndbi_val
                _, _, _, r_stats = run_analysis(r_selected_veg, r_selected_water, r_ndbi, r_n_thresh, r_w_thresh, r_b_thresh, ml_refinement_on, confidence_margin, true_ndwi=r_ndwi)

                # Spatial alignment check
                if p_selected_veg.shape != r_selected_veg.shape:
                    st.error(
                        f"❌ Spatial mismatch: Past scene is {p_selected_veg.shape}, "
                        f"Recent scene is {r_selected_veg.shape}. "
                        "Both scenes must cover the same area at the same resolution."
                    )
                    st.stop()

                changes   = compare_time_series(p_stats, r_stats)
                diff_map  = get_difference_map(p_selected_veg, r_selected_veg)
                c_insights = generate_change_insights(p_stats, r_stats)

        except ValueError as ve:
            st.error(f"❌ Input Error: {ve}")
            st.stop()
        except Exception as e:
            st.error(f"❌ An unexpected error occurred: {e}")
            st.stop()

        st.header("2. Change Detection Results")
        c1, c2, c3 = st.columns(3)
        with c1: st.metric("Vegetation Change", f"{changes['Vegetation Change']:.2f}%", delta=changes['Vegetation Change'])
        with c2: st.metric("Water Change",       f"{changes['Water Change']:.2f}%",       delta=changes['Water Change'])
        u_change = r_stats["Urban %"] - p_stats["Urban %"]
        with c3: st.metric("Urban Change",       f"{u_change:.2f}%",                      delta=u_change)

        st.subheader("🗺️ Interactive Change Detection Heatmap (NDVI Delta)")
        with st.spinner("Rendering interactive difference map..."):
            m_diff = generate_continuous_map(diff_map, ref_transform, ref_crs, cmap_name='RdYlGn', vmin=-0.3, vmax=0.3, opacity=0.85)
            st_folium(m_diff, use_container_width=True, height=600, returned_objects=[])

        st.subheader("💡 Change Insights")
        for ci in c_insights:
            st.warning(ci)


# ---------------------------------------------------------------------------
elif analysis_mode == "Multi-Year Trend Analysis":
    st.header("📈 Multi-Year Trend Analysis")
    st.info(
        "This mode will be fully implemented in Phase 3. "
        "It will accept N uploaded scene sets and compute real NDVI/NDWI trends "
        "with linear regression and breakpoint detection."
    )


# ---------------------------------------------------------------------------
elif analysis_mode == "Seasonal Analysis":
    st.header("🍂 Seasonal Analysis")
    st.info(
        "This mode will be fully implemented in Phase 3. "
        "It will accept 4 seasonal scene sets and compute real seasonal variation "
        "in vegetation, water, and urban extent."
    )