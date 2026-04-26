# 🔍 Project Weakness Analysis — Satellite Image Analysis Pipeline

> Analyzed: `d:\Aashish\SPIT\SEM_II\MajorProject\src - Copy`  
> Total files reviewed: `app.py`, `main.py`, `config.py`, `Dockerfile`, `README.md`, and all 13 modules.

---

## 🔴 CRITICAL BUGS (Will Cause Crashes / Wrong Results)

### 1. `report.py` — Hard Crash When Method Comparison Is Disabled
- **File:** `modules/report.py`, line 57
- **Problem:** `comparison_df.values` is accessed unconditionally. If the user generates a PDF report without enabling "Method Comparison" in the sidebar, `comparison_df` is `None`, causing an `AttributeError` crash.
- **Impact:** PDF generation is broken in the most common use case (comparison toggled off).

### 2. `app.py` — Wrong Variable Used as NDWI Threshold in Time-Series Mode
- **File:** `app.py`, lines 278 and 285
- **Problem:** When `adaptive_on` is `False`, both the past and recent **NDWI thresholds** (`p_w_thresh`, `r_w_thresh`) are set to `ndvi_val` instead of `ndwi_val`. This silently applies the NDVI slider's value to NDWI classification, producing completely wrong water detection results.
- **Impact:** Time-Series Change Detection mode is scientifically invalid under manual thresholding.

### 3. `main.py` — Incompatible API Call to `classify()`
- **File:** `main.py`, line 31
- **Problem:** `main.py` calls `classify(ndvi, ndwi, mndwi)` with 3 positional args using the old API. The current `classifier.py` signature is `classify(ndvi, ndwi=None, ndbi=None, ...)`. The third argument is `ndbi`, but `mndwi` (a different index) is passed positionally, and `compute_stats()` on line 34 is called with only `classified` (missing the required `ndvi` argument).
- **Impact:** `main.py` (CLI mode) is completely broken and will crash at runtime.

### 4. `classifier.py` — Confidence Map Is Never Actually Computed
- **File:** `modules/classifier.py`, lines 11, 60
- **Problem:** `confidence_map` is initialized to `np.ones(ndvi.shape)` and is **never modified**. The function returns a uniform array of 1s regardless of which pixels are near-threshold. The "Low Confidence Areas" overlay in the UI is therefore meaningless — it always shows a blank/white map.
- **Impact:** A core advertised feature ("Confidence Margin" slider, grey overlay in legend) is non-functional.

---

## 🟠 SCIENTIFIC / ALGORITHMIC WEAKNESSES

### 5. ML Model Is Self-Supervised on Its Own Pseudo-Labels (Circular Logic)
- **File:** `modules/ml_model.py`, `modules/comparison.py`
- **Problem:** The Random Forest is trained on `classified` output from the rule-based threshold classifier, then evaluated by comparing its output to that same data source. It learns from its own pseudo-labels and is never compared against any ground truth. The "Method Comparison" table has no accuracy metric — it only shows percentage distributions, which can look similar even for wrong predictions.
- **Impact:** The "ML Refinement" feature adds latency and complexity but provides no verifiable improvement; the comparison table is scientifically misleading.

### 6. `loader.py` — Wrong No-Data Masking Order
- **File:** `modules/loader.py`, lines 11–19
- **Problem:** The scaling formula `band * 2.75e-5 - 0.2` is applied **before** the no-data (`nodata`) value is masked out. If the no-data value is a large integer (e.g., `0` or `65535`), it gets scaled to a fake reflectance value first. The no-data check then compares the *scaled* value against the *original* no-data value, so the mask will **never match** and no-data pixels remain as valid fake data.
- **Impact:** Edge pixels (image collar) will produce corrupted index values.

### 7. `loader.py` — Data Assumed to Be L2 Scaling, But Test Data Is L1 (`_L1TP_`)
- **File:** `modules/loader.py`, line 12; data filenames in `data/`
- **Problem:** The scaler hardcodes Landsat Collection 2 **Level-2 Surface Reflectance** scaling (`DN * 0.0000275 - 0.2`). The test data files in `data/` are named `LC09_L1TP_...`, which is **Level-1 Top-of-Atmosphere** radiance/reflectance with completely different DN scaling. Applying L2 scaling to L1 data produces garbage reflectance values.
- **Impact:** All results generated using the provided test data are scientifically invalid.

### 8. `area.py` — Pixel Size Is Hard-Coded and Cannot Be Changed
- **File:** `modules/area.py`, line 3
- **Problem:** `pixel_size=30` (Landsat 30m) is a fixed default. If the user uploads Sentinel-2 data (10m), MODIS (500m), or any other sensor, the km² area calculations will be wrong by orders of magnitude. There is no UI control or metadata extraction to set the correct resolution.
- **Impact:** Area calculations are wrong for any sensor other than Landsat.

### 9. `timeseries.py` — Difference Map Does Not Account for Spatial Misalignment
- **File:** `modules/timeseries.py`, line 19
- **Problem:** `get_difference_map` simply subtracts two arrays. No check is done to ensure the two images have the same spatial extent, CRS, or pixel dimensions. If the two uploaded scenes cover different areas or have different sizes, the subtraction will either crash with a shape mismatch or silently produce a meaningless map if NumPy broadcasts incorrectly.
- **Impact:** Time-Series mode is fragile and provides no user error for mismatched inputs.

### 10. `adaptive.py` — Otsu Thresholding on an Index Is Statistically Inappropriate
- **File:** `modules/adaptive.py`, line 14
- **Problem:** Otsu's method assumes a **bimodal histogram**. Spectral indices like NDVI and NDBI frequently have unimodal or skewed distributions (e.g., a desert scene with almost no water). Applying Otsu's method on such data will produce an arbitrary threshold at the distribution's peak, which is completely wrong for classification. There is no check for bimodality before applying Otsu.
- **Impact:** Adaptive thresholding can systematically misclassify entire scenes.

---

## 🟡 ARCHITECTURE / DESIGN WEAKNESSES

### 11. `app.py` — Monolithic, 329-Line Single File
- **Problem:** `app.py` contains page config, CSS injection, helper functions (`process_image_set`, `run_analysis`), and the entire UI logic for 4 modes. There is no separation between the UI layer and business logic. This makes the code difficult to test, maintain, and extend.
- **Impact:** Poor maintainability; adding a new mode requires touching a huge file.

### 12. `app.py` — Temporary Files Written to Current Working Directory
- **File:** `app.py`, lines 83–91
- **Problem:** Uploaded files are saved as `temp_red_<tag>.tif`, `temp_nir_<tag>.tif`, etc. directly in the current working directory. There is no use of `tempfile.TemporaryDirectory()` or any OS-aware temp path. Multiple concurrent Streamlit users would overwrite each other's temporary files.
- **Impact:** Multi-user deployment is broken; files collide.

### 13. Two Parallel Codebases (`main.py` vs `app.py`) That Have Diverged
- **Problem:** `main.py` is a CLI entry point that uses the old API (no NDBI, no adaptive thresholding, no stats signature). `app.py` is the Streamlit UI. These two were never kept in sync. The CLI is broken (see Bug #3), and `visualization.py` / `temporal.py` are only used by the broken CLI.
- **Impact:** Dead/broken code paths create confusion and maintenance overhead.

### 14. `config.py` Is Largely Ignored
- **File:** `config.py`
- **Problem:** `config.py` defines `NDVI_THRESH`, `NDWI_THRESH`, and `MNDWI_THRESH`, but none of these are imported or used in `app.py` or any active module. Only `EPSILON` is used (in `indices.py`). The config file's threshold constants are completely ignored.
- **Impact:** The config file provides a false sense of centralized configuration.

### 15. No `requirements.txt` or `pyproject.toml`
- **Problem:** The README lists `pip install streamlit rasterio numpy pandas matplotlib scikit-learn scipy` inline. There is no `requirements.txt` or lockfile. The Dockerfile only installs `rasterio numpy matplotlib` — missing `streamlit`, `scikit-learn`, `scipy`, and `pandas`, meaning the Docker image cannot run the application.
- **Impact:** Deployment is broken; reproducible environments are impossible.

### 16. `Dockerfile` Uses a Non-Existent Python Image
- **File:** `Dockerfile`, line 1
- **Problem:** `FROM python:3.14.3-trixie` references Python 3.14.3, which does not exist (latest stable is 3.13.x as of 2026). This Dockerfile will fail to build.
- **Impact:** Docker deployment is completely non-functional.

---

## 🟡 UI / UX WEAKNESSES

### 17. "Multi-Year Trend Analysis" and "Seasonal Analysis" Are Hardcoded Dummy Data
- **File:** `app.py`, lines 315–329
- **Problem:** Both of these modes plot hardcoded arrays (`[0.45, 0.42, ...]`, `[0.2, 0.35, ...]`). There is no actual file upload or processing. These modes are non-functional stubs that look functional to a casual observer.
- **Impact:** Two of the four advertised analysis modes are fake.

### 18. `report.py` — PDF Uses `matplotlib` Text Renderer (No Real Formatting)
- **File:** `modules/report.py`, line 68
- **Problem:** Insights are rendered as raw `ax.text()` inside a matplotlib figure. Long insight strings will overflow the plot area without wrapping correctly (the `wrap=True` parameter in `ax.text` has limited support in matplotlib PDF backends). There is no page numbering, timestamp, or metadata in the report.
- **Impact:** PDF reports look unprofessional and may clip content.

### 19. Sliders Show Wrong NDWI Range
- **File:** `app.py`, line 57
- **Problem:** The NDWI slider is configured with range `(0.0, 1.0)`, but NDWI can range from `-1.0` to `1.0`. Water pixels typically cluster around `0.0` to `0.5`. The slider's minimum of `0.0` prevents users from exploring the full scientifically valid range.
- **Impact:** Users cannot correctly threshold NDWI-positive pixels in mixed or near-threshold scenes.

### 20. No Input Validation — Mismatched Band Dimensions Are Silent
- **Problem:** If a user uploads four bands with different spatial resolutions or extents, the index computation in `indices.py` will either crash with a cryptic NumPy shape error or silently produce wrong results. There is no validation that the 4 uploaded bands share the same dimensions/CRS before processing begins.
- **Impact:** Poor user experience; confusing error messages.

---

## 🔵 CODE QUALITY WEAKNESSES

### 21. Bare `except: pass` in Critical Code Path
- **File:** `modules/classifier.py`, lines 55–58
- **Problem:** The `median_filter` call is wrapped in a `try/except` that silently swallows **all exceptions**. If the filter fails for any reason (wrong data type, memory error, etc.), the code continues with unfiltered data and no warning to the user.
- **Impact:** Silent failures that produce wrong output with no indication of error.

### 22. `import gc` Inside a Function Body
- **File:** `app.py`, line 77
- **Problem:** `import gc` is placed inside the module body but after all other top-level imports, at line 77 — effectively a "top-level but late" import. Conventionally, all imports go at the top of the file. This is a style violation that could confuse collaborators.

### 23. `compute_mndwi` Is Defined but Never Used in Active Code
- **File:** `modules/indices.py`, line 10
- **Problem:** `compute_mndwi` is defined and imported in `main.py` (the broken CLI), but is never called in `app.py`. It is dead code in the active application.

### 24. `temporal.py` Is a Near-Empty Module (2 Lines of Logic)
- **File:** `modules/temporal.py`
- **Problem:** Contains only a single function `ndvi_change` that does `return ndvi2 - ndvi1`. This is identical to `get_difference_map` in `timeseries.py`. It is dead code — unused anywhere in the active app — and duplicates existing logic.

### 25. Inconsistent Error Handling Across Modules
- **Problem:** Some functions return `default_threshold` on failure (`adaptive.py`), some use bare `except: pass` (`classifier.py`), and others do no error handling at all (`indices.py`, `timeseries.py`, `area.py`). There is no consistent error handling strategy.

### 26. No Unit Tests
- **Problem:** There are zero test files in the project. With complex numerical processing pipelines, edge cases like all-NaN images, single-class scenes, or zero-pixel valid areas are untested and will produce unhandled errors or division-by-zero.

---

## Summary Table

| # | Severity | Category | Description |
|---|----------|----------|-------------|
| 1 | 🔴 Critical | Bug | PDF crash when comparison is disabled |
| 2 | 🔴 Critical | Bug | Wrong variable (ndvi_val) used for NDWI in time-series |
| 3 | 🔴 Critical | Bug | CLI `main.py` is completely broken |
| 4 | 🔴 Critical | Bug | Confidence map is never computed (always flat) |
| 5 | 🟠 High | Science | ML model trained and evaluated on same pseudo-labels |
| 6 | 🟠 High | Science | No-data masking applied after scaling (wrong order) |
| 7 | 🟠 High | Science | L2 scaling applied to L1 test data |
| 8 | 🟠 High | Science | Pixel size hard-coded; wrong for non-Landsat sensors |
| 9 | 🟠 High | Science | No spatial alignment check in time-series mode |
| 10 | 🟠 High | Science | Otsu thresholding inappropriate for non-bimodal data |
| 11 | 🟡 Medium | Architecture | `app.py` is monolithic (no separation of concerns) |
| 12 | 🟡 Medium | Architecture | Temp files in CWD (not thread-safe) |
| 13 | 🟡 Medium | Architecture | Two diverged codebases (`main.py` vs `app.py`) |
| 14 | 🟡 Medium | Architecture | `config.py` thresholds are unused |
| 15 | 🟡 Medium | Architecture | No `requirements.txt`; Dockerfile missing packages |
| 16 | 🟡 Medium | Architecture | Dockerfile uses non-existent Python version |
| 17 | 🟡 Medium | UI/UX | Multi-Year and Seasonal modes are fake/stubbed |
| 18 | 🟡 Medium | UI/UX | PDF reports clip text; no metadata |
| 19 | 🟡 Medium | UI/UX | NDWI slider range is scientifically incorrect |
| 20 | 🟡 Medium | UI/UX | No input validation for mismatched band dimensions |
| 21 | 🔵 Low | Quality | Bare `except: pass` silences errors |
| 22 | 🔵 Low | Quality | `import gc` placed mid-file |
| 23 | 🔵 Low | Quality | `compute_mndwi` is dead code |
| 24 | 🔵 Low | Quality | `temporal.py` is duplicate dead code |
| 25 | 🔵 Low | Quality | Inconsistent error handling strategy |
| 26 | 🔵 Low | Quality | Zero unit tests |
