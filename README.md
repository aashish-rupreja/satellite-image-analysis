# Mumbai Urban Land Cover AI — Simplified Report

---

## Problem Statement

Urban planners, environmental researchers, and policymakers need **up-to-date, accurate land-cover maps** to track urban sprawl, vegetation loss, and water-body changes. Traditional methods rely on manual field surveys or coarse-resolution imagery, which are expensive, slow, and difficult to repeat.

This project addresses the gap by providing:
- **Automated classification** of satellite imagery using machine learning.
- **Multi-year analysis** (2019–2024) to track temporal changes.
- **Quantitative metrics** (accuracy, kappa, F1 scores) for scientific rigour.
- An **accessible dashboard** that non-technical stakeholders can use without GIS expertise.
---

## 1. Introduction to NDVI and NDWI

### 1.1 What Are Spectral Indices?

Spectral indices are simple mathematical ratios computed from satellite imagery bands. They amplify specific surface characteristics — such as vegetation greenness or water presence — that are difficult to distinguish from raw band values alone. Two of the most widely used indices in remote sensing are **NDVI** and **NDWI**.

### 1.2 NDVI — Normalized Difference Vegetation Index

NDVI quantifies **vegetation health and density**. It exploits the fact that healthy green vegetation strongly reflects Near-Infrared (NIR) light while absorbing visible Red light for photosynthesis.

**Formula:**

```
NDVI = (NIR − Red) / (NIR + Red)
```

Using Sentinel-2 band names:

```
NDVI = (B8 − B4) / (B8 + B4)
```

| Value Range | Interpretation |
|-------------|----------------|
| −1.0 to 0.0 | Water, bare soil, snow, clouds |
| 0.0 to 0.2 | Barren rock, sand, or urban surfaces |
| 0.2 to 0.4 | Sparse vegetation (grassland, shrubs) |
| 0.4 to 0.6 | Moderate vegetation (crops, mixed land) |
| 0.6 to 1.0 | Dense, healthy vegetation (forests, mangroves) |

In the Mumbai study area, high NDVI values are observed over the Sanjay Gandhi National Park and mangrove belts, while low values dominate the densely built-up zones of South Mumbai.

### 1.3 NDWI — Normalized Difference Water Index

NDWI identifies **open water bodies and surface moisture**. It leverages the strong absorption of NIR light by water, contrasted with its higher reflectance in the Green band.

**Formula:**

```
NDWI = (Green − NIR) / (Green + NIR)
```

Using Sentinel-2 band names:

```
NDWI = (B3 − B8) / (B3 + B8)
```

| Value Range | Interpretation |
|-------------|----------------|
| −1.0 to 0.0 | Non-water surfaces (vegetation, soil, built-up) |
| 0.0 to 0.3 | Moist surfaces, wetlands, or shallow water |
| 0.3 to 1.0 | Open water bodies (rivers, lakes, sea) |

In the Mumbai context, NDWI clearly delineates the Arabian Sea coastline, Thane Creek, Powai Lake, and Vihar & Tulsi lakes from surrounding land.

### 1.4 Why These Indices Matter for Classification

NDVI and NDWI serve as **engineered features** that improve the machine learning classifier's ability to separate land-cover classes. Rather than relying solely on raw spectral bands, these indices compress multi-band information into a single value that directly corresponds to a physical surface property. This makes the classification more accurate and interpretable.

---

## 2. Use of Google Earth Engine (GEE) Data

### 2.1 What Is Google Earth Engine?

Google Earth Engine (GEE) is a **cloud-based geospatial analysis platform** developed by Google. It hosts a multi-petabyte catalogue of publicly available satellite imagery and geospatial datasets. More importantly, it provides the computational infrastructure to process this data at planetary scale — without requiring the user to download, store, or manage any imagery locally.

### 2.2 Why GEE Was Used in This Project

| Benefit | Explanation |
|---------|-------------|
| **No Local Storage Needed** | Sentinel-2 and Sentinel-1 imagery for Mumbai across multiple years amounts to hundreds of gigabytes. GEE stores and serves this data in the cloud. |
| **Server-Side Computation** | All filtering, compositing, index calculation, and machine learning run on Google's distributed servers, not on a personal computer. |
| **Pre-Processed Archives** | GEE provides surface reflectance (SR) products that are already atmospherically corrected, saving significant preprocessing effort. |
| **Built-In ML** | GEE includes machine learning classifiers (including Random Forest) that operate directly on imagery at scale. |
| **Reproducibility** | Any analysis can be re-run for a different year or region by simply changing parameters — no re-downloading needed. |

### 2.3 GEE Collections Used

| Collection ID | Data Type | Purpose |
|---------------|-----------|---------|
| `COPERNICUS/S2_SR_HARMONIZED` | Sentinel-2 optical imagery | Primary spectral bands and index computation |
| `COPERNICUS/S1_GRD` | Sentinel-1 SAR radar imagery | Weather-independent structural features |
| `GOOGLE/DYNAMICWORLD/V1` | AI-generated land-cover labels | Ground-truth reference for training and validation |

### 2.4 How GEE Data Is Processed

The processing workflow within GEE follows these steps:

1. **Filter** — Select images by Region of Interest (ROI), date range, and quality criteria (e.g., cloud cover threshold).
2. **Composite** — Combine multiple images into a single cloud-free image using the **median** reducer (for optical and SAR) or **mode** reducer (for land-cover labels).
3. **Compute Indices** — Calculate NDVI, NDWI, NDBI, and EVI from the composited bands.
4. **Stack** — Merge all bands, indices, and SAR features into a single multi-band image (the "Data Cube").
5. **Sample** — Extract labelled pixel values for machine learning.
6. **Classify** — Train and apply the Random Forest model entirely within GEE.

All of these operations happen server-side. The local Python application only sends instructions to GEE and receives results.

---

## 3. Why Sentinel Data Is Preferred Over Landsat (USGS)

### 3.1 Overview

Both Sentinel (ESA/Copernicus) and Landsat (USGS/NASA) are widely used satellite programmes for Earth observation. However, for urban-scale land-cover mapping — particularly in a dense metropolis like Mumbai — Sentinel data offers several critical advantages.

### 3.2 Detailed Comparison

| Parameter | Sentinel-2 | Landsat 8/9 |
|-----------|-----------|-------------|
| **Spatial Resolution** | **10 m** (visible & NIR) | 30 m (visible & NIR) |
| **Revisit Time** | **5 days** (with two satellites, 2A & 2B) | 16 days (single satellite); 8 days (combined L8 + L9) |
| **Spectral Bands** | 13 bands | 11 bands |
| **SWIR Resolution** | 20 m | 30 m |
| **Free & Open** | Yes | Yes |
| **Launch Date** | 2015 (S2A), 2017 (S2B) | 2013 (L8), 2021 (L9) |

### 3.3 Why 10 m Resolution Matters for Mumbai

Mumbai is one of the most densely packed cities in the world. At Landsat's 30 m resolution, a single pixel covers **900 m²** — roughly the size of 3–4 residential buildings in Mumbai's urban fabric. This leads to severe **mixed-pixel problems** where a single pixel contains a blend of building, road, and vegetation, making accurate classification difficult.

At Sentinel-2's 10 m resolution, a single pixel covers **100 m²** — small enough to resolve individual building footprints, narrow roads, and small parks. This **9× spatial detail** is the single most important reason for choosing Sentinel over Landsat.

### 3.4 Why Faster Revisit Time Matters

Mumbai experiences heavy monsoon cloud cover from June to September. A 5-day revisit cycle (Sentinel-2) provides **roughly 3× more acquisition opportunities** than Landsat's 16-day cycle. This significantly increases the chance of obtaining cloud-free scenes during cloudy seasons, resulting in higher-quality annual composites.

### 3.5 SAR Complement — Sentinel-1

An additional advantage of the Sentinel programme is the availability of **Sentinel-1 SAR radar data**, which operates at the same 10 m resolution. There is no equivalent freely available radar dataset in the Landsat programme. SAR is weather-independent (penetrates clouds, works day and night) and adds structural information about the surface, which is particularly useful for distinguishing built-up areas from bare ground.

### 3.6 Summary

| Advantage | Impact |
|-----------|--------|
| 3× finer resolution (10 m vs 30 m) | Resolves Mumbai's dense urban features |
| 3× faster revisit (5 days vs 16 days) | More cloud-free images during monsoon |
| SAR companion (Sentinel-1) | Weather-independent data fusion |
| More spectral bands | Richer information for classification |
| Harmonised archive on GEE | Easy multi-year analysis |

---

## 4. Machine Learning Pipeline

### 4.1 Algorithm — Random Forest

The project uses **Random Forest (RF)**, an ensemble machine learning algorithm that constructs multiple decision trees during training and outputs the class that is the **mode (majority vote)** of all individual trees' predictions.

**How it works conceptually:**

```
Input Pixel (13 features)
     │
     ├──► Tree 1 → predicts "Built-up"
     ├──► Tree 2 → predicts "Water"
     ├──► Tree 3 → predicts "Built-up"
     ├──► ...
     └──► Tree N → predicts "Built-up"
     │
     ▼
  Majority Vote → Final Class = "Built-up"
```

Each tree is trained on a **random subset** of training samples and a **random subset** of features, which decorrelates the trees and reduces overfitting.

### 4.2 Why Random Forest?

| Reason | Explanation |
|--------|-------------|
| **Resistant to overfitting** | The ensemble of many trees averages out individual tree errors |
| **Handles high-dimensional data** | Works well with the 13-feature data cube without dimensionality reduction |
| **Fast to train** | Runs efficiently on GEE's cloud infrastructure |
| **No feature scaling needed** | Unlike SVM or neural networks, RF does not require normalisation |
| **Feature importance** | Provides a built-in ranking of which features matter most |
| **Proven in remote sensing** | Widely used and validated in the satellite classification literature |

### 4.3 Input Features (The Data Cube)

The classifier receives **13 features per pixel**:

| # | Feature | Source | Type |
|---|---------|--------|------|
| 1 | B2 (Blue) | Sentinel-2 | Raw band |
| 2 | B3 (Green) | Sentinel-2 | Raw band |
| 3 | B4 (Red) | Sentinel-2 | Raw band |
| 4 | B8 (NIR) | Sentinel-2 | Raw band |
| 5 | B11 (SWIR-1) | Sentinel-2 | Raw band |
| 6 | B12 (SWIR-2) | Sentinel-2 | Raw band |
| 7 | NDVI | Computed | Spectral index |
| 8 | NDWI | Computed | Spectral index |
| 9 | NDBI | Computed | Spectral index |
| 10 | EVI | Computed | Spectral index |
| 11 | VV | Sentinel-1 | SAR backscatter |
| 12 | VH | Sentinel-1 | SAR backscatter |
| 13 | VV/VH | Computed | SAR ratio |

This combination of optical bands, derived indices, and radar features is called **SAR-Optical Fusion** — the key technical approach of the project.

### 4.4 Training Labels — Dynamic World

The classifier learns from **Dynamic World V1** (`GOOGLE/DYNAMICWORLD/V1`), a global 10 m land-cover dataset produced by Google. It provides pixel-level labels for **9 land-cover classes**:

| Class ID | Class Name |
|----------|------------|
| 0 | Water |
| 1 | Trees |
| 2 | Grass |
| 3 | Flooded Vegetation |
| 4 | Crops |
| 5 | Shrub / Scrub |
| 6 | Built-up |
| 7 | Bare Ground |
| 8 | Snow / Ice |

### 4.5 Sampling Strategy

Training and validation data is generated through **stratified sampling**:

- The Data Cube is overlaid with Dynamic World labels.
- A fixed number of **sample points per class** (configurable: 200–1000) is drawn, ensuring that rare classes like Flooded Vegetation and Snow/Ice are not underrepresented.
- GEE's `ee.Image.stratifiedSample()` function handles this directly on the server.

### 4.6 Train/Validation Split

The sampled data is split into two non-overlapping subsets:

| Subset | Proportion | Purpose |
|--------|------------|---------|
| **Training** | 80% | Used to build the Random Forest model |
| **Validation** | 20% | Used to evaluate model accuracy (never seen during training) |

The split is performed using a random column with a fixed seed to ensure reproducibility.

### 4.7 Model Evaluation Metrics

After classification, the model is evaluated using the validation set:

| Metric | What It Measures |
|--------|-----------------|
| **Overall Accuracy (OA)** | Percentage of all validation pixels classified correctly |
| **Cohen's Kappa (κ)** | Agreement beyond what would occur by chance alone. κ > 0.6 = substantial, κ > 0.8 = excellent |
| **Confusion Matrix** | A table showing how each true class was predicted — reveals systematic misclassifications |
| **Precision** | Of all pixels predicted as class X, how many actually were class X |
| **Recall** | Of all actual class X pixels, how many were correctly predicted |
| **F1 Score** | Harmonic mean of Precision and Recall — balances both into a single metric |
| **Macro F1** | Average F1 across all classes — penalises poor performance on rare classes |

### 4.8 Multi-Seed Evaluation

To verify that the model's accuracy is **stable and not dependent on a lucky random split**, the evaluation is repeated with up to 5 different random seeds. The final reported accuracy is the **mean ± standard deviation** across all seeds.

### 4.9 Feature Importance

Random Forest provides a built-in **Gini importance** score for each of the 13 input features. This quantifies how much each feature contributed to reducing classification uncertainty. The feature importance chart helps answer the question: *"Does adding SAR data actually improve classification?"*

### 4.10 Ablation Study

To scientifically prove the value of each data source, three separate models are trained:

| Model | Features Used | Purpose |
|-------|---------------|---------|
| **Optical Only** | 6 Sentinel-2 bands | Baseline performance |
| **Optical + Indices** | 6 bands + NDVI, NDWI, NDBI, EVI | Tests whether derived indices help |
| **Full Fusion** | All 13 features (optical + indices + SAR) | Tests whether SAR adds value |

By comparing accuracy across these three configurations, the ablation study demonstrates that each additional data source incrementally improves classification performance.

### 4.11 Classification Output

The trained model is applied to **every pixel** in the Data Cube, producing a classified land-cover map where each pixel is assigned one of the 9 class labels. This map is then visualised on the interactive dashboard alongside the original satellite imagery.

---

*Report prepared for MCA Major Project — Mumbai Urban Land Cover AI Dashboard.*
