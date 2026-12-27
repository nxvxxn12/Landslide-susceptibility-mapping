Landslide Susceptibility Mapping in Idukki District Using Deep Learning

A reproducible geospatial machine learning and deep learning framework for Landslide Susceptibility Mapping (LSM) in Idukki District, Kerala, India (Western Ghats). Developed as part of the M.Tech Software Engineering dissertation (SWE3004) at VIT, Vellore, this project integrates multi-source satellite and national geospatial datasets (Google Earth Engine, ISRO Bhoonidhi, ISRO Bhuvan, and GSI–CLAUSE) processed in QGIS to compare Random Forest against 2D Patch-CNNs across 16 environmental conditioning factors under both random and 5 km spatial-block validation protocols.

 Key Highlights & Findings

• Multi-Source Geospatial Data Collection: Combines cloud-processed remote sensing products from Google Earth Engine (GEE) with national Indian geospatial portals (ISRO Bhoonidhi and ISRO Bhuvan) and historical landslide inventories from GSI–CLAUSE (2016–2025).
• Study Area & Balanced Dataset: 2,200 curated observations (1,101 historical landslide points and 1,099 non-landslide points) aligned to a unified ~29.73 m spatial grid in EPSG:32643.
• Multi-Scale Spatial Context: Evaluates 1×1 (central pixel), 5×5, 9×9, and 15×15 pixel patches to measure how local terrain neighborhood context impacts landslide classification.
• Spatial Validation Rigor: Contrasts standard Random Splitting against ~5 km Spatial-Block Splitting to prevent spatial autocorrelation leakage and test true geographic generalization.
• Core Takeaway: While Random Forest achieves strong accuracy under random splitting (86.23%), the 5×5 Patch-CNN (10-seed ensemble) generalizes significantly better to unseen geographic areas under spatial-block testing (84.08% accuracy, 0.9109 ROC-AUC vs. RF's 79.14% accuracy—a drop of only 1.84 percentage points compared to RF's 7.09 points).

 Data Collection & QGIS Preprocessing Workflow


1. Data Sources

• Google Earth Engine (GEE): Cloud-based extraction and temporal compositing of optical satellite imagery (spectral indices such as NDVI and NDBI), thermal bands (Land Surface Temperature), and multi-year monsoon rainfall datasets (2016–2025).
• ISRO Bhoonidhi & ISRO Bhuvan: Acquisition of high-resolution Indian thematic, terrain/DEM, geomorphological, soil, and land-use/land-cover (LULC) geospatial layers for Kerala / Idukki District.
• GSI–CLAUSE & Vector Base Layers: Historical landslide occurrence records (2016–2025) alongside road and drainage/stream networks for proximity analysis.

2. QGIS Feature Engineering & Harmonization (16 Conditioning Factors)

All raw rasters and vector layers were brought into QGIS to construct a standardized 16-band predictor stack (Idukki_Conditioning_Stack.tif):
1. Terrain Derivative Extraction: Generated primary and secondary morphometric layers from the Digital Elevation Model (Elevation, Slope, Aspect, Curvature, TPI, TRI, and TWI).
2. Proximity Analysis: Computed Euclidean distance rasters from vector road and stream networks.
3. Spatial Harmonization: Clipped all layers to the Idukki District boundary, reprojected them to a common projected coordinate system (UTM Zone 43N / EPSG:32643), resampled all rasters to an identical ~29.73 m pixel grid, and merged them into a single 16-band GeoTIFF.

3. Complete List of 16 Conditioning Factors

• Terrain & Topographic (6): Elevation, Slope, Aspect, Curvature, Topographic Position Index (TPI), Terrain Ruggedness Index (TRI)
• Hydrological & Climatic (3): Average Monsoon Rainfall (2016–2025), Topographic Wetness Index (TWI), Land Surface Temperature (LST)
• Surface & Land Cover (5): NDVI, NDBI, Land Use/Land Cover (LULC), Soil Texture, Geomorphology (categorical layers encoded via training-set Frequency Ratio)
• Proximity Factors (2): Euclidean Distance to Roads, Euclidean Distance to Streams

 Model Performance Comparison


1. Random Split vs. Spatial-Block Split (~5 km Blocks)


Model Configuration	Random Accuracy	Random F1-Score	Random ROC-AUC	Spatial Accuracy	Spatial F1-Score	Spatial ROC-AUC	Accuracy Drop
Random Forest (Baseline)
	86.23%	0.8617	0.9397	79.14%	0.7737	0.8923	-7.09%
CNN 1×1 (Central Pixel)
	85.28%	0.8521	0.9299	82.80%	0.8206	0.9082	-2.48%
CNN 5×5 (10-Seed Ensemble)
	85.92%	0.8590	0.9355	84.08%	0.8322	0.9109	-1.84%
CNN 9×9
	86.55%	0.8674	0.9325	82.32%	0.8189	0.9061	-4.23%
CNN 15×15
	87.18%	0.8724	0.9211	83.12%	0.8301	0.9023	-4.06%

1. Random Split vs. Spatial-Block Split (~5 km Blocks)Export to Sheets

2. 5×5 Patch-CNN Ensemble Stability (10 Random Seeds, 95% Bootstrap CI)


Metric	Random Test Ensemble (95% CI)	Spatial Test Ensemble (95% CI)	Spatial Individual Runs (Mean ± SD)
Accuracy
	0.8592 (0.8323–0.8861)	0.8408 (0.8121–0.8695)	0.8209 ± 0.0110
F1-Score
	0.8590 (0.8280–0.8866)	0.8322 (0.8000–0.8643)	0.8134 ± 0.0132
ROC-AUC
	0.9355 (0.9172–0.9524)	0.9109 (0.8867–0.9320)	0.9003 ± 0.0098
Matthews Correlation (MCC)
	0.7196 (0.6655–0.7720)	0.6815 (0.6240–0.7398)	0.6423 ± 0.0213

2. 5×5 Patch-CNN Ensemble Stability (10 Random Seeds, 95% Bootstrap CI)Export to Sheets

 Deep Learning & Cartographic Pipeline

1. Python Preprocessing (Rasterio, Joblib): Frequency-ratio encoding for categorical bands (Geomorphology, LULC, Soil_Texture), log1p transformation on skewed bands, Z-score standardization, and zero-padding for spatial patch extraction.
2. Deep Learning (PyTorch PatchCNN): Two convolutional blocks (Conv2d → BatchNorm2d → ReLU × 2, 24 and 48 channels) with MaxPool2d, AdaptiveAvgPool2d(2), and a regularized classifier head (Dropout(0.5) → Linear(192, 32) → Linear(32, 1)), ensembled across 10 seeds.
3. Susceptibility Zonation (QGIS): Tile-by-tile (32×32 row tiles) full-district probability inference exported to GeoTIFF and classified in QGIS into 5 quantile susceptibility zones (Very Low, Low, Moderate, High, Very High).

 Dataset & Reproducibility Note

• External Storage: The 16-band raster stack (Idukki_Conditioning_Stack.tif) and raw GIS files exceed GitHub's 100 MB file limit and are stored externally on Google Drive.
• Embedded Proof: All .ipynb notebooks in this repository are saved with their executed outputs, confusion matrices, ROC/PR curves, bootstrap tables, and susceptibility map previews intact for direct inspection on GitHub.
• Running from Scratch: To re-run the pipeline, assemble the 16 conditioning rasters from GEE, ISRO Bhoonidhi, and ISRO Bhuvan in QGIS (EPSG:32643, Idukki_Conditioning_Stack.tif), then update FOLDER and OUT_DIR at the top of the notebook.



Disclaimer

The susceptibility rasters and classified maps produced by this framework represent relative spatial likelihood based on historical GSI–CLAUSE inventory data and static/averaged environmental factors. They are intended for academic research and preliminary hazard zonation, not deterministic event forecasting or real-time early warning.


