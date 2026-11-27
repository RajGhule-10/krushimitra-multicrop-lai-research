# Winter Wheat — Zlatia, Bulgaria

## Research configuration
- **Original/source data:** [`data/krushimitra_all_campaigns.csv`](../../data/krushimitra_all_campaigns.csv) is a 142-row matched table; a separate raw field ground-truth source was not found. The copied file is retained as a modelling input, not relabelled as raw data.
- **Final modelling dataset:** 142 rows, 12 `Unit_ID` groups. Input table includes LAI, Sentinel-2 dates/scene metadata, ten bands and six indices.
- **Target:** `LAI_mean`.
- **Features:** NDVI-only; ten bands (`B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12`); and those bands plus `NDVI,NDRE,EVI,SAVI,NDMI,NDWI`.
- **Algorithms:** Random Forest (300 trees, `max_features=1.0`, `min_samples_leaf=2`, seed 42); standardized Ridge (`alpha=1`).
- **Validation:** five-fold `GroupKFold` grouped by `Unit_ID`; OOF predictions exist. Individual fold metrics and fold IDs were not saved.
- **Relevant outputs:** `metrics/lai_model_comparison.csv`, `predictions/lai_out_of_fold_predictions.csv`, `error_analysis/lai_error_by_unit.csv`, and `plots/`.
- **Limitations / missing evidence:** 12 groups provide limited independent validation; original ground-truth lineage, satellite matching/cloud-mask workflow and per-fold metrics need verification. No feature-importance output was found. The saved OOF file has residuals but no fold identifier.
- **Vegetation-indices-only experiment:** not implemented. The copied proposal in `shared/documentation/` is a plan only, not a result.

Per-file original path, destination, type, purpose and status are in the [central copy manifest](../README.md#winter_wheat).
