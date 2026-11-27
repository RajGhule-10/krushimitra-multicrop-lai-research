# Cassava — Thailand

## Research configuration
- **Original/source data:** `raw_datasets/Ground-LAI-Clean.csv` (2,022 field rows) and `raw_datasets/all_index_zonal_median.csv` (7,755 long-format satellite index rows).
- **Final modelling dataset:** `processed_datasets/cassava_lai_s2_matched.csv`, 232 plot-MAP matches across 47 plots and five acquisition dates. Preparation aggregates ground LAI by plot-MAP, pivots indices and joins on plot-MAP.
- **Target / grouping:** `LAI` / `Plot_ID`.
- **Features:** 13 vegetation indices: `BNDVI,CIG,DVI,EVI,GNDVI,GRVI,NDVI,NDWI,RVI,SAVI,SeLI,TCARI,VIG`.
- **Algorithms:** baseline mean, standardized Ridge alpha 1 and Random Forest; nested Ridge compares fixed alpha 1 against alpha tuning over `[0.001,0.01,0.1,1,10,100]`.
- **Validation:** five outer and four inner `GroupKFold` folds grouped by `Plot_ID`; inner selection uses MAE. Fold-wise alpha and permutation importance are saved, but fold-wise model metrics are not.
- **Feature importance:** existing held-out permutation importance ranks **SeLI first**, with mean importance **0.0406025623760636** (summary output). This is predictive permutation importance, not causal importance.
- **Relevant outputs:** Phase 02 baseline and Phase 03 fixed/tuned Ridge metrics, predictions, alpha selections, and importance files.
- **Limitations / missing evidence:** no Earth Engine extraction script or study-area boundary/coordinates located; satellite source provenance needs verification. No per-row residual output or fold-wise metric table was found.

Per-file original path, destination, type, purpose and status are in the [central copy manifest](../README.md#cassava_thailand).
