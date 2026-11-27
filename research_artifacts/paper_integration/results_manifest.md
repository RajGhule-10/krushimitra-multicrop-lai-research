# Verified Results Manifest

The figures and metrics below are crop-specific experiment results. They are **not a controlled cross-crop comparison**: the study sites, samples, feature sources, targets, model procedures, and validation details differ. Report each result with its experiment and grouped validation procedure.

## Selected model results

| Crop and experiment | N / groups | Validation | R² | RMSE (LAI units) | MAE (LAI units) | Metric source |
|---|---:|---|---:|---:|---:|---|
| Winter wheat, Bands + indices Random Forest | 142 / 12 `Unit_ID` | 5-fold `GroupKFold` by `Unit_ID`; pooled OOF predictions | 0.715990 | 1.050623 | 0.748988 | [`winter_wheat/metrics/lai_model_comparison.csv`](../winter_wheat/metrics/lai_model_comparison.csv) |
| Ahero rice, Phase 12 tuned Ridge | 177 / 74 `Farm_ID` | Nested 5 outer / 4 inner `GroupKFold` by `Farm_ID`; pooled outer-fold OOF predictions | 0.693315 | 0.772025 | 0.612470 | [`rice_ahero/metrics/phase12_ridge_comparison.csv`](../rice_ahero/metrics/phase12_ridge_comparison.csv) |
| Kenya maize, Phase 04A baseline Random Forest (`Spatial_Reliable`) | 201 / 50 `Farm_ID` | 5-fold `GroupKFold` by `Farm_ID`; pooled OOF predictions | 0.106407 | 0.772515 | 0.599753 | [`maize_kenya/metrics/phase04a_model_comparison.csv`](../maize_kenya/metrics/phase04a_model_comparison.csv) |
| Kenya maize, Phase 04B nested full-feature Random Forest | 201 / 50 `Farm_ID` | Nested 5 outer / up to 4 inner `GroupKFold` by `Farm_ID`; pooled outer-fold OOF predictions | 0.092836 | 0.778359 | 0.603259 | [`maize_kenya/metrics/phase04b_nested_model_comparison.csv`](../maize_kenya/metrics/phase04b_nested_model_comparison.csv) |
| Thailand cassava, Phase 03 nested Ridge | 232 / 47 `Plot_ID` | Nested 5 outer / 4 inner `GroupKFold` by `Plot_ID`; pooled outer-fold OOF predictions | 0.514711 | 0.405304 | 0.304584 | [`cassava_thailand/metrics/phase03_cassava_ridge_comparison.csv`](../cassava_thailand/metrics/phase03_cassava_ridge_comparison.csv) |

## Configuration and evidence context

| Crop | Target and selected inputs | Prediction evidence | Configuration evidence and caveats |
|---|---|---|---|
| Winter wheat — Zlatia, Bulgaria | Target `LAI_mean`; ten Sentinel-2 bands plus `NDVI,NDRE,EVI,SAVI,NDMI,NDWI`. Random Forest configuration in the crop README: 300 trees, `max_features=1.0`, `min_samples_leaf=2`, seed 42. | [`winter_wheat/predictions/lai_out_of_fold_predictions.csv`](../winter_wheat/predictions/lai_out_of_fold_predictions.csv) | Five-fold grouped validation by `Unit_ID`. The OOF file does not preserve fold IDs or per-fold metrics. The feature set is Bands + indices; it is not the proposed vegetation-indices-only experiment. |
| Ahero rice — Kenya | Target `LAI`; 24 spectral/index predictors enumerated in the Phase 11 and Phase 12 scripts. Tuned Ridge selects alpha from `[0.001, 0.01, 0.1, 1, 10, 100]` using inner-CV MAE. | [`rice_ahero/predictions/phase12_ridge_predictions.csv`](../rice_ahero/predictions/phase12_ridge_predictions.csv) | Nested grouped validation by `Farm_ID`; no row-level fold IDs or fold-wise metrics are saved. The three campaign datasets total 177 rows. |
| Kenya maize | Target `LAI`; Phase 04A baseline Random Forest uses nine non-duplicate indices. Phase 04B full-feature Random Forest uses that full nine-feature set and tunes its parameters. | [`maize_kenya/predictions/phase04a_oof_predictions.csv`](../maize_kenya/predictions/phase04a_oof_predictions.csv); [`maize_kenya/predictions/phase04b_oof_predictions.csv`](../maize_kenya/predictions/phase04b_oof_predictions.csv) | Phase 04A fixed RF and Phase 04B nested-tuned RF are distinct experiments. Both use the 201-row spatially reliable evaluation subset; the separate satellite-feature source has 316 rows. Do not combine the two RF metric rows. |
| Thailand cassava | Target `LAI`; 13 indices: `BNDVI,CIG,DVI,EVI,GNDVI,GRVI,NDVI,NDWI,RVI,SAVI,SeLI,TCARI,VIG`. Tuned Ridge selects alpha from `[0.001, 0.01, 0.1, 1, 10, 100]` using inner-CV MAE. | [`cassava_thailand/predictions/phase03_cassava_ridge_predictions.csv`](../cassava_thailand/predictions/phase03_cassava_ridge_predictions.csv) | Nested grouped validation by `Plot_ID`; fold-wise model metrics and row-level fold IDs are not saved. Matched sample contains 232 plot-MAP records. |

The selected metrics are reproduced from the saved comparison CSVs and correspond to the listed prediction series. They should be quoted with their model phase and validation method. Grouped cross-validation is internal validation, not independent external validation.
