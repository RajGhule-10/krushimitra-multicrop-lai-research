# KrushiMitra Research Artifacts

Central, copy-only inventory for the four independent LAI studies. Original repository files remain in their original paths; no experiments were run and no metric values were edited. Crop-level methods, configuration and limitations: [winter wheat](winter_wheat/README.md), [Ahero rice](rice_ahero/README.md), [Kenya maize](maize_kenya/README.md), [Thailand cassava](cassava_thailand/README.md).

## Verification summary

- 104 existing source files copied: winter wheat 17 (including its coordinate summary stored under `shared/study_areas/`), Ahero rice 21, Kenya maize 42, Thailand cassava 21, plus 3 shared documentation/spatial files. Crop counts exclude the five new README files.
- All 104 source files passed preflight; no source paths were missing and no destination existed before copy.
- SHA-256 hashes and file sizes matched between source and copy for every copied file; source sizes and hashes were unchanged after copying.
- No copy failures. The old duplicated maize Phase 04 fold/prediction/importance outputs were not copied. The 316-row maize satellite source and the 201-row evaluation sample are explicitly distinguished.
- Status definitions: `verified` = file and role confirmed in inspected code/output; `intermediate` = preprocessing/audit/supporting output; `historical` = plan or prior context, not a completed result; `needs verification` = source lineage or validation interpretation remains unresolved.

## Folder layout

```text
research_artifacts/
  README.md
  winter_wheat/{raw_datasets,processed_datasets,predictions,metrics,cross_validation,feature_importance,error_analysis,plots,configurations,source_scripts}/
  rice_ahero/{raw_datasets,processed_datasets,predictions,metrics,cross_validation,feature_importance,error_analysis,plots,configurations,source_scripts}/
  maize_kenya/{raw_datasets,processed_datasets,predictions,metrics,cross_validation,feature_importance,error_analysis,plots,configurations,source_scripts}/
  cassava_thailand/{raw_datasets,processed_datasets,predictions,metrics,cross_validation,feature_importance,error_analysis,plots,configurations,source_scripts}/
  shared/{methodology,study_areas,workflows,documentation}/
```

Empty categories are intentional where no corresponding artifact was found; no missing results were fabricated. The exact original source and destination for every copied file follow.

## winter_wheat

| Original repository path | New destination path | File type | Purpose | Status |
|---|---|---|---|---|
| `outputs/lai_error_by_unit.csv` | `research_artifacts/winter_wheat/error_analysis/lai_error_by_unit.csv` | CSV | Saved grouped or stratified error analysis. | intermediate |
| `outputs/dataset_summary.csv` | `research_artifacts/winter_wheat/metrics/dataset_summary.csv` | CSV | Saved model comparison or dataset metric output. | intermediate |
| `outputs/lai_model_comparison.csv` | `research_artifacts/winter_wheat/metrics/lai_model_comparison.csv` | CSV | Wheat metrics for three feature sets and two models; validation needs verification. | needs verification |
| `outputs/missing_values.csv` | `research_artifacts/winter_wheat/metrics/missing_values.csv` | CSV | Saved model comparison or dataset metric output. | intermediate |
| `outputs/observations_by_season_and_unit.csv` | `research_artifacts/winter_wheat/metrics/observations_by_season_and_unit.csv` | CSV | Saved model comparison or dataset metric output. | intermediate |
| `outputs/spectral_target_summary.csv` | `research_artifacts/winter_wheat/metrics/spectral_target_summary.csv` | CSV | Saved model comparison or dataset metric output. | intermediate |
| `outputs/lai_actual_vs_predicted.png` | `research_artifacts/winter_wheat/plots/lai_actual_vs_predicted.png` | PNG image | Existing research plot copied unchanged. | verified |
| `outputs/lai_by_acquisition_date.png` | `research_artifacts/winter_wheat/plots/lai_by_acquisition_date.png` | PNG image | Existing research plot copied unchanged. | verified |
| `outputs/lai_distribution.png` | `research_artifacts/winter_wheat/plots/lai_distribution.png` | PNG image | Existing research plot copied unchanged. | verified |
| `outputs/lai_out_of_fold_predictions.csv` | `research_artifacts/winter_wheat/predictions/lai_out_of_fold_predictions.csv` | CSV | Wheat actual LAI, grouped OOF predictions and residuals. | needs verification |
| `data/krushimitra_all_campaigns.csv` | `research_artifacts/winter_wheat/processed_datasets/krushimitra_all_campaigns.csv` | CSV | 142-row matched wheat modelling input; separate raw ground-truth source not located. | needs verification |
| `01_data_audit.py` | `research_artifacts/winter_wheat/source_scripts/01_data_audit.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `02_lai_model_comparison.py` | `research_artifacts/winter_wheat/source_scripts/02_lai_model_comparison.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `03_plot_lai_predictions.py` | `research_artifacts/winter_wheat/source_scripts/03_plot_lai_predictions.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `04_unit_error_analysis.py` | `research_artifacts/winter_wheat/source_scripts/04_unit_error_analysis.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `05_verify_physical_units.py` | `research_artifacts/winter_wheat/source_scripts/05_verify_physical_units.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |

## rice_ahero

| Original repository path | New destination path | File type | Purpose | Status |
|---|---|---|---|---|
| `outputs/rice/models/phase12_selected_alphas.csv` | `research_artifacts/rice_ahero/cross_validation/phase12_selected_alphas.csv` | CSV | Ridge alpha selected in each outer fold; not fold-level metrics. | verified |
| `outputs/rice/models/phase11_model_comparison.csv` | `research_artifacts/rice_ahero/metrics/phase11_model_comparison.csv` | CSV | Saved model comparison or dataset metric output. | needs verification |
| `outputs/rice/models/phase12_ridge_comparison.csv` | `research_artifacts/rice_ahero/metrics/phase12_ridge_comparison.csv` | CSV | Saved model comparison or dataset metric output. | needs verification |
| `outputs/rice/models/phase11_oof_predictions.csv` | `research_artifacts/rice_ahero/predictions/phase11_oof_predictions.csv` | CSV | Saved actual values and out-of-fold predictions. | needs verification |
| `outputs/rice/models/phase12_ridge_predictions.csv` | `research_artifacts/rice_ahero/predictions/phase12_ridge_predictions.csv` | CSV | Saved actual values and out-of-fold predictions. | needs verification |
| `data/rice/processed/final_df_rice_campaign_1.csv` | `research_artifacts/rice_ahero/processed_datasets/final_df_rice_campaign_1.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | verified |
| `data/rice/processed/final_df_rice_campaign_2.csv` | `research_artifacts/rice_ahero/processed_datasets/final_df_rice_campaign_2.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | verified |
| `data/rice/processed/final_df_rice_campaign_3.csv` | `research_artifacts/rice_ahero/processed_datasets/final_df_rice_campaign_3.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | verified |
| `outputs/rice/reports/phase10/audited_rice_dataset.csv` | `research_artifacts/rice_ahero/processed_datasets/phase10_audit/audited_rice_dataset.csv` | CSV | Ahero raw-to-processed integrity audit output. | intermediate |
| `outputs/rice/reports/phase10/campaign_1_lai_comparison.csv` | `research_artifacts/rice_ahero/processed_datasets/phase10_audit/campaign_1_lai_comparison.csv` | CSV | Ahero raw-to-processed integrity audit output. | intermediate |
| `outputs/rice/reports/phase10/campaign_2_lai_comparison.csv` | `research_artifacts/rice_ahero/processed_datasets/phase10_audit/campaign_2_lai_comparison.csv` | CSV | Ahero raw-to-processed integrity audit output. | intermediate |
| `outputs/rice/reports/phase10/campaign_3_lai_comparison.csv` | `research_artifacts/rice_ahero/processed_datasets/phase10_audit/campaign_3_lai_comparison.csv` | CSV | Ahero raw-to-processed integrity audit output. | intermediate |
| `outputs/rice/reports/phase10/campaign_integrity_summary.csv` | `research_artifacts/rice_ahero/processed_datasets/phase10_audit/campaign_integrity_summary.csv` | CSV | Ahero raw-to-processed integrity audit output. | intermediate |
| `outputs/rice/reports/phase10/farm_campaign_history.csv` | `research_artifacts/rice_ahero/processed_datasets/phase10_audit/farm_campaign_history.csv` | CSV | Ahero raw-to-processed integrity audit output. | intermediate |
| `outputs/rice/reports/phase10/missing_farms_report.csv` | `research_artifacts/rice_ahero/processed_datasets/phase10_audit/missing_farms_report.csv` | CSV | Ahero raw-to-processed integrity audit output. | intermediate |
| `data/rice/raw/Rice_campaign_1_LAI_Data.csv` | `research_artifacts/rice_ahero/raw_datasets/Rice_campaign_1_LAI_Data.csv` | CSV | Original ground-truth or source dataset copied unchanged. | verified |
| `data/rice/raw/Rice_campaign_2_LAI_Data.csv` | `research_artifacts/rice_ahero/raw_datasets/Rice_campaign_2_LAI_Data.csv` | CSV | Original ground-truth or source dataset copied unchanged. | verified |
| `data/rice/raw/Rice_campaign_3_LAI_Data.csv` | `research_artifacts/rice_ahero/raw_datasets/Rice_campaign_3_LAI_Data.csv` | CSV | Original ground-truth or source dataset copied unchanged. | verified |
| `scripts/rice/phase10_audit_ahero_dataset.py` | `research_artifacts/rice_ahero/source_scripts/phase10_audit_ahero_dataset.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/rice/phase11_train_lai_models.py` | `research_artifacts/rice_ahero/source_scripts/phase11_train_lai_models.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/rice/phase12_optimize_ridge.py` | `research_artifacts/rice_ahero/source_scripts/phase12_optimize_ridge.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |

## maize_kenya

| Original repository path | New destination path | File type | Purpose | Status |
|---|---|---|---|---|
| `outputs/maize/reports/phase04a_fold_metrics.csv` | `research_artifacts/maize_kenya/cross_validation/phase04a_fold_metrics.csv` | CSV | Saved fold-level validation or tuning output. | verified |
| `outputs/maize/reports/phase04b_best_parameters_by_fold.csv` | `research_artifacts/maize_kenya/cross_validation/phase04b_best_parameters_by_fold.csv` | CSV | Saved fold-level validation or tuning output. | verified |
| `outputs/maize/reports/phase04b_outer_fold_metrics.csv` | `research_artifacts/maize_kenya/cross_validation/phase04b_outer_fold_metrics.csv` | CSV | Saved fold-level validation or tuning output. | verified |
| `outputs/maize/reports/phase04a_campaign_error_analysis.csv` | `research_artifacts/maize_kenya/error_analysis/phase04a_campaign_error_analysis.csv` | CSV | Saved grouped or stratified error analysis. | verified |
| `outputs/maize/reports/phase04a_error_analysis_report.txt` | `research_artifacts/maize_kenya/error_analysis/phase04a_error_analysis_report.txt` | Plain text | Saved grouped or stratified error analysis. | verified |
| `outputs/maize/reports/phase04a_extraction_method_error_analysis.csv` | `research_artifacts/maize_kenya/error_analysis/phase04a_extraction_method_error_analysis.csv` | CSV | Saved grouped or stratified error analysis. | verified |
| `outputs/maize/reports/phase04a_lai_range_error_analysis.csv` | `research_artifacts/maize_kenya/error_analysis/phase04a_lai_range_error_analysis.csv` | CSV | Saved grouped or stratified error analysis. | verified |
| `outputs/maize/reports/phase04b_optimization_report.txt` | `research_artifacts/maize_kenya/error_analysis/phase04b_optimization_report.txt` | Plain text | Saved grouped or stratified error analysis. | verified |
| `outputs/maize/reports/phase04a_permutation_importance_by_fold.csv` | `research_artifacts/maize_kenya/feature_importance/phase04a_permutation_importance_by_fold.csv` | CSV | Saved feature importance output. | verified |
| `outputs/maize/reports/phase04a_permutation_importance_summary.csv` | `research_artifacts/maize_kenya/feature_importance/phase04a_permutation_importance_summary.csv` | CSV | Saved feature importance output. | verified |
| `outputs/maize/reports/phase04a_model_comparison.csv` | `research_artifacts/maize_kenya/metrics/phase04a_model_comparison.csv` | CSV | Corrected Phase 04A metrics; spatial-reliable RF R²=0.1064. | verified |
| `outputs/maize/reports/phase04b_nested_model_comparison.csv` | `research_artifacts/maize_kenya/metrics/phase04b_nested_model_comparison.csv` | CSV | Phase 04B nested tuned RF metrics; R²=0.0928, a distinct experiment. | verified |
| `outputs/maize/reports/phase04a_oof_predictions.csv` | `research_artifacts/maize_kenya/predictions/phase04a_oof_predictions.csv` | CSV | Saved actual values and out-of-fold predictions. | verified |
| `outputs/maize/reports/phase04b_oof_predictions.csv` | `research_artifacts/maize_kenya/predictions/phase04b_oof_predictions.csv` | CSV | Saved actual values and out-of-fold predictions. | verified |
| `data/maize/processed/maize_excluded_observations.csv` | `research_artifacts/maize_kenya/processed_datasets/maize_excluded_observations.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/maize/processed/maize_final_master_456.csv` | `research_artifacts/maize_kenya/processed_datasets/maize_final_master_456.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/maize/processed/maize_final_satellite_features.csv` | `research_artifacts/maize_kenya/processed_datasets/maize_final_satellite_features.csv` | CSV | 316-row satellite-feature source; distinct from the 201-row evaluation subset. | verified |
| `data/maize/processed/maize_gps_parcel_validation.csv` | `research_artifacts/maize_kenya/processed_datasets/maize_gps_parcel_validation.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/maize/processed/maize_ground_truth_audited.csv` | `research_artifacts/maize_kenya/processed_datasets/maize_ground_truth_audited.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | verified |
| `data/maize/processed/maize_held_observations.csv` | `research_artifacts/maize_kenya/processed_datasets/maize_held_observations.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/maize/processed/maize_invalid_gps_records.csv` | `research_artifacts/maize_kenya/processed_datasets/maize_invalid_gps_records.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/maize/processed/maize_parcel_distance_diagnostics.csv` | `research_artifacts/maize_kenya/processed_datasets/maize_parcel_distance_diagnostics.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/maize/processed/maize_sentinel2_candidate_observations.csv` | `research_artifacts/maize_kenya/processed_datasets/maize_sentinel2_candidate_observations.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/maize/processed/maize_sentinel2_extracted.csv` | `research_artifacts/maize_kenya/processed_datasets/maize_sentinel2_extracted.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/maize/processed/maize_spatial_mismatches.csv` | `research_artifacts/maize_kenya/processed_datasets/maize_spatial_mismatches.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/maize/processed/maize_suspicious_records_review.csv` | `research_artifacts/maize_kenya/processed_datasets/maize_suspicious_records_review.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/maize/processed/maize_unmatched_field_farms.csv` | `research_artifacts/maize_kenya/processed_datasets/maize_unmatched_field_farms.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/maize/raw/Maize_campaign_1_LAI_Data.csv` | `research_artifacts/maize_kenya/raw_datasets/Maize_campaign_1_LAI_Data.csv` | CSV | Original ground-truth or source dataset copied unchanged. | verified |
| `data/maize/raw/Maize_campaign_2_LAI_Data.csv` | `research_artifacts/maize_kenya/raw_datasets/Maize_campaign_2_LAI_Data.csv` | CSV | Original ground-truth or source dataset copied unchanged. | verified |
| `data/maize/raw/Maize_campaign_3_LAI_Data.csv` | `research_artifacts/maize_kenya/raw_datasets/Maize_campaign_3_LAI_Data.csv` | CSV | Original ground-truth or source dataset copied unchanged. | verified |
| `scripts/maize/phase01_prepare_maize_dataset.py` | `research_artifacts/maize_kenya/source_scripts/phase01_prepare_maize_dataset.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/maize/phase01b_investigate_spatial_mismatches.py` | `research_artifacts/maize_kenya/source_scripts/phase01b_investigate_spatial_mismatches.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/maize/phase01c_measure_parcel_distances.py` | `research_artifacts/maize_kenya/source_scripts/phase01c_measure_parcel_distances.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/maize/phase01d_inspect_gps_outliers.py` | `research_artifacts/maize_kenya/source_scripts/phase01d_inspect_gps_outliers.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/maize/phase01e_review_suspicious_records.py` | `research_artifacts/maize_kenya/source_scripts/phase01e_review_suspicious_records.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/maize/phase02_prepare_final_maize_dataset.py` | `research_artifacts/maize_kenya/source_scripts/phase02_prepare_final_maize_dataset.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/maize/phase03_extract_sentinel2.py` | `research_artifacts/maize_kenya/source_scripts/phase03_extract_sentinel2.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/maize/phase03b_diagnose_sentinel2_failures.py` | `research_artifacts/maize_kenya/source_scripts/phase03b_diagnose_sentinel2_failures.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/maize/phase03c_compare_exact_vs_neighbourhood.py` | `research_artifacts/maize_kenya/source_scripts/phase03c_compare_exact_vs_neighbourhood.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/maize/phase03d_build_final_maize_dataset.py` | `research_artifacts/maize_kenya/source_scripts/phase03d_build_final_maize_dataset.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/maize/phase04a_corrected_error_analysis.py` | `research_artifacts/maize_kenya/source_scripts/phase04a_corrected_error_analysis.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/maize/phase04b_optimize_maize_models.py` | `research_artifacts/maize_kenya/source_scripts/phase04b_optimize_maize_models.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |

## cassava_thailand

| Original repository path | New destination path | File type | Purpose | Status |
|---|---|---|---|---|
| `outputs/cassava/models/phase03_cassava_selected_alphas.csv` | `research_artifacts/cassava_thailand/cross_validation/phase03_cassava_selected_alphas.csv` | CSV | Saved fold-level validation or tuning output. | verified |
| `outputs/cassava/models/phase02_cassava_map_error_analysis.csv` | `research_artifacts/cassava_thailand/error_analysis/phase02_cassava_map_error_analysis.csv` | CSV | Saved grouped or stratified error analysis. | intermediate |
| `outputs/cassava/models/phase02_cassava_plot_type_error_analysis.csv` | `research_artifacts/cassava_thailand/error_analysis/phase02_cassava_plot_type_error_analysis.csv` | CSV | Saved grouped or stratified error analysis. | intermediate |
| `outputs/cassava/models/phase03_cassava_feature_importance.csv` | `research_artifacts/cassava_thailand/feature_importance/phase03_cassava_feature_importance.csv` | CSV | Held-out permutation importance summary; SeLI ranks first. | verified |
| `outputs/cassava/models/phase03_cassava_feature_importance_by_fold.csv` | `research_artifacts/cassava_thailand/feature_importance/phase03_cassava_feature_importance_by_fold.csv` | CSV | Held-out permutation importance values by outer fold. | verified |
| `outputs/cassava/models/phase02_cassava_model_comparison.csv` | `research_artifacts/cassava_thailand/metrics/phase02_cassava_model_comparison.csv` | CSV | Saved model comparison or dataset metric output. | verified |
| `outputs/cassava/models/phase03_cassava_ridge_comparison.csv` | `research_artifacts/cassava_thailand/metrics/phase03_cassava_ridge_comparison.csv` | CSV | Saved model comparison or dataset metric output. | verified |
| `outputs/cassava/models/phase02_cassava_oof_predictions.csv` | `research_artifacts/cassava_thailand/predictions/phase02_cassava_oof_predictions.csv` | CSV | Saved actual values and out-of-fold predictions. | verified |
| `outputs/cassava/models/phase03_cassava_ridge_predictions.csv` | `research_artifacts/cassava_thailand/predictions/phase03_cassava_ridge_predictions.csv` | CSV | Saved actual values and out-of-fold predictions. | verified |
| `data/cassava/processed/cassava_lai_plot_map_aggregated.csv` | `research_artifacts/cassava_thailand/processed_datasets/cassava_lai_plot_map_aggregated.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/cassava/processed/cassava_lai_s2_matched.csv` | `research_artifacts/cassava_thailand/processed_datasets/cassava_lai_s2_matched.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | verified |
| `data/cassava/processed/cassava_sentinel2_plot_map_features.csv` | `research_artifacts/cassava_thailand/processed_datasets/cassava_sentinel2_plot_map_features.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/cassava/processed/cassava_unmatched_lai_records.csv` | `research_artifacts/cassava_thailand/processed_datasets/cassava_unmatched_lai_records.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/cassava/processed/cassava_unmatched_s2_records.csv` | `research_artifacts/cassava_thailand/processed_datasets/cassava_unmatched_s2_records.csv` | CSV | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `outputs/cassava/reports/phase01_cassava_data_quality.txt` | `research_artifacts/cassava_thailand/processed_datasets/phase01_cassava_data_quality.txt` | Plain text | Processed, matched, candidate, extracted or QA dataset; see crop README for row-role distinction. | intermediate |
| `data/cassava/raw/Ground-LAI-Clean.csv` | `research_artifacts/cassava_thailand/raw_datasets/Ground-LAI-Clean.csv` | CSV | Original ground-truth or source dataset copied unchanged. | verified |
| `data/cassava/raw/all_index_zonal_median.csv` | `research_artifacts/cassava_thailand/raw_datasets/all_index_zonal_median.csv` | CSV | Satellite-derived zonal index source; upstream Earth Engine workflow is not present. | needs verification |
| `scripts/cassava/phase01_prepare_cassava_dataset.py` | `research_artifacts/cassava_thailand/source_scripts/phase01_prepare_cassava_dataset.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/cassava/phase01b_check_lai_types.py` | `research_artifacts/cassava_thailand/source_scripts/phase01b_check_lai_types.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/cassava/phase02_train_cassava_models.py` | `research_artifacts/cassava_thailand/source_scripts/phase02_train_cassava_models.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |
| `scripts/cassava/phase03_optimize_ridge.py` | `research_artifacts/cassava_thailand/source_scripts/phase03_optimize_ridge.py` | Python script | Original preprocessing, audit, training or evaluation script copied unchanged. | verified |

## shared

| Original repository path | New destination path | File type | Purpose | Status |
|---|---|---|---|---|
| `README.md` | `research_artifacts/shared/documentation/README.md` | Markdown | Original project scope and methodology overview. | verified |
| `docs/wheat_vegetation_indices_only_plan.md` | `research_artifacts/shared/documentation/wheat_vegetation_indices_only_plan.md` | Markdown | Unimplemented, approval-gated wheat indices-only plan; not an experiment result. | historical |
| `data/maize/raw/Narok.gpkg` | `research_artifacts/shared/study_areas/Narok.gpkg` | GeoPackage | Narok maize/wheat parcel geometries used for GPS and parcel validation. | verified |
| `outputs/physical_unit_coordinate_summary.csv` | `research_artifacts/shared/study_areas/physical_unit_coordinate_summary.csv` | CSV | Wheat field-unit coordinate summary; not a boundary. | verified |

## Known omissions and cautions

- Wheat’s separate original ground-truth source, feature-importance output, fold IDs/metrics and GEE matching workflow were not located. The wheat vegetation-indices-only document is an unimplemented plan.
- Ahero rice has no saved fold-wise metrics or feature importance in the inspected artifacts; no Ahero GEE extraction/matching workflow was found. Ranchi/India research was not copied into `rice_ahero/`.
- Maize Phase 04A (baseline R² 0.1064) and Phase 04B (nested tuned R² 0.0928) are distinct 201-observation evaluations. The old Phase 04 output files with duplicated records were excluded.
- Cassava SeLI is first in the existing held-out permutation-importance summary (mean 0.0406025623760636). Upstream satellite processing provenance and study-area geometry remain unresolved.

## Phase 3 publication figures

Generated by [`generate_research_figures.py`](./generate_research_figures.py), using only the copied prediction, metric, fold-metric and feature-importance CSVs. The script does not fit models. It checks selected OOF metrics against the saved comparison tables and records the source CSV and script name in each figure. There are 39 generated figure stems, each saved as PNG (300 DPI) and PDF. Three pre-existing wheat source PNGs remain alongside the generated figures; the copied `winter_wheat/plots/lai_distribution.png` was restored and SHA-256 verified against `outputs/lai_distribution.png`. The generated wheat OOF-sample distribution uses a distinct stem.

Metrics below are copied as stored in the source comparison CSVs (six decimal places). The performance charts are crop-specific; these are separate studies and must not be interpreted as a controlled cross-crop comparison. Model labels and validation details distinguish different datasets and procedures within each crop.

### Selected OOF prediction series and distributions

| Crop / series | Prediction source | Target; validation; sample | Saved MAE | Saved RMSE | Saved R² | Actual LAI mean / median |
|---|---|---|---:|---:|---:|---:|
| Winter wheat, Bands_and_indices Random Forest | `winter_wheat/predictions/lai_out_of_fold_predictions.csv` | `LAI_mean`; 5-fold `GroupKFold` by `Unit_ID`; N=142, 12 units | 0.748988 | 1.050623 | 0.715990 | 2.185704 / 1.800000 |
| Ahero rice, Phase 12 tuned Ridge | `rice_ahero/predictions/phase12_ridge_predictions.csv` | `LAI`; nested 5 outer / 4 inner `GroupKFold` by `Farm_ID`; N=177 | 0.612470 | 0.772025 | 0.693315 | 4.844642 / 5.090000 |
| Kenya maize, Phase 04A spatial-reliable baseline Random Forest | `maize_kenya/predictions/phase04a_oof_predictions.csv` | `LAI`; 5-fold `GroupKFold` by `Farm_ID`; N=201, 50 farms | 0.599753 | 0.772515 | 0.106407 | 2.221493 / 2.190000 |
| Kenya maize, Phase 04B nested full-feature Random Forest | `maize_kenya/predictions/phase04b_oof_predictions.csv` | `LAI`; nested 5 outer / up to 4 inner grouped folds by `Farm_ID`; N=201, 50 farms | 0.603259 | 0.778359 | 0.092836 | Same 201-row spatial-reliable sample as Phase 04A |
| Cassava, Phase 03 nested tuned Ridge | `cassava_thailand/predictions/phase03_cassava_ridge_predictions.csv` | `LAI`; nested 5 outer / 4 inner `GroupKFold` by `Plot_ID`; N=232 | 0.304584 | 0.405304 | 0.514711 | 1.299796 / 1.225000 |

LAI distribution figures use the actual values in the listed OOF prediction sample, not an independently reconstructed or expanded dataset. Residuals in the two residual figures for each prediction series are calculated as actual minus predicted LAI.

### Figure catalog

Each listed stem has both `.png` and `.pdf` outputs under that crop's `plots/` directory. Actual-versus-predicted figures include the 1:1 line and the corresponding saved MAE, RMSE and R². Residual figures use actual-minus-predicted residuals and include a zero-error reference. Distribution figures show the ground-measured LAI values, mean, median and N.

| Crop | Output stems | Source CSVs and figure content |
|---|---|---|
| Winter wheat | `actual_vs_predicted_bands_and_indices_random_forest`; `residuals_vs_predicted_bands_and_indices_random_forest`; `residual_distribution_bands_and_indices_random_forest`; `lai_distribution_oof_sample`; `model_performance_mae`; `model_performance_rmse`; `model_performance_r2` | Prediction and residual/distribution figures: `winter_wheat/predictions/lai_out_of_fold_predictions.csv` (Bands_and_indices Random Forest subset). Three performance charts: `winter_wheat/metrics/lai_model_comparison.csv` (six saved model/experiment rows listed below). No feature-importance or fold-level metric figure was generated. |
| Ahero rice | `actual_vs_predicted_phase12_nested_ridge`; `residuals_vs_predicted_phase12_nested_ridge`; `residual_distribution_phase12_nested_ridge`; `lai_distribution`; `model_performance_mae`; `model_performance_rmse`; `model_performance_r2` | Prediction and residual/distribution figures: `rice_ahero/predictions/phase12_ridge_predictions.csv` (tuned Ridge). Performance charts: `rice_ahero/metrics/phase11_model_comparison.csv` and `rice_ahero/metrics/phase12_ridge_comparison.csv`. No feature-importance or fold-level metric figure was generated. |
| Kenya maize | `actual_vs_predicted_phase04a_baseline_random_forest`; `residuals_vs_predicted_phase04a_baseline_random_forest`; `residual_distribution_phase04a_baseline_random_forest`; `actual_vs_predicted_phase04b_nested_random_forest`; `residuals_vs_predicted_phase04b_nested_random_forest`; `residual_distribution_phase04b_nested_random_forest`; `lai_distribution`; `phase04a_spatial_reliable_permutation_importance`; `model_performance_mae`; `model_performance_rmse`; `model_performance_r2`; `phase04a_spatial_reliable_fold_mae`; `phase04a_spatial_reliable_fold_rmse`; `phase04a_spatial_reliable_fold_r2`; `phase04b_nested_fold_mae`; `phase04b_nested_fold_rmse`; `phase04b_nested_fold_r2` | Phase 04A prediction figures: `maize_kenya/predictions/phase04a_oof_predictions.csv`; Phase 04B prediction figures: `maize_kenya/predictions/phase04b_oof_predictions.csv`; importance: `maize_kenya/feature_importance/phase04a_permutation_importance_summary.csv` (corrected Spatial_Reliable rows); performance: `maize_kenya/metrics/phase04a_model_comparison.csv` and `maize_kenya/metrics/phase04b_nested_model_comparison.csv`; fold charts: `maize_kenya/cross_validation/phase04a_fold_metrics.csv` and `maize_kenya/cross_validation/phase04b_outer_fold_metrics.csv`. The two RF prediction series remain separate. |
| Cassava Thailand | `actual_vs_predicted_phase03_nested_ridge`; `residuals_vs_predicted_phase03_nested_ridge`; `residual_distribution_phase03_nested_ridge`; `lai_distribution`; `phase03_nested_ridge_permutation_importance`; `model_performance_mae`; `model_performance_rmse`; `model_performance_r2` | Prediction and residual/distribution figures: `cassava_thailand/predictions/phase03_cassava_ridge_predictions.csv`; importance: `cassava_thailand/feature_importance/phase03_cassava_feature_importance.csv` (held-out permutation importance; SeLI ranks first, mean importance 0.0406025623760636); performance: `cassava_thailand/metrics/phase02_cassava_model_comparison.csv` and `cassava_thailand/metrics/phase03_cassava_ridge_comparison.csv`. No fold-level metric figure was generated. |

### Saved values shown in model-performance charts

The three `model_performance_*` charts for a crop use only the rows listed for that crop below. `MAE`, `RMSE` and `R²` are kept as separate charts; model names retain their dataset/phase distinctions. Rows present in a source comparison CSV but not listed here are not plotted.

**Winter wheat** — source: `winter_wheat/metrics/lai_model_comparison.csv`; all rows have N=142, 12 units and 5 folds.

The `NDVI_only` label below is retained from the existing comparison CSV; it does not mark the separate proposed vegetation-indices-only experiment as completed.

| Experiment | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Bands_and_indices | Random_Forest | 0.748988 | 1.050623 | 0.715990 |
| Multispectral_bands | Random_Forest | 0.797579 | 1.094438 | 0.691808 |
| Multispectral_bands | Ridge_Regression | 0.886395 | 1.163265 | 0.651826 |
| Bands_and_indices | Ridge_Regression | 0.910195 | 1.202249 | 0.628098 |
| NDVI_only | Random_Forest | 1.012010 | 1.425638 | 0.477053 |
| NDVI_only | Ridge_Regression | 1.291410 | 1.684009 | 0.270327 |

**Ahero rice** — sources: `rice_ahero/metrics/phase11_model_comparison.csv` (5-fold grouped validation by `Farm_ID`) and `rice_ahero/metrics/phase12_ridge_comparison.csv` (nested 5/4-fold grouped validation by `Farm_ID`); N=177. The chart plots the Phase 11 Random Forest and both Phase 12 Ridge rows. Phase 11 Ridge Regression is present in its source CSV but is omitted from the chart.

| Phase / model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Phase 11 Random Forest | 0.614678 | 0.794409 | 0.675274 |
| Phase 12 Ridge alpha=1.0 (fixed) | 0.609468 | 0.774095 | 0.691668 |
| Phase 12 Ridge (nested CV tuned) | 0.612470 | 0.772025 | 0.693315 |

**Kenya maize** — sources: `maize_kenya/metrics/phase04a_model_comparison.csv` (5-fold `Farm_ID` grouping) and `maize_kenya/metrics/phase04b_nested_model_comparison.csv` (5 outer grouped folds). The chart plots three Phase 04A `Spatial_Reliable` rows (N=201) and all four Phase 04B rows (N=201), with phases kept separately labeled. Phase 04A `Full_316` and `Original_Phase03` rows are present in its source CSV but omitted from the chart.

| Phase / dataset | Model | N | MAE | RMSE | R² |
|---|---|---:|---:|---:|---:|
| Phase 04A Spatial_Reliable | Ridge | 201 | 0.632975 | 0.805392 | 0.028728 |
| Phase 04A Spatial_Reliable | Random Forest | 201 | 0.599753 | 0.772515 | 0.106407 |
| Phase 04A Spatial_Reliable | Dummy Mean | 201 | 0.636808 | 0.819430 | -0.005425 |
| Phase 04B nested | Ridge_Full | 201 | 0.653786 | 0.842357 | -0.062473 |
| Phase 04B nested | RandomForest_Full | 201 | 0.603259 | 0.778359 | 0.092836 |
| Phase 04B nested | RandomForest_Reduced | 201 | 0.607857 | 0.790415 | 0.064515 |
| Phase 04B nested | Dummy_Mean | 201 | 0.636808 | 0.819430 | -0.005425 |

**Cassava Thailand** — sources: `cassava_thailand/metrics/phase02_cassava_model_comparison.csv` (5-fold grouped validation by `Plot_ID`) and `cassava_thailand/metrics/phase03_cassava_ridge_comparison.csv` (nested 5/4-fold grouped validation by `Plot_ID`); N=232. The chart plots the Phase 02 Mean Baseline and Random Forest, plus both Phase 03 Ridge rows. Phase 02 Ridge Regression is present in its source CSV but omitted from the chart; its saved metrics match the Phase 03 fixed Ridge row shown.

| Phase / model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Phase 02 Random Forest | 0.319741 | 0.431526 | 0.449887 |
| Phase 02 Mean Baseline | 0.458586 | 0.582753 | -0.003248 |
| Phase 03 Ridge alpha=1.0 (fixed) | 0.308198 | 0.407744 | 0.508851 |
| Phase 03 Ridge (nested CV tuned) | 0.304584 | 0.405304 | 0.514711 |

### Limitations and figure validation

- Wheat, rice and cassava OOF prediction files do not contain saved fold assignments; their figures therefore show pooled OOF predictions and no fabricated per-fold metrics. The maize fold charts use only the saved corrected Phase 04A and Phase 04B fold-metric CSVs.
- Wheat and Ahero rice feature-importance outputs were not found. Importance charts were generated only for corrected maize Phase 04A and cassava Phase 03. Permutation importance is predictive importance, not causal influence.
- Actual-vs-predicted plots use the selected saved OOF columns and source metric checks passed. The maize R² values 0.106407 and 0.092836 refer to different labeled model configurations/procedures and were not merged into one prediction series.
- All 39 generated PNGs were checked for at least 300 DPI and adequate image dimensions; all 39 PDFs passed signature and non-empty-file checks. No failed outputs were found.
