# Research Limitations Register

This register separates evidence present in the repository from information that remains unverified. The paper should not fill these gaps by inference.

## 1. Upstream satellite extraction provenance — wheat, Ahero rice, and cassava

- **What is known:** The modelling tables contain Sentinel-2 bands or vegetation-index features. Maize has copied extraction scripts documenting Sentinel-2 SR Harmonized, SCL classes 4/5, and temporal/spatial extraction choices. The crop-specific READMEs identify the wheat, Ahero, and cassava feature datasets used downstream.
- **What is missing:** No corresponding upstream GEE/extraction scripts or complete extraction records were found for wheat, Ahero rice, or cassava. Thus the exact collection/version, date windows, cloud masking, spatial reducer, and feature-generation sequence cannot be verified for those three datasets.
- **Why it matters:** Satellite features cannot be independently regenerated or checked for consistency without extraction provenance. It also limits reproducibility and interpretation of differences between crop experiments.
- **Accurate paper statement:** State that the models use the saved Sentinel-2-derived feature tables. Do not claim a specific cloud mask, collection configuration, or reproducible extraction workflow for these three crops until supporting records are located.
- **Evidence:** `../winter_wheat/README.md`; `../rice_ahero/README.md`; `../cassava_thailand/README.md`; maize extraction scripts are inventoried under `../maize_kenya/source_scripts/`.

## 2. Incomplete winter-wheat ground-truth lineage

- **What is known:** The modelling input `data/krushimitra_all_campaigns.csv` contains 142 matched rows and the model target `LAI_mean`; the evaluated sample has 12 `Unit_ID` groups.
- **What is missing:** A separate original raw ground-truth source and a complete record of measurement, cleaning, matching, and exclusion steps were not found in the copied evidence. The matched modelling input must not be relabelled as the original ground-truth dataset.
- **Why it matters:** The provenance, representativeness, and possible selection of the observations cannot be independently audited from the matched table alone.
- **Accurate paper statement:** Describe the 142-row table as the modelling/evaluation input and explicitly qualify the availability of the underlying ground-truth lineage. Do not make claims about complete campaign coverage or exclusion rules without evidence.
- **Evidence:** `../winter_wheat/README.md`; `../winter_wheat/processed_datasets/` and `../winter_wheat/raw_datasets/`; inventory in `../README.md`; source table `../../data/krushimitra_all_campaigns.csv`.

## 3. Unresolved Ahero campaign exclusions

- **What is known:** Three raw Ahero campaign files and three processed campaign tables are present. The processed tables total 177 observations (43, 60, and 74). Phase 10 integrity audit outputs compare LAI values and list farms absent from processed campaign data.
- **What is missing:** The reason and eligibility rule for every farm or record absent from the processed campaign tables are not fully established by the audit outputs. The completeness of the campaign-level exclusion history remains to be verified.
- **Why it matters:** Unexplained exclusions may affect sample representativeness, campaign balance, and the interpretation of grouped validation.
- **Accurate paper statement:** Report that the model used the 177 observations in the three processed campaign tables. Do not describe absent records as quality-control exclusions or assert that all eligible farms were retained unless the exclusion criteria and records are resolved.
- **Evidence:** `../rice_ahero/processed_datasets/phase10_audit/`; `../rice_ahero/raw_datasets/`; `../rice_ahero/README.md`.

## 4. Maize 316-row feature source versus 201-row evaluation subset

- **What is known:** The satellite-feature source contains 316 records. The Phase 04A and Phase 04B results and OOF predictions use 201 spatially reliable observations across 50 `Farm_ID` groups. The crop README identifies the evaluation subset with `GPS_Inside_Matched_Parcel`.
- **What is missing:** A standalone persisted 201-row dataset and a fully consolidated row-level accounting of every exclusion from 316 to 201 are not present in the central artifact set.
- **Why it matters:** The data population behind each metric must be clear; using 316 as the reported evaluation sample would misstate the validation results.
- **Accurate paper statement:** State that the source feature dataset has 316 rows and the reported Phase 04A/04B evaluation uses a 201-row spatially reliable subset. Keep the two populations and their results separate; do not imply that the 316-row experiment produced the reported 201-row metrics.
- **Evidence:** `../maize_kenya/processed_datasets/maize_final_satellite_features.csv`; `../maize_kenya/predictions/phase04a_oof_predictions.csv`; `../maize_kenya/predictions/phase04b_oof_predictions.csv`; Phase 04A/04B scripts under `../maize_kenya/source_scripts/`.

## 5. Cassava matching and unmatched records

- **What is known:** The raw Ground-LAI-Clean source has 2,022 field rows and the long-format satellite index source has 7,755 rows. Preparation aggregates by plot-MAP, pivots indices, and joins by plot-MAP. The modelling table contains 232 matched records across 47 `Plot_ID` groups. Separate unmatched LAI and satellite-record CSVs are present.
- **What is missing:** A complete account of unmatched-record causes, any duplicate resolution, and the full set of inclusion/exclusion decisions has not been verified from the available summary alone.
- **Why it matters:** Match success and exclusion patterns may introduce selection effects and affect the representativeness of the model sample.
- **Accurate paper statement:** Describe the 232-row matched dataset and the plot-MAP aggregation/join supported by the preparation workflow. Do not claim all field or satellite records were matched; quantify and explain unmatched records only after reviewing the records and documented matching rules.
- **Evidence:** `../cassava_thailand/raw_datasets/Ground-LAI-Clean.csv`; `../cassava_thailand/raw_datasets/all_index_zonal_median.csv`; `../cassava_thailand/processed_datasets/cassava_lai_s2_matched.csv`; `../cassava_thailand/processed_datasets/cassava_unmatched_lai_records.csv`; `../cassava_thailand/processed_datasets/cassava_unmatched_s2_records.csv`.

## 6. Missing fold assignments and fold-wise metrics — wheat, Ahero rice, and cassava

- **What is known:** These crops have saved OOF prediction files and aggregate metric results. Their validation procedures are described in the scripts/READMEs: wheat uses five-fold grouping by `Unit_ID`; Ahero Phase 12 uses nested five outer/four inner folds by `Farm_ID`; cassava Phase 03 uses nested five outer/four inner folds by `Plot_ID`. Cassava also has fold-wise alpha and permutation-importance outputs.
- **What is missing:** The wheat, rice, and cassava prediction tables do not preserve per-row fold assignments, and no fold-wise model metric outputs were found for these experiments. Cassava's alpha/importance fold outputs are not fold-wise prediction metrics.
- **Why it matters:** Fold-level error distributions cannot be recovered reliably from pooled predictions alone. Inventing fold labels or calling pooled OOF plots fold-wise would misrepresent the validation evidence.
- **Accurate paper statement:** Report pooled OOF metrics and identify them as pooled. Do not report fold-wise model metrics for these three crops. To add them, generate/preserve fold IDs and fold metrics from a documented rerun or from existing fold-level records if they are located.
- **Evidence:** `../winter_wheat/predictions/lai_out_of_fold_predictions.csv`; `../rice_ahero/predictions/phase12_ridge_predictions.csv`; `../cassava_thailand/predictions/phase03_cassava_ridge_predictions.csv`; corresponding `cross_validation/` directories.

## 7. No independent external validation

- **What is known:** The reported validation is grouped cross-validation within each crop's available sample: wheat by `Unit_ID`, rice and maize by `Farm_ID`, and cassava by `Plot_ID`.
- **What is missing:** No separate, untouched external site, campaign/year, or independently collected cohort is reported as a final evaluation set.
- **Why it matters:** Grouped folds reduce leakage between records sharing the grouping identifier, but do not establish transfer to new regions, seasons, sensors, or acquisition workflows.
- **Accurate paper statement:** Describe results as internal grouped cross-validation evidence. Do not claim external validation, broad geographic generalization, or deployment readiness.
- **Evidence:** Crop-specific READMEs and validation scripts under each crop's `../<crop>/source_scripts/` directory.

## 8. Weak maize predictive performance

- **What is known:** The 201-row Phase 04A baseline Random Forest has R² 0.106407, RMSE 0.772515, and MAE 0.599753. The distinct Phase 04B nested full-feature Random Forest has R² 0.092836, RMSE 0.778359, and MAE 0.603259. Both use 50 grouped farms; the Phase 04A and Phase 04B procedures are not interchangeable.
- **What is missing:** The saved evidence does not establish a robust improvement from nested tuning or performance that supports operational LAI estimation. No external validation is available.
- **Why it matters:** Low R² and fold variability indicate limited predictive strength on this sample and constrain the practical conclusions that can be drawn.
- **Accurate paper statement:** Report each result separately, state that maize prediction was weak on the evaluated sample, and discuss the result as a limitation. Do not present tuning as an improvement or characterize this performance as reliable for field decisions.
- **Evidence:** `../maize_kenya/metrics/phase04a_model_comparison.csv`; `../maize_kenya/metrics/phase04b_nested_model_comparison.csv`; corresponding fold-metric CSVs under `../maize_kenya/cross_validation/`.

## 9. Limits of permutation feature importance

- **What is known:** Corrected Phase 04A maize outputs contain held-out, fold-aggregated permutation importance. Cassava Phase 03 held-out permutation importance ranks SeLI first, with saved mean importance 0.0406025623760636.
- **What is missing:** These values do not establish causal effects. Importance can depend on the evaluated sample, model, feature correlations, fold composition, and permutation procedure; they do not establish stable agronomic relevance by themselves. No wheat or Ahero rice feature-importance output was found.
- **Why it matters:** Readers may otherwise interpret a predictive diagnostic as causal evidence or infer omitted feature rankings for crops without results.
- **Accurate paper statement:** Call the values held-out permutation importance for the stated model and validation procedure. Say that SeLI ranked highest in the saved cassava analysis, not that it causes higher LAI. State that wheat and rice importance results are unavailable.
- **Evidence:** `../maize_kenya/feature_importance/phase04a_permutation_importance_summary.csv`; `../cassava_thailand/feature_importance/phase03_cassava_feature_importance.csv`; crop `feature_importance/` directories.

## 10. No validated farmer-advisory deployment

- **What is known:** The repository contains crop-specific modelling experiments and saved evaluation artifacts.
- **What is missing:** No validated farmer-facing deployment, prospective field trial, advisory workflow, or evidence that recommendations improve agricultural outcomes was found.
- **Why it matters:** Predictive model evaluation alone does not demonstrate safe, useful, or effective agricultural advice in practice.
- **Accurate paper statement:** Present KrushiMitra as a research framework for LAI estimation experiments. Do not claim that it is deployed for farmers or provides validated agricultural recommendations.
- **Evidence:** Research artifact inventory and the four crop-specific experiment records; no deployment validation evidence is included.
