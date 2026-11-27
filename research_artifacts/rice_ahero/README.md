# Rice — Ahero, Kenya

## Research configuration
- **Original/source data:** the three raw campaign ground-truth CSVs under `raw_datasets/`; source rows carry LAI, farm ID, date/time and GPS. The copied Phase 10 audits compare processed per-farm LAI means with these inputs.
- **Final modelling dataset:** the three `final_df_rice_campaign_*.csv` files, 43 + 60 + 74 = **177 observations**. They are separate campaign inputs pooled by the model scripts, not Ranchi/India data.
- **Target:** `LAI`; group: `Farm_ID`.
- **Features:** 24 spectral/index predictors as enumerated in `source_scripts/phase11_train_lai_models.py` and `phase12_optimize_ridge.py`.
- **Algorithms:** Phase 11 Random Forest (500 trees, unbounded depth, leaf minimum 2, seed 42) and standardized Ridge (`alpha=1`). Phase 12 fixed Ridge versus tuned Ridge; alpha candidates `[0.001,0.01,0.1,1,10,100]`, selected by inner-CV MAE.
- **Validation:** Phase 11 five-fold grouped CV. Phase 12 five outer and four inner `GroupKFold` folds, both grouped by `Farm_ID`.
- **Relevant outputs:** Phase 11/12 comparison and prediction CSVs; `cross_validation/phase12_selected_alphas.csv`; Phase 10 integrity comparisons under `processed_datasets/phase10_audit/`.
- **Limitations / missing evidence:** no fold-wise metric file, fold IDs or residual column; feature importance is not present. Raw satellite scene/date matching and Ahero Earth Engine extraction scripts were not found. Phase 10 records raw farms missing from the first two processed campaigns; follow up before making claims about exclusions.

Only Ahero campaign files are copied here. Ranchi and India files remain outside this folder.

Per-file original path, destination, type, purpose and status are in the [central copy manifest](../README.md#rice_ahero).
