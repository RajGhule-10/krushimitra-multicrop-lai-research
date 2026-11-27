# Maize — Kenya (Narok)

## Research configuration
- **Original/source data:** three campaign LAI CSVs; parcel evidence is `shared/study_areas/Narok.gpkg`.
- **Dataset distinctions:** audited master = 456 records; satellite candidate set = 441; final satellite-feature source = **316** records; spatially reliable evaluation subset = **201 observations / 50 farms** (`GPS_Inside_Matched_Parcel`). The 201-row subset is defined in the training scripts and represented in prediction outputs; it is not copied as a standalone dataset.
- **Target / grouping:** `LAI` / `Farm_ID`.
- **Features:** Phase 04A baseline uses nine non-duplicate indices (NDWI excluded as negative GNDVI); Phase 04B full set uses the same nine, reduced set is `NDMI,BNDVI,EVI`.
- **Algorithms:** Phase 04A fixed RF (500 trees, max features 1.0, leaf minimum 2), standardized Ridge alpha 1 and mean dummy. Phase 04B nested-tuned RF (400 trees; depth, max-features and leaf-size grid), full-feature Ridge with alpha tuning, reduced-feature RF and dummy baseline.
- **Validation:** Phase 04A five-fold `GroupKFold` by `Farm_ID`. Phase 04B five outer and up to four inner grouped folds; inner-CV MAE selects parameters. OOF predictions and fold metrics are included.
- **Distinct RF results:** Phase 04A 201-row spatial-reliable baseline R² **0.1064**; Phase 04B 201-row nested-tuned full-feature RF R² **0.0928**. These are not interchangeable results.
- **GEE/extraction:** copied Python Earth Engine scripts document Sentinel-2 SR Harmonized, SCL classes 4/5, ±7-day Phase 03 point extraction, and ±15-day Phase 03C exact/neighbourhood comparisons.
- **Limitations / missing evidence:** performance is weak and fold-varying. The 316-row feature file and 201-row evaluation population must remain distinct. Old Phase 04 duplicate fold/prediction/importance outputs were deliberately excluded. No Phase 04B feature importance was found.

Per-file original path, destination, type, purpose and status are in the [central copy manifest](../README.md#maize_kenya).
