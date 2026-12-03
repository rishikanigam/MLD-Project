# Person B handoff to Person C

## Final report text
- `report/results_discussions.md` — updated Q1/Q2/Q3 discussion. Includes B2 feature-ranking comparison and a combined Year 1–3 Black-minus-White FPR/FNR gap table.
- `report/Limitations.md` — limitations paragraph from the latest team draft.
- `report/B4_NIJ_leakage_audit.md` — 16-variable NIJ codebook audit, including definitions, scales, timing, and release-time availability conclusion.

## Code and analysis outputs
- `src/scripts/intersectional.py`
- `src/notebooks/year2_year3.ipynb`
- `results/analysis/intersectional_model_comparison.csv`
- `results/analysis/intersectional_group_metrics.csv`
- `results/analysis/intersectional_validation_predictions.csv`
- `results/analysis/permutation_feature_importance.csv`
- `results/analysis/extras_D_race_predictors_top10.csv`
- `results/analysis/year2_year3_model_summary.csv`
- `results/analysis/year2_year3_race_metrics.csv`
- `results/analysis/year2_year3_race_gaps.csv`
- `results/analysis/B2_race_vs_rearrest_feature_comparison.csv`
- `results/analysis/B3_year1_to_year3_race_gaps.csv`

## Figures in `results/figures/`
1. `fig1_leakage_auc.png`
2. `fig2_error_rates_by_race.png`
3. `fig3_calibration_by_race.png`
4. `fig4_leakage_sources.png`
5. `fig5_simple_vs_complex.png`
6. `fig6_leakage_timing.png`
7. `fig7_gap_confidence_intervals.png`
8. `fig8_seven_models_test.png`

## Notes for integration
- B2: the top-10 overlap between race prediction and re-arrest prediction is Age_at_Release, Gang_Affiliated, and Condition_MH_SA. Residence_PUMA_17 and Residence_PUMA_24 rank highly for race prediction but have near-zero re-arrest permutation importance.
- B3: Year 1 gaps come from `results/analysis/extras_A_gap_confidence_intervals_test.csv`; Year 2–3 gaps come from `results/analysis/year2_year3_race_gaps.csv`.
- B4: all 16 fields are classified by NIJ as Supervision Activities. None is identified as measured at release. Dataset alias: `Violations_Instruction` corresponds to codebook `Violations_InstructionsNotFollowed`.
- B1 threshold method in `intersectional.py` maximizes validation F1. Team `src/scripts/fixes.py` uses a prevalence-quantile global threshold for its main comparison, so do not describe the two threshold procedures as identical.
