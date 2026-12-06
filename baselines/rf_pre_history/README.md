# Baseline: Random Forest before the history features

Saved on 5 Dec 2026, before the full ML and simulation rerun that adds the longer yield-history
features (`r2`, `r3`, `cv_past`, `trend_past`, `yrs_since_short`, `share_short`). These files are a
permanent copy of the outputs as they stood; nothing reads them, and the rerun does not overwrite them.

| File | What it is |
|---|---|
| `model/risk_india.json` | Random Forest final model, metrics, SHAP (groups: place, crop and season, year, area, last year's yield, rain; no history group). Generated 2026-12-05T04:06:11Z, code e00d291 |
| `model/lookup/` | District lookup and map tables from the same run |
| `model/abs_results.json` | Simulation results for rice (paddy) and wheat (`wheat` key), mitigation analysis and sensitivity. Generated 2026-12-05T04:31:58Z, code e00d291 |
| `model/feature_test.json` | The out-of-time test that compared this model (column "current") with the history features |
| `derived/network_live.json`, `derived/network_live_wheat.json` | Live Monte Carlo inputs the simulation run used |

Headline figures of this baseline: 101,582 records, disruption rate 16.5%; out-of-time backtest ROC-AUC
0.7176 (2020-2024 mean), out-of-fold 0.789; feature test "current" (all records) 0.7148.

The copies were taken from the working tree before the rerun started (the files match byte for byte;
checked with SHA-256). Each JSON keeps its own `provenance` block.

This is not a reconstruction: no file was rebuilt from git history. `risk_india.json → metrics.evaluation`
includes the per-crop consistency table (`consistency`), the Random Forest vs XGBoost comparison (`models`),
calibration and the rice and wheat severity checks, as they were before the rerun.
