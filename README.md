# Harvest Resilience: ML risk, agent-based simulation, live dashboard (all on GitHub)

```
 live APIs ─┐
            ├─► ML retrain ──► risk tables ──► ABS simulation ──► JSON ──► static mobile dashboard (GitHub Pages)
 data/raw ──┘     (weekly)                      (every 6 h, with live road routes and weather alerts)
```

## Quick start (15 minutes)
1. Create a **public** GitHub repository (empty, no README). Free Pages needs public.
2. Unzip this folder and upload everything inside it (including the hidden `.github` folder), or `git init && git add -A && git commit && git push`.
3. **Settings → Pages → Source: GitHub Actions.**
4. **Settings → Actions → General → Workflow permissions: Read and write.**
5. Optional: **Settings → Secrets → Actions → `DATA_GOV_IN_API_KEY`** (free key from data.gov.in) for mandi prices.
6. **Actions → "full pipeline" → Run workflow.** Open the Pages URL from the finished run.
7. Check the status chips at the top of the page. Green is live; hover a red or orange one to see the error and send it to me.

## Workflows
| File | When | Does |
|---|---|---|
| `live.yml` | every 6 h, and on a push that changes the page or live data | tests, live APIs, simulation with live routes (500 seasons; keeps the weekly experiment results), deploy, then commit the data |
| `pipeline.yml` | Mondays or on demand | tests, live APIs, **ML retrain on the UPAg data**, simulation and experiments (4,000 seasons), phone-width check, deploy, then commit the data |
| `scripts/refresh_local.ps1` | daily on a PC in India (Task Scheduler) | sources that block cloud runners: data.gov.in mandi prices, CWWG reports, IMD gridded rain and the district rain features, CWC weekly reservoir storage |

Both workflows commit through `scripts/commit_data.sh`, which retries the push and turns the run red if the data never reaches the repository. The commit runs after the deploy, so a failed push cannot publish a half-merged file.

## What runs where
| Stage | Code | Output (read by the page) |
|---|---|---|
| Live APIs | `fetch/` | `site/data/live/*.json`, `site/data/derived/*.json` |
| ML risk | `src/agri_scm/ml.py` | `site/data/model/risk_india.json`, `site/data/model/lookup/*.json`, refreshed `p_disrupt` and `sev` in `site/data/static/network_inputs.json` |
| Simulation | `src/agri_scm/network.py`, `abs_export.py` | `site/data/model/abs_results.json` |
| Dashboard | `page_template.html` + `sim_live.js` → `site/index.html` | static page, no numbers embedded |

Run it all locally: `pip install -r requirements.txt && python scripts/run_all.py && python build_site.py`, then serve `site/` (e.g. `python -m http.server -d site`).

## ML data and validation
* **Data:** `data/raw/cropwise-area-production-yield-upag.csv` (UPAg district crop panel, about 17 MB, stored with Git LFS; the workflows check out with `lfs: true`). `config.json` maps its column headers. District seasonal rain features come from `data/derived/rain_district_season.csv`, built on the PC by `scripts/build_rain_features.py`.
* **Every weekly run retrains on this file.** No stored-probability fallback is in use: if the file were missing, the ML step would print that it skipped and keep the previous outputs, and `metrics.provenance` would not change.
* **Checking a result:** `risk_india.json → metrics.provenance` and `abs_results.json → provenance` record the input files (SHA-256 with line endings normalised, so Windows and GitHub agree; bytes; rows), the code commit, the Actions run, library versions and seeds. The same code and data can differ by about 0.001 ROC-AUC between machines (XGBoost threading and platform maths); the versions explain such gaps.
* **Validation reported in `risk_india.json` and Module 1:** random split (optimistic); a rolling-origin backtest from `temporal_from` (train on earlier years, score each later year); the same backtest without rain; three naive rules (fell short last year, last year's yield vs normal, share of past seasons short) with 95% intervals from a state-year cluster bootstrap; calibration (Brier skill, reliability curve, isotonic recalibration fitted on earlier test years).
* **Final model and benchmark (`metrics.evaluation.models`):** the final model (Random Forest) and the benchmark (XGBoost) are trained on the same features and scored on the same out-of-time records, with fixed settings (no tuning on the test years). Reported for each: ROC-AUC with its state-year cluster-bootstrap interval, PR-AUC, Brier score and skill, calibration error, training time, and grouped permutation importance (ROC-AUC lost when one input is shuffled within a test year). The interval for the ROC-AUC difference (final minus benchmark) and the number of years the final model wins say whether the gap is real; the Spearman correlation of the two models' state averages says whether the choice matters for the network. The Random Forest cannot take missing values, so missing rain is set to 0 (a normal season) with a missing flag.
* **Final model: Random Forest (`config.json → india.final_model`, recorded in `metrics.final_model` and `final_model_reason`).** It drives the risk scores, the year-by-year backtest, the lookup, the calibration, the severity check and the network inputs; in `metrics.evaluation`, `model` is always the final model. Why: on the pooled later-year records (2020–2024, 59,393 records) it scores ROC-AUC 0.715 against 0.705 for XGBoost; the difference, +0.010, has a 95% state-year interval of +0.003 to +0.017, which excludes 0; it is better in 4 of 5 test years; Brier skill +9.7% against +8.8%. XGBoost is kept as the benchmark and scored on every run. Both rank states almost the same (Spearman 0.98), so the network inputs change little. Cost: training takes about 3x longer, and Random Forest slightly overpredicts (mean 16.3% against 15.1% observed; calibration error 0.023 against 0.019). Setting `final_model` to `xgboost` switches back.
* **SHAP (`metrics.shap`):** explains the final model on the held-out records whose predictions feed the network. One-hot columns of a variable are summed (SHAP values are additive), giving six groups: place, crop and season, year, area, last year's yield, season rainfall. Random Forest: `shap.TreeExplainer` with interventional perturbation, in probability units (the dashboard shows percentage points), against 100 background training records. Its trees are about 100 levels deep, where the default path-dependent algorithm is numerically unstable (sums of about 1e16) and takes seconds per record, so 1,654 of the 20,317 held-out records are explained, stratified by state (at least 40 each) and weighted back for the global shares; the values add up to the model's probability exactly (`additivity_max_err` 0). XGBoost, if chosen: exact TreeSHAP (`pred_contribs`) in log-odds on every held-out record. Current shares: last year's yield 34%, place 26%, crop and season 17%, rain 10%, year 9%, area 5%. Reported also: each state's mean SHAP per group and binned dependence curves for last year's yield and rain.
* **District map (`site/data/model/lookup/map.json`):** for each UPAg district, the mean out-of-fold probability and record count per crop-season series; the page weights these by record count when the crop or season filter is "all". Each lookup history row is `[year, shortfall %, disrupted, out-of-fold probability, yield t/ha, production t, season rain departure %]`. The SHAP split and the simulation shown next to a district are the state's, and labelled so: the simulation has no districts.
* **District outlines (`site/data/static/districts.geojson`, `states.geojson`):** DataMeet India community maps (https://github.com/datameet/maps): Census 2011 districts (CC BY 2.5 India) and states (CC BY 4.0), simplified to about 1 km. Built once on a PC by `scripts/build_boundaries.py`, which matches UPAg names to the 2011 outlines (exact, a table of renamed districts, then close spellings within the same state). 621 of 751 UPAg districts match; the other 130 were created after 2011 and have no outline, but stay in the lookup.
* **Severity check (`metrics.evaluation.severity_check`, rice):** severity is the median shortfall of a state's disrupted records, clipped to 15-60% (25% when a state has none). For each test year it is re-estimated from earlier years only and compared with the shortfalls actually seen that year, against one pooled median and a fixed 25%. The ABS input risk = probability x severity is checked the same way: out-of-time model probability x severity per state-year against the observed loss (share disrupted x mean shortfall), and against the state's past disruption rate x severity.

## Simulation experiments (Module 2, `abs_results.json`)
* **Risk-driven vs uniform shocks:** the same expected tonnage lost, drawn from the ML probabilities or spread evenly; shows whether the ML pattern changes the stress on hubs.
* **Risk-aware agents:** hubs that share extra cover by ML exposure, and buyers that move standing orders away from flagged states, against fixed-rule agents at equal stock, with a dispatch-limit mechanism check.
* **Risk mitigation analysis (`mitigation_analysis`):** five scenarios (drought, flood, transport disruption, warehouse failure, demand surge) x seven arms (no mitigation, each of five agent responses alone, all together), 600 seasons each. A state is hit with its ML probability and harvest losses use its ML severity; for roads and warehouses this is an assumption (the model predicts yield shortfalls, not transport or storage failures). KPIs: fill rate, unmet demand, stockout hub-days, recovery time, stock lost. Each arm is compared with no mitigation season by season: improvement %, 95% bootstrap interval, Wilcoxon signed-rank test with Holm adjustment over all 150 tests, rank-biserial effect size, seasons better and worse. States are also labelled Low, Medium or High risk by thirds of the ML probability. `seasons_with_shortfall` counts seasons where unmet demand with no mitigation is above zero (not seasons in which a state was hit).
* **Two baselines, on purpose:** the mitigation "No mitigation" arm switches every response off, including alternative sourcing (`REROUTE=False`), so drought unmet demand is 0.32% of hub demand (600 seasons). The risk-vs-uniform and risk-aware experiments and the Monte Carlo use the network's default, which has sourcing on (`REROUTE=True`): 0.059% over 4,000 seasons. The drought "Alternative sourcing" arm is that same setup and gives 0.050%, within sampling of 0.059% (different seasons and seeds). Quote the first as "with no response at all" and the second as "with today's rerouting".
* **Route diversification in floods:** on its own it makes floods worse in most seasons: unmet demand rises in 265 seasons and falls in 118 (Holm p = 1e-9), stockout hub-days rise 35% and recovery time 87% (both intervals exclude 0). The mean change in unmet demand, +14%, has an interval that includes 0 because a few seasons dominate it. The cause is not the slower detour (the result does not change with route length or transit time, even 5 days longer) but fixed-share ordering: the flooded state ships through its closure and empties its warehouses early, so in the last weeks before demand ends hubs still order that state's fixed share and it goes unfilled, while other states keep paddy that is never shipped. With alternative sourcing on as well, the route arm is about neutral in floods (-0.5% unmet) and removes almost all unmet demand in transport closures (-99.5%).
* **Agent responses** (`src/agri_scm/network.py`, mirrored in `sim_live.js`; all off by default, tested to 1e-9 against the browser engine):
  * alternative regional sourcing (hubs fill unmet orders from any state with spare stock; the existing reroute);
  * route diversification (distributors: half the cut capacity comes back over a route 1.5x longer, at least a day slower);
  * warehouse stock transfer (warned 3 days ahead, a failing warehouse moves half its stock to the 3 nearest working warehouses, split by their dispatch capacity);
  * hub inventory rebalancing (hubs more than 0.1 above the average cover send stock to hubs more than 0.1 below it);
  * farmers use other collection centres (while their state's roads are cut, 30% of the day's harvest goes to the 3 nearest working states).
  Price fluctuation and market diversification are not modelled: the simulation has no prices.
* **Sensitivity analysis (`sensitivity`):** one parameter at a time, the others at their defaults, 200 seasons on the same seeds as the mitigation analysis: dispatch capacity (1.0, 1.25, 1.5 x peak day) and hub stock target (4, 7, 14 days), which change every arm, and alternative route capacity (30, 50, 70%), route length (1.2, 1.5, 2.0x), warehouse transfer share (25, 50, 75%) and farmers' share sold next door (20, 30, 50%), which change one arm. Each arm is only run where it can act. Reported per value: improvement in unmet demand with its 95% bootstrap interval, the verdict (better, worse or unclear), the best single arm per scenario, and every change of verdict or winner across the values.
* **Wheat network (`abs_results.json` → `wheat`):** the same engine, agents, scenarios and mitigation arms as rice, as a second crop configuration (`abs_export.build_wheat`). Origins are the 5 states that procured at least 1 LMT of central-pool wheat in RMS 2024-25 (Punjab 124.6, Haryana 71.5, Madhya Pradesh 48.4, Rajasthan 12.1, Uttar Pradesh 9.3 LMT; Rajya Sabha via data.gov.in, `site/data/wheat/procurement.json`), with the ML wheat probability and severity (held-out records: 3.4% to 8.0%; severity 20% to 25%) and the same 6 hubs. Inputs: `site/data/static/network_inputs_wheat.json`, rebuilt by the ML step. Assumptions that differ from rice: K = 1 (procured wheat is grain); great-circle routes (live routes cover the rice states only); hub cover = longest wheat haul (7 days, Punjab to Chennai and Bengaluru) + 3 = 10 days, because the rice cover of 7 days left the southern hubs empty before their first delivery in every season (0.39% unmet with no shock); the 90-day arrival curve is read as the rabi season. Results (4,000 / 600 seasons): mean unmet demand 0.014%; shortfalls are rare (5 drought, 4 flood, 16 transport, 13 warehouse and 234 demand-surge seasons of 600) because wheat probabilities are low and Punjab alone is half the supply. Unlike rice, ML-risk shocks give less unmet demand than uniform shocks (0.014% vs 0.024%, difference -0.016 to -0.003), because the model puts the risk on Madhya Pradesh and Punjab while Uttar Pradesh and Haryana, nearer the hubs' orders, are rated lower. Route diversification removes almost all of a transport disruption (-99%, Holm p 0.004) and collection centres cut it by 28%; sourcing helps most in a demand surge (-2.4%, Holm p 3e-9); in a drought no single response helps. With so few shortfall seasons most other changes are not significant. Two extra days of cover cut unmet demand by 77%. A Punjab harvest -50% is the only single-state shock that leaves unmet demand (10.3%).
* All four use the same seeded random draws in every arm and report paired 95% bootstrap intervals. The 6-hourly refresh keeps the weekly results (`--keep-experiments`).

## What is included and what is not
* **Included:** live fetchers, Python simulation (with its JavaScript twin for the page), the India ML model on UPAg data, workflows, the PC refresh, the dashboard (Simple and Full views, seven languages; four sections: risk prediction with the district map, its validation and severity check, risk mitigation analysis with the sensitivity table, the in-browser simulator with mitigation switches, and this week's conditions), 47 tests.
* **Not included:** the global (FAO country) model.
* **Not live:** CFPP procurement volumes (no API; dated snapshot in `site/data/static/network_inputs.json`).
* **Simulated crops:** paddy/rice and wheat (wheat as a second configuration of the same engine; its arrival curve, equal hub demand and routes are assumptions, see above); risk prediction covers all 30 UPAg crops.
* **Not validated:** the network against a real past episode (needs FCI stock or movement data for, for example, 2015–16).

## What the tests check
* Labels use only earlier years (changing a future value cannot change an earlier label).
* The Python simulation equals the dashboard's JavaScript engine to 1e-9 on 7 scenarios (`tests/ref_js.json`), and reproduces the reported 2.4983% (Punjab + Haryana harvest -35%).
* More mitigation never makes unmet demand worse; live routes are picked up.
* The CWC bulletin parser reads Table-01 (states, all-India row, date) and refuses a table it cannot read; the bulletin finder tries only later numbers, keeps the last bulletin until a newer one appears, and reports an error once it is over 16 days old.
* Fetchers parse mocked API responses; a failed source keeps its last good data and shows as stale; a missing key shows "needs setup", never zeros.
* Naive baselines and rain features use earlier years only; evaluation output has no NaN or infinity.
* Every mitigation behaviour matches the browser engine to 1e-9 on six cases; each does what it says (detours add supply and haul distance, transfers cut stock lost, diverted paddy is procured elsewhere, nothing moves without a disruption); the experiment uses the same seasons in every arm and Holm-adjusts its p-values. At the default value the sensitivity sweep reproduces the mitigation analysis exactly; severity is estimated from earlier years only.
* The Random Forest is scored on the same records as XGBoost, its design matrix has no NaN and flags missing rain; permutation importance of year is 0; SHAP groups add up to the model output, also for state averages, for both models. `final_model` switches the risk scores, lookup, calibration and SHAP together, and an unknown name is refused.
* The HTTP helper retries a timed-out source and still gives up, with the reason, when it stays down.
* The wheat network uses the RMS procurement states (at least 1 LMT, largest first), the same hubs and K = 1, holds the longest haul plus 3 days of cover (no shortfall without a shock), and runs every mitigation test; the ML step writes one network table per crop.
* Risk-vs-uniform arms lose the same expected tonnage; risk-aware agents with risk aversion 0 equal today's agents, and hub arms share the same total stock.
* The built page opens at phone width without errors or sideways scrolling.

## Live sources
They run every 6 hours on GitHub (and daily from the PC for the ones that block cloud runners). The status chips at the top of the page show each source's last good update; a failing source keeps its last good data and is marked stale.

CWC reservoir storage (`fetch/cwc.py`, needs `pdfplumber`): CWC posts a PDF bulletin every Thursday at
`rsms.cwc.gov.in/admin/storage/bulletins/bulletin-DD-MM-YYYY-NN.pdf`, where NN is a running number. There is no public
list or plain API (the RSMS portal's own API is encrypted and signed, so it is not used), so the script tries the few names
a bulletin since the last one could have and reads Table-01 (live storage by state against capacity, last year and the
10-year normal). If CWC's numbering jumps and nothing is found for 16 days, the source shows an error: set `KNOWN` in
`fetch/cwc.py` to a recent bulletin's date and number. Storage is shown as an early warning for rabi paddy; the risk model
does not use it.

## Limits that stay
The simulation is illustrative and unvalidated (no real node-to-node flow data; read rankings and comparisons, not percentages). Risk scores are held-out values, not
forecasts. They rest mostly on last year's yield and place (SHAP and permutation importance agree on this); seasonal rain gets
about a tenth of the SHAP explanation but does not improve out-of-time ROC-AUC (Random Forest backtest mean 0.7176 with rain, 0.7185 without, -0.001; under XGBoost it was +0.003; `metrics.backtest_mean` and `backtest_mean_no_rain`). Weather alerts create scenarios; they do not change the ML probabilities.
District risk comes from the ML model; the simulation works per state, so the district map shows the state's SHAP split and simulation result, labelled as state-level. District outlines are from 2011, so districts created since are not drawn.
In the simulation the ML output sets the shocks and can steer the risk-aware agents; the fixed-rule agents ignore it.
Mitigation arms are tested one at a time against an arm with no sourcing; an arm's effect can depend on whether hubs can re-source (route diversification in floods is the clearest case), so read single-arm results as "with fixed-share ordering".
