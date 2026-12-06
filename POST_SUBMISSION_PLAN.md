# Post-submission plan

The submitted version is tagged **`v1.0-submission`**. Its Random Forest, simulation results, thesis and deck stay
frozen. Everything below is new work, reported as new work and kept apart from the submitted tables, so every thesis
number stays traceable to that tag.

## 1. State-wise historical validation (first priority)

**Goal:** test whether the network gets the right *states*, not only the national picture. The national check
(`scripts/historical_check.py`) is a consistency check, not a validation.

**Data needed**
- State-wise rice procurement, KMS 2016-17 to 2024-25 (Lok Sabha and Rajya Sabha answers, data.gov.in, PIB annexures).
- FCI central-pool rice stock by state or region, monthly, at least for 2017-18 and 2023-24 (FCI stock position reports).
- Optional: state-wise PDS offtake (DFPD); DES final state rice production estimates to cross-check UPAg.

**Method**
- Extend `scripts/historical_check.py`.
- Per state and year, compare the simulated supply change with the actual procurement change: sign agreement and
  Spearman rank correlation, with bootstrap intervals.
- Compare simulated hub shortfalls with stock in deficit regions.
- Fix the metrics before looking at the results; do not retune the network to fit.

**Done when:** a state x year agreement table is published with intervals, with text that says plainly where the network
agrees and where it does not.

**Data found (2026-12-06):** state-wise rice procurement, KMS 2016-17 to 2024-25, from five DFPD Foodgrains Bulletins
(Dec 2019, Apr 2021, Apr 2023, Nov 2024, May 2026; three via the Internet Archive). Each season is taken from the latest
issue dated after that season ended. Extracted by `scripts/extract_dfpd_procurement.py` into
`data/raw/dfpd_rice_procurement_state_kms.csv`; all 15 network states, all nine seasons. Depot or regional stocks were
not found, so the hub-shortfall comparison is not possible yet.

**Metrics, fixed on 2026-12-06 before any comparison was computed** (`scripts/state_validation.py`):
- Units: the 15 network states; UPAg crop year y = KMS y-(y+1). The network, its inputs and the yield-based shock rule of
  the national check are used unchanged.
- *M1, volume weights:* Spearman rank correlation, across the 15 states, between the network's paddy volume (`est_lmt`)
  and mean rice procurement 2016-17 to 2024-25, with a 95% bootstrap interval over states. Each state's share of network
  volume is set against its share of procurement; a state is reported as off when the ratio is below 0.67 or above 1.5
  (a reporting convention, not a test).
- *M2, shock direction (primary):* for each state and season 2019-20 to 2024-25, the network's shock signal (pooled UPAg
  rice yield against the median of the three previous years, as in the national check) and the procurement change
  against the median of the state's three previous seasons. Pooled Spearman correlation over the 90 state-seasons, with a
  95% cluster-bootstrap interval resampling states. Then the share of state-seasons with procurement below its baseline,
  among those the network cuts (yield below baseline) and among those it does not, and the difference with its interval.
- *M2b (secondary):* the same with year-on-year changes, seasons 2017-18 to 2024-25 (120 state-seasons).
- Per-season correlations across the 15 states are reported but not tested (n = 15).
- 2,000 bootstrap resamples, seed 2026. No retuning of the network to fit, whatever the result.
- Known confounder, not adjusted: procurement also follows policy (state bonuses over MSP, decentralised procurement,
  coverage drives), so a weak link between yield and procurement does not by itself mean the network is wrong.

**Blocker:** access. PIB pages return 403 to automated fetches, and the Lok Sabha library (eparlib) did not resolve
from the working PC. Download the files in a browser and add them under `data/raw/`, with their sources.

## 2. Resilience scorecard

**Goal:** one readable table of results that already exist.

**Data needed:** none new (`site/data/model/abs_results.json`).
- Preparedness: hub cover days and stock.
- Response: change in unmet demand and fill rate for each response.
- Recovery: recovery time and stockout hub-days.

**Method:** group the existing KPIs by scenario and response, each with its interval. **No composite score and no
invented weights.**

**Done when:** it is on the dashboard and in a short README section. Lowest-risk item.

## 3. Adaptive procurement agent

**Goal:** test whether a procurement agency that adjusts its targets or buffers using ML risk beats today's fixed rules.

**Data needed**
- State procurement targets and rules: MSP, decentralised-procurement states, state-agency versus FCI shares.
- Storage capacity by state, covered and CAP (FCI, WDRA).
- Milling capacity by state.
- CFPP D1 daily procurement, for a measured arrival curve.

**Before building**
- A research justification from the literature on adaptive procurement and buffer policies (the scope freeze requires
  one for any new strategy).
- A written comparison plan: same seeds, paired tests, Holm correction, as for the existing five responses.

**Risk:** it reopens the simulation, so publish it as a separate experiment and leave the frozen tables untouched.

**Run (2026-12-06) as an upper bound with no storage cap** (storage, milling and daily rice procurement data were not found): justification, plan and results in `docs/adaptive_procurement_plan.md`, output `site/data/model/adaptive_procurement.json` from `scripts/adaptive_procurement.py`. With the same extra stock as +2 days at every hub, an in-season rule that raises hub cover when procurement falls behind is worse than holding that stock all season in every rice scenario (adaptive + ML: no clear difference under flood only). No better arm was found, so nothing changes in the simulation's responses.

## 4. Farmer advisory panel

**Goal:** a decision-support table per state or district: risk level, likely type of disruption, nearby markets and
storage options.

**Data needed**
- Agmarknet mandi prices and market locations (data.gov.in key; currently fetched on the PC).
- WDRA registered warehouses.
- Crop calendars.
- Native-speaker review of the six regional translations.

**Wording rules:** label it "decision support, not a recommendation", and make no claims about income or welfare, as in
the thesis. Field validation with farmers is needed before any benefit is claimed.

**Started (2026-12-06), English only:** a district table on the dashboard (yield-shortfall history and out-of-fold risk from UPAg, district mandi medians from Agmarknet via the PC refresh, WDRA-registered warehouses by district). Crop calendars were not added: the panel shows the season from UPAg and the procurement window instead. Translations wait for the native-speaker review.

## Smaller items

- **Downloadable simulation report** (PDF or CSV of a what-if run) from the dashboard. *Done 2026-12-06 as a CSV of the run on screen (settings, three result columns, hubs, states, corridors, daily fill); a PDF version is not built.*
- **Yearly model recheck:** when UPAg adds 2025, rerun the backtest and the Random Forest versus XGBoost comparison
  (the margin is 0.008).
- **Wheat:** replace the assumed arrival curve with CFPP D1 data, and equal hub demand with FCI allocation data.
- **data.gov.in:** add the resource links so the cloud workflow can use them.

## Suggested order

1. Resilience scorecard (no new data).
2. State-wise validation, as soon as the procurement tables are in hand.
3. Farmer advisory panel, after the translation review.
4. Adaptive procurement agent, only with the justification and the constraint data, since it is the largest change.
