# Wheat simulation extension: data requirements and acquisition plan

**Project:** Integrated ML–ABS Framework for Agricultural Supply-Chain Resilience
**Crop:** Wheat
**Status:** implemented on 5 Dec 2026 as a first version (`abs_export.build_wheat`, inputs `site/data/static/network_inputs_wheat.json`, results in `abs_results.json` → `wheat`). It uses the procurement data (2.1) and the ML wheat probability and severity. Still assumed, not acquired: the rabi arrival curve (the rice 90-day curve is reused), and hub demand (equal across hubs). Road routes now come from OSRM (`routes_wheat`). The sections below remain the plan for replacing those assumptions.
**Current simulation coverage:** paddy/rice, 15 states, 6 hubs
**Written:** 4 Dec 2026, against commit 0218d7a; procurement section updated 4 Dec 2026 (data commit f90f6be)

## 1. Objective

This document lists the official sources, variables, acquisition methods and checks needed before wheat can be added to the existing agent-based simulation (ABS). Wheat would be a second crop configuration of the same engine (`src/agri_scm/network.py` and its browser twin `sim_live.js`), not a separate engine, and the paddy/rice configuration and results would stay as they are.

The first wheat results rest on the assumptions named in the status line; they should be read as illustrative until the inputs below are acquired.

The paddy/rice simulation is itself illustrative: it is not validated against real node-to-node flows (see the README, "Limits that stay"). A wheat version would carry the same limit.

## 2. Sources and variables

### 2.1 State-wise wheat procurement

**Acquired (season totals by state).** `fetch/wheat.py` reads two data.gov.in tables through the data.gov.in API. Both tables were published from Rajya Sabha answers, under the Government Open Data License – India:

| data.gov.in resource | Content | Published on data.gov.in |
|---|---|---|
| `235a38be-4e75-43f0-9b50-3f5cca09d2ad` | State/UT-wise procurement of wheat, RMS 2020-21 to 2023-24 (14 rows) | 27 Mar 2025 |
| `4a42ba79-7de9-4a74-87c1-be3aec555019` | State/UT-wise wheat procured by State agencies and FCI for the central pool, with MSP value, RMS 2022-23 to 2024-25 (10 rows) | 10 Aug 2025 |

The fetcher keeps the procurement columns in LMT and drops the MSP-value columns and total rows. Where the two tables overlap (RMS 2022-23 and 2023-24), their values are checked against each other: they agree to 0.01 LMT. First fetch: 4 Dec 2026, 61 state-season values for 13 states. Output: `site/data/wheat/procurement.json`.

data.gov.in refuses GitHub's cloud runners, so this fetch runs from the PC refresh (`scripts/refresh_local.ps1`), like the mandi prices. The cloud runs keep the last good copy.

**Check totals.** The sums of the state values are 389.92, 433.44, 187.92, 262.03 and 266.05 LMT for RMS 2020-21 to 2024-25. **266.05 LMT for RMS 2024-25** is now cited to data.gov.in resource `4a42ba79-7de9-4a74-87c1-be3aec555019` (Rajya Sabha answer, published on data.gov.in 10 Aug 2025). The same state-wise table appears in the Rajya Sabha answer of 4 Feb 2025 (reference 8).

**Cross-check source:** the DFPD monthly Foodgrains Bulletin (reference 9), which gives state-wise procurement for the last four seasons as a PDF table. It has no API, so it is used by hand to check the fetched values.

**Still missing:** RMS 2025-26 and later season totals by state. The CFPP D1 table (section 2.3) covers the current season only.

### 2.2 Wheat area, production and yield

**Source:** Unified Portal for Agricultural Statistics (UPAg)
- Portal: https://upag.gov.in/
- Five-year APY reports: https://upag.gov.in/dash-reports/fiveyearapy
- API documentation: https://data.upag.gov.in/docs

**Already in the repository.** `data/raw/cropwise-area-production-yield-upag.csv` holds district-level wheat area, production and yield: 6,321 rows, crop years 2013-14 to 2024-25, 30 states. The ML step already uses them (4,506 labelled wheat district-season records, 2016–2024). A state-level APY export is only needed as a cross-check of the district totals.

### 2.3 Seasonal arrival profile

**Source:** CFPP "Procurement of Rabi Cereals – D1 (Wheat)" table, https://cfpp.nic.in/cfppui/reports/reportsdata.html (public, no login). It shows only the current season's position per state (estimate in LMT, the day's and the cumulative procurement in tonnes, and the date of the figure).

**Collection started.** `fetch/wheat.py` reads the table on every 6-hourly cloud run and adds each state's dated figure to a kept history in `site/data/wheat/cfpp_d1.json`. As of 4 Dec 2026 it holds the end of RMS 2025-26 only (page last updated 28 May 2025). A usable curve needs the runs through one full season, April to June 2027 (RMS 2027-28). The table has no licence statement, so it is cited as "CFPP, accessed <date>".

**Variables:** state, date, daily and cumulative procurement, RMS period.

**Purpose:** a rabi procurement curve per state, replacing the paddy profile (procurement over days 10–120 of a 150-day season). Procurement timing is not the same as harvest arrival timing, and the two must be kept apart in the documentation.

### 2.4 Wheat risk and severity

**Partly available.** The ML model already scores every wheat record out-of-fold, and the district map and lookup show wheat risk. What is missing is a wheat **severity** (typical shortfall in a disruption year) per state, and a wheat version of the out-of-time severity check that exists for rice (`ml.severity_check`, `ml.risk_tables(crop_for_network=...)`).

**Variables still needed:** wheat severity per state, tested out-of-time as for rice. Heat-stress or temperature features would be a model change and fall under the scope freeze (no new features without measuring their contribution).

Rice severity and rice probabilities must not be reused for wheat.

### 2.5 Hub demand

**Possible sources:** Department of Food and Public Distribution (https://dfpd.gov.in/msp-for-wheat-and-rice/en) allocation and offtake statistics, and official consumption statistics.

**Variables:** state or hub, wheat allocation or offtake, period, unit, category.

**Purpose:** demand weights for the hubs. The paddy/rice simulation currently splits demand equally across its 6 hubs; a wheat version needs its own weights and must not reuse the rice ones.

## 3. Staging in the repository

| Dataset | Path | Format | Unit | Method |
|---|---|---|---|---|
| Wheat procurement | `site/data/wheat/procurement.json` (present) | JSON | LMT | data.gov.in API, PC refresh |
| Wheat area, production, yield | `data/raw/cropwise-area-production-yield-upag.csv` (already present) | CSV | ha, t, t/ha | UPAg |
| Seasonal arrivals | `site/data/wheat/cfpp_d1.json` (collecting) | JSON | t, cumulative by date | CFPP D1 table, cloud runs |
| Wheat severity | `data/derived/wheat/` | CSV | % shortfall | derived by the ML step |
| Hub demand | `data/raw/wheat/demand/` | CSV or JSON | t per period | DFPD and official statistics |

The fetched files sit in `site/data/wheat/` because the workflows commit only `site/data`; the other `wheat/` paths are proposals and do not exist yet.

## 4. Readiness gate

| No. | Dataset | Status |
|---|---|---|
| 1 | State-wise wheat procurement | Acquired for RMS 2020-21 to 2024-25 (season totals, 13 states); later seasons not yet published |
| 2 | Wheat area, production and yield | Acquired (district level, in the repository) |
| 3 | Seasonal arrival profile | Collecting from CFPP; needs one full season (April–June 2027) |
| 4 | Wheat risk and severity | Partly available: risk yes, severity no |
| 5 | Hub demand | Not acquired |

Wheat simulation work stays blocked until all five are complete and each has passed:

1. source and provenance check (portal, report, date, licence);
2. schema and variable check;
3. state and district name matching against the UPAg names;
4. coverage and completeness over the seasons used;
5. unit standardisation;
6. a written note on missing values and any estimation, with a sensitivity check for every estimated input.

No paddy/rice value may stand in for a missing wheat input.

## 5. Where the paddy assumptions sit in the code

A wheat configuration has to change all of these together, in Python and in the browser engine, or the parity test (`tests/ref_js.json`, 1e-9) fails:

| Assumption | Paddy value | Location |
|---|---|---|
| Season length, procurement start, draw | `T=150`, `D0=10`, `DRAW=0.95` | `network.DEFAULTS`; `sim_live.js` defaults |
| Procurement window end | 120 days, written as a number | `network.py` (4 places), `sim_live.js` (5 places) |
| Paddy-to-rice conversion | `K=0.67` (wheat: not needed) | `network.DEFAULTS`, `sim_live.js`, and a separate `0.67` in `abs_export.py` |
| Dispatch surge duration | 120 days | `abs_export.py` |
| Supply per state | CFPP KMS paddy estimate | `site/data/static/network_inputs.json` (`est_lmt`) |
| Probability and severity per state | rice | `ml.risk_tables(crop_for_network="Rice")`, `run_all.py` |
| Live layer | paddy mandi prices, kharif rain | `fetch/sources.py`, dashboard |

## 6. Planned experiments (after the gate)

The wheat run would reuse the paddy design unchanged:
- the same five scenarios: drought, flood, transport disruption, warehouse failure and demand surge;
- the same five responses: alternative regional sourcing, alternative routes, warehouse transfer, hub rebalancing and farmer sales at nearby collection centres;
- paired Monte Carlo seasons with Wilcoxon tests and Holm correction;
- the sensitivity sweep;
- the same measures: unmet hub demand, hub fill, stockout hub-days, recovery time and stock lost.

Comparing the two crops would show how kharif and rabi supply chains differ in vulnerability.

## 7. Restrictions until then

- The paddy/rice simulation, its inputs and its results stay unchanged.
- No wheat parameters, placeholder data or synthetic inputs go into the code.
- No fetcher that bypasses a portal's access controls.
- No wheat mitigation results are reported, and the dashboard keeps showing "Risk prediction only" for wheat.
- The Python–JavaScript parity tests stay as they are.

The thesis presents multi-crop risk prediction and explanation, with simulation and mitigation experiments for paddy/rice only.

## 8. References

1. Central Food Grains Procurement Portal (CFPP). https://cfpp.nic.in/
2. CFPP WPMS day-wise procurement reports. https://cfpp.nic.in/cfppui/reports/wpms_days_reports.html
3. CFPP API documentation. https://cfpp.nic.in/cfpp/swagger-ui/index.html
4. Department of Food and Public Distribution, MSP for wheat and rice. https://dfpd.gov.in/msp-for-wheat-and-rice/en
5. Unified Portal for Agricultural Statistics (UPAg). https://upag.gov.in/
6. UPAg five-year area, production and yield reports. https://upag.gov.in/dash-reports/fiveyearapy
7. UPAg API documentation. https://data.upag.gov.in/docs
8. Rajya Sabha, answer of 4 Feb 2025 (state-wise wheat estimates and procurement, RMS 2022-23 to 2024-25). https://rsdebate.nic.in/bitstream/123456789/757651/1/PQ_267_04022025_S17_p12_p30.pdf
9. DFPD Foodgrains Bulletin, May 2026. https://dfpd.gov.in/WriteReadData/FoodBulletinUploadDocuments/8e362a0a-a5b9-45e1-9956-131f4a9c8755_Foodgrains%20Bulletin%20For%20May,%202026.pdf
10. data.gov.in, State/UT-wise Details of Procurement of Wheat RMS 2020-21 to 2023-24, resource 235a38be-4e75-43f0-9b50-3f5cca09d2ad. https://data.gov.in/resource/stateut-wise-details-procurement-wheat-rms-2020-21-2023-24
11. data.gov.in, State/UT-wise Details of Wheat Procured by State Government Agencies and FCI for Central Pool and MSP value paid to Farmers from RMS 2022-23 to 2024-25, resource 4a42ba79-7de9-4a74-87c1-be3aec555019. https://www.data.gov.in/resource/stateut-wise-details-wheat-procured-state-government-agencies-and-food-corporation-india

All links answered on 4 Dec 2026. References 10 and 11 were fetched and checked (section 2.1); for the others, whether each holds the variables listed, at state level and for the seasons needed, is still step 1 of the gate.
