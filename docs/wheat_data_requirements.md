# Wheat simulation extension: data requirements and acquisition plan

**Project:** Integrated ML–ABS Framework for Agricultural Supply-Chain Resilience
**Crop:** Wheat
**Status:** deferred until after thesis submission. Nothing in this document is implemented.
**Current simulation coverage:** paddy/rice, 15 states, 6 hubs
**Written:** 4 Dec 2026, against commit 0218d7a

## 1. Objective

This document lists the official sources, variables, acquisition methods and checks needed before wheat can be added to the existing agent-based simulation (ABS). Wheat would be a second crop configuration of the same engine (`src/agri_scm/network.py` and its browser twin `sim_live.js`), not a separate engine, and the paddy/rice configuration and results would stay as they are.

No wheat simulation result will be produced until the inputs below have been acquired, checked and documented.

The paddy/rice simulation is itself illustrative: it is not validated against real node-to-node flows (see the README, "Limits that stay"). A wheat version would carry the same limit.

## 2. Sources and variables

### 2.1 State-wise wheat procurement

**Source:** Central Food Grains Procurement Portal (CFPP)
- Portal: https://cfpp.nic.in/
- WPMS day-wise reports: https://cfpp.nic.in/cfppui/reports/wpms_days_reports.html
- API documentation: https://cfpp.nic.in/cfpp/swagger-ui/index.html

**Variables:** state (and district where reported), Rabi Marketing Season (RMS), date, wheat procured, cumulative procurement, reporting period.

**Reference figure:** national wheat procurement of about 266.05 LMT is reported for RMS 2024-25. *The DFPD or parliamentary reply and its date must be cited before this figure is used anywhere.* It is a check total, not a substitute for state-wise data.

**Acquisition:** the portal's own report export, or the API where access is granted. Access controls on the portal are not to be bypassed.

### 2.2 Wheat area, production and yield

**Source:** Unified Portal for Agricultural Statistics (UPAg)
- Portal: https://upag.gov.in/
- Five-year APY reports: https://upag.gov.in/dash-reports/fiveyearapy
- API documentation: https://data.upag.gov.in/docs

**Already in the repository.** `data/raw/cropwise-area-production-yield-upag.csv` holds district-level wheat area, production and yield: 6,321 rows, crop years 2013-14 to 2024-25, 30 states. The ML step already uses them (4,506 labelled wheat district-season records, 2016–2024). A state-level APY export is only needed as a cross-check of the district totals.

### 2.3 Seasonal arrival profile

**Source:** CFPP WPMS day-wise procurement reports.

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
| Wheat procurement | `data/raw/wheat/procurement/` | CSV or JSON | t or LMT | CFPP export or API |
| Wheat area, production, yield | `data/raw/cropwise-area-production-yield-upag.csv` (already present) | CSV | ha, t, t/ha | UPAg |
| Seasonal arrivals | `data/raw/wheat/arrivals/` | CSV | t per day | CFPP day-wise reports |
| Wheat severity | `data/derived/wheat/` | CSV | % shortfall | derived by the ML step |
| Hub demand | `data/raw/wheat/demand/` | CSV or JSON | t per period | DFPD and official statistics |

The `wheat/` paths are proposals; none of these files exist yet.

## 4. Readiness gate

| No. | Dataset | Status |
|---|---|---|
| 1 | State-wise wheat procurement | Not acquired |
| 2 | Wheat area, production and yield | Acquired (district level, in the repository) |
| 3 | Seasonal arrival profile | Not acquired |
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

All seven links answered on 4 Dec 2026. Whether each holds the variables listed, at state level and for the seasons needed, has not been checked; that is step 1 of the gate.
