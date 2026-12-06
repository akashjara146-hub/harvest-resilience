# Adaptive procurement agent: justification and comparison plan

Status (2026-12-06): **run as an upper bound with no storage cap** (option 2 in Section 5, chosen by the user). Results:
`site/data/model/adaptive_procurement.json`, written by `scripts/adaptive_procurement.py`. POST_SUBMISSION_PLAN.md item 3 asks for a research justification and a
written comparison plan before any code, because the scope freeze allows a new strategy only with one. This file is
both. The frozen `v1.0-submission` results are not touched: the experiment, if run, writes its own file and is reported
as a separate post-submission experiment.

## 1. What already exists, and what it found

The simulation already has hubs and buyers that act on the ML risk, decided **before** the season
(`risk_aware()` in `src/agri_scm/abs_export.py`, thesis Section 6.7). Results from the current `abs_results.json`
(4,000 seasons, shocks drawn from the ML probabilities and severities, 12 extra hub-days in total):

| Arm | Mean unmet demand | vs fixed rules (95% CI) | vs the same stock spread evenly (95% CI) |
|---|---|---|---|
| Fixed rules (today) | 0.067% | | |
| +2 days of cover at every hub | 0.019% | −0.049 (−0.056 to −0.042) | |
| ML-aware hubs: the same extra stock, shared by exposure | 0.019% | −0.048 (−0.055 to −0.041) | +0.0005 (+0.0003 to +0.0006) |
| ML-aware buyers, risk aversion 1 | 0.110% | +0.043 (+0.032 to +0.052) | |
| ML-aware hubs and buyers | 0.047% | −0.020 (−0.027 to −0.014) | +0.028 (+0.021 to +0.036) |

So extra stock helps, but **placing it by ML risk before the season does no better than spreading it evenly** (slightly
worse), and buyers who shift orders away from risky states make things worse, because the states they shift towards hit
their dispatch limit (the mechanism check removes the harm when the limit is lifted). An adaptive agent has to be
justified against this: it must use information the static arms do not have, not the same ML risk again.

## 2. Research justification

- **Inventory and contingency responses depend on the kind of disruption.** Tomlin (2006) shows that the best mix of
  mitigation (inventory held in advance, sourcing) and contingency (acting once a disruption happens, such as rerouting)
  depends on the supplier's uptime and on whether disruptions are frequent and short or rare and long; contingent
  rerouting is often part of the best strategy and can noticeably cut cost. The existing arms are all mitigation decided
  in advance; a contingent response triggered by an observed shortfall is the missing case.
- **Inventory under disruption is an established modelling area.** The review by Snyder et al. (2016) covers about 180
  works in six groups (evaluating disruptions, strategic decisions, sourcing, contracts, inventory and facility location),
  so an inventory rule that responds to disruption sits within a recognised class of models.
- **Simulation is the usual tool for multi-echelon disruption risk.** Schmitt and Singh (2012) analyse disruption risk in
  a multi-echelon chain with simulation, as this network does. (Only the bibliographic record was checked; their
  findings on buffer placement are to be read from the full text before they are cited for anything more.)
- **Indian practice is a fixed quarterly norm.** Central-pool buffer norms are set per quarter (revised by the Cabinet
  Committee on Economic Affairs in January 2015: for example 7.61 million t of rice and 13.80 million t of wheat for
  1 January), and stock above the norm is offloaded through open sale or export. They do not change within a season
  with observed procurement. The current model's fixed cover target (`COVER`, 7 days) plays this role.

The research question is therefore narrow: **does raising hub cover during the season, when procurement is observed to
fall behind its expected path, cut unmet demand by more than the same extra stock held from the start of the season?**
If it does not, that is a result too (in-season information adds nothing over a fixed buffer in this network), and it
is reported as such.

## 3. The agent (one rule, no new architecture)

*Adaptive procurement agency* (one per hub, using only information available that day):
- Each week, for the states that supply the hub (its standing-order shares `A`), compare paddy procured to date with the
  expected arrival curve to date. The shortfall ratio `s = 1 − procured / expected` (floored at 0) is the signal.
- The hub's cover target becomes `COVER + min(E_max, κ · s · COVER)` days for the next week, and returns towards `COVER`
  when the shortfall closes.
- `κ` and `E_max` are fixed in advance (κ = 2, E_max = 4 days) and not tuned. The sensitivity run uses κ = 1 and 4,
  reported but not used to pick a winner.
- No new agent type: it is a rule on the existing hub agent, switched on by one parameter, like the five responses.

Optional second arm: the same rule with the ML expected loss added to the signal (`s + p_disrupt × sev`), to test
whether the ML risk helps once in-season data are used.

## 4. Comparison plan (fixed before any run)

- **Arms:** fixed rules (today); +2 days everywhere (static even); ML-aware hubs (existing static arm); adaptive
  (observed shortfall); adaptive + ML. All with the same extra stock budget, measured as mean tonne-days held over the
  season, so that no arm wins only by holding more grain. The adaptive arms' budget is matched on a separate calibration
  seed set (seed 7, 500 seasons), never on the evaluation seeds.
- **Seasons:** 4,000 seasons, shocks drawn from the ML probabilities and severities as in `risk_aware()`, seed 2026,
  the same random numbers for every arm. All five disruption scenarios of the mitigation experiment are also run
  (600 seasons each).
- **Primary metric:** mean unmet demand. **Secondary:** stockout hub-days, recovery days, tonne-days held, haul km.
- **Tests:** paired differences against fixed rules and against static even, 95% bootstrap intervals (2,000
  resamples), Wilcoxon signed-rank p values with Holm correction across all comparisons, as for the existing responses.
- **Decision rule:** the adaptive agent is reported as better only if its paired interval against static even excludes
  zero in its favour after Holm correction. No retuning after the results are seen.
- **Output:** `site/data/model/adaptive_procurement.json`, written by an on-demand script; never in `abs_results.json`
  and never in the 6-hourly workflow.

**Amendment, 2026-12-06, before any evaluation run.** Scaling `E_max` alone cannot match the budget: when the cap is
not binding, raising it changes nothing. The calibration therefore scales the response strength and the cap together
(`κ = 2c`, `E_max = 4c` days) and finds `c` by bisection so that the arm's mean extra hub tonne-days over fixed rules
equals the static even arm's, on the seed-7 seasons. Only rice is run (the network of the frozen tables).

## 5. Constraint data

| Needed | Status (2026-12-06) |
|---|---|
| Storage capacity by state (covered and CAP) | **Not found yet.** The FCI storage page loads its figures by script and gave no table to a plain request. WDRA-registered capacity is in hand (`site/data/static/wdra_warehouses.json`) but leaves out most FCI and state godowns, so it cannot serve as the cap. |
| Daily rice procurement (CFPP D1, kharif) | **Not available now.** The CFPP daily report page currently shows only the rabi (wheat) table. The arrival curve stays the assumed one; this is stated. |
| Milling capacity by state | Not found. |
| State procurement rules (MSP, decentralised-procurement states, state agency versus FCI shares) | Not collected. Not needed for the hub rule above, which acts at hubs, not at state agencies. |

Without a storage cap, the adaptive arm could raise cover beyond what godowns can hold. Two ways forward, to be chosen
before building:
1. Wait for state storage capacity (FCI, data.gov.in) and cap each hub's extra cover by it.
2. Run without a cap, with the matched stock budget as the only limit, and label the result an upper bound on what
   in-season adaptation can add.

## 6. Results (2026-12-06, rice, upper bound with no storage cap)

Calibration (seed 7, 500 seasons): to hold the same extra stock as +2 days at every hub (113 million hub tonne-days a
season), the adaptive arm needed `κ = 13.2`, `E_max = 26.4` days, and the adaptive + ML arm `κ = 5.9`, `E_max = 11.8` days.

Mean unmet demand (% of demand); change against the static even arm with its 95% interval, Holm-adjusted over 42 tests (seven paired comparisons in each of the six season sets):

| Seasons | Fixed rules | Static even (+2 days) | ML-aware hubs | Adaptive | Adaptive + ML |
|---|---|---|---|---|---|
| ML harvest shocks (4,000) | 0.067 | 0.019 | 0.019 | 0.067 (+0.048, +0.042 to +0.055) | 0.045 (+0.027, +0.022 to +0.031) |
| Drought (600) | 0.059 | 0.016 | 0.016 | 0.060 (+0.044, +0.030 to +0.058) | 0.034 (+0.018, +0.008 to +0.029) |
| Flood (600) | 0.003 | 0.000 | 0.000 | 0.002 (+0.002, +0.001 to +0.004) | 0.001 (+0.001, 0.000 to +0.003; Holm p 0.63) |
| Transport (600) | 0.025 | 0.010 | 0.009 | 0.025 (+0.016, +0.006 to +0.028) | 0.021 (+0.012, +0.004 to +0.021) |
| Warehouse failure (600) | 0.043 | 0.018 | 0.018 | 0.043 (+0.025, +0.012 to +0.042) | 0.034 (+0.016, +0.007 to +0.028) |
| Demand surge (600) | 0.057 | 0.007 | 0.008 | 0.057 (+0.050, +0.036 to +0.064) | 0.037 (+0.030, +0.020 to +0.040) |

**By the decision rule fixed in advance, neither adaptive arm is better than holding the same extra stock all season.**
Both are worse in every case except adaptive + ML under flood, where the difference is not clear.
- The adaptive arm spends the same stock budget on the ML harvest shocks as the static arm but does not lower unmet demand
  against fixed rules (−0.0002 points, −0.005 to +0.005); it does cut stockout hub-days (0.81 to 0.54). It raises cover
  only after procurement is seen to fall behind, when the states it buys from are already short.
- It responds only to a harvest shortfall, so under transport, warehouse and demand shocks it never acts and equals
  fixed rules exactly; its budget matching came from harvest seasons.
- Adding the ML expected loss makes it act before any shortfall, and it then behaves like a smaller static buffer:
  better than fixed rules everywhere, still worse than the even buffer.

So in this network, in-season information does not beat a buffer placed in advance, even without a storage cap; with a
cap the adaptive arms could only do worse. This agrees with the static result in Section 1: extra stock helps, and
neither ML placement nor reacting to observed procurement adds to it. The network remains illustrative (no real flow
data, assumed arrival curve), and the result is about this rule, not every possible adaptive policy.

## References

- Cabinet Committee on Economic Affairs (2015) revision of the buffer norms for the central pool, 16 January 2015
  (reported in Lok Sabha answers of March 2015).
- Schmitt, A. J. and M. Singh (2012) A quantitative analysis of disruption risk in a multi-echelon supply chain.
  International Journal of Production Economics, 139, 22–32.
- Snyder, L. V., Z. Atan, P. Peng, Y. Rong, A. J. Schmitt and B. Sinsoysal (2016) OR/MS models for supply chain
  disruptions: a review. IIE Transactions, 48(2), 89–109.
- Tomlin, B. (2006) On the value of mitigation and contingency strategies for managing supply chain disruption risks.
  Management Science, 52(5), 639–657.
