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
| `live.yml` | every 6 h | tests, live APIs, simulation with live routes (500 seasons), deploy |
| `pipeline.yml` | Mondays or on demand | tests, live APIs, **ML retrain**, simulation (4,000 seasons), phone-width check, deploy |

## What runs where
| Stage | Code | Output (read by the page) |
|---|---|---|
| Live APIs | `fetch/` | `site/data/live/*.json`, `site/data/derived/*.json` |
| ML risk | `src/agri_scm/ml.py` | `site/data/model/risk_india.json`, refreshed `p_disrupt` and `sev` in `site/data/static/network_inputs.json` |
| Simulation | `src/agri_scm/network.py`, `abs_export.py` | `site/data/model/abs_results.json` |
| Dashboard | `page_template.html` + `sim_live.js` → `site/index.html` | static page, no numbers embedded |

Run it all locally: `pip install -r requirements.txt && python scripts/run_all.py && python build_site.py`, then serve `site/` (e.g. `python -m http.server -d site`).

## Turning on the ML step
1. Put the UPAg district-crop exports in `data/raw/` (stored with Git LFS: `git lfs install` first).
2. Edit `config.json`: the `columns` map must name YOUR column headers for state, district, crop, season, year, area, production.
3. Run the pipeline. Until then the page uses the stored India v4.1 probabilities and says so.

## What is included and what is not
* **Included:** live fetchers, Python simulation, India ML model, workflows, dashboard, 15 tests.
* **Not included:** the global (FAO country) model and its weekly upstream check. `ml.py` is generic enough to add it; I did not have the two upstream CSVs to test with.
* **Not live:** CFPP procurement volumes (no API; dated snapshot in `site/data/static/network_inputs.json`).
* **Not your old package:** `ml.py` is a reference implementation written from the documented method, tested on synthetic data only. Before relying on it, compare its India numbers with your earlier package (ROC-AUC about 0.886 on a random split, about 0.78-0.81 on a temporal split). If you have the tested package, drop its modules into `src/agri_scm/` and keep the function names `load_panel`, `add_labels`, `train`, `risk_tables`.

## What the tests check
* Labels use only earlier years (changing a future value cannot change an earlier label).
* The Python simulation equals the dashboard's JavaScript engine to 1e-9 on 7 scenarios (`tests/ref_js.json`), and reproduces the reported 2.4983% (Punjab + Haryana harvest -35%).
* More mitigation never makes unmet demand worse; live routes are picked up.
* Fetchers parse mocked API responses; a failed source keeps its last good data and shows as stale; a missing key shows "needs setup", never zeros.
* The built page opens at phone width without errors or sideways scrolling.

## Not verified
The real APIs (this package was built without internet). Unverified details: the Agmarknet resource id, the field names of the agriwelfare.gov.in index,
OSRM demo-server limits for a 15x6 table, and the exact column layout of your UPAg exports. The first run may need one round of fixes.

## Limits that stay
The simulation is illustrative and unvalidated (no real node-to-node flow data; read rankings, not percentages). Risk scores are held-out values, not
forecasts, and are mostly place identity (geography), not weather. Weather alerts create scenarios; they do not change the ML probabilities.
