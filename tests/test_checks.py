"""The on-demand checks (data quality, network dependence, national historical check) and the data files the dashboard reads.

Reproduction tests rerun a check and compare it with the committed JSON only while the inputs recorded in that JSON
(LF-normalised SHA-256) are unchanged; when an input has changed (for example the weekly road-route refresh) the test is
skipped with a note to rerun the script, so a stale check never blocks the live refresh."""
import json, os, sys
import numpy as np, pandas as pd, pytest
HERE = os.path.dirname(__file__); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import data_quality as dq
M = lambda f: os.path.join(ROOT, "site", "data", "model", f)
load = lambda p: json.load(open(p, encoding="utf-8"))

# --- data quality --------------------------------------------------------------------------------------------------
def _panel():
    rows = []
    for y in range(2016, 2022):
        for d in range(4):                                   # 4 districts every year; a 5th... 7th from 2020
            rows.append(dict(state="A", district=f"D{d}", crop="Rice", season="Rabi" if y < 2020 else "Kharif", year=str(y), area=100.0, production=300.0, yield_=3000))
        if y >= 2020:
            for d in range(4, 8): rows.append(dict(state="A", district=f"D{d}", crop="Rice", season="Kharif", year=str(y), area=100.0, production=300.0, yield_=3000))
        rows.append(dict(state="B", district="E0", crop="Wheat", season="Rabi", year=str(y), area=50.0, production=100.0, yield_=2000))
    rows.append(dict(state="B", district="E0", crop="Wheat", season="Rabi", year="2021", area=50.0, production=120.0, yield_=2400))   # duplicate key, other value
    rows.append(dict(state="B", district="E1", crop="Wheat", season="Rabi", year="2021", area=50.0, production=None, yield_=None))    # missing
    rows.append(dict(state="B", district="E2", crop="Wheat", season="Rabi", year="2021", area=1.0, production=100.0, yield_=100000))  # abnormal
    rows.append(dict(state="B", district="E3", crop="Wheat", season="Rabi", year="2021", area=50.0, production=100.0, yield_=5000))    # unit mismatch
    df = pd.DataFrame(rows).rename(columns={"yield_": "yield"})
    cm = {k: k for k in ("state", "district", "crop", "season", "year", "area", "production")}
    df.to_csv("_dq_tmp.csv", index=False)
    try: return dq.read_raw(["_dq_tmp.csv"], cm)
    finally: os.remove("_dq_tmp.csv")

def test_data_quality_flags_each_kind_of_problem():
    q = dq.assess(_panel(), "Rice", ["A"])
    assert q["missing"]["records"] == 1 and q["missing"]["by_reason"]["no_production"] == 1
    assert q["duplicates"]["records"] == 1 and q["duplicates"]["keys_with_different_values"] == 1
    assert q["abnormal_yield"]["records"] == 1 and q["abnormal_yield"]["top_crops"][0]["crop"] == "Wheat"
    assert q["yield_units"]["differ_over_5pct"] == 1
    assert q["season_changes"]["focus"] == [dict(state="A", year=2020, from_season="Rabi", to_season="Kharif")]
    assert [(r["state"], r["year"], r["districts_before"], r["districts"]) for r in q["district_changes"]["rows"]] == [("A", 2020, 4, 8)]

# --- national historical check -------------------------------------------------------------------------------------
def test_historical_losses_use_yield_and_ignore_season_relabels_and_district_splits():
    import historical_check as hc
    rows = []
    for y in range(2013, 2019):
        # state S: main season relabelled in 2017 and districts split in 2017, yield unchanged -> no loss
        for d in (["D0", "D1"] if y < 2017 else ["D0", "D1", "D2", "D3"]):
            a = 100.0 if y < 2017 else 50.0
            rows.append(dict(state="S", district=d, crop="Rice", season="Rabi" if y < 2017 else "Kharif", year=y, area=a, production=3 * a))
        # state T: a real 20% yield fall in 2018
        rows.append(dict(state="T", district="X", crop="Rice", season="Kharif", year=y, area=100.0, production=240.0 if y == 2018 else 300.0))
    L = hc.state_losses(pd.DataFrame(rows), ["S", "T"], [2017, 2018])
    assert abs(L[2017]["S"]["change"]) < 1e-12 and abs(L[2018]["S"]["change"]) < 1e-12
    assert abs(L[2018]["T"]["change"] + 0.2) < 1e-12 and abs(L[2017]["T"]["change"]) < 1e-12

# --- reproduction of the committed results while their inputs are unchanged ----------------------------------------
STAMP = ("generated_at", "code_commit", "inputs")
def _same_inputs(res):
    from data_quality import sha_lf
    for i in res.get("inputs", []):
        f = os.path.join(ROOT, i["file"])
        if not os.path.exists(f): return f"{i['file']} is missing"
        if sha_lf(f) != i["sha256_lf"]: return f"{i['file']} changed since the check was run"
    return None if res.get("inputs") else "no input hashes recorded"

def _strip(d): return {k: v for k, v in d.items() if k not in STAMP}

@pytest.mark.parametrize("name", ["historical_check", "network_checks", "state_validation"])
def test_check_reproduces_committed_result(name):
    path = M(name + ".json")
    if not os.path.exists(path): pytest.skip(f"{name}.json not generated")
    old = load(path); why = _same_inputs(old)
    if why: pytest.skip(f"{why}: rerun scripts/{name}.py")
    mod = __import__(name)
    assert _strip(json.loads(json.dumps(mod.compute()))) == _strip(old)

def test_data_quality_reproduces_committed_result():
    path = M("data_quality.json")
    if not os.path.exists(path): pytest.skip("data_quality.json not generated")
    old = load(path); why = _same_inputs(old)
    if why: pytest.skip(f"{why}: rerun scripts/data_quality.py")
    cfg = load(os.path.join(ROOT, "config.json"))["india"]
    files = [os.path.join(ROOT, i["file"]) for i in old["inputs"]]
    states = [o["state"] for o in load(os.path.join(ROOT, "site", "data", "static", "network_inputs.json"))["origins"]]
    new = json.loads(json.dumps(dq.assess(dq.read_raw(files, cfg["columns"]), "Rice", states)))
    assert new == {k: v for k, v in old.items() if k in new}

# --- what the dashboard reads -------------------------------------------------------------------------------------
def _need(obj, path, where):
    """path like 'years[].crop_year': every element of a list must have the field."""
    head, _, rest = path.partition(".")
    lst = head.endswith("[]"); key = head[:-2] if lst else head
    assert isinstance(obj, dict) and key in obj, f"{where}: missing {key!r}"
    val = obj[key]
    if lst:
        assert isinstance(val, list) and val, f"{where}: {key!r} is not a non-empty list"
        if rest:
            for k, v in enumerate(val): _need(v, rest, f"{where}.{key}[{k}]")
    elif rest: _need(val, rest, f"{where}.{key}")

SCHEMA = {   # fields the dashboard script uses from each file (page_template.html)
    "model/network_checks.json": ["generated_at", "code_commit", "baseline.volume[].state", "baseline.volume[].unmet_pct", "baseline.volume[].unmet_t",
        "baseline.risk[].state", "baseline.risk[].exposure_t_day", "baseline.risk_top3", "city_weights.volume[].unmet_pct", "city_weights.risk[].exposure_t_day",
        "city_weights.risk_top3", "settings_18.rows[].cover", "settings_18.rows[].draw", "settings_18.rows[].thru", "settings_18.rows[].states_with_unmet",
        "settings_18.rows[].unmet_pct", "settings_18.n_any_unmet", "settings_18.first_counts", "risk_pm30.draws", "risk_pm30.in_top3_share", "risk_pm30.same_top3_as_baseline"],
    "model/historical_check.json": ["generated_at", "code_commit", "years[].year", "years[].crop_year", "years[].states_hit", "years[].network_supply_change_pct",
        "years[].unmet_pct", "years[].unmet_pct_cover4", "observed_stocks[].item", "observed_stocks[].value", "observed_stocks[].vs", "observed_stocks[].below_norm",
        "observed_stocks[].source", "observed_procurement[].kms", "observed_procurement[].unit", "observed_procurement[].change_pct", "observed_procurement[].year"],
    "model/data_quality.json": ["generated_at", "code_commit", "records", "years", "states", "districts", "crops", "missing.records", "missing.share",
        "duplicates.records", "duplicates.keys_with_different_values", "abnormal_yield.records", "abnormal_yield.share", "abnormal_yield.top_crops[].crop",
        "season_changes.changes", "season_changes.series", "season_changes.focus", "district_changes.rows"],
    "model/abs_results.json": ["montecarlo.mean_unmet_pct", "criticality[].state", "criticality[].unmet_pct_harvest_minus50", "mitigation_analysis.scenarios[].arms",
        "mitigation_analysis.best_single", "mitigation_analysis.seasons", "mitigation_analysis.scenarios[].seasons_with_shortfall",
        "mitigation_analysis.scenarios[].arms[].kpis[].mean", "mitigation_analysis.best_single[].arm",
        "montecarlo_weekly.p_over_1pct", "montecarlo_weekly.mean_states_disrupted", "risk_vs_uniform.levers[].diff_unmet_ci", "risk_vs_uniform.levers[].unmet_cut_pct",
        "wheat.mitigation_analysis.scenarios[].arms[].kpis[].mean", "wheat.mitigation_analysis.best_single[].arm", "wheat.montecarlo_weekly.p_over_1pct", "sensitivity.params[].param", "sensitivity.rows", "ml_to_farmer[].state", "provenance.generated_at"],
    "model/state_validation.json": ["generated_at", "code_commit", "volume.spearman", "volume.spearman_ci", "volume.rows[].state", "volume.rows[].network_share_pct",
        "volume.rows[].procurement_share_pct", "volume.rows[].ratio", "direction.spearman", "direction.spearman_ci", "direction.down_gap_ci", "direction.rows[].agree",
        "direction.per_year[].spearman", "direction_yoy.spearman_ci", "by_state[].state", "by_state[].agree"],
    "model/risk_india.json": ["metrics.roc_auc_random_split", "metrics.backtest_mean", "metrics.provenance.generated_at"],
    "static/network_inputs.json": ["origins[].state", "origins[].p_disrupt", "origins[].sev", "origins[].est_lmt", "hubs[].hub"],
}

@pytest.mark.parametrize("rel", sorted(SCHEMA))
def test_dashboard_data_file_has_the_fields_the_page_uses(rel):
    path = os.path.join(ROOT, "site", "data", *rel.split("/"))
    if not os.path.exists(path): pytest.skip(f"{rel} not present")
    d = load(path)
    for p in SCHEMA[rel]: _need(d, p, rel)

def test_historical_check_values_are_in_range():
    path = M("historical_check.json")
    if not os.path.exists(path): pytest.skip("historical_check.json not generated")
    d = load(path)
    for r in d["years"]:
        assert 0 <= r["unmet_pct"] <= r["unmet_pct_cover4"] + 1e-9 <= 100       # less cover never leaves less unmet
        assert all(0 < c <= 0.9 for _, c in r["states_hit"])
    assert [r["year"] for r in d["years"]] == sorted(r["year"] for r in d["years"])

def test_scorecard_best_responses_have_intervals():
    """The resilience scorecard reads, for each disruption, the best single response's paired interval and Holm p."""
    path = M("abs_results.json")
    if not os.path.exists(path): pytest.skip("abs_results.json not present")
    d = load(path)
    for R in (d, d.get("wheat")):
        if not R or "mitigation_analysis" not in R: continue
        MA = R["mitigation_analysis"]
        for s in MA["scenarios"]:
            b = next(x for x in MA["best_single"] if x["scenario"] == s["scenario"])
            arm = next(a for a in s["arms"] if a["arm"] == b["arm"])
            k = {x["kpi"]: x for x in arm["kpis"]}
            for kk in ("unmet_t", "recovery_days", "stockout_hub_days"): assert kk in k
            lo, hi = k["unmet_t"]["diff_ci"][1:]; assert lo <= hi and "p_holm" in k["unmet_t"] and "improvement_pct" in k["unmet_t"]
            none = {x["kpi"]: x for x in next(a for a in s["arms"] if a["arm"] == "none")["kpis"]}
            assert 0 <= none["fill_rate"]["mean"] <= 100 and 0 <= s["seasons_with_shortfall"] <= MA["seasons"]

def test_state_validation_is_consistent():
    """Shares sum to 100, intervals contain their estimate, and every network state appears in every season."""
    path = M("state_validation.json")
    if not os.path.exists(path): pytest.skip("state_validation.json not generated")
    d = load(path)
    assert abs(sum(r["network_share_pct"] for r in d["volume"]["rows"]) - 100) < 0.1
    assert abs(sum(r["procurement_share_pct"] for r in d["volume"]["rows"]) - 100) < 0.1
    for k in ("direction", "direction_yoy"):
        x = d[k]; lo, hi = x["spearman_ci"]; assert lo <= x["spearman"] <= hi
        assert x["n"] == len(x["rows"]) == 15 * len(x["seasons"])

def test_wdra_warehouses_keep_counts_only():
    """Per-district counts add up to the state totals, and nothing but counts and capacity is stored (no owner names or phone numbers)."""
    path = os.path.join(ROOT, "site", "data", "static", "wdra_warehouses.json")
    if not os.path.exists(path): pytest.skip("wdra_warehouses.json not fetched")
    d = load(path)
    assert d["source"].startswith("https://wdra.gov.in/") and d["fetched_at"]
    net = load(os.path.join(ROOT, "site", "data", "static", "network_inputs.json"))
    assert {o["state"] for o in net["origins"]} <= set(d["states"])
    for s, v in d["states"].items():
        assert set(v) == {"n_active", "capacity_t_active", "n_listed", "districts"}
        assert sum(x["n_active"] for x in v["districts"]) == v["n_active"] and sum(x["n_listed"] for x in v["districts"]) == v["n_listed"]
        for x in v["districts"]:
            assert set(x) == {"district", "n_active", "capacity_t_active", "n_listed", "capacity_t_listed"}
            assert 0 <= x["n_active"] <= x["n_listed"] and 0 <= x["capacity_t_active"] <= x["capacity_t_listed"]

def test_adaptive_procurement_is_budget_matched_and_adjusted():
    """Adaptive arms hold the same extra stock as the static arm (calibration seeds), and every test is Holm-adjusted."""
    path = M("adaptive_procurement.json")
    if not os.path.exists(path): pytest.skip("adaptive_procurement.json not generated")
    d = load(path)
    for c in d["calibration"].values():
        assert abs(c["extra_tonne_days"] - c["target_extra_tonne_days"]) <= 0.01 * c["target_extra_tonne_days"]
    n = 0
    for b in d["scenarios"]:
        assert [r["arm"] for r in b["arms"]] == ["fixed", "even", "ml_hubs", "adaptive", "adaptive_ml"]
        for r in b["arms"]:
            for ref in ("vs_fixed", "vs_even"):
                if ref in r:
                    t = r[ref]; n += 1; lo, hi = t["diff_unmet_pct_ci"][1:]
                    assert lo <= t["diff_unmet_pct_ci"][0] <= hi and t["p_holm"] >= t["p"]
    assert n == d["n_tests"] and set(d["verdict"]) == {"adaptive", "adaptive_ml"}

def test_simulator_report_download_is_built_in_the_page():
    """The what-if CSV is made in the browser from the run on screen: the button, its builder and the column header are in the page."""
    page = open(os.path.join(ROOT, "page_template.html"), encoding="utf-8").read()
    assert 'id="sim-csv"' in page and "function simCSV(L)" in page and "lastSim={S:" in page
    assert "['section','item','detail','no_shock','shock_no_mitigation','shock_with_your_responses']" in page
    assert "fetch(" not in page[page.index("function simCSV"):page.index("syncCtrls(); runSim();")]   # nothing is sent anywhere

# --- workflow checks: source freshness (warning only) and the post-deploy live-site check --------------------------
def test_freshness_warns_only_past_each_source_limit():
    import datetime as dt, check_freshness as cf
    now = dt.datetime(2026, 12, 6, 12, tzinfo=dt.timezone.utc)
    src = dict(weather=dict(status="ok", last_ok="2026-12-06T06:00:00Z"),                  # 0.25 days, limit 1
               mandi=dict(status="stale", last_ok="2026-12-04T12:00:00Z", error="refused"),  # 2 days, limit 3: stale is normal on the runner
               routes=dict(status="ok", last_ok="2026-11-26T12:00:00Z"),                     # 10 days, limit 8
               cwc=dict(status="error", last_ok=None))                                       # never fetched
    w = dict(cf.check(src, now))
    assert set(w) == {"routes", "cwc"} and "10.0 days" in w["routes"] and "no successful fetch" in w["cwc"]
    assert cf.main() == 0                                                                    # never fails the run

def test_smoke_check_compares_page_hash_and_results_time(monkeypatch):
    import hashlib, smoke_check as sc
    page, res = b"<html>built</html>", json.dumps(dict(generated_at="2026-12-06T13:28:11Z")).encode()
    live = {"index.html": (200, page), "abs_results.json": (200, res)}
    monkeypatch.setattr(sc, "get", lambda url: live[url.rsplit("/", 1)[1]])
    h = hashlib.sha256(page).hexdigest()
    assert sc.compare("https://x/", h, "2026-12-06T13:28:11Z") == []
    live["index.html"] = (200, b"<html>old</html>"); live["abs_results.json"] = (404, b"")
    p = sc.compare("https://x/", h, "2026-12-06T13:28:11Z")
    assert len(p) == 2 and "differs" in p[0] and "HTTP 404" in p[1]
