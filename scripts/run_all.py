"""One command for the whole chain:  python scripts/run_all.py [--steps fetch,ml,abs] [--mc 1000]

fetch : live APIs -> site/data/live, site/data/derived
ml    : retrain from data/raw (needs config.json) -> site/data/model/risk_india.json, and refresh p_disrupt / sev in the network inputs
abs   : network scenarios, mitigation, Monte Carlo, risk-vs-uniform and risk-aware agents -> site/data/model/abs_results.json
        (rice; and wheat, block "wheat", when site/data/static/network_inputs_wheat.json exists)
        (--keep-experiments reuses the last two from the previous file; the 6-hourly refresh uses it)
A step that cannot run says why and leaves the previous outputs untouched."""
import argparse, json, os, sys, glob
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "fetch"))
D = os.path.join(ROOT, "site", "data")
def J(*p): return os.path.join(D, *p)

def provenance(files, seeds):
    """What produced this output: input files (SHA-256, bytes, rows), code commit, library versions, seeds.
    Lets a reader check that a result came from the real data and the stated code, and explains small cross-machine
    differences (XGBoost results can move by about 0.001 between platforms with the same code and data)."""
    import hashlib, platform, subprocess, datetime as dt
    from importlib.metadata import version, PackageNotFoundError
    def ver(pkg):
        try: return version(pkg)
        except PackageNotFoundError: return None
    def rows(f):
        with open(f, "rb") as fh: return max(sum(1 for _ in fh) - 1, 0)
    def sha(f):   # line endings normalised to LF, so a Windows checkout (CRLF) and the GitHub runner give the same hash
        with open(f, "rb") as fh: return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()
    # the commit actually checked out (the workflows check out the newest main, which can be newer than GITHUB_SHA)
    try: commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip() or None
    except Exception: commit = None
    commit = commit or os.environ.get("GITHUB_SHA")
    return dict(generated_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), code_commit=commit,
                run=os.environ.get("GITHUB_RUN_ID") and f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{os.environ.get('GITHUB_REPOSITORY')}/actions/runs/{os.environ['GITHUB_RUN_ID']}",
                machine=f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
                libraries={k: ver(k) for k in ("numpy", "pandas", "scikit-learn", "xgboost", "scipy")},
                inputs=[dict(file=os.path.relpath(f, ROOT).replace(os.sep, "/"), sha256_lf=sha(f), bytes=os.path.getsize(f), rows=rows(f)) for f in files if os.path.exists(f)],
                seeds=seeds)

def step_fetch():
    sys.argv = sys.argv[:1]
    import run as live; live.main()

def step_ml():
    from agri_scm import ml
    cfg = json.load(open(os.path.join(ROOT, "config.json")))["india"]
    files = [f for pat in cfg["files"] for f in glob.glob(os.path.join(ROOT, pat))]
    if not files:
        print("ml: no files match config.json india.files (put the UPAg exports in data/raw/). Skipped; previous risk outputs kept."); return
    df = ml.add_labels(ml.load_panel(files, cfg["columns"]))
    rain = os.path.join(ROOT, "data", "derived", "rain_district_season.csv")   # built on a PC by scripts/build_rain_features.py
    if os.path.exists(rain): df = ml.add_rain(df, rain); print("ml: IMD rain features joined for", round(100 * df["rain_dep_pct"].notna().mean(), 1), "% of records")
    ml.set_final_model(cfg.get("final_model", "xgboost"))
    r = ml.train(df, temporal_from=cfg.get("temporal_from"))
    r["metrics"]["final_model_reason"] = cfg.get("final_model_reason")
    tab = ml.risk_tables(r["preds"]); tab["metrics"] = r["metrics"]
    os.makedirs(J("model"), exist_ok=True); json.dump(tab, open(J("model", "risk_india.json"), "w"), indent=1)
    # risk lookup (state -> district -> crop -> year), every record scored out-of-fold
    oof, auc = ml.oof_predict(df)
    index, docs = ml.lookup_tables(oof, auc)
    lk = J("model", "lookup"); os.makedirs(lk, exist_ok=True)
    for f in glob.glob(os.path.join(lk, "*.json")): os.remove(f)
    for slug, d in docs.items(): json.dump(d, open(os.path.join(lk, slug + ".json"), "w"), separators=(",", ":"), allow_nan=False)   # browsers reject NaN/Infinity
    json.dump(index, open(os.path.join(lk, "index.json"), "w"), separators=(",", ":"), allow_nan=False)
    json.dump(ml.map_table(oof), open(os.path.join(lk, "map.json"), "w"), separators=(",", ":"), allow_nan=False)
    tab["metrics"]["oof_roc_auc"] = round(auc, 4)
    tab["metrics"]["provenance"] = provenance(files + [rain], dict(model=42, oof_folds=42, bootstrap=7, temporal_from=cfg.get("temporal_from")))
    json.dump(tab, open(J("model", "risk_india.json"), "w"), indent=1)
    net = json.load(open(J("static", "network_inputs.json"))); upd = {x["state"]: x for x in tab["network"]}
    for o in net["origins"]:
        if o["state"] in upd: o["p_disrupt"], o["sev"] = upd[o["state"]]["p_disrupt"], upd[o["state"]]["sev"]
    net["note"] = ("p_disrupt and sev come from the ML step of " + tab["metrics"]["provenance"]["generated_at"][:10] + " (UPAg retrain; mean held-out rice "
                   "probability and median shortfall in disruption years, per state). est_lmt is the CFPP KMS 2026-27 paddy estimate downloaded "
                   "27 Oct 2026 (no public API exists for it); hub coordinates are city centres.")
    json.dump(net, open(J("static", "network_inputs.json"), "w"), indent=1)
    wheat = wheat_inputs(tab.get("network_by_crop", {}).get("Wheat", []), net)
    if wheat: json.dump(wheat, open(J("static", "network_inputs_wheat.json"), "w"), indent=1)
    print("ml:", r["metrics"])

WHEAT_MIN_LMT = 1.0          # states procuring at least 1 LMT of wheat in the latest RMS year
WHEAT_XY = {"Rajasthan": (25.98, 75.23), "Uttar Pradesh": (26.38, 80.12)}   # mean of the state outline (states.geojson)

def wheat_inputs(ml_rows, rice_net):
    """Wheat network inputs: origins = states procuring >= WHEAT_MIN_LMT in the latest RMS year (Rajya Sabha via
    data.gov.in, site/data/wheat/procurement.json), est_lmt = that year's procurement, p_disrupt and sev from the wheat
    rows of the ML step; the same 6 hubs as rice. Coordinates: the rice origin where the state is in both networks."""
    f = J("wheat", "procurement.json")
    if not os.path.exists(f) or not ml_rows: print("wheat: procurement or ML rows missing; wheat inputs not refreshed"); return None
    rows = json.load(open(f))["data"]["rows"]; last = max(r["rms"] for r in rows)
    ml_by = {x["state"]: x for x in ml_rows}; xy = {o["state"]: (o["lat"], o["lon"]) for o in rice_net["origins"]}; xy.update({k: v for k, v in WHEAT_XY.items() if k not in xy})
    origins = []
    for r in sorted(rows, key=lambda r: -r["lmt"]):
        s = r["state"]
        if r["rms"] != last or r["lmt"] < WHEAT_MIN_LMT or s not in ml_by or s not in xy: continue
        origins.append(dict(state=s, lat=xy[s][0], lon=xy[s][1], p_disrupt=ml_by[s]["p_disrupt"], sev=ml_by[s]["sev"], est_lmt=r["lmt"]))
    return dict(note=f"Wheat: est_lmt is central-pool wheat procurement in RMS {last} (Rajya Sabha, data.gov.in); p_disrupt and sev are the mean "
                     "held-out wheat probability and median wheat shortfall in disruption years from the ML step; same hubs as rice.",
                rms=last, origins=origins, hubs=rice_net["hubs"])

def step_abs(mc, keep_experiments=False):
    from agri_scm import abs_export
    net = json.load(open(J("static", "network_inputs.json")))
    live = json.load(open(J("derived", "network_live.json"))) if os.path.exists(J("derived", "network_live.json")) else None
    out = abs_export.build(net, live, mc, experiments=not keep_experiments)
    prev = J("model", "abs_results.json")
    if keep_experiments and os.path.exists(prev):          # carry the weekly 4000-season experiments over unchanged
        old = json.load(open(prev))
        for k in abs_export.EXPERIMENTS + ("montecarlo_weekly",):
            if k in old: out[k] = old[k]
    else:   # weekly run: its Monte Carlo is the headline (the 6-hourly run's smaller one is only a quick check)
        out["montecarlo_weekly"] = dict(out["montecarlo"], generated_at=out["generated_at"])
    out["provenance"] = provenance([J("static", "network_inputs.json"), J("derived", "network_live.json"), J("static", "network_inputs_wheat.json"), J("derived", "network_live_wheat.json")],
                                   dict(montecarlo=2026, experiments=2026, bootstrap=1, mc_seasons=mc, experiments_from="previous file" if keep_experiments else "this run"))
    wf = J("static", "network_inputs_wheat.json")
    if os.path.exists(wf):          # wheat: the same engine, second crop configuration
        wl = J("derived", "network_live_wheat.json")
        out["wheat"] = abs_export.build_wheat(json.load(open(wf)), mc, experiments=not keep_experiments, live=json.load(open(wl)) if os.path.exists(wl) else None)
        if keep_experiments and os.path.exists(prev):
            ow = json.load(open(prev)).get("wheat") or {}
            for k in abs_export.EXPERIMENTS + ("montecarlo_weekly",):
                if k in ow: out["wheat"][k] = ow[k]
        if not keep_experiments: out["wheat"]["montecarlo_weekly"] = dict(out["wheat"]["montecarlo"], generated_at=out["wheat"]["generated_at"])
    os.makedirs(J("model"), exist_ok=True); json.dump(out, open(J("model", "abs_results.json"), "w"), indent=1)
    print("abs: routes =", out["routes"], "| Monte Carlo mean unmet", round(out["montecarlo"]["mean_unmet_pct"], 3), "%")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", default="fetch,ml,abs"); ap.add_argument("--mc", type=int, default=1000)
    ap.add_argument("--keep-experiments", action="store_true", help="abs: reuse the risk-vs-uniform and risk-aware results already in abs_results.json")
    a = ap.parse_args(); steps = a.steps.split(",")
    if "fetch" in steps: step_fetch()
    if "ml" in steps: step_ml()
    if "abs" in steps: step_abs(a.mc, a.keep_experiments)
