"""One command for the whole chain:  python scripts/run_all.py [--steps fetch,ml,abs] [--mc 1000]

fetch : live APIs -> site/data/live, site/data/derived
ml    : retrain from data/raw (needs config.json) -> site/data/model/risk_india.json, and refresh p_disrupt / sev in the network inputs
abs   : network scenarios, mitigation, Monte Carlo, risk-vs-uniform and risk-aware agents -> site/data/model/abs_results.json
        (--keep-experiments reuses the last two from the previous file; the 6-hourly refresh uses it)
A step that cannot run says why and leaves the previous outputs untouched."""
import argparse, json, os, sys, glob
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "fetch"))
D = os.path.join(ROOT, "site", "data")
def J(*p): return os.path.join(D, *p)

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
    r = ml.train(df, temporal_from=cfg.get("temporal_from"))
    tab = ml.risk_tables(r["preds"]); tab["metrics"] = r["metrics"]
    os.makedirs(J("model"), exist_ok=True); json.dump(tab, open(J("model", "risk_india.json"), "w"), indent=1)
    # risk lookup (state -> district -> crop -> year), every record scored out-of-fold
    oof, auc = ml.oof_predict(df)
    index, docs = ml.lookup_tables(oof, auc)
    lk = J("model", "lookup"); os.makedirs(lk, exist_ok=True)
    for f in glob.glob(os.path.join(lk, "*.json")): os.remove(f)
    for slug, d in docs.items(): json.dump(d, open(os.path.join(lk, slug + ".json"), "w"), separators=(",", ":"), allow_nan=False)   # browsers reject NaN/Infinity
    json.dump(index, open(os.path.join(lk, "index.json"), "w"), separators=(",", ":"), allow_nan=False)
    tab["metrics"]["oof_roc_auc"] = round(auc, 4); json.dump(tab, open(J("model", "risk_india.json"), "w"), indent=1)
    net = json.load(open(J("static", "network_inputs.json"))); upd = {x["state"]: x for x in tab["network"]}
    for o in net["origins"]:
        if o["state"] in upd: o["p_disrupt"], o["sev"] = upd[o["state"]]["p_disrupt"], upd[o["state"]]["sev"]
    json.dump(net, open(J("static", "network_inputs.json"), "w"), indent=1)
    print("ml:", r["metrics"])

def step_abs(mc, keep_experiments=False):
    from agri_scm import abs_export
    net = json.load(open(J("static", "network_inputs.json")))
    live = json.load(open(J("derived", "network_live.json"))) if os.path.exists(J("derived", "network_live.json")) else None
    out = abs_export.build(net, live, mc, experiments=not keep_experiments)
    prev = J("model", "abs_results.json")
    if keep_experiments and os.path.exists(prev):          # carry the weekly 4000-season experiments over unchanged
        old = json.load(open(prev))
        for k in abs_export.EXPERIMENTS:
            if k in old: out[k] = old[k]
    os.makedirs(J("model"), exist_ok=True); json.dump(out, open(J("model", "abs_results.json"), "w"), indent=1)
    print("abs: routes =", out["routes"], "| Monte Carlo mean unmet", round(out["montecarlo"]["mean_unmet_pct"], 3), "%")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", default="fetch,ml,abs"); ap.add_argument("--mc", type=int, default=1000)
    ap.add_argument("--keep-experiments", action="store_true", help="abs: reuse the risk-vs-uniform and risk-aware results already in abs_results.json")
    a = ap.parse_args(); steps = a.steps.split(",")
    if "fetch" in steps: step_fetch()
    if "ml" in steps: step_ml()
    if "abs" in steps: step_abs(a.mc, a.keep_experiments)
