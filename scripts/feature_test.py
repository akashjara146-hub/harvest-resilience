"""Out-of-time test of two candidate model improvements, without changing the production model.

  1. Longer yield history: yield 2 and 3 years back (against the record's earlier-year median), the variability and
     trend of earlier yields, years since the last shortfall and the share of earlier seasons short.
  2. Per-crop model: the same Random Forest trained on one crop's records only (rice; wheat for comparison).

Protocol (as evaluate() in ml.py): for each test year Y from config temporal_from (2020) to 2024, train on years < Y
and score year Y. Every history feature uses years before the record's own year only. ROC-AUC per crop and for all
records, with 95% intervals clustered by state-year; the gap is variant minus the current model.

    python scripts/feature_test.py      -> site/data/model/feature_test.json
"""
import json, os, sys, glob
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from agri_scm import ml

KEYS = ["state", "district", "crop", "season"]
HIST = ml.HIST        # computed by ml.add_labels (production since 5 Dec 2026)

def design(df, enc=None, hist=False):
    """The production Random Forest design; hist=False drops the history columns (the model before 5 Dec 2026)."""
    return ml.design(df if hist else df.drop(columns=HIST), enc, impute=True)

def main():
    cfg = json.load(open(os.path.join(ROOT, "config.json")))["india"]
    files = [f for pat in cfg["files"] for f in glob.glob(os.path.join(ROOT, pat))]
    df = ml.add_labels(ml.load_panel(files, cfg["columns"]))
    rain = os.path.join(ROOT, "data", "derived", "rain_district_season.csv")
    if os.path.exists(rain): df = ml.add_rain(df, rain)
    start = cfg.get("temporal_from", 2020); seed = 42
    rows = []
    for Y in sorted(df.loc[df.year >= start, "year"].unique()):
        a, b = df[df.year < Y], df[df.year == Y]
        r = b[["year", "state", "crop", "disrupted"]].copy()
        for name, hist in (("current", False), ("history", True)):          # pooled models, all crops
            Xa, e = design(a, hist=hist); m = ml._rf(seed).fit(Xa, a["disrupted"]); r[name] = m.predict_proba(design(b, e, hist)[0])[:, 1]
        for crop in ("Rice", "Wheat"):                                         # per-crop models
            ac, sel = a[a.crop == crop], (b.crop == crop).values
            for name, hist in (("crop_only", False), ("crop_only_history", True)):
                Xa, e = design(ac, hist=hist); m = ml._rf(seed).fit(Xa, ac["disrupted"])
                r.loc[sel, name] = m.predict_proba(design(b[sel], e, hist)[0])[:, 1]
        r["last_year_rule"] = -b["prev_ratio"].clip(0, 5).fillna(-1.0).values
        rows.append(r); print("year", Y, "done")
    P = pd.concat(rows, ignore_index=True)
    variants = {"current": "Current Random Forest (all crops)", "history": "+ longer yield history (all crops)",
                "crop_only": "Crop-only Random Forest", "crop_only_history": "Crop-only + longer history", "last_year_rule": "Rule: last year's yield vs normal"}
    out = dict(test_years=sorted(int(y) for y in P.year.unique()), features=HIST, labels=variants, groups={},
               note="Rolling origin, train on years before each test year; every history feature uses earlier years only. "
                    "Gap = variant minus current, 95% interval clustered by state-year. Production model unchanged.")
    for grp, g in (("All records", P), ("Rice", P[P.crop == "Rice"]), ("Wheat", P[P.crop == "Wheat"])):
        ks = [k for k in variants if g[k].notna().all()]
        yv = g["disrupted"].values; cl = (g["state"] + "|" + g["year"].astype(str)).values
        sc = {"model": g["current"].values, **{k: g[k].values for k in ks if k != "current"}}
        ci, gap = ml._cluster_boot(yv, sc, cl, B=400)
        per_year = {int(y): {k: round(float(roc_auc_score(h["disrupted"], h[k])), 4) for k in ks} for y, h in g.groupby("year")}
        out["groups"][grp] = dict(n=int(len(g)), n_disrupted=int(yv.sum()),
                                  roc_auc={k: round(float(roc_auc_score(yv, g[k])), 4) for k in ks},
                                  ci={("current" if k == "model" else k): v for k, v in ci.items()},
                                  gap_vs_current={k: [-v[1], -v[0]] for k, v in gap.items()},          # variant minus current
                                  years_beating_current={k: int(sum(per_year[y][k] > per_year[y]["current"] for y in per_year)) for k in ks if k != "current"},
                                  per_year=per_year)
    json.dump(out, open(os.path.join(ROOT, "site", "data", "model", "feature_test.json"), "w"), indent=1)
    for grp, v in out["groups"].items():
        print(grp, v["n"], v["roc_auc"]); print("   gap vs current", v["gap_vs_current"], "years", v["years_beating_current"])

if __name__ == "__main__":
    main()
