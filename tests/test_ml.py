import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
from agri_scm import ml

def synth(seed=0, n_series=60, years=20):
    g = np.random.default_rng(seed); rows = []
    for s in range(n_series):
        risky = s % 4 == 0; base = 2 + g.random() * 2
        for y in range(2000, 2000 + years):
            yld = base * (1 + .05 * g.standard_normal())
            if g.random() < (.35 if risky else .05): yld *= .6
            rows.append(dict(state=f"S{s % 5}", district=f"D{s}", crop="Rice" if s % 2 == 0 else "Wheat", season="Kharif", year=y, area=100, production=100 * yld))
    return pd.DataFrame(rows)

def test_labels_use_only_earlier_years():
    df = pd.DataFrame(dict(state="A", district="d", crop="c", season="k", year=range(2000, 2008), area=1.0, production=[10, 10, 10, 10, 10, 5, 10, 10.0]))
    df["yield"] = df["production"] / df["area"]
    out = ml.add_labels(df).set_index("year")
    assert out.loc[2005, "disrupted"] == 1 and out.loc[2004, "disrupted"] == 0 and out.loc[2006, "disrupted"] == 0
    assert 2002 not in out.index           # fewer than 3 earlier years: no label
    # changing a FUTURE value must not change an earlier label
    df2 = df.copy(); df2.loc[df2.year == 2007, "yield"] = 0.1
    assert ml.add_labels(df2).set_index("year").loc[2005, "disrupted"] == 1

def test_baseline_ignores_current_row():
    df = pd.DataFrame(dict(state="A", district="d", crop="c", season="k", year=range(2000, 2006), area=1.0, production=[10.0] * 5 + [1.0])); df["yield"] = df["production"]
    out = ml.add_labels(df).set_index("year"); assert out.loc[2005, "baseline"] == 10.0

def test_model_learns_synthetic_risk_and_tables():
    df = ml.add_labels(ml.load_panel_from_df(synth()) if hasattr(ml, "load_panel_from_df") else synth().assign(**{"yield": lambda d: d.production / d.area}))
    r = ml.train(df, temporal_from=2012)
    assert r["metrics"]["roc_auc_random_split"] > 0.6
    t = ml.risk_tables(r["preds"])
    assert t["states"] and t["network"] and all(0 <= x["p_disrupt"] <= 1 for x in t["network"]) and all(0.15 <= x["sev"] <= 0.6 for x in t["network"])

def test_lookup_is_out_of_fold_and_nested():
    df = ml.add_labels(synth().assign(**{"yield": lambda d: d.production / d.area}))
    oof, auc = ml.oof_predict(df, k=3)
    assert len(oof) == len(df) and oof["pred"].between(0, 1).all() and auc > 0.6
    index, docs = ml.lookup_tables(oof, auc)
    assert sum(s["n"] for s in index["states"]) == len(df) and set(docs) == {s["doc"] for s in index["states"]}
    d = docs[index["states"][0]["doc"]]
    assert sum(x["n"] for x in d["districts"]) == d["n"]
    c = d["districts"][0]["crops"][0]
    assert len(c["hist"]) == c["n"] and all(len(h) == 4 for h in c["hist"]) and c["hist"] == sorted(c["hist"])
