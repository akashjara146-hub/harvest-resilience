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

def test_rain_features_join_and_help_when_rain_matters(tmp_path):
    g = np.random.default_rng(1); df = synth(seed=3, years=14); dep = g.normal(0, 30, len(df))
    df.loc[dep < -35, "production"] *= .55                    # droughts cut yield
    rain = df[["state", "district", "season", "year"]].assign(rain_dep_pct=dep, max3_dep_pct=0.0, dry_spell_anom=0.0)
    rain["district"] = rain["district"].str.lower() + " "       # names are normalised like the UPAg panel
    p = tmp_path / "rain.csv"; rain.to_csv(p, index=False)
    df["yield"] = df["production"] / df["area"]
    lab = ml.add_rain(ml.add_labels(df), p)
    assert lab["rain_dep_pct"].notna().all()
    with_rain, without = ml.backtest(lab, 2008), ml.backtest(lab, 2008, rain=False)
    assert np.mean(list(with_rain.values())) > np.mean(list(without.values())) + .05

def test_rain_departure_is_leave_one_out():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts")); import build_rain_features as b
    idx = pd.date_range("2016-01-01", "2019-12-31"); col = pd.MultiIndex.from_tuples([("S", "D")])
    rain = pd.DataFrame(5.0, index=idx, columns=col); rain.loc["2018-06-01":"2018-09-30"] = 10.0
    f = b.features(rain, [2016, 2017, 2018, 2019]).set_index(["season", "year"])
    assert f.loc[("Kharif", 2018), "rain_dep_pct"] == 100.0 and f.loc[("Kharif", 2016), "rain_dep_pct"] < 0
    assert ("Rabi", 2019) not in f.index                         # window runs past the archive

def test_lookup_has_no_nan_or_infinity():
    import json
    df = pd.DataFrame(dict(state="A", district="d", crop="c", season="k", year=range(2000, 2008), area=1.0, production=[0, 0, 0, 0, 5, 0, 0, 0.0]))
    df["yield"] = df["production"] / df["area"]
    lab = ml.add_labels(df).assign(pred=0.1)
    index, docs = ml.lookup_tables(lab, 0.5)
    json.dumps(docs, allow_nan=False)            # raises if any value is NaN or Infinity

def test_naive_baselines_use_only_earlier_years():
    d = synth(3); d["yield"] = d["production"] / d["area"]; lab = ml.add_baselines(ml.add_labels(d))
    s = lab[lab.district == "D0"].sort_values("year")
    hist = s["disrupted"].expanding().mean().shift(1).values; assert np.allclose(s["history_rate"].values, hist, equal_nan=True)
    assert np.allclose(s["last_year_fell_short"].values[1:], s["disrupted"].values[:-1])
    d2 = d.copy(); d2.loc[(d2.district == "D0") & (d2.year == 2019), "yield"] = 0.01        # change the last year only
    s2 = ml.add_baselines(ml.add_labels(d2)); s2 = s2[s2.district == "D0"].sort_values("year")
    assert np.allclose(s2["history_rate"].values, s["history_rate"].values, equal_nan=True)  # nothing earlier moves

def test_evaluate_reports_baselines_cis_and_calibration():
    import json
    d = synth(4, n_series=80); d["yield"] = d["production"] / d["area"]
    ev = ml.evaluate(ml.add_labels(d), 2014, boot=60)
    assert set(ev["pooled"]) == {"model", *ml.BASELINES} and ev["n_years"] == len(ev["per_year"]) >= 4
    for k, (lo, hi) in ev["ci"].items(): assert lo <= ev["pooled"][k] <= hi
    c = ev["calibration"]; assert sum(r["n"] for r in c["reliability"]) == ev["n"] and 0 <= c["ece"] < 1
    assert 0 <= c["brier_model"] < 1 and 0 <= c["brier_climatology"] < 1 and ev["pooled"]["history_rate"] > 0.6   # synthetic risk is history-driven
    assert c["recalibrated"]["years"] == sorted(ev["per_year"])[1:]      # first test year has no earlier year to calibrate on
    json.dumps(ev, allow_nan=False)
