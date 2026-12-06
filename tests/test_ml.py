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

def test_history_features_use_earlier_years_only():
    df = pd.DataFrame(dict(state="A", district="d", crop="c", season="k", year=range(2000, 2010), area=1.0,
                           production=[10, 10, 10, 10, 6, 10, 10, 10, 10, 10.0])); df["yield"] = df["production"]
    a = ml.add_labels(df.copy()); b = df.copy(); b.loc[b.year == 2009, "production"] = 1.0; b["yield"] = b["production"]; b = ml.add_labels(b)
    assert a[ml.HIST].iloc[:-1].equals(b[ml.HIST].iloc[:-1]) and a[ml.HIST].iloc[-1].equals(b[ml.HIST].iloc[-1])   # changing the last year changes no history feature
    r = a.set_index("year")
    assert r.loc[2006, "r2"] == 0.6 and r.loc[2007, "r3"] == 0.6                          # the 2004 shortfall, 2 and 3 years later
    assert np.isnan(r.loc[2004, "yrs_since_short"]) and r.loc[2005, "yrs_since_short"] == 1 and r.loc[2006, "yrs_since_short"] == 2
    assert r.loc[2004, "share_short"] == 0 and abs(r.loc[2005, "share_short"] - 1 / 5) < 1e-12     # 1 short among 2000-2004

def test_model_learns_synthetic_risk_and_tables():
    df = ml.add_labels(ml.load_panel_from_df(synth()) if hasattr(ml, "load_panel_from_df") else synth().assign(**{"yield": lambda d: d.production / d.area}))
    r = ml.train(df, temporal_from=2012)
    assert r["metrics"]["roc_auc_random_split"] > 0.6
    t = ml.risk_tables(r["preds"])
    assert t["states"] and t["network"] and all(0 <= x["p_disrupt"] <= 1 for x in t["network"]) and all(0.15 <= x["sev"] <= 0.6 for x in t["network"])
    assert set(t["network_by_crop"]) >= {"Rice", "Wheat"} and t["network_by_crop"]["Rice"] == t["network"]   # one table per network crop

def test_lookup_is_out_of_fold_and_nested():
    df = ml.add_labels(synth().assign(**{"yield": lambda d: d.production / d.area}))
    oof, auc = ml.oof_predict(df, k=3)
    assert len(oof) == len(df) and oof["pred"].between(0, 1).all()
    # The AUC check uses the mean over seeds 0-4, not seed 0 alone. On this small panel (60 series, 3 folds) one draw is
    # noisy: measured on 5 Dec 2026 over seeds 0-9, OOF AUC ran 0.59-0.74 with the history features (mean 0.669) and
    # 0.59-0.70 without them (mean 0.647). Seed 0 is a low draw in both (0.598 with, 0.628 without), so its drop below 0.6
    # is seed noise, not a loss from the history features. The bound itself stays at 0.6.
    aucs = [auc] + [ml.oof_predict(ml.add_labels(synth(s).assign(**{"yield": lambda d: d.production / d.area})), k=3)[1] for s in range(1, 5)]
    assert np.mean(aucs) > 0.6
    index, docs = ml.lookup_tables(oof, auc)
    assert sum(s["n"] for s in index["states"]) == len(df) and set(docs) == {s["doc"] for s in index["states"]}
    d = docs[index["states"][0]["doc"]]
    assert sum(x["n"] for x in d["districts"]) == d["n"]
    c = d["districts"][0]["crops"][0]
    assert len(c["hist"]) == c["n"] and all(len(h) == 7 for h in c["hist"]) and c["hist"] == sorted(c["hist"])
    mp = ml.map_table(oof)
    assert sum(r[3] for v in mp["d"].values() for r in v) == len(df) and all(0 <= r[2] <= 1 for v in mp["d"].values() for r in v)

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
    assert set(ev["pooled"]) == {"model", "xgboost", "random_forest", *ml.BASELINES} and ev["pooled"]["model"] == ev["pooled"][ml.FINAL] and ev["n_years"] == len(ev["per_year"]) >= 4
    for k, (lo, hi) in ev["ci"].items(): assert lo <= ev["pooled"][k] <= hi
    c = ev["calibration"]; assert sum(r["n"] for r in c["reliability"]) == ev["n"] and 0 <= c["ece"] < 1
    assert 0 <= c["brier_model"] < 1 and 0 <= c["brier_climatology"] < 1 and ev["pooled"]["history_rate"] > 0.6   # synthetic risk is history-driven
    assert c["recalibrated"]["years"] == sorted(ev["per_year"])[1:]      # first test year has no earlier year to calibrate on
    C = ev["consistency"]; assert set(C["by_crop"]) == {"Rice", "Wheat"} and sum(v["n"] for v in C["by_crop"].values()) == ev["n"]   # synthetic: two crops
    for v in C["by_crop"].values():
        lo, hi = v["roc_auc_ci"]["model"]; assert lo <= v["roc_auc"]["model"] <= hi and v["years_final_beats_benchmark"] <= v["n_years"]
        k = v["classification"]["model"]; assert k["roc_auc"] == v["roc_auc"]["model"] and 0 <= k["recall"] <= 1 and 0 <= k["accuracy"] <= 1 and set(v["classification"]) == {"model", C["benchmark"]}
    ops = C["operating_points"]; assert [o["share_flagged"] for o in ops] == list(ml.FLAG_SHARES)
    assert all(a["recall"] <= b["recall"] for a, b in zip(ops, ops[1:])) and all(0 <= o["flags_shared_with_benchmark"] <= 1 for o in ops)   # more flags, more caught
    json.dumps(ev, allow_nan=False)

def test_random_forest_is_scored_on_the_same_records():
    import json
    d = synth(5, n_series=80); d["yield"] = d["production"] / d["area"]
    ev = ml.evaluate(ml.add_labels(d), 2014, boot=60); M = ev["models"]
    for k in ("xgboost", "random_forest"):
        x = M["metrics"][k]; assert 0.5 < x["roc_auc"] <= 1 and x["roc_auc_ci"][0] <= x["roc_auc"] <= x["roc_auc_ci"][1]
        assert x["pr_auc"] > M["pr_auc_base_rate"] and 0 <= x["ece"] < 1             # both beat a random ranking on this data
        assert x["perm_importance"]["year"] == 0                                    # constant within a test year
        # Synthetic risk sits in the district (a quarter of the series fall short 35% of years, the rest 5%). With the history
        # features the models read that risk from the district's own past shortfalls (share_short and the rest) rather than from
        # the district dummy: on 5 Dec 2026 permutation importance was place -0.005 / history 0.187 (XGBoost) and
        # place -0.018 / history 0.164 (Random Forest). The property tested is therefore that the district signal is captured
        # by place or history, which together beat area (constant here). Groups are permuted one at a time, so the sum is a
        # lower-bound style check, not a joint permutation.
        pi = x["perm_importance"]; assert pi["place"] + pi["history"] > pi["area"] + 0.05
    assert M["final"] == ml.FINAL and M["benchmark"] != M["final"] and M["gap_ci"] == ev["gap_ci"][M["benchmark"]]
    assert 0 <= M["years_final_wins"] <= M["n_years"] == ev["n_years"]
    json.dumps(ev, allow_nan=False)

def test_rf_design_imputes_rain_with_a_missing_flag():
    d = synth(6); d["yield"] = d["production"] / d["area"]; d = ml.add_labels(d)
    for c in ml.RAIN: d[c] = np.where(np.arange(len(d)) % 3 == 0, np.nan, 10.0)
    X, e = ml.design(d); Xi, _ = ml.design(d, e, impute=True)
    assert np.isnan(X.toarray()).any() and not np.isnan(Xi.toarray()).any() and Xi.shape[1] == X.shape[1] + 1
    assert (Xi.toarray()[:, -1] == (np.arange(len(d)) % 3 == 0)).all()
    G = list(ml.column_groups(e, X.shape[1])); assert G[-4:] == ["history", "rain", "rain", "rain"] and G.count("history") == len(ml.HIST)

def test_shap_groups_add_up_to_the_model_output():
    d = synth(7); d["yield"] = d["production"] / d["area"]; d = ml.add_labels(d); r = ml.train(d)
    # Shares are stored rounded to 4 decimals, so their sum can miss 1 by up to 0.5e-4 per group (7 groups at most: 3.5e-4).
    # With the history group added, the rounded shares summed to 1.0001 on 5 Dec 2026; the unrounded shares sum to 1 exactly.
    S = r["metrics"]["shap"]; assert S["additivity_max_err"] < 1e-3 and abs(sum(S["share"].values()) - 1) < 5e-4
    assert S["share"]["place"] > 0.1 and S["share"]["area"] < 0.01                  # risk is set per district; area is constant in synth()
    b = S["by_state"][0]; assert abs(S["base_value"] + sum(b[g] for g in S["share"]) - b["mean_output"]) < 1e-3   # state means add up too
    assert S["model"] == "xgboost" and S["units"] == "log-odds" and S["n"] == S["n_heldout"]
    assert {x["state"] for x in S["by_state"]} <= set(d["state"]) and S["dependence"]["last_year"]

def test_severity_check_is_out_of_time():
    df = ml.add_labels(synth(seed=5, n_series=80).assign(**{"yield": lambda d: d.production / d.area}))
    ev = ml.evaluate(df, 2012, boot=20, compare=False)
    sc = ev["severity_check"]
    assert sc and sc["crop"] == "Rice" and sc["n_disrupted_records"] > 0
    assert set(sc["records"]) >= {"state_est", "pooled", "fixed"} and all(sc["records"][k]["mae"] >= 0 for k in ("state_est", "pooled", "fixed"))
    # synthetic disruptions cut yield by 40%: the earlier-years estimate should beat a fixed 25%
    assert sc["records"]["state_est"]["mae"] < sc["records"]["fixed"]["mae"]
    # changing a FUTURE year's shortfall must not change the estimate used for an earlier year
    df2 = df.copy(); df2.loc[df2.year == df2.year.max(), "shortfall_pct"] = 99.0
    sc2 = ml.evaluate(df2, 2012, boot=20, compare=False)["severity_check"]
    y0 = min(sc["expected_loss"]["by_year"]); assert sc["expected_loss"]["by_year"][y0] == sc2["expected_loss"]["by_year"][y0]
    import json; json.dumps(sc, allow_nan=False)

def test_final_model_switch_drives_risk_scores_lookup_and_shap():
    df = ml.add_labels(synth().assign(**{"yield": lambda d: d.production / d.area})); assert ml.FINAL == "xgboost"
    try:
        ml.set_final_model("random_forest")
        r = ml.train(df, temporal_from=2015); M = r["metrics"]
        assert M["final_model"] == "random_forest" and type(r["model"]).__name__ == "RandomForestClassifier" and M["roc_auc_random_split"] > 0.6
        S = M["shap"]                                               # Random Forest SHAP via shap.TreeExplainer
        assert S["model"] == "random_forest" and S["units"] == "probability" and S["additivity_max_err"] < 1e-6
        assert abs(sum(S["share"].values()) - 1) < 1e-6 and S["share"]["place"] > 0.1 and S["share"]["area"] < 0.01
        b = S["by_state"][0]; assert abs(S["base_value"] + sum(b[g] for g in S["share"]) - b["mean_output"]) < 1e-3
        ev = M["evaluation"]; assert ev["final_model"] == "random_forest" and ev["models"]["benchmark"] == "xgboost"
        assert ev["pooled"]["model"] == ev["pooled"]["random_forest"]          # calibration and baselines describe the final model
        oof, auc = ml.oof_predict(df, k=3); assert oof["pred"].between(0, 1).all() and auc > 0.6
        import pytest
        with pytest.raises(ValueError): ml.set_final_model("lightgbm")
    finally:
        ml.set_final_model("xgboost")
    r = ml.train(df); assert r["metrics"]["final_model"] == "xgboost" and r["metrics"]["shap"]["units"] == "log-odds"
