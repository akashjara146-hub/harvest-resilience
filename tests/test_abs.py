import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from agri_scm.network import Network
from agri_scm import abs_export
HERE = os.path.dirname(__file__)
NET = json.load(open(os.path.join(HERE, "..", "site", "data", "static", "network_inputs.json")))
REF = json.load(open(os.path.join(HERE, "ref_js.json")))     # produced by the dashboard's JavaScript engine
O, H = NET["origins"], NET["hubs"]; IDX = {o["state"]: i for i, o in enumerate(O)}; PH = ["Punjab", "Haryana"]

def close(r, ref):
    assert abs(r["unmet_pct"] - ref["u"]) < 1e-9 and r["stockout_hub_days"] == ref["so"]
    assert np.abs(r["offtake"] - np.array(ref["off"])).max() < 1e-9 and np.abs(r["dwell_days"] - np.array(ref["dw"])).max() < 1e-8

def test_python_matches_javascript_engine():
    n = Network(O, H); w = [.2 if j == 0 else 3 for j in range(len(H))]; ip = IDX["Punjab"]; ed = [dict(i=ip, j=0, start=40, dur=30, cut=1)]
    close(n.run(), REF["base"])
    close(n.run([dict(i=IDX[s], start=0, dur=90, cut=.35, kind="harvest") for s in PH]), REF["harvest"])
    close(n.run([dict(i=IDX[s], start=40, dur=30, cut=1, kind="transport") for s in PH]), REF["transport"])
    close(n.run(edges=ed), REF["edge"])
    close(n.run(edges=ed, boost=dict(i=ip, w=w, start=30, dur=50)), REF["boost"])
    close(n.run(edges=ed, boost=dict(i=ip, w=w, start=40, dur=30), thru_o=dict(i=ip, mult=2, start=40, dur=60)), REF["thru"])
    close(Network(O, H, REROUTE=False).run(), REF["norr"])

def test_warehouse_failure_and_recovery_match_javascript():
    n = Network(O, H)
    r = n.run([dict(i=IDX[s], start=60, dur=30, cut=.6, kind="storage") for s in PH]); close(r, REF["storage"])
    assert np.abs(r["lost_o"] - np.array(REF["storage"]["lost"])).max() < 1e-4 and r["recovery_days"] == REF["storage"]["rec"]
    assert n.run([dict(i=IDX[s], start=0, dur=90, cut=.35, kind="harvest") for s in PH])["recovery_days"] == REF["harvest"]["rec"]
    assert n.run()["recovery_days"] == 0 and n.run()["lost_o"].sum() == 0

def test_reported_headlines():
    n = Network(O, H)
    assert abs(n.run([dict(i=IDX[s], start=0, dur=90, cut=.35, kind="harvest") for s in PH])["unmet_pct"] - 2.4983) < 5e-4      # project's reported figure
    assert n.run()["unmet_pct"] == 0

def test_export_shapes_and_monotone_mitigation():
    out = abs_export.build(NET, None, mc_seasons=30)
    assert out["scenarios"][0]["unmet_pct"] == 0 and out["montecarlo"]["n"] == 30
    rows = {r["strategy"]: r for r in out["mitigation"]["Punjab + Haryana roads shut 30 days"]}
    assert rows["Buffer + surge"]["unmet_pct"] <= rows["Current practice"]["unmet_pct"] <= rows["No rerouting"]["unmet_pct"]
    assert len(out["ml_to_farmer"]) == len(O)

def test_live_routes_are_used():
    live = dict(km=[[1000.0] * len(H) for _ in O], lag_days=[[3] * len(H) for _ in O], missing_pairs=0)
    assert abs_export.build(NET, live, 5)["routes"] == "live road routes"

def test_risk_vs_uniform_matches_tonnage_and_shares_random_numbers():
    r = abs_export.risk_vs_uniform(O, H, {}, seasons=40)
    vol = Network(O, H).est_t; p = np.array([o["p_disrupt"] for o in O]); s = np.array([o["sev"] for o in O])
    assert abs(r["uniform_p"] * r["uniform_sev"] * vol.sum() - (p * s * vol).sum()) / (p * s * vol).sum() < 1e-3   # same expected tonnage lost
    assert abs(sum(x["risk_pct"] for x in r["loss_share"]) - 100) < 0.5 and abs(sum(x["uniform_pct"] for x in r["loss_share"]) - 100) < 0.5
    assert len(r["levers"]) == 3 and all(x["diff_unmet_ci"][1] <= x["diff_unmet_ci"][0] <= x["diff_unmet_ci"][2] for x in r["levers"])
    flat = [dict(o, p_disrupt=0.15, sev=0.3) for o in O]       # identical states: both arms must give the same seasons
    f = abs_export.risk_vs_uniform(flat, H, {}, seasons=40)
    assert f["diff_unmet_ci"][0] == 0 and f["diff_stockout_ci"][0] == 0 and f["risk"] == f["uniform"]

def test_risk_aware_agents_reduce_to_fixed_rules_and_share_stock_fairly():
    fixed = Network(O, H); zero = Network(O, H, SOURCING="risk", RISK_AVERSION=0.0)
    assert np.allclose(fixed.A, zero.A)                                         # aversion 0 = today's buyers
    cut = [dict(i=IDX[s], start=0, dur=90, cut=.35, kind="harvest") for s in PH]
    assert abs(fixed.run(cut)["unmet_pct"] - zero.run(cut)["unmet_pct"]) < 1e-12
    rc = fixed.risk_cover(12); assert abs(rc.sum() - (7 * len(H) + 12)) < 1e-9 and (rc >= 7).all()   # same total stock, only placement differs
    flat = Network([dict(o, p_disrupt=.1, sev=.3) for o in O], H); assert np.allclose(flat.risk_cover(12), 9.0)   # equal risk -> even cover
    aware = Network(O, H, SOURCING="risk", RISK_AVERSION=2.0); worst = int(np.argmax(fixed.risk))
    assert (aware.A[worst] < fixed.A[worst]).all()                              # buyers order less from the riskiest state

def test_risk_aware_experiment_output():
    import json
    r = abs_export.risk_aware(O, H, {}, seasons=30)
    keys = [a["key"] for a in r["arms"]]; assert keys[:3] == ["fixed", "even", "ml_hubs"] and "ml_both" in keys
    fx = r["arms"][0]; assert fx["vs_fixed_unmet_ci"] is None and fx["normal_season_unmet_pct"] == 0
    assert all(a["vs_fixed_unmet_ci"][1] <= a["vs_fixed_unmet_ci"][0] <= a["vs_fixed_unmet_ci"][2] for a in r["arms"][1:])
    assert abs(sum(h["ml_cover_days"] for h in r["hubs"]) - (7 * len(H) + r["extra_hub_days"])) < 0.05
    json.dumps(r, allow_nan=False)
    out = abs_export.build(NET, None, mc_seasons=20, experiments=False); assert not any(k in out for k in abs_export.EXPERIMENTS)
