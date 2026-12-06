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

# --- mitigation behaviours: Python twin = browser engine (cases in ref_js.json, produced by sim_live.js) -----------------
def _mit_cases():
    ip, PHi, AP = IDX["Punjab"], [IDX[s] for s in PH], [IDX["Andhra Pradesh"], IDX["Telangana"]]
    tr = lambda st, d: [dict(i=i, start=st, dur=d, cut=1, kind="transport") for i in PHi]
    return {"m_alt": (dict(REROUTE=False, ALT_ROUTE=True), dict(cuts=tr(40, 30), edges=[dict(i=ip, j=0, start=40, dur=30, cut=1)])),
            "m_wh": (dict(REROUTE=False, WH_TRANSFER=True), dict(cuts=[dict(i=i, start=60, dur=30, cut=.6, kind="storage") for i in PHi])),
            "m_farm": (dict(REROUTE=False, FARMER_ALT=True), dict(cuts=tr(40, 30))),
            "m_reb": (dict(REROUTE=False, HUB_REBALANCE=True), dict(cuts=[dict(i=i, start=0, dur=90, cut=.5, kind="harvest") for i in AP])),
            "m_dem": (dict(HUB_REBALANCE=True), dict(dem=[dict(j=2, start=40, dur=30, mult=1.8)])),
            "m_all": (dict(ALT_ROUTE=True, WH_TRANSFER=True, HUB_REBALANCE=True, FARMER_ALT=True, COVER=np.array([7, 9, 5, 7, 8, 6.])),
                      dict(cuts=[dict(i=i, start=0, dur=90, cut=.2, kind="harvest") for i in PHi] + [dict(i=PHi[0], start=35, dur=20, cut=1, kind="transport"),
                           dict(i=IDX["Chhattisgarh"], start=55, dur=30, cut=.5, kind="storage")],
                           dem=[dict(j=0, start=50, dur=20, mult=1.4)], edges=[dict(i=IDX["Odisha"], j=2, start=30, dur=25, cut=.7)]))}

def test_mitigation_behaviours_match_javascript():
    for k, (P, x) in _mit_cases().items():
        r = Network(O, H, **P).run(x.get("cuts", ()), edges=x.get("edges", ()), dem=x.get("dem", ())); ref = REF[k]
        close(r, ref); assert r["recovery_days"] == ref["rec"] and abs(r["unmet_t"] - ref["ut"]) < 1e-3, k
        assert np.abs(r["lost_o"] - np.array(ref["lost"])).max() < 1e-3 and np.abs(r["hub_fill"] - np.array(ref["hf"])).max() < 1e-9, k
        assert np.allclose([r["alt_route_t"], r["transferred_t"], r["rebalanced_t"], r["diverted_t"]], ref["mv"], atol=0.06), k

def test_behaviours_do_what_they_say():
    PHi = [IDX[s] for s in PH]; roads = [dict(i=i, start=40, dur=30, cut=1, kind="transport") for i in PHi]
    none = Network(O, H, REROUTE=False)
    r0, r1 = none.run(roads), Network(O, H, REROUTE=False, ALT_ROUTE=True).run(roads)
    assert r1["unmet_pct"] < r0["unmet_pct"] and r1["alt_route_t"] > 0 and r1["haul_km"] > r0["haul_km"]      # detour: more supply, longer haul
    wf = [dict(i=i, start=60, dur=30, cut=.6, kind="storage") for i in PHi]
    w0, w1 = none.run(wf), Network(O, H, REROUTE=False, WH_TRANSFER=True).run(wf)
    assert w1["lost_o"].sum() < 0.6 * w0["lost_o"].sum() and w1["transferred_t"] > 0                          # transfer saves stock
    f1 = Network(O, H, REROUTE=False, FARMER_ALT=True).run(roads)
    assert f1["diverted_t"] > 0 and abs(f1["proc_o"].sum() - r0["proc_o"].sum()) < 1                         # diverted paddy is procured elsewhere, not lost
    assert Network(O, H, REROUTE=False, FARMER_ALT=True).run(wf)["diverted_t"] == 0                           # farmers react to roads, not warehouse failure
    for k in ("ALT_ROUTE", "WH_TRANSFER", "HUB_REBALANCE", "FARMER_ALT"):                                     # no disruption: nothing moves, nothing changes
        r = Network(O, H, **{k: True}).run(); assert r["unmet_pct"] == 0 and r["alt_route_t"] == r["transferred_t"] == r["diverted_t"] == 0

def test_mitigation_experiment_is_paired_and_adjusted():
    import json
    M = abs_export.mitigation_analysis(O, H, {}, seasons=25)
    assert [s["scenario"] for s in M["scenarios"]] == [s[0] for s in abs_export.MIT_SCEN] and M["n_tests"] == 5 * 6 * 5
    for sc in M["scenarios"]:
        none = sc["arms"][0]; assert none["arm"] == "none" and all(k["seasons_better"] == k["seasons_worse"] == 0 for k in none["kpis"])
        for a in sc["arms"][1:]:
            for k in a["kpis"]:
                assert k["p"] <= k["p_holm"] <= 1 and -1 <= k["effect_r"] <= 1 and k["diff_ci"][1] <= k["diff_ci"][0] <= k["diff_ci"][2]
    a, b = abs_export._seasons("drought", O, H, 10, 3), abs_export._seasons("drought", O, H, 10, 3)
    assert a == b                                                                                             # same seeds, same seasons for every arm
    assert {r["level"] for r in M["risk_levels"]["states"]} == {"Low", "Medium", "High"}
    json.dumps(M, allow_nan=False)

def test_sensitivity_sweep_shapes_and_defaults_match_main_experiment():
    O, H = NET["origins"], NET["hubs"]
    S = abs_export.sensitivity(O, H, {}, seasons=12)
    assert {p["param"] for p in S["params"]} == {k for k, *_ in abs_export.SENS}
    from agri_scm.network import DEFAULTS
    assert all(p["default"] in p["values"] for p in S["params"])
    # at the default value, every row equals the main experiment on the same seasons
    M = abs_export.mitigation_analysis(O, H, {}, seasons=12)
    main = {(sc["scenario"], a["arm"]): a["kpis"][1]["improvement_pct"] for sc in M["scenarios"] for a in sc["arms"]}
    for r in S["rows"]:
        if r["default"]: assert r["improvement_pct"] == main[(r["scenario"], r["arm"])], r
    # arms only appear where they can act
    assert not [r for r in S["rows"] if r["arm"] == "transfer" and r["scenario"] != "warehouse"]
    import json; json.dumps(S, allow_nan=False)

def test_wheat_is_a_second_configuration_of_the_same_engine():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_all", os.path.join(HERE, "..", "scripts", "run_all.py")); ra = importlib.util.module_from_spec(spec); spec.loader.exec_module(ra)
    rows = [dict(state=s, p_disrupt=p, sev=0.2) for s, p in [("Punjab", .1), ("Haryana", .12), ("Madhya Pradesh", .2), ("Rajasthan", .15), ("Uttar Pradesh", .18), ("Bihar", .2)]]
    W = ra.wheat_inputs(rows, NET)
    names = [o["state"] for o in W["origins"]]
    assert names[0] == "Punjab" and "Bihar" not in names and all(o["est_lmt"] >= ra.WHEAT_MIN_LMT for o in W["origins"])   # 1 LMT floor, largest first
    assert W["hubs"] == H and W["rms"] == "2024-25"
    out = abs_export.build_wheat(W, mc_seasons=20, experiments=True)
    assert out["crop"] == "Wheat" and out["assumptions"]["K"] == 1.0 and out["montecarlo"]["n"] == 20
    assert out["assumptions"]["hub_cover_days"] == max(7, out["assumptions"]["longest_haul_days"] + abs_export.WHEAT_COVER_MARGIN)
    assert Network(W["origins"], H, K=1.0, COVER=out["assumptions"]["hub_cover_days"]).run()["unmet_pct"] < 1e-9   # no shortfall without a shock
    assert out["mitigation_analysis"]["n_tests"] == 5 * 6 * 5 and len(out["criticality"]) == len(W["origins"])
    f = {x["state"]: x for x in out["ml_to_farmer"]}["Punjab"]
    assert f["volume_t"] == round(124.56 * 1e5)                                # wheat is grain: no paddy-to-rice factor
    names = [o["state"] for o in W["origins"]]; live = dict(origins=names, missing_pairs=0, km=[[500.0] * len(H)] * len(names), lag_days=[[2] * len(H)] * len(names))
    r = abs_export.build_wheat(W, mc_seasons=10, experiments=False, live=live)
    assert r["routes"] == "live road routes" and r["assumptions"]["longest_haul_days"] == 2 and r["assumptions"]["hub_cover_days"] == 7   # road routes used, cover follows them
    assert abs_export.build_wheat(W, mc_seasons=10, experiments=False, live=dict(live, missing_pairs=1))["routes"].startswith("great-circle")   # any gap: fall back
    json.dumps(out, allow_nan=False)

def test_adaptive_hubs_reduce_to_fixed_rules_and_react_only_to_a_shortfall():
    """Post-submission ADAPT rule: no shortfall or zero strength gives today's hubs exactly; a harvest cut raises hub stock."""
    fixed = Network(O, H); cut = [dict(i=IDX[s], start=0, dur=90, cut=.35, kind="harvest") for s in PH]
    for a in (Network(O, H, ADAPT=True), Network(O, H, ADAPT=True, ADAPT_K=0.0)):
        for c in ([], cut if a.P["ADAPT_K"] == 0 else []):
            r0, r1 = fixed.run(c), a.run(c)
            assert r0["unmet_pct"] == r1["unmet_pct"] and r0["hub_tonne_days"] == r1["hub_tonne_days"]
    assert Network(O, H, ADAPT=True).run(cut)["hub_tonne_days"] > fixed.run(cut)["hub_tonne_days"]
    assert Network(O, H, ADAPT=True, ADAPT_ML=True).run()["hub_tonne_days"] > fixed.run()["hub_tonne_days"]   # the ML term acts with no shock
