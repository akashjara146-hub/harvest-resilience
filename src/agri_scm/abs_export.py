"""Run the network scenarios and write the JSON the dashboard reads. Nothing here is typed in by hand."""
import json, os, datetime as dt
import numpy as np
from .network import Network

STRATS = [("No rerouting", dict(REROUTE=False)), ("Current practice", {}), ("Larger hub buffer", dict(COVER=14)),
          ("Dispatch surge", dict(THRU=2.0)), ("Buffer + surge", dict(COVER=14, THRU=2.0))]

def _m(r):
    return dict(unmet_pct=round(float(r["unmet_pct"]), 4), min_roll7=round(float(r["min_roll7"]), 4), stockout_hub_days=int(r["stockout_hub_days"]),
                recovery_days=int(r["recovery_days"]), recovered=bool(r["recovered"]), stock_lost_t=round(float(r["lost_o"].sum())))

def build(net_inputs, live=None, mc_seasons=1000):
    O, H = net_inputs["origins"], net_inputs["hubs"]; idx = {o["state"]: i for i, o in enumerate(O)}
    kw = {}
    if live and live.get("missing_pairs") == 0:
        kw = dict(DIST=live["km"], LAG=live["lag_days"])
    out = dict(generated_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), routes="live road routes" if kw else "great-circle x 1.3 (assumption)",
               assumptions=dict(hub_cover_days=7, demand_share_of_supply=0.95, dispatch_limit_x_peak=1.25, equal_hub_demand=True, note="Illustrative and not validated: no real node-to-node flow data."))
    n = Network(O, H, **kw); PH = [s for s in ("Punjab", "Haryana") if s in idx]
    def harvest(states, cut): return [dict(i=idx[s], start=0, dur=90, cut=cut, kind="harvest") for s in states]
    def transport(states, d=30): return [dict(i=idx[s], start=40, dur=d, cut=1.0, kind="transport") for s in states]
    def storage(states, cut=.6, d=30): return [dict(i=idx[s], start=60, dur=d, cut=cut, kind="storage") for s in states]
    scen = {"No disruption": [], "Punjab harvest -35%": harvest(["Punjab"], .35), "Punjab + Haryana harvest -35%": harvest(PH, .35),
            "Punjab roads shut 30 days": transport(["Punjab"]), "Punjab + Haryana roads shut 30 days": transport(PH),
            "Punjab + Haryana warehouse failure": storage(PH)}
    out["scenarios"] = [dict(scenario=k, **_m(n.run(v))) for k, v in scen.items() if all(c["i"] is not None for c in v)]
    out["montecarlo"] = n.monte_carlo(mc_seasons)
    crit = []
    for s, i in idx.items():
        r = n.run(harvest([s], .5)); o = O[i]
        crit.append(dict(state=s, est_lmt=o["est_lmt"], unmet_pct_harvest_minus50=round(float(r["unmet_pct"]), 4), p_disrupt=o["p_disrupt"], expected_loss_index=round(float(r["unmet_pct"]) * o["p_disrupt"], 5)))
    out["criticality"] = sorted(crit, key=lambda x: -x["unmet_pct_harvest_minus50"])
    mit = {}
    out["assumptions"]["warehouse_failure"] = "day 60: 60% of the state's stored paddy is lost and dispatch runs at 40% for 30 days"
    for name, cuts in {"Punjab + Haryana roads shut 30 days": transport(PH), "Punjab + Haryana harvest -35%": harvest(PH, .35),
                       "Punjab + Haryana warehouse failure": storage(PH), "Chhattisgarh harvest -50%": harvest(["Chhattisgarh"], .5)}.items():
        rows = []
        for sn, p in STRATS:
            nn = Network(O, H, **kw, **p); r = nn.run(cuts); base = nn.run()
            ia = [idx[s] for s in PH] if "Punjab" in name else [idx["Chhattisgarh"]]
            off = float(r["shipped_o"][ia].sum() / r["proc_o"][ia].sum()); offb = float(base["shipped_o"][ia].sum() / base["proc_o"][ia].sum())
            rows.append(dict(strategy=sn, **_m(r), farmer_offtake=round(off, 4), farmer_offtake_normal=round(offb, 4)))
        mit[name] = rows
    out["mitigation"] = mit
    cp, bs = Network(O, H, **kw), Network(O, H, **kw, COVER=14, THRU=2.0); farm = []
    for s, i in idx.items():
        o = O[i]; vol = o["est_lmt"] * 1e5 * 0.67; hit = harvest([s], o["sev"])
        farm.append(dict(state=s, p_disrupt=o["p_disrupt"], sev=o["sev"], volume_t=round(vol), expected_farm_loss_t=round(o["p_disrupt"] * o["sev"] * vol),
                         hub_unmet_now_pct=round(float(cp.run(hit)["unmet_pct"]), 4), hub_unmet_buffer_surge_pct=round(float(bs.run(hit)["unmet_pct"]), 4)))
    out["ml_to_farmer"] = sorted(farm, key=lambda x: -x["expected_farm_loss_t"])
    return out
