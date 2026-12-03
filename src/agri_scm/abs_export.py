"""Run the network scenarios and write the JSON the dashboard reads. Nothing here is typed in by hand."""
import json, os, datetime as dt
import numpy as np
from .network import Network

STRATS = [("No rerouting", dict(REROUTE=False)), ("Current practice", {}), ("Larger hub buffer", dict(COVER=14)),
          ("Dispatch surge", dict(THRU=2.0)), ("Buffer + surge", dict(COVER=14, THRU=2.0))]

def _m(r):
    return dict(unmet_pct=round(float(r["unmet_pct"]), 4), min_roll7=round(float(r["min_roll7"]), 4), stockout_hub_days=int(r["stockout_hub_days"]),
                recovery_days=int(r["recovery_days"]), recovered=bool(r["recovered"]), stock_lost_t=round(float(r["lost_o"].sum())))

def _ci(d, B=2000, seed=1):
    """Mean of paired differences with a 95% bootstrap interval."""
    g = np.random.default_rng(seed); bs = np.array([d[g.integers(0, len(d), len(d))].mean() for _ in range(B)])
    return [round(float(d.mean()), 5), round(float(np.quantile(bs, .025)), 5), round(float(np.quantile(bs, .975)), 5)]

def _rank(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r

def risk_vs_uniform(O, H, kw, seasons=1000, seed=2026):
    """Stage 1 -> Stage 2 test. Risk-driven: each state is hit with its own model probability and severity.
    Uniform: every state gets the same probability (the mean) and a severity chosen so that the expected tonnage lost is
    identical. Both arms use the same random numbers, so any difference comes from WHERE the losses fall, not how large."""
    n = Network(O, H, **kw); names = [o["state"] for o in O]; hubs = [h["hub"] for h in H]
    p = np.array([o["p_disrupt"] for o in O], float); sev = np.array([o["sev"] for o in O], float); vol = n.est_t
    pu = float(p.mean()); su = float((p * sev * vol).sum() / (pu * vol.sum()))
    el_r, el_u = p * sev * vol, pu * su * vol
    U = np.random.default_rng(seed).random((seasons, len(O)))
    def mc(net, pv, sv, **x):
        m, hf = [], []
        for u in U:
            hit = np.where(u < pv)[0]
            r = net.run([dict(i=int(i), start=0, dur=90, cut=float(sv[i]), kind="harvest") for i in hit], **x)
            m.append((r["unmet_pct"], r["stockout_hub_days"])); hf.append(1 - r["hub_fill"])
        return np.array(m, float), 100 * np.array(hf).mean(0)
    A_r, h_r = mc(n, p, sev); A_u, h_u = mc(n, np.full(len(O), pu), np.full(len(O), su))
    arm = lambda A: dict(mean_unmet_pct=round(float(A[:, 0].mean()), 5), mean_stockout_hub_days=round(float(A[:, 1].mean()), 4),
                         seasons_with_stockout=round(float((A[:, 1] > 0).mean()), 4))
    top2 = [int(j) for j in np.argsort(-h_r)[:2]]
    def cover(sel, extra): c = np.full(len(H), float(n.P["COVER"])); c[sel] += extra; return c
    top3 = [int(i) for i in np.argsort(-el_r)[:3]]
    levers = []
    for name, P, x in [("+2 days of cover at every hub", dict(COVER=cover(list(range(len(H))), 2)), {}),
                       ("+6 days of cover at the 2 most exposed hubs (" + " and ".join(hubs[j] for j in top2) + ")", dict(COVER=cover(top2, 6)), {}),
                       ("2x dispatch in the 3 highest-risk states (" + ", ".join(names[i] for i in top3) + ")", {}, dict(thru_o=dict(i=top3, mult=2.0, start=0, dur=120)))]:
        A, _ = mc(Network(O, H, **kw, **P), p, sev, **x)
        levers.append(dict(lever=name, mean_unmet_pct=round(float(A[:, 0].mean()), 5), mean_stockout_hub_days=round(float(A[:, 1].mean()), 4),
                           unmet_cut_pct=round(100 * (1 - A[:, 0].mean() / A_r[:, 0].mean()), 1) if A_r[:, 0].mean() > 0 else None,
                           diff_unmet_ci=_ci(A[:, 0] - A_r[:, 0])))
    share = sorted([dict(state=names[i], risk_pct=round(100 * el_r[i] / el_r.sum(), 1), uniform_pct=round(100 * el_u[i] / el_u.sum(), 1)) for i in range(len(O))],
                   key=lambda x: -abs(x["risk_pct"] - x["uniform_pct"]))
    rr, ru = _rank(el_r), _rank(el_u)
    return dict(seasons=seasons, uniform_p=round(pu, 4), uniform_sev=round(su, 4),
                note="Same random numbers and the same expected tonnage lost in both arms; only where the losses fall differs.",
                spearman_expected_loss=round(float(np.corrcoef(rr, ru)[0, 1]), 3), loss_share=share,
                risk=arm(A_r), uniform=arm(A_u), diff_unmet_ci=_ci(A_r[:, 0] - A_u[:, 0]), diff_stockout_ci=_ci(A_r[:, 1] - A_u[:, 1]),
                hub_unmet=[dict(hub=hubs[j], risk_pct=round(float(h_r[j]), 4), uniform_pct=round(float(h_u[j]), 4)) for j in range(len(H))],
                top_hubs_risk=[hubs[j] for j in top2], top_hubs_uniform=[hubs[j] for j in np.argsort(-h_u)[:2]], levers=levers)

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
    out["risk_vs_uniform"] = risk_vs_uniform(O, H, kw, mc_seasons)
    return out
