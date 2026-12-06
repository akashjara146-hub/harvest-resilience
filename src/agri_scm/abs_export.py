"""Run the network scenarios and write the JSON the dashboard reads. Nothing here is typed in by hand."""
import json, os, datetime as dt
import numpy as np
from .network import Network

EXPERIMENTS = ("risk_vs_uniform", "risk_aware", "mitigation_analysis", "sensitivity")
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
        A, _ = mc(Network(O, H, **{**kw, **P}), p, sev, **x)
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

def risk_aware(O, H, kw, seasons=1000, seed=2026, extra_hub_days=None):
    """Do agents that ACT on the ML output do better than fixed-rule agents? Same seasons (shocks drawn from the ML
    probabilities and severities) for every arm. Hub arms get the same total extra stock, so only its placement differs.
    Buyers: standing orders weighted by exp(-a x risk / mean risk), risk = p_disrupt x severity from the ML step."""
    base = Network(O, H, **kw); names = [o["state"] for o in O]; hubs = [h["hub"] for h in H]
    p = np.array([o["p_disrupt"] for o in O], float); sev = np.array([o["sev"] for o in O], float)
    extra = 2.0 * len(H) if extra_hub_days is None else float(extra_hub_days)
    U = np.random.default_rng(seed).random((seasons, len(O))); top3 = [int(i) for i in np.argsort(-base.risk)[:3]]
    def mc(net, n=None):
        m = []
        for u in U[:n]:
            hit = np.where(u < p)[0]; r = net.run([dict(i=int(i), start=0, dur=90, cut=float(sev[i]), kind="harvest") for i in hit])
            m.append((r["unmet_pct"], r["stockout_hub_days"], r["haul_km"], r["shipped_o"].sum() / r["proc_o"].sum(), r["shipped_o"][top3].sum() / r["proc_o"][top3].sum()))
        return np.array(m, float)
    rc = base.risk_cover(extra)
    arms = [("fixed", "Fixed rules (today)", base),
            ("even", f"+{extra / len(H):g} days of cover at every hub", Network(O, H, **kw, COVER=float(base.P["COVER"]) + extra / len(H))),
            ("ml_hubs", "ML-aware hubs: the same extra stock, shared by exposure", Network(O, H, **kw, COVER=rc))]
    for a in (0.5, 1.0, 2.0):
        arms.append((f"ml_buyers_{a:g}", f"ML-aware buyers (risk aversion {a:g})", Network(O, H, **kw, SOURCING="risk", RISK_AVERSION=a)))
    nb = Network(O, H, **kw, SOURCING="risk", RISK_AVERSION=1.0)
    arms.append(("ml_both", "ML-aware hubs and buyers (aversion 1)", Network(O, H, **kw, SOURCING="risk", RISK_AVERSION=1.0, COVER=nb.risk_cover(extra))))
    res = {k: mc(n) for k, _, n in arms}; F, E = res["fixed"], res["even"]
    rows = []
    for k, label, n in arms:
        A = res[k]; normal = n.run()
        rows.append(dict(key=k, label=label, mean_unmet_pct=round(float(A[:, 0].mean()), 5), mean_stockout_hub_days=round(float(A[:, 1].mean()), 4),
                         seasons_with_stockout=round(float((A[:, 1] > 0).mean()), 4), haul_km=round(float(A[:, 2].mean()), 1),
                         farmer_offtake=round(float(A[:, 3].mean()), 4), offtake_top_risk_states=round(float(A[:, 4].mean()), 4),
                         normal_season_unmet_pct=round(float(normal["unmet_pct"]), 5),
                         vs_fixed_unmet_ci=None if k == "fixed" else _ci(A[:, 0] - F[:, 0]),
                         vs_even_unmet_ci=None if k in ("fixed", "even") else _ci(A[:, 0] - E[:, 0])))
    # mechanism: is the buyers' harm caused by the dispatch limit of the states they shift towards?
    nm = min(seasons, 1000); free = dict(THRU=10.0)
    f0, b0 = mc(Network(O, H, **{**kw, **free}), nm), mc(Network(O, H, **kw, **free, SOURCING="risk", RISK_AVERSION=1.0), nm)
    mech = dict(seasons=nm, dispatch_limit_x_peak=10.0, fixed_unmet_pct=round(float(f0[:, 0].mean()), 5), ml_buyers_unmet_pct=round(float(b0[:, 0].mean()), 5),
                diff_unmet_ci=_ci(b0[:, 0] - f0[:, 0]))
    return dict(seasons=seasons, extra_hub_days=extra, top_risk_states=[names[i] for i in top3],
                note="Shocks drawn from the ML probabilities and severities; the same random draws for every arm.",
                hubs=[dict(hub=hubs[j], exposure=round(float(base.exposure()[j]), 4), ml_cover_days=round(float(rc[j]), 2)) for j in range(len(H))],
                arms=rows, mechanism=mech)

# --- Risk mitigation experiment ---------------------------------------------------------------------------------------
ARMS = [("none", "No mitigation", dict(REROUTE=False)),
        ("sourcing", "Alternative regional sourcing", dict(REROUTE=True)),
        ("route", "Route diversification", dict(REROUTE=False, ALT_ROUTE=True)),
        ("transfer", "Warehouse stock transfer", dict(REROUTE=False, WH_TRANSFER=True)),
        ("rebalance", "Hub inventory rebalancing", dict(REROUTE=False, HUB_REBALANCE=True)),
        ("farmer", "Farmers use other collection centres", dict(REROUTE=False, FARMER_ALT=True)),
        ("all", "All five together", dict(REROUTE=True, ALT_ROUTE=True, WH_TRANSFER=True, HUB_REBALANCE=True, FARMER_ALT=True))]
AGENTS = {"sourcing": "Hubs (distributors) fill unmet orders from any state with spare stock",
          "route": "Distributors ship over a longer route when a state's roads or a corridor are cut",
          "transfer": "Warned warehouses move half their stock to nearby working warehouses before failing",
          "rebalance": "Hubs with more cover than average send stock to hubs below average",
          "farmer": "Farmers sell part of their harvest to working collection centres next door while their roads are cut",
          "all": "Every response above at once"}
MIT_SCEN = [("drought", "Drought", "Harvest falls by the state's typical shortfall (ML severity) for the whole season"),
            ("flood", "Flood", "Half the typical shortfall, plus the state's roads shut for 10-30 days mid-season"),
            ("transport", "Transport disruption", "The state's roads shut for 15-40 days"),
            ("warehouse", "Warehouse failure", "40-80% of the state's stored paddy is lost and dispatch drops to the same share for 30 days"),
            ("demand", "Demand surge", "Each hub has a 30% chance of 30-80% more demand for 30 days (not from the ML model)")]
KPIS = [("fill_rate", "Fill rate, %", 1), ("unmet_t", "Unmet demand, t", -1), ("stockout_hub_days", "Stockout hub-days", -1),
        ("recovery_days", "Recovery time, days", -1), ("stock_lost_t", "Stock lost, t", -1)]

def _seasons(kind, O, H, n, seed):
    """Disruption events for n seasons. A state is hit with its ML probability (p_disrupt); harvest losses use its ML
    severity (sev). The ML model predicts yield shortfalls, so using p_disrupt for roads and warehouses too is an
    assumption: it ranks states by how often things go wrong there, it is not a transport or storage forecast."""
    g = np.random.default_rng(seed); p = np.array([o["p_disrupt"] for o in O]); sev = np.array([o["sev"] for o in O]); out = []
    for _ in range(n):
        u = g.random(len(O)); hit = np.where(u < p)[0]; cuts, dem = [], []
        a = g.integers(0, 10 ** 6, size=(len(O), 3)); b = g.random((max(len(O), len(H)), 2))     # same draws for every kind
        for i in hit:
            i = int(i)
            if kind == "drought": cuts.append(dict(i=i, start=0, dur=90, cut=float(sev[i]), kind="harvest"))
            elif kind == "flood":
                cuts += [dict(i=i, start=0, dur=90, cut=float(sev[i]) / 2, kind="harvest"),
                         dict(i=i, start=30 + int(a[i, 0] % 31), dur=10 + int(a[i, 1] % 21), cut=1.0, kind="transport")]
            elif kind == "transport": cuts.append(dict(i=i, start=20 + int(a[i, 0] % 61), dur=15 + int(a[i, 1] % 26), cut=1.0, kind="transport"))
            elif kind == "warehouse": cuts.append(dict(i=i, start=50 + int(a[i, 0] % 41), dur=30, cut=round(0.4 + 0.4 * float(b[i, 0]), 3), kind="storage"))
        if kind == "demand":
            for j in range(len(H)):
                if b[j, 1] < 0.3: dem.append(dict(j=j, start=20 + int(a[j % len(O), 2] % 61), dur=30, mult=round(1.3 + 0.5 * float(b[j, 0]), 3)))
        out.append((cuts, dem))
    return out

def _holm(ps):
    """Holm-Bonferroni adjusted p-values (controls the chance of any false positive across all tests)."""
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, k in enumerate(o): run = max(run, min(1.0, (len(ps) - r) * ps[k])); adj[k] = run
    return adj

def mitigation_analysis(O, H, kw, seasons=500, seed=2026):
    """Every scenario x every mitigation arm on the SAME simulated seasons (common random numbers), so each arm is
    compared with no mitigation season by season. Per KPI: mean, improvement % vs no mitigation, 95% bootstrap interval
    of the paired difference, Wilcoxon signed-rank test (Holm-adjusted over all tests), rank-biserial effect size, and
    how many seasons got better or worse."""
    from scipy.stats import rankdata, wilcoxon
    levels = np.quantile([o["p_disrupt"] for o in O], [1 / 3, 2 / 3])
    risk = [dict(state=o["state"], p_disrupt=o["p_disrupt"], sev=o["sev"],
                 level="High" if o["p_disrupt"] > levels[1] else "Medium" if o["p_disrupt"] > levels[0] else "Low") for o in O]
    nets = {k: Network(O, H, **{**kw, **P}) for k, _, P in ARMS}; out = []; tests = []
    for si, (sk, sl, sd) in enumerate(MIT_SCEN):
        specs = _seasons(sk, O, H, seasons, seed + si)
        R = {}
        for ak, _, _ in ARMS:
            rows = []
            for cuts, dem in specs:
                r = nets[ak].run(cuts, dem=dem)
                rows.append([100 - r["unmet_pct"], r["unmet_t"], r["stockout_hub_days"], r["recovery_days"], float(r["lost_o"].sum()),
                             r["alt_route_t"] + r["transferred_t"] + r["rebalanced_t"] + r["diverted_t"]])
            R[ak] = np.array(rows, float)
        base = R["none"]; arms = []
        for ak, al, _ in ARMS:
            X = R[ak]; k_out = []
            for q, (kk, kl, sign) in enumerate(KPIS):
                d = X[:, q] - base[:, q]; b0 = base[:, q].mean(); good = sign * d > 1e-9; bad = sign * d < -1e-9
                imp = None if abs(b0) < 1e-9 else round(100 * sign * d.mean() / abs(b0), 2)   # (without - with) / without; fill rate reversed
                p = 1.0
                if ak != "none" and np.any(np.abs(d) > 1e-9):
                    try: p = float(wilcoxon(d[np.abs(d) > 1e-9]).pvalue)
                    except ValueError: p = 1.0
                nz = d[np.abs(d) > 1e-9]
                if len(nz):
                    rk = rankdata(np.abs(nz)); rb = float((rk[nz * sign > 0].sum() - rk[nz * sign < 0].sum()) / rk.sum())
                else: rb = 0.0
                row = dict(kpi=kk, mean=round(float(X[:, q].mean()), 4), improvement_pct=imp, diff_ci=_ci(d), p=p, effect_r=round(rb, 3),
                           seasons_better=int(good.sum()), seasons_worse=int(bad.sum()))
                if ak != "none": tests.append(row)
                k_out.append(row)
            arms.append(dict(arm=ak, label=al, moved_t=round(float(X[:, 5].mean())), kpis=k_out))
        out.append(dict(scenario=sk, label=sl, description=sd, seasons_with_shortfall=int((base[:, 1] > 1e-6).sum()), arms=arms))
    for row, a in zip(tests, _holm([t["p"] for t in tests])):
        row["p_holm"] = float(f"{a:.3g}"); row["p"] = float(f"{row['p']:.3g}")
    best = []
    for sc in out:      # best single arm by mean unmet demand; "all" is reported but not counted as a single strategy
        singles = [a for a in sc["arms"] if a["arm"] not in ("none", "all")]
        b = min(singles, key=lambda a: a["kpis"][1]["mean"]); best.append(dict(scenario=sc["scenario"], arm=b["arm"], label=b["label"]))
    return dict(seasons=seasons, seed=seed, arms=[dict(arm=k, label=l) for k, l, _ in ARMS], agents=AGENTS, kpis=[dict(kpi=k, label=l, higher_is_better=s > 0) for k, l, s in KPIS],
                risk_levels=dict(thresholds=[round(float(x), 4) for x in levels], states=risk), scenarios=out, best_single=best,
                n_tests=len(tests), method="Common random numbers; Wilcoxon signed-rank on paired season differences (seasons with no difference left out); Holm adjustment over all arm x scenario x KPI tests; rank-biserial effect size (+ = mitigation better).",
                assumptions=dict(detour_x=nets["route"].P["DETOUR"], alt_route_capacity=nets["route"].P["ALT_CAP"], transfer_share=nets["transfer"].P["TRANSFER_SHARE"],
                                 transfer_warning_days=nets["transfer"].P["TRANSFER_LEAD"], rebalance_gap=nets["rebalance"].P["REB_GAP"], farmer_share=nets["farmer"].P["FARM_SHARE"]))

# --- Sensitivity of the mitigation results to the assumed parameters ------------------------------------------------
# One parameter at a time, the others at their defaults. "arms" = the arms the parameter can change ("*" = every arm,
# because it changes the network all arms share); "scen" = the scenarios where those arms can act at all (elsewhere the
# arm does nothing whatever the value, which the main experiment shows as 0 seasons better or worse).
SENS = [("THRU", "Dispatch capacity, x peak harvest day", [1.0, 1.25, 1.5], "*", None),
        ("COVER", "Hub stock target, days of demand", [4, 7, 14], "*", None),
        ("ALT_CAP", "Alternative route capacity, share of lost capacity", [0.3, 0.5, 0.7], ["route"], ["flood", "transport"]),
        ("DETOUR", "Alternative route length, x normal", [1.2, 1.5, 2.0], ["route"], ["flood", "transport"]),
        ("TRANSFER_SHARE", "Warehouse transfer, share of stock moved", [0.25, 0.5, 0.75], ["transfer"], ["warehouse"]),
        ("FARM_SHARE", "Farmers' share sold next door", [0.2, 0.3, 0.5], ["farmer"], ["flood", "transport"])]

NO_SHORTFALL_T = 1000      # mean unmet demand below this (t per season, under 0.01% of demand): nothing for an arm to fix
ACTS = {"route": ("flood", "transport"), "transfer": ("warehouse",), "farmer": ("flood", "transport")}   # where the arm can act at all

def sensitivity(O, H, kw, seasons=200, seed=2026):
    """Do the mitigation conclusions survive other plausible parameter values? For every value: each affected arm vs
    no mitigation on the same seasons as mitigation_analysis (same seeds, common random numbers), unmet demand only.
    Reports improvement % with a 95% bootstrap interval of the paired difference, and per scenario the best single
    arm, so a change of winner or a change of sign is visible."""
    from .network import DEFAULTS
    singles = [(k, l, P) for k, l, P in ARMS if k not in ("none", "all")]
    specs = {sk: _seasons(sk, O, H, seasons, seed + si) for si, (sk, _, _) in enumerate(MIT_SCEN)}
    cache = {}
    def unmet(arm_P, extra, sk):
        key = (tuple(sorted(arm_P.items())), tuple(sorted(extra.items())), sk)
        if key not in cache:
            n = Network(O, H, **kw, **arm_P, **extra); cache[key] = np.array([n.run(c, dem=d)["unmet_t"] for c, d in specs[sk]], float)
        return cache[key]
    noneP = dict(ARMS[0][2]); rows, best, summary = [], [], []
    for pk, pl, vals, arms, scen in SENS:
        default = DEFAULTS[pk]; flips = []; winners_changed = []
        use = singles if arms == "*" else [a for a in singles if a[0] in arms]
        for v in vals:
            extra = {pk: v}
            for sk, sl, _ in MIT_SCEN:
                if scen is not None and sk not in scen: continue
                base = unmet(noneP, extra if arms == "*" else {}, sk); b0 = base.mean(); res = {}   # a one-arm parameter leaves "none" unchanged
                for ak, al, aP in use:
                    if sk not in ACTS.get(ak, (sk,)): continue
                    d = base - unmet(aP, extra, sk)                      # + = less unmet demand with the arm
                    imp = None if b0 < 1e-9 else round(100 * d.mean() / b0, 2)
                    ci = _ci(d)
                    rows.append(dict(param=pk, value=v, default=v == default, scenario=sk, arm=ak, base_unmet_t=round(float(b0)), improvement_pct=imp,
                                     diff_ci_t=ci, significant=bool(ci[1] > 0 or ci[2] < 0)))
                    res[ak] = (imp, ci)
                if arms == "*" and b0 >= NO_SHORTFALL_T:       # no winner when there is nothing to fix
                    b = max(res, key=lambda a: res[a][0] if res[a][0] is not None else -1e9)
                    best.append(dict(param=pk, value=v, scenario=sk, arm=b, default=v == default))
        # does any arm's verdict (better / worse / no clear effect) change across the values?
        R = [r for r in rows if r["param"] == pk]
        verdict = lambda r: ("no shortfall" if r["base_unmet_t"] < NO_SHORTFALL_T else
                             "better" if r["diff_ci_t"][1] > 0 else "worse" if r["diff_ci_t"][2] < 0 else "unclear")
        for sk in {r["scenario"] for r in R}:
            for ak in {r["arm"] for r in R if r["scenario"] == sk}:
                vs = {r["value"]: verdict(r) for r in R if r["scenario"] == sk and r["arm"] == ak}
                if len(set(vs.values())) > 1:
                    flips.append(dict(scenario=sk, arm=ak, verdicts={str(k): x for k, x in vs.items()},
                                      real=len(set(vs.values()) - {"no shortfall"}) > 1))
        if arms == "*":
            for sk, _, _ in MIT_SCEN:
                ws = {b["value"]: b["arm"] for b in best if b["param"] == pk and b["scenario"] == sk}
                if len(set(ws.values())) > 1: winners_changed.append(dict(scenario=sk, best={str(k): a for k, a in ws.items()}))
        summary.append(dict(param=pk, label=pl, values=vals, default=default, arms=arms, scenarios=scen or [s for s, _, _ in MIT_SCEN],
                            verdict_changes=flips, best_arm_changes=winners_changed))
    return dict(seasons=seasons, seed=seed, rows=rows, best_single=best, params=summary,
                method="One parameter at a time, others at defaults; same simulated seasons for every value and arm (common random numbers); "
                       "improvement = (unmet without - unmet with) / unmet without; 95% bootstrap interval of the paired difference in tonnes. "
                       "A verdict is better or worse when the interval excludes 0, else unclear; 'no shortfall' when mean unmet demand without mitigation is under 1,000 t. "
                       "verdict_changes lists every arm whose verdict differs across the values; real = it changes between better, worse and unclear, not only to 'no shortfall'.")

def build(net_inputs, live=None, mc_seasons=1000, experiments=True):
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
            nn = Network(O, H, **{**kw, **p}); r = nn.run(cuts); base = nn.run()
            ia = [idx[s] for s in PH] if "Punjab" in name else [idx["Chhattisgarh"]]
            off = float(r["shipped_o"][ia].sum() / r["proc_o"][ia].sum()); offb = float(base["shipped_o"][ia].sum() / base["proc_o"][ia].sum())
            rows.append(dict(strategy=sn, **_m(r), farmer_offtake=round(off, 4), farmer_offtake_normal=round(offb, 4)))
        mit[name] = rows
    out["mitigation"] = mit
    cp, bs = Network(O, H, **kw), Network(O, H, **kw, COVER=14, THRU=2.0); farm = []
    for s, i in idx.items():
        o = O[i]; vol = o["est_lmt"] * 1e5 * n.P["K"]; hit = harvest([s], o["sev"])
        farm.append(dict(state=s, p_disrupt=o["p_disrupt"], sev=o["sev"], volume_t=round(vol), expected_farm_loss_t=round(o["p_disrupt"] * o["sev"] * vol),
                         hub_unmet_now_pct=round(float(cp.run(hit)["unmet_pct"]), 4), hub_unmet_buffer_surge_pct=round(float(bs.run(hit)["unmet_pct"]), 4)))
    out["ml_to_farmer"] = sorted(farm, key=lambda x: -x["expected_farm_loss_t"])
    if experiments:   # slow; the 6-hourly live refresh keeps the weekly results instead
        out["risk_vs_uniform"] = risk_vs_uniform(O, H, kw, mc_seasons)
        out["risk_aware"] = risk_aware(O, H, kw, mc_seasons)
        out["mitigation_analysis"] = mitigation_analysis(O, H, kw, min(mc_seasons, 600))
        out["sensitivity"] = sensitivity(O, H, kw, min(mc_seasons, 200))
    return out


# --- Wheat: the same engine, a second crop configuration ---------------------------------------------------------------
WHEAT_K = 1.0      # procured wheat is grain already (rice: K = 0.67 turns paddy into rice)
WHEAT_COVER_MARGIN = 3   # days of hub cover beyond the longest wheat haul

def build_wheat(net_inputs, mc_seasons=1000, experiments=True, live=None):
    """Wheat network: the same agents, rules, scenarios and mitigation arms as rice, with wheat origins (RMS procurement
    states), the wheat ML probability and severity, K = 1. Road distances are OSRM driving routes (fetch: routes_wheat) when every pair is present, else great-circle x 1.3 (the rice routes cover the
    rice states only). The arrival curve keeps the 90-day shape of the rice engine, read as the rabi marketing season
    (April to June); hub demand is again equal across hubs."""
    O, H = net_inputs["origins"], net_inputs["hubs"]; idx = {o["state"]: i for i, o in enumerate(O)}
    road = dict(DIST=live["km"], LAG=live["lag_days"]) if live and live.get("missing_pairs") == 0 and live.get("origins") == [o["state"] for o in O] else {}
    # hub cover: wheat comes from 5 northern and central states, so the southern hubs are up to a week away. The rice
    # cover (7 days) would leave them empty before the first delivery in every season, even with no disruption, so
    # wheat hubs hold the longest haul plus WHEAT_COVER_MARGIN days (central-pool stock is held all year).
    lag = Network(O, H, K=WHEAT_K, **road).lag; cover = max(7, int(lag.max()) + WHEAT_COVER_MARGIN)
    kw = dict(K=WHEAT_K, COVER=cover, **road)
    n = Network(O, H, **kw)
    out = dict(generated_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), crop="Wheat", routes="live road routes" if road else "great-circle x 1.3 (assumption)",
               note=net_inputs.get("note"), origins=[dict(state=o["state"], est_lmt=o["est_lmt"], p_disrupt=o["p_disrupt"], sev=o["sev"]) for o in O],
               assumptions=dict(hub_cover_days=cover, longest_haul_days=int(lag.max()), demand_share_of_supply=0.95, dispatch_limit_x_peak=1.25, equal_hub_demand=True, K=WHEAT_K,
                                arrival="90-day curve of the rice engine, read as the rabi season (April-June)",
                                note="Illustrative and not validated: no real node-to-node flow data."))
    out["montecarlo"] = n.monte_carlo(mc_seasons)
    crit, farm = [], []
    for s, i in idx.items():
        o = O[i]; r = n.run([dict(i=i, start=0, dur=90, cut=.5, kind="harvest")])
        crit.append(dict(state=s, est_lmt=o["est_lmt"], unmet_pct_harvest_minus50=round(float(r["unmet_pct"]), 4), p_disrupt=o["p_disrupt"]))
        vol = o["est_lmt"] * 1e5 * WHEAT_K
        farm.append(dict(state=s, p_disrupt=o["p_disrupt"], sev=o["sev"], volume_t=round(vol), expected_farm_loss_t=round(o["p_disrupt"] * o["sev"] * vol)))
    out["criticality"] = sorted(crit, key=lambda x: -x["unmet_pct_harvest_minus50"])
    out["ml_to_farmer"] = sorted(farm, key=lambda x: -x["expected_farm_loss_t"])
    if experiments:
        out["risk_vs_uniform"] = risk_vs_uniform(O, H, kw, mc_seasons)
        out["mitigation_analysis"] = mitigation_analysis(O, H, kw, min(mc_seasons, 600))
    return out
