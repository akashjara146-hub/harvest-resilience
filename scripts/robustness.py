"""Robustness checks of the integrated ML -> simulation result, run on demand only (not in the 6-hourly or weekly workflows).

Uses the frozen model's risk inputs (site/data/static/network_inputs*.json) and the unchanged engine. Writes
site/data/model/robustness.json only; abs_results.json is not touched.

  a. Historical-rate arm: each state's ML probability (p_disrupt) is replaced by its observed disruption rate over all
     labelled UPAg records of the same crop (2016-2024). Severity is unchanged. Does the ranking of responses change?
  b. Monte Carlo convergence: mean unmet demand, and the paired gap between no mitigation and the best response per
     scenario, at 500, 1000, 2000 and 4000 seasons, with 95% bootstrap intervals. The draws for n seasons are the first
     n of the 4000 (one random stream), as in Network.monte_carlo and mitigation_analysis.
  c. Disruption level: probability and severity scaled down and up. The levels are ILLUSTRATIVE ASSUMPTIONS, not
     measured frequencies. Does the ranking of responses hold?

Results are reported with intervals and effect sizes only; a better simulated outcome under one risk input is not
evidence that the input is more accurate.

    python scripts/robustness.py [--seasons 600] [--mc 4000]
"""
import argparse, copy, datetime as dt, glob, json, os, sys, time
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from agri_scm import abs_export as ax, ml
from agri_scm.network import Network

J = lambda *p: os.path.join(ROOT, "site", "data", *p)
LEVELS = [("low", "Low (illustrative): probability x 0.5, severity x 0.75", 0.5, 0.75),
          ("medium", "Medium: the model's probability and severity as they are", 1.0, 1.0),
          ("high", "High (illustrative): probability x 2 (at most 0.9), severity x 1.25 (at most 0.6)", 2.0, 1.25)]
STEPS = [500, 1000, 2000, 4000]

def ci(x, B=2000, seed=1):
    x = np.asarray(x, float); g = np.random.default_rng(seed); m = g.choice(x, (B, len(x))).mean(1)
    return [round(float(x.mean()), 4), round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)]

def setups():
    """(crop, origins, hubs, engine kwargs) exactly as abs_export.build / build_wheat set them."""
    out = []
    net = json.load(open(J("static", "network_inputs.json"))); live = J("derived", "network_live.json")
    live = json.load(open(live)) if os.path.exists(live) else None
    kw = dict(DIST=live["km"], LAG=live["lag_days"]) if live and live.get("missing_pairs") == 0 else {}
    out.append(("Rice", net["origins"], net["hubs"], kw))
    wf, wl = J("static", "network_inputs_wheat.json"), J("derived", "network_live_wheat.json")
    if os.path.exists(wf):
        w = json.load(open(wf)); O, H = w["origins"], w["hubs"]; live = json.load(open(wl)) if os.path.exists(wl) else None
        road = dict(DIST=live["km"], LAG=live["lag_days"]) if live and live.get("missing_pairs") == 0 and live.get("origins") == [o["state"] for o in O] else {}
        lag = Network(O, H, K=ax.WHEAT_K, **road).lag; cover = max(7, int(lag.max()) + ax.WHEAT_COVER_MARGIN)
        out.append(("Wheat", O, H, dict(K=ax.WHEAT_K, COVER=cover, **road)))
    return out

def historical_rates():
    cfg = json.load(open(os.path.join(ROOT, "config.json")))["india"]
    files = [f for pat in cfg["files"] for f in glob.glob(os.path.join(ROOT, pat))]
    df = ml.add_labels(ml.load_panel(files, cfg["columns"]))
    g = df.groupby(["crop", "state"])["disrupted"].agg(["mean", "size"])
    return {(c, s): (float(r["mean"]), int(r["size"])) for (c, s), r in g.iterrows()}

def ranking(ma):
    """Per scenario: single arms ranked by mean unmet demand, with improvement %, its paired CI and effect size."""
    out = {}
    for sc in ma["scenarios"]:
        rows = []
        for a in sc["arms"]:
            if a["arm"] in ("none", "all"): continue
            k = a["kpis"][1]; rows.append(dict(arm=a["arm"], mean_unmet_t=round(k["mean"]), improvement_pct=k["improvement_pct"],
                                               diff_ci_t=[round(v) for v in k["diff_ci"]], effect_r=k["effect_r"], p_holm=k.get("p_holm")))
        rows.sort(key=lambda r: r["mean_unmet_t"])
        none = [a for a in sc["arms"] if a["arm"] == "none"][0]["kpis"][1]["mean"]
        out[sc["scenario"]] = dict(no_mitigation_unmet_t=round(none), order=[r["arm"] for r in rows], arms=rows)
    return out

def compare(base, other):
    """Same best arm? Same full order? Spearman of the arm ranks, per scenario."""
    from scipy.stats import spearmanr
    res = {}
    for s in base:
        a, b = base[s]["order"], other[s]["order"]
        rho = spearmanr([a.index(x) for x in a], [b.index(x) for x in a]).statistic
        res[s] = dict(same_best=a[0] == b[0], same_order=a == b, spearman=None if np.isnan(rho) else round(float(rho), 3))
    return res

def convergence(O, H, kw, best, mc):
    n = Network(O, H, **kw); g = np.random.default_rng(2026); p = np.array([o["p_disrupt"] for o in O]); sev = np.array([o["sev"] for o in O]); u = []
    for _ in range(mc):     # identical to Network.monte_carlo, keeping every season's value
        hit = np.where(g.random(len(O)) < p)[0]
        u.append(n.run([dict(i=int(i), start=0, dur=90, cut=float(sev[i]), kind="harvest") for i in hit])["unmet_pct"])
    out = dict(mean_unmet_pct={str(k): ci(u[:k]) for k in STEPS if k <= mc}, p_over_1pct={str(k): round(float(np.mean(np.array(u[:k]) > 1)), 4) for k in STEPS if k <= mc})
    gaps = {}
    for si, (sk, _, _) in enumerate(ax.MIT_SCEN):     # same seeds as mitigation_analysis
        arm = best[sk]; P = dict(ax.ARMS_P)[arm]; specs = ax._seasons(sk, O, H, mc, 2026 + si)
        n0, n1 = Network(O, H, **{**kw, **dict(ax.ARMS_P)["none"]}), Network(O, H, **{**kw, **P})
        d = [n1.run(c, dem=dm)["unmet_t"] - n0.run(c, dem=dm)["unmet_t"] for c, dm in specs]
        gaps[sk] = dict(arm=arm, unmet_diff_t={str(k): [round(v) for v in ci(d[:k])] for k in STEPS if k <= mc})
    out["best_arm_gap"] = gaps
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seasons", type=int, default=600); ap.add_argument("--mc", type=int, default=4000)
    a = ap.parse_args(); ax.ARMS_P = [(k, P) for k, _, P in ax.ARMS]; t0 = time.time()
    hist = historical_rates(); res = dict(generated_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), seasons=a.seasons, mc_max=a.mc,
                                          note=__doc__.split("\n\n")[0], levels_note="The low and high levels are illustrative assumptions, not measured frequencies.",
                                          reporting="Intervals and effect sizes only. A better simulated outcome under one risk input does not show that input is more accurate.",
                                          crops={})
    for crop, O, H, kw in setups():
        print(f"{crop}: {len(O)} states, {len(H)} hubs ({time.time() - t0:.0f}s)", flush=True)
        R = dict(states=[])
        ml_rank = ranking(ax.mitigation_analysis(O, H, kw, a.seasons)); R["model"] = ml_rank
        # a. historical-rate arm
        Oh = copy.deepcopy(O)
        for o in Oh:
            r = hist.get((crop, o["state"]))
            R["states"].append(dict(state=o["state"], p_model=o["p_disrupt"], p_historical=None if r is None else round(r[0], 4), n_records=None if r is None else r[1], sev=o["sev"]))
            if r is not None: o["p_disrupt"] = round(r[0], 4)
        print(f"  historical arm ({time.time() - t0:.0f}s)", flush=True)
        R["historical"] = dict(ranking=ranking(ax.mitigation_analysis(Oh, H, kw, a.seasons))); R["historical"]["vs_model"] = compare(ml_rank, R["historical"]["ranking"])
        # c. disruption levels
        R["levels"] = {}
        for lk, ll, fp, fs in LEVELS:
            if lk == "medium": R["levels"][lk] = dict(label=ll, ranking=ml_rank, vs_model=compare(ml_rank, ml_rank)); continue
            Ol = copy.deepcopy(O)
            for o in Ol: o["p_disrupt"] = round(min(0.9, o["p_disrupt"] * fp), 4); o["sev"] = round(min(0.6, o["sev"] * fs), 4)
            print(f"  level {lk} ({time.time() - t0:.0f}s)", flush=True)
            rk = ranking(ax.mitigation_analysis(Ol, H, kw, a.seasons)); R["levels"][lk] = dict(label=ll, prob_x=fp, sev_x=fs, ranking=rk, vs_model=compare(ml_rank, rk))
        # b. convergence
        print(f"  convergence ({time.time() - t0:.0f}s)", flush=True)
        R["convergence"] = convergence(O, H, kw, {s: v["order"][0] for s, v in ml_rank.items()}, a.mc)
        res["crops"][crop] = R
        json.dump(res, open(J("model", "robustness.json"), "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s -> site/data/model/robustness.json")

if __name__ == "__main__":
    main()
