"""Adaptive procurement agent: post-submission experiment, run on demand only (not in the 6-hourly or weekly workflows).

Follows docs/adaptive_procurement_plan.md, fixed before this was run. Rice network, frozen risk inputs, unchanged engine
except the ADAPT rule (off by default). Writes site/data/model/adaptive_procurement.json; abs_results.json is not touched.

UPPER BOUND: there is no storage cap. The only limit on the adaptive hubs is a stock budget matched to the static arm
(the same mean extra hub tonne-days over fixed rules), so the result is the most in-season adaptation could add here.

Arms (all with the engine's default settings, as in risk_aware):
  fixed        fixed rules (7 days of cover)
  even         +2 days of cover at every hub, held all season
  ml_hubs      the same extra cover-days shared by ML exposure (existing static arm)
  adaptive     weekly cover target raised with the observed procurement shortfall
  adaptive_ml  the same, with the ML expected loss added to the shortfall signal
Seasons: 4,000 seasons with harvest shocks drawn from the ML probabilities and severities (seed 2026), and the five
disruption scenarios of the mitigation experiment (600 seasons each, seeds 2026 + k). Same random numbers for every arm.
Calibration of the adaptive arms: seed 7, 500 seasons, never the evaluation seeds.

    python scripts/adaptive_procurement.py [--seasons 4000] [--scenario-seasons 600]
"""
import argparse, datetime as dt, json, os, subprocess, sys, time
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agri_scm import abs_export as ax
from agri_scm.network import Network
from robustness import setups, J

K0, MAX0, EXTRA_DAYS, CAL_SEED, CAL_N, SEED = 2.0, 4.0, 2.0, 7, 500, 2026
LABELS = dict(fixed="Fixed rules (7 days of cover)", even="+2 days of cover at every hub, all season",
              ml_hubs="ML-aware hubs: the same extra cover-days shared by exposure",
              adaptive="Adaptive: cover raised with the observed procurement shortfall",
              adaptive_ml="Adaptive + ML: observed shortfall plus the ML expected loss")

def ml_seasons(O, n, seed):
    p = np.array([o["p_disrupt"] for o in O]); sev = np.array([o["sev"] for o in O])
    U = np.random.default_rng(seed).random((n, len(O)))
    return [([dict(i=int(i), start=0, dur=90, cut=float(sev[i]), kind="harvest") for i in np.where(u < p)[0]], []) for u in U]

def run(net, specs):
    """unmet %, unmet t, stockout hub-days, recovery days, hub tonne-days, haul km per season."""
    out = []
    for cuts, dem in specs:
        r = net.run(cuts, dem=dem)
        out.append([r["unmet_pct"], r["unmet_t"], r["stockout_hub_days"], r["recovery_days"], r["hub_tonne_days"], r["haul_km"]])
    return np.array(out, float)

def calibrate(O, H, kw, specs, budget, ml):
    """Scale c so that ADAPT_K = K0 c and ADAPT_MAX = MAX0 c give the same mean extra hub tonne-days as the static arm."""
    base = run(Network(O, H, **kw), specs)[:, 4].mean()
    extra = lambda c: run(Network(O, H, **kw, ADAPT=True, ADAPT_ML=ml, ADAPT_K=K0 * c, ADAPT_MAX=MAX0 * c), specs)[:, 4].mean() - base
    lo, hi = 0.0, 1.0
    while extra(hi) < budget and hi < 1e4: lo, hi = hi, hi * 2
    for _ in range(25):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if extra(mid) < budget else (lo, mid)
    c = (lo + hi) / 2
    return dict(scale=round(c, 4), adapt_k=round(K0 * c, 4), adapt_max_days=round(MAX0 * c, 4), extra_tonne_days=round(float(extra(c))), target_extra_tonne_days=round(float(budget)))

def compare(R, specs_name):
    from scipy.stats import wilcoxon
    F, E = R["fixed"], R["even"]; rows, tests = [], []
    for k in LABELS:
        X = R[k]; row = dict(arm=k, label=LABELS[k], mean_unmet_pct=round(float(X[:, 0].mean()), 5), mean_unmet_t=round(float(X[:, 1].mean())),
                             mean_stockout_hub_days=round(float(X[:, 2].mean()), 4), mean_recovery_days=round(float(X[:, 3].mean()), 3),
                             extra_hub_tonne_days=round(float((X[:, 4] - F[:, 4]).mean())), haul_km=round(float(X[:, 5].mean()), 1))
        for ref, Y in (("fixed", F), ("even", E)):
            if k == ref or (ref == "even" and k == "fixed"): continue
            d = X[:, 0] - Y[:, 0]; nz = d[np.abs(d) > 1e-12]
            try: p = float(wilcoxon(nz).pvalue) if len(nz) else 1.0
            except ValueError: p = 1.0
            t = dict(scenario=specs_name, arm=k, vs=ref, diff_unmet_pct_ci=ax._ci(d), p=p, seasons_better=int((d < -1e-12).sum()), seasons_worse=int((d > 1e-12).sum()))
            row["vs_" + ref] = t; tests.append(t)
        rows.append(row)
    return rows, tests

def main(seasons, scen_seasons):
    t0 = time.time()
    crop, O, H, kw = setups()[0]; assert crop == "Rice"
    fixed = Network(O, H, **kw); cover = float(fixed.P["COVER"])
    nets = dict(fixed=fixed, even=Network(O, H, **kw, COVER=cover + EXTRA_DAYS),
                ml_hubs=Network(O, H, **kw, COVER=fixed.risk_cover(EXTRA_DAYS * len(H))))
    cal_specs = ml_seasons(O, CAL_N, CAL_SEED)
    cal_f, cal_e = run(fixed, cal_specs), run(nets["even"], cal_specs)
    budget = float((cal_e[:, 4] - cal_f[:, 4]).mean())
    cal = {k: calibrate(O, H, kw, cal_specs, budget, ml) for k, ml in (("adaptive", False), ("adaptive_ml", True))}
    for k, ml in (("adaptive", False), ("adaptive_ml", True)):
        nets[k] = Network(O, H, **kw, ADAPT=True, ADAPT_ML=ml, ADAPT_K=cal[k]["adapt_k"], ADAPT_MAX=cal[k]["adapt_max_days"])
    print("calibrated", cal, f"{time.time() - t0:.0f}s")
    blocks, tests = [], []
    specs = [("ml", "Harvest shocks from the ML probabilities and severities", ml_seasons(O, seasons, SEED))]
    specs += [(sk, sl, ax._seasons(sk, O, H, scen_seasons, SEED + si)) for si, (sk, sl, _) in enumerate(ax.MIT_SCEN)]
    for sk, sl, sp in specs:
        R = {k: run(nets[k], sp) for k in LABELS}
        rows, ts = compare(R, sk); tests += ts
        blocks.append(dict(scenario=sk, label=sl, seasons=len(sp), seasons_with_shortfall=int((R["fixed"][:, 1] > 1e-6).sum()), arms=rows))
        print(sk, [(r["arm"], r["mean_unmet_pct"]) for r in rows], f"{time.time() - t0:.0f}s")
    for t, a in zip(tests, ax._holm([t["p"] for t in tests])):
        t["p_holm"] = float(f"{a:.3g}"); t["p"] = float(f"{t['p']:.3g}")
    verdict = {}
    for b in blocks:
        for r in b["arms"]:
            if r["arm"].startswith("adaptive"):
                v = r["vs_even"]; lo, hi = v["diff_unmet_pct_ci"][1:]
                verdict.setdefault(r["arm"], {})[b["scenario"]] = ("better than static even" if hi < 0 and v["p_holm"] < 0.05 else
                                                                    "worse than static even" if lo > 0 and v["p_holm"] < 0.05 else "no clear difference")
    out = dict(generated_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               code_commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
               note=__doc__.split("\n\n")[0], upper_bound=__doc__.split("\n\n")[1].strip(), plan="docs/adaptive_procurement_plan.md",
               crop="Rice", base_cover_days=cover, extra_days_static=EXTRA_DAYS, seeds=dict(evaluation=SEED, calibration=CAL_SEED, calibration_seasons=CAL_N),
               calibration=cal, decision_rule="Better only if the paired 95% interval against static even excludes zero in its favour and the Holm-adjusted Wilcoxon p is below 0.05.",
               verdict=verdict, scenarios=blocks, n_tests=len(tests), runtime_s=round(time.time() - t0))
    json.dump(out, open(J("model", "adaptive_procurement.json"), "w"), indent=1)
    print("verdict", json.dumps(verdict, indent=1)); print("wrote site/data/model/adaptive_procurement.json")

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--seasons", type=int, default=4000); a.add_argument("--scenario-seasons", type=int, default=600)
    x = a.parse_args(); main(x.seasons, x.scenario_seasons)
