"""Network dependence checks of thesis Section 6.6, on the frozen model's rice inputs (site/data/static/network_inputs.json)
and the unchanged engine. Run on demand only. Writes site/data/model/network_checks.json; nothing else is touched.

Two rankings of the 15 rice supply states:
  volume ranking  unmet hub demand (t) when that state alone loses 50% of its harvest for the season (single-state shock);
                  ties, including states that leave no unmet demand, are broken by paddy volume.
  risk ranking    risk-weighted exposure: p_disrupt x severity x the state's daily share of hub orders (t/day), i.e. the
                  hub orders the model expects the state to fail to supply. It depends on hub demand weights, not on cover.

  1. Hub demand weighted by city size (Census 2011 urban-agglomeration population) instead of equal demand.
  2. 18 settings: hub cover {4, 7, 14} days x hub draw {0.90, 0.95} of supply x dispatch {1.0, 1.25, 1.5} x peak day.
     Volume ranking under each; top-three overlap with the default setting.
  3. Risk values changed by up to +-30%: 200 draws, each state's p_disrupt and severity multiplied by independent
     Uniform(0.7, 1.3) factors; how often each state is in the risk-weighted top three.

Internal checks of the illustrative network, not validation against real flows.

    python scripts/network_checks.py
"""
import datetime as dt, json, os, subprocess, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agri_scm.network import Network
from robustness import setups, J
from historical_check import input_files, hashes

CENSUS_2011_UA = {"Delhi NCR": 16349831, "Mumbai": 18394912, "Kolkata": 14057991, "Chennai": 8653521, "Bengaluru": 8520435, "Hyderabad": 7677018}

def volume_rank(O, H, kw):
    n = Network(O, H, **kw); rows = []
    for i, o in enumerate(O):
        r = n.run([dict(i=i, start=0, dur=90, cut=0.5, kind="harvest")])
        rows.append(dict(state=o["state"], unmet_t=round(float(r["unmet_t"])), unmet_pct=round(float(r["unmet_pct"]), 4), est_lmt=o["est_lmt"]))
    rows.sort(key=lambda x: (-x["unmet_t"], -x["est_lmt"]))
    return rows

def risk_rank(O, H, kw):
    n = Network(O, H, **kw); orders = (n.A * n.demand_day[None, :]).sum(1)          # t/day of hub orders placed on each state
    rows = [dict(state=o["state"], exposure_t_day=round(float(n.risk[i] * orders[i]), 2), p_disrupt=o["p_disrupt"], sev=o["sev"]) for i, o in enumerate(O)]
    rows.sort(key=lambda x: -x["exposure_t_day"]); return rows

top3 = lambda rows: [r["state"] for r in rows[:3]]
any_unmet = lambda rows: [r["state"] for r in rows if r["unmet_t"] > 0]

def compute():
    crop, O, H, kw = setups()[0]; assert crop == "Rice"
    res = dict(generated_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               code_commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
               inputs=hashes(input_files(cfg_files=False)), note=__doc__.split("\n\n")[0], routes="live road routes" if kw else "great-circle x 1.3")
    base_v, base_r = volume_rank(O, H, kw), risk_rank(O, H, kw)
    res["baseline"] = dict(volume=base_v, risk=base_r, volume_top3=top3(base_v), risk_top3=top3(base_r), states_with_unmet=any_unmet(base_v))

    # 1. city-size weights
    tot = sum(CENSUS_2011_UA[h["hub"]] for h in H); Hw = [dict(h, w=CENSUS_2011_UA[h["hub"]] / tot) for h in H]
    v1, r1 = volume_rank(O, Hw, kw), risk_rank(O, Hw, kw)
    res["city_weights"] = dict(weights={h["hub"]: round(h["w"], 4) for h in Hw}, source="Census of India 2011, urban-agglomeration population",
                               volume=v1, risk=r1, volume_top3=top3(v1), risk_top3=top3(r1), states_with_unmet=any_unmet(v1))

    # 2. 18 settings
    grid, b3 = [], set(top3(base_v))
    for cover in (4, 7, 14):
        for draw in (0.90, 0.95):
            for thru in (1.0, 1.25, 1.5):
                v = volume_rank(O, H, dict(kw, COVER=cover, DRAW=draw, THRU=thru))
                grid.append(dict(cover=cover, draw=draw, thru=thru, any_unmet=v[0]["unmet_t"] > 0, first=v[0]["state"] if v[0]["unmet_t"] > 0 else None,
                                 top3=top3(v), states_with_unmet=any_unmet(v), overlap=round(len(b3 & set(top3(v))) / 3, 3),
                                 unmet_pct={r["state"]: r["unmet_pct"] for r in v if r["unmet_t"] > 0}))
    firsts = {}
    for g in grid:
        if g["first"]: firsts[g["first"]] = firsts.get(g["first"], 0) + 1
    res["settings_18"] = dict(rows=grid, n_any_unmet=sum(g["any_unmet"] for g in grid), first_counts=firsts,
                              overlap_mean=round(float(np.mean([g["overlap"] for g in grid])), 3), overlap_min=min(g["overlap"] for g in grid),
                              top3_counts={s: sum(s in g["top3"] for g in grid) for s in sorted({s for g in grid for s in g["top3"]})})

    # 3. +-30% risk perturbation
    g = np.random.default_rng(2026); counts = {o["state"]: 0 for o in O}; tops = []
    for _ in range(200):
        Op = [dict(o, p_disrupt=o["p_disrupt"] * g.uniform(.7, 1.3), sev=o["sev"] * g.uniform(.7, 1.3)) for o in O]
        t = top3(risk_rank(Op, H, kw)); tops.append(t)
        for s in t: counts[s] += 1
    res["risk_pm30"] = dict(draws=200, seed=2026, in_top3_share={s: round(c / 200, 3) for s, c in sorted(counts.items(), key=lambda x: -x[1]) if c},
                            same_top3_as_baseline=round(float(np.mean([set(t) == set(top3(base_r)) for t in tops])), 3))
    return res

def main():
    res = compute(); B, v1, r1, grid = res["baseline"], res["city_weights"]["volume"], res["city_weights"]["risk"], res["settings_18"]["rows"]
    json.dump(res, open(J("model", "network_checks.json"), "w"), indent=1)
    print(json.dumps(dict(baseline=dict(volume_top3=res["baseline"]["volume_top3"], risk_top3=res["baseline"]["risk_top3"], unmet=res["baseline"]["states_with_unmet"]),
                          city=dict(volume_top3=v1 and top3(v1), risk_top3=top3(r1), unmet=any_unmet(v1), w=res["city_weights"]["weights"]),
                          s18={k: v for k, v in res["settings_18"].items() if k != "rows"}, pm30=res["risk_pm30"]), indent=1))
    for gr in grid: print(gr["cover"], gr["draw"], gr["thru"], gr["first"], gr["top3"], gr["unmet_pct"])

if __name__ == "__main__":
    main()
