"""State-wise check of the rice network against actual procurement, run on demand only. Writes site/data/model/state_validation.json.

The metrics were fixed before any comparison was computed (POST_SUBMISSION_PLAN.md, item 1, 2026-12-06). The network,
its inputs and the yield-based shock rule of the national check (historical_check.state_losses) are used unchanged;
nothing is retuned to fit.
  M1  volume weights: network paddy volume (est_lmt) against mean rice procurement 2016-17 to 2024-25, across states.
  M2  shock direction (primary): yield against the median of the three previous years, and procurement against the
      median of the state's three previous seasons, seasons 2019-20 to 2024-25.
  M2b the same with year-on-year changes, seasons 2017-18 to 2024-25.
Procurement: DFPD Foodgrains Bulletins (data/raw/dfpd_rice_procurement_state_kms.csv). Procurement also follows policy
(state bonuses, decentralised procurement), which is not adjusted for.

    python scripts/state_validation.py
"""
import datetime as dt, glob, json, os, subprocess, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agri_scm import ml
from historical_check import hashes, J
PROC = os.path.join(ROOT, "data", "raw", "dfpd_rice_procurement_state_kms.csv")
B, SEED = 2000, 2026

def rho(x, y):
    r = spearmanr(x, y).statistic
    return float(r) if r == r else None

def boot_states(df, stat, key="state"):
    """95% interval of stat(df) resampling whole states (cluster bootstrap)."""
    rng = np.random.default_rng(SEED); states = df[key].unique(); g = {s: d for s, d in df.groupby(key)}; out = []
    for _ in range(B):
        v = stat(pd.concat([g[s] for s in rng.choice(states, len(states))], ignore_index=True))
        if v is not None and v == v: out.append(v)
    return [round(float(np.percentile(out, 2.5)), 3), round(float(np.percentile(out, 97.5)), 3)]

def yields(states):
    cfg = json.load(open(os.path.join(ROOT, "config.json")))["india"]
    df = ml.load_panel([f for p in cfg["files"] for f in glob.glob(os.path.join(ROOT, p))], cfg["columns"])
    r = df[(df.crop == "Rice") & df.state.isin(states)].groupby(["state", "year"])[["production", "area"]].sum()
    return (r["production"] / r["area"]).unstack("year")

def changes(tab, years, mode):
    """Relative change per state and year: against the median of the three previous years, or the previous year."""
    rows = []
    for y in years:
        prev = [y - 3, y - 2, y - 1] if mode == "median3" else [y - 1]
        if y not in tab.columns or not all(c in tab.columns for c in prev): continue
        base = tab[prev].median(axis=1)
        for s in tab.index:
            v, b = tab.at[s, y], base[s]
            if v == v and b == b and b > 0: rows.append(dict(state=s, year=y, change=float(v / b - 1)))
    return pd.DataFrame(rows)

def direction(Y, P, years, mode):
    d = changes(Y, years, mode).merge(changes(P, years, mode), on=["state", "year"], suffixes=("_yield", "_proc"))
    corr = lambda x: rho(x.change_yield, x.change_proc)
    cut = d.change_yield < 0; down = d.change_proc < 0
    def gap(x):
        c = x.change_yield < 0; dn = x.change_proc < 0
        return float(dn[c].mean() - dn[~c].mean()) if c.any() and (~c).any() else None
    per_year = [dict(year=int(y), crop_year=f"{y}-{str(y + 1)[2:]}", n=len(g), spearman=None if len(g) < 5 else round(corr(g), 3)) for y, g in d.groupby("year")]
    rows = [dict(state=r.state, year=int(r.year), yield_change_pct=round(100 * r.change_yield, 1), procurement_change_pct=round(100 * r.change_proc, 1),
                 network_cuts=bool(r.change_yield < 0), procurement_down=bool(r.change_proc < 0),
                 agree=bool((r.change_yield < 0) == (r.change_proc < 0))) for r in d.itertuples()]
    return dict(mode=mode, seasons=[f"{y}-{str(y + 1)[2:]}" for y in sorted(d.year.unique())], n=len(d),
                spearman=round(corr(d), 3), spearman_ci=boot_states(d, corr),
                cut_n=int(cut.sum()), down_when_cut=round(float(down[cut].mean()), 3), down_when_not_cut=round(float(down[~cut].mean()), 3),
                down_gap=round(gap(d), 3), down_gap_ci=boot_states(d, gap), sign_agreement=round(float((cut == down).mean()), 3),
                per_year=per_year, rows=rows)

def compute():
    net = json.load(open(J("static", "network_inputs.json"), encoding="utf-8"))["origins"]
    states = [o["state"] for o in net]; vol = pd.Series({o["state"]: float(o["est_lmt"]) for o in net})
    p = pd.read_csv(PROC); p = p[p.state.isin(states)]
    P = p.pivot_table(index="state", columns="crop_year", values="rice_lmt", aggfunc="first").reindex(states)
    Y = yields(states).reindex(states)
    mean_proc = P.mean(axis=1)
    m1 = pd.DataFrame(dict(state=states, est_lmt=vol[states].values, mean_proc_lmt=mean_proc[states].values))
    m1["network_share_pct"] = 100 * m1.est_lmt / m1.est_lmt.sum(); m1["procurement_share_pct"] = 100 * m1.mean_proc_lmt / m1.mean_proc_lmt.sum()
    m1["ratio"] = m1.network_share_pct / m1.procurement_share_pct
    m1["off"] = (m1.ratio < 0.67) | (m1.ratio > 1.5)
    rng = np.random.default_rng(SEED); bs = []
    for _ in range(B):
        i = rng.integers(0, len(m1), len(m1)); r = rho(m1.est_lmt.values[i], m1.mean_proc_lmt.values[i])
        if r is not None: bs.append(r)
    M1 = dict(spearman=round(rho(m1.est_lmt, m1.mean_proc_lmt), 3), spearman_ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
              seasons="2016-17 to 2024-25", rows=[{k: (round(v, 2) if isinstance(v, float) else (bool(v) if isinstance(v, (bool, np.bool_)) else v)) for k, v in r.items()}
                                                  for r in m1.sort_values("procurement_share_pct", ascending=False).to_dict("records")])
    M2 = direction(Y, P, range(2019, 2025), "median3")
    M2b = direction(Y, P, range(2017, 2025), "yoy")
    by_state = []
    for s in states:
        r = [x for x in M2["rows"] if x["state"] == s]
        by_state.append(dict(state=s, seasons=len(r), agree=sum(x["agree"] for x in r), cuts=sum(x["network_cuts"] for x in r),
                             spearman=None if len(r) < 5 else round(rho([x["yield_change_pct"] for x in r], [x["procurement_change_pct"] for x in r]) or 0, 3)))
    files = [J("static", "network_inputs.json"), PROC] + [f for pat in json.load(open(os.path.join(ROOT, "config.json")))["india"]["files"] for f in glob.glob(os.path.join(ROOT, pat))]
    return dict(generated_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                code_commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
                inputs=hashes(files), note=__doc__.split("\n\n")[0], method=__doc__.split("\n\n")[1].strip(),
                bootstrap=dict(resamples=B, seed=SEED), volume=M1, direction=M2, direction_yoy=M2b, by_state=by_state)

def main():
    res = compute()
    json.dump(res, open(J("model", "state_validation.json"), "w"), indent=1)
    v = res["volume"]; print("M1 volume: spearman", v["spearman"], v["spearman_ci"], "| off:", [(r["state"], r["ratio"]) for r in v["rows"] if r["off"]])
    for k in ("direction", "direction_yoy"):
        d = res[k]; print(k, d["seasons"][0], "-", d["seasons"][-1], "n", d["n"], "spearman", d["spearman"], d["spearman_ci"],
                          "| down when cut", d["down_when_cut"], "vs not cut", d["down_when_not_cut"], "gap", d["down_gap"], d["down_gap_ci"], "| sign agreement", d["sign_agreement"])
        print("   per year", [(p["crop_year"], p["spearman"]) for p in d["per_year"]])
    print("by state", [(b["state"], f"{b['agree']}/{b['seasons']}", b["spearman"]) for b in res["by_state"]])

if __name__ == "__main__":
    main()
