"""National-level historical check of the rice network, run on demand only. Writes site/data/model/historical_check.json.

Each crop year 2016-2024 is replayed through the unchanged rice network with the shortfalls that actually happened:
for every supply state, its pooled rice yield that year (UPAg, all districts and seasons) is set against the median of
its three previous years, and a fall is applied as a whole-season harvest cut. The simulated outcome is set beside the few national figures that are public and reachable:
  - central-pool rice stock against the buffer norm (news reports of FCI data, 2023 and 2024);
  - national rice / paddy procurement, year on year (Rajya Sabha answers via data.gov.in and search results).
This is a plausibility check at national level only. State-wise procurement and depot-level stocks were not available,
so it cannot test which states or hubs the network gets right. UPAg year y is read as crop year y-(y+1).

    python scripts/historical_check.py
"""
import datetime as dt, glob, json, os, subprocess, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agri_scm import ml
from agri_scm.network import Network
from robustness import setups, J
from data_quality import sha_lf

def input_files(cfg_files=True):
    """Files the result depends on; their LF-normalised SHA-256 is stored so a test can tell whether the result still
    matches the inputs (tests/test_checks.py)."""
    f = [J("static", "network_inputs.json"), J("derived", "network_live.json")]
    if cfg_files:
        cfg = json.load(open(os.path.join(ROOT, "config.json")))["india"]
        f += [x for pat in cfg["files"] for x in glob.glob(os.path.join(ROOT, pat))]
    return [x for x in f if os.path.exists(x)]

def hashes(files): return [dict(file=os.path.relpath(f, ROOT).replace(os.sep, "/"), sha256_lf=sha_lf(f)) for f in files]

# Public national figures (as reported; see sources). Units as printed.
OBSERVED = [
    dict(item="Central-pool rice stock, 1 Oct 2023", value="22.2 million t", vs="buffer norm (Oct-Dec) 10.25 million t", below_norm=False,
         source="https://informistmedia.com/MoneyWire/20708/Rice-Stocks-Rice-stocks-with-FCI-at-31-1-mln-tn-as-of-Oct-1-highest-since-2005"),
    dict(item="Central-pool rice stock, 1 Oct 2024", value="31.1 million t", vs="buffer norm (Oct-Dec) 10.25 million t", below_norm=False,
         source="https://informistmedia.com/MoneyWire/20708/Rice-Stocks-Rice-stocks-with-FCI-at-31-1-mln-tn-as-of-Oct-1-highest-since-2005"),
    dict(item="Central-pool rice stock, 1 Sep 2024", value="32.3 million t", vs="buffer norm (Jul-Sep) 13.5 million t", below_norm=False,
         source="https://informistmedia.com/MoneyWire/19631/Food-Corp-Data-FCI-rice-stocks-at-32-3-mln-tn-as-of-September-1-highest-since-2005"),
]
PROCUREMENT = [   # national, year on year
    dict(kms="2015-16 -> 2016-17", unit="LMT rice", before=342.18, after=381.06, year=2016,
         source="https://community.data.gov.in/?p=105115 (Rajya Sabha Unstarred Q 674)"),
    dict(kms="2022-23 -> 2023-24", unit="LMT paddy", before=846.38, after=782.25, year=2023,
         source="PIB PRID 1942780 (KMS 2022-23, position 18.07.2023) and https://rsdebate.nic.in/bitstream/123456789/757651/1/PQ_267_04022025_S17_p12_p30.pdf (KMS 2023-24)",
         note="2022-23 figure is the position on 18 Jul 2023, close to but not the final season total; taken from search-result text, the PIB page itself returns 403 here"),
]

def state_losses(df, states, years):
    """Pooled state rice yield (all seasons and districts: production / area) against the median of the three previous
    years. Yield, not production, because UPAg relabels seasons (Odisha's main crop is Rabi to 2022, Kharif from 2023)
    and splits districts (Andhra Pradesh 13 -> 26 in 2022), which breaks totals and district-season matching."""
    r = df[(df.crop == "Rice") & df.state.isin(states)].groupby(["state", "year"])[["production", "area"]].sum()
    yld = (r["production"] / r["area"]).unstack("year")
    out = {}
    for y in years:
        prev = [c for c in (y - 3, y - 2, y - 1) if c in yld.columns]
        if y not in yld.columns or len(prev) < 2: continue
        exp = yld[prev].median(axis=1)
        out[y] = {s: dict(yield_t_ha=round(float(yld.at[s, y]), 3), expected_t_ha=round(float(exp[s]), 3),
                          change=float(yld.at[s, y] / exp[s] - 1)) if s in yld.index and yld.at[s, y] == yld.at[s, y] and exp[s] > 0
                  else dict(change=None) for s in states}
    return out

def compute():
    crop, O, H, kw = setups()[0]; assert crop == "Rice"
    cfg = json.load(open(os.path.join(ROOT, "config.json")))["india"]
    files = [f for pat in cfg["files"] for f in glob.glob(os.path.join(ROOT, pat))]
    df = ml.load_panel(files, cfg["columns"])
    states = [o["state"] for o in O]; years = list(range(2016, 2025))
    L = state_losses(df, states, years)
    n = Network(O, H, **kw); vol = np.array([o["est_lmt"] for o in O], float)
    rows = []
    for y, d in L.items():
        cuts = [dict(i=i, start=0, dur=90, cut=round(min(0.9, -d[s]["change"]), 4), kind="harvest")
                for i, s in enumerate(states) if d[s]["change"] is not None and d[s]["change"] < 0]
        r = n.run(cuts); r4 = Network(O, H, **kw, COVER=4).run(cuts)
        chg = np.array([d[s]["change"] if d[s]["change"] is not None else 0.0 for s in states])
        rows.append(dict(year=y, crop_year=f"{y}-{str(y + 1)[2:]}", states_hit=sorted([(states[c['i']], c['cut']) for c in cuts], key=lambda x: -x[1]),
                         network_supply_change_pct=round(100 * float((vol * chg).sum() / vol.sum()), 2),
                         network_supply_loss_pct=round(100 * float((vol * np.minimum(chg, 0)).sum() / vol.sum()), 2),
                         unmet_pct=round(float(r["unmet_pct"]), 4), unmet_t=round(float(r["unmet_t"])), unmet_pct_cover4=round(float(r4["unmet_pct"]), 4)))
    for p in PROCUREMENT: p["change_pct"] = round(100 * (p["after"] / p["before"] - 1), 1)
    res = dict(generated_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               code_commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
               inputs=hashes(input_files()), note=__doc__.split("\n\n")[0], method=__doc__.split("\n\n")[1].strip(), years=rows, observed_stocks=OBSERVED, observed_procurement=PROCUREMENT,
               state_changes={str(y): {s: (None if v["change"] is None else round(100 * v["change"], 1)) for s, v in d.items()} for y, d in L.items()})
    return res

def main():
    res = compute(); rows = res["years"]
    json.dump(res, open(J("model", "historical_check.json"), "w"), indent=1)
    for r in rows: print(r["crop_year"], "supply chg", r["network_supply_change_pct"], "loss", r["network_supply_loss_pct"], "unmet", r["unmet_pct"], "cover4", r["unmet_pct_cover4"], r["states_hit"][:5])
    for p in PROCUREMENT: print(p["kms"], p["change_pct"], "%")

if __name__ == "__main__":
    main()
