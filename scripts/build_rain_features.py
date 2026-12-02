"""District-level seasonal rainfall features for the ML model, from IMD's 0.25-degree gridded archive (via imdlib).

    python scripts/build_rain_features.py        # on a PC in India (IMD may refuse cloud servers); needs imdlib

For every UPAg district and agricultural year it measures the rain of the crop season:
  Kharif  Jun-Sep of year Y      Rabi  Oct Y - Feb Y+1      Summer  Mar-May Y+1
(UPAg labels the agricultural year "Y-Y+1"; the ML step reads it as Y.)
Features: season total and its departure, wettest 3 days (flood signal) and its departure, longest dry spell
(consecutive days under 2.5 mm, IMD's rainy-day threshold) and its anomaly. Departures are against the mean of the
OTHER archive years (leave-one-out), so a season is never compared with itself.
Writes data/derived/rain_district_season.csv, which the weekly pipeline reads (it cannot reach IMD itself)."""
import os, sys, glob
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
CACHE = os.environ.get("IMD_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "harvest-imd"))
OUT = os.path.join(ROOT, "data", "derived", "rain_district_season.csv")
WINDOWS = {"Kharif": ((0, 6, 1), (0, 9, 30)), "Rabi": ((0, 10, 1), (1, 2, 28)), "Summer": ((1, 3, 1), (1, 5, 31))}
DRY_MM, MIN_MEAN_MM = 2.5, 10.0

def longest_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0; best = max(best, cur)
    return best

def districts():
    import json
    cfg = json.load(open(os.path.join(ROOT, "config.json")))["india"]; c = cfg["columns"]
    files = [f for pat in cfg["files"] for f in glob.glob(os.path.join(ROOT, pat))]
    try:
        u = pd.concat([pd.read_csv(f, usecols=[c["state"], c["district"]]) for f in files]).drop_duplicates()
        return u.rename(columns={c["state"]: "state", c["district"]: "district"})
    except Exception:          # UPAg file absent or an LFS pointer (the daily refresh clone skips LFS): reuse the last list
        return pd.read_csv(OUT, usecols=["state", "district"]).drop_duplicates()

def daily(imd, years, u):
    """Daily mm for every UPAg district: DataFrame indexed by date, columns (state, district)."""
    arch = os.path.join(CACHE, "archive"); os.makedirs(arch, exist_ok=True); frames = []
    for y in years:
        csv = os.path.join(CACHE, f"district_daily_{y}.csv")
        if os.path.exists(csv):
            df = pd.read_csv(csv, index_col=0, parse_dates=True, header=[0, 1])
        else:
            try: grid = imd.get_data("rain", y, y, file_dir=arch)
            except Exception as e: print(f"  {y}: not available ({e})"); continue
            cols = {}
            for st, g in u.groupby("state"):
                ds = list(g["district"])
                try:                                  # one call per state; columns come back in the order asked
                    r = grid.region(district=[d.strip() for d in ds], state=[st.strip()] * len(ds))
                    for d, c in zip(ds, r.columns): cols[(st, d)] = r[c]
                except Exception:
                    for d in ds:
                        try: cols[(st, d)] = grid.region(district=[d.strip()], state=[st.strip()]).iloc[:, 0]
                        except Exception: pass        # name IMD's boundary set does not have (a few tiny enclaves)
            df = pd.DataFrame(cols); df.columns = pd.MultiIndex.from_tuples(df.columns); df.to_csv(csv)
        if df.notna().sum().sum(): frames.append(df)
        print(f"  {y}: {df.shape[1]} districts")
    return pd.concat(frames).sort_index()

def features(rain, years):
    rows = []
    for season, (a, b) in WINDOWS.items():
        for y in years:
            s, e = pd.Timestamp(y + a[0], a[1], a[2]), pd.Timestamp(y + b[0], b[1], b[2])
            w = rain.loc[s:e]
            if len(w) < (e - s).days * 0.95: continue           # window not fully in the archive
            ok = w.notna().mean() >= 0.9                          # off-grid districts (islands) stay missing, not "dry"
            tot, mx3 = w.sum().where(ok), w.rolling(3).sum().max().where(ok)
            dry = w.apply(lambda c: longest_run((c.fillna(0) < DRY_MM).to_numpy())).astype(float).where(ok)
            rows.append(pd.DataFrame({"season": season, "year": y, "rain_mm": tot, "max3_mm": mx3, "dry_spell_days": dry}))
    f = pd.concat(rows); f.index = pd.MultiIndex.from_tuples(f.index, names=["state", "district"]); f = f.reset_index()
    g = f.groupby(["state", "district", "season"])
    for col in ("rain_mm", "max3_mm", "dry_spell_days"):        # leave-one-out mean of the other years
        s, n = g[col].transform("sum"), g[col].transform("count")
        f[col + "_loo"] = (s - f[col]) / (n - 1).where(n > 1)
    dep = lambda o, m: (100 * (o - m) / m).where(m >= MIN_MEAN_MM).clip(-100, 300)
    f["rain_dep_pct"], f["max3_dep_pct"] = dep(f.rain_mm, f.rain_mm_loo), dep(f.max3_mm, f.max3_mm_loo)
    f["dry_spell_anom"] = f.dry_spell_days - f.dry_spell_days_loo
    keep = ["state", "district", "season", "year", "rain_mm", "rain_dep_pct", "max3_mm", "max3_dep_pct", "dry_spell_days", "dry_spell_anom"]
    return f[keep].round(2)

if __name__ == "__main__":
    import imdlib as imd
    u = districts(); have = sorted(int(os.path.basename(p)[12:16]) for p in glob.glob(os.path.join(CACHE, "archive", "Rainfall_ind*_rfp25.grd")))
    years = sorted(set(have) | set(int(a) for a in sys.argv[1:])) or list(range(2016, 2026))
    print(f"IMD archive years: {years[0]}-{years[-1]} | {len(u)} UPAg districts")
    rain = daily(imd, years, u)
    f = features(rain, years)
    os.makedirs(os.path.dirname(OUT), exist_ok=True); f.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(f)} rows, {f[['state','district']].drop_duplicates().shape[0]} districts, years {f.year.min()}-{f.year.max()}")
