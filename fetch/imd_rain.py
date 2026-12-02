"""IMD observed rainfall for the paddy-procuring states: the last 7 and 30 days against the same calendar window
in the previous 10 years, from IMD's 0.25-degree gridded data (imdpune.gov.in) via imdlib.

    pip install imdlib
    python fetch/imd_rain.py            # run from a PC in India; GitHub's runners may be refused

State values are area-weighted means over the state boundary (imdlib's built-in mask), in mm.
The recent days come from IMD's real-time grid (provisional); the 10-year average from the archived grid.
The average is not IMD's official long-period normal (1971-2020). Writes site/data/live/imd.json."""
import datetime as dt, glob, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import write_source, OUT, NotConfigured, now

CACHE = os.environ.get("IMD_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "harvest-imd"))
BASE_YEARS = 10
MIN_AVG_MM = 5.0   # below this the window is dry season: a % departure would be noise

def category(dep_pct):
    """IMD rainfall categories by % departure."""
    if dep_pct is None: return None
    if dep_pct <= -99.5: return "No rain"
    if dep_pct <= -60: return "Large deficient"
    if dep_pct <= -20: return "Deficient"
    if dep_pct < 20: return "Normal"
    if dep_pct < 60: return "Excess"
    return "Large excess"

def departure(obs, avg):
    return None if avg is None or avg < MIN_AVG_MM else round(100 * (obs - avg) / avg, 1)

def _shift(d, years):
    try: return d.replace(year=d.year - years)
    except ValueError: return d.replace(year=d.year - years, day=28)   # 29 Feb

def _realtime(imd, states):
    """Daily state means for the newest ~35 days the real-time grid has. Returns (DataFrame, last_day)."""
    rt = os.path.join(CACHE, "realtime"); os.makedirs(rt, exist_ok=True)
    end = dt.date.today() - dt.timedelta(days=1)
    last_err = None
    for _ in range(6):   # the grid lags a day or two
        try:
            d = imd.get_real_data("rain", str(end - dt.timedelta(days=34)), str(end), file_dir=rt)
            df = d.region(state=states)
            df = df[df.notna().any(axis=1)]
            if len(df) >= 30:
                break
        except Exception as e:
            last_err = e
        end -= dt.timedelta(days=1)
    else:
        raise RuntimeError(f"IMD real-time grid not available: {last_err}")
    for f in glob.glob(os.path.join(rt, "*.grd")):   # keep the cache small
        if os.path.getmtime(f) < (dt.datetime.now() - dt.timedelta(days=60)).timestamp(): os.remove(f)
    return df, df.index.max().date()

def _year_states(imd, year, states):
    """Daily state means for one archived year, cached as CSV (None if IMD has not published that year)."""
    import pandas as pd
    csv = os.path.join(CACHE, f"state_daily_{year}.csv")
    if os.path.exists(csv):
        df = pd.read_csv(csv, index_col=0, parse_dates=True)
        if all(s in df.columns for s in states): return df
    arch = os.path.join(CACHE, "archive"); os.makedirs(arch, exist_ok=True)
    try:
        df = imd.get_data("rain", year, year, file_dir=arch).region(state=states)
    except Exception:
        return None
    if df.notna().sum().sum() == 0: return None
    df.to_csv(csv)
    return df

def fetch():
    try:
        import imdlib as imd
    except ImportError:
        raise NotConfigured("imdlib is not installed (pip install imdlib). The daily PC refresh installs it.")
    net = json.load(open(os.path.join(OUT, "static", "network_inputs.json")))
    states = [o["state"] for o in net["origins"]]
    rec, last = _realtime(imd, states)
    w30 = (last - dt.timedelta(days=29), last); w7 = (last - dt.timedelta(days=6), last)
    def tot(df, a, b): return df.loc[str(a):str(b)].sum()
    base7, base30, years = [], [], []
    for k in range(1, BASE_YEARS + 4):              # look back far enough to find 10 published years
        if len(years) == BASE_YEARS: break
        a, b = _shift(w30[0], k), _shift(w30[1], k)
        parts = [_year_states(imd, y, states) for y in range(a.year, b.year + 1)]
        if any(p is None for p in parts): continue
        import pandas as pd
        df = pd.concat(parts)
        base30.append(tot(df, a, b)); base7.append(tot(df, _shift(w7[0], k), b)); years.append(b.year)
    if len(years) < 5:
        raise RuntimeError(f"only {len(years)} archived years available for the baseline")
    import pandas as pd
    avg7, avg30 = pd.concat(base7, axis=1).mean(axis=1), pd.concat(base30, axis=1).mean(axis=1)
    o7, o30 = tot(rec, *w7), tot(rec, *w30)
    out = []
    for s in states:
        if s not in rec.columns: continue
        r = dict(state=s, last7_mm=round(float(o7[s]), 1), last30_mm=round(float(o30[s]), 1),
                 avg7_mm=round(float(avg7[s]), 1), avg30_mm=round(float(avg30[s]), 1),
                 wettest_day_mm=round(float(rec.loc[str(w30[0]):str(w30[1]), s].max()), 1))
        r["dep7_pct"], r["dep30_pct"] = departure(r["last7_mm"], r["avg7_mm"]), departure(r["last30_mm"], r["avg30_mm"])
        r["cat7"], r["cat30"] = category(r["dep7_pct"]), category(r["dep30_pct"])
        out.append(r)
    return {"window_end": str(last), "window30_start": str(w30[0]), "window7_start": str(w7[0]),
            "baseline_years": sorted(years), "min_avg_mm_for_departure": MIN_AVG_MM, "states": out,
            "note": "IMD 0.25-degree gridded rainfall, state area-weighted means. Recent days are IMD's provisional real-time grid; the average is the same window in the previous published years, not IMD's official 1971-2020 normal."}

def update_status(rec):
    p = os.path.join(OUT, "live", "status.json")
    idx = json.load(open(p)) if os.path.exists(p) else {}
    idx["imd"] = {k: rec.get(k) for k in ("status", "fetched_at", "last_ok", "error", "url")}
    json.dump(idx, open(p, "w"), indent=1)

if __name__ == "__main__":
    r = write_source("imd", "https://imdpune.gov.in/ (imdlib gridded rainfall)", fetch)
    update_status(r)
    print(f"{'imd':10s} {r['status']:15s} {r['error'] or ''}")
