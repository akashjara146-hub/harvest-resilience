"""Data-quality status of the UPAg district crop panel, run on demand only. Writes site/data/model/data_quality.json.

Reports, without changing any data or model result:
  missing      records with a missing or non-numeric area or production, area <= 0 or production < 0
               (ml.load_panel drops these before training);
  duplicates   records repeating a state, district, crop, season and year (load_panel keeps the first), and how many
               of them disagree in area or production;
  yield units  records whose reported yield (kg/ha) differs by more than 5% from production / area;
  abnormal     records whose yield is more than 10 times above or below the median yield of the same crop;
  seasons      state and crop series whose main season (largest area) changes from one year to the next, as when
               UPAg relabels Odisha's main rice crop from Rabi (to 2022) to Kharif (2023);
  districts    states whose number of reporting districts changes by at least 20% and 3 districts between years,
               as when Andhra Pradesh goes from 13 to 26 districts in 2022.
The model's labels compare each state-district-crop-season series with its own earlier years, so a relabelled season
or a split district starts a new series. Flagged records are listed for reading, not removed.

    python scripts/data_quality.py
"""
import datetime as dt, glob, hashlib, json, os, subprocess, sys
import numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "site", "data", "model", "data_quality.json")
KEY = ["state", "district", "crop", "season", "year"]

def sha_lf(f):
    with open(f, "rb") as fh: return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()

def read_raw(paths, colmap):
    """The panel as read by ml.load_panel, but before it drops or de-duplicates anything."""
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True).rename(columns={v: k for k, v in colmap.items()})
    for c in ("state", "district", "crop", "season"): df[c] = df[c].astype(str).str.strip().str.title()
    df["year"] = pd.to_numeric(df["year"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    df["area_n"] = pd.to_numeric(df["area"], errors="coerce"); df["production_n"] = pd.to_numeric(df["production"], errors="coerce")
    return df

def assess(df, focus_crop="Rice", focus_states=None):
    n = len(df); out = dict(records=n)
    bad = df["year"].isna() | df["area_n"].isna() | df["production_n"].isna() | (df["area_n"] <= 0) | (df["production_n"] < 0)
    out["missing"] = dict(records=int(bad.sum()), share=round(float(bad.mean()), 4),
                          by_reason=dict(no_year=int(df["year"].isna().sum()), no_area=int(df["area_n"].isna().sum()), no_production=int(df["production_n"].isna().sum()),
                                         area_not_positive=int((df["area_n"] <= 0).sum()), production_negative=int((df["production_n"] < 0).sum())))
    ok = df[~bad].copy(); ok["yld"] = ok["production_n"] / ok["area_n"]
    out.update(years=[int(ok["year"].min()), int(ok["year"].max())], states=int(ok["state"].nunique()), districts=int(ok[["state", "district"]].drop_duplicates().shape[0]),
               crops=int(ok["crop"].nunique()))
    dup = ok.duplicated(KEY, keep=False); g = ok[dup].groupby(KEY)
    conflict = int((g[["area_n", "production_n"]].nunique().max(axis=1) > 1).sum()) if dup.any() else 0
    out["duplicates"] = dict(records=int(ok.duplicated(KEY).sum()), keys=int(g.ngroups) if dup.any() else 0, keys_with_different_values=conflict)
    if "yield" in ok.columns:
        rep = pd.to_numeric(ok["yield"], errors="coerce"); calc = 1000 * ok["yld"]; m = rep.notna() & (calc > 0)
        diff = (rep[m] - calc[m]).abs() / calc[m]
        out["yield_units"] = dict(checked=int(m.sum()), differ_over_5pct=int((diff > 0.05).sum()), share=round(float((diff > 0.05).mean()), 4) if m.any() else None)
    med = ok.groupby("crop")["yld"].transform("median"); ab = (ok["yld"] > 10 * med) | (ok["yld"] < med / 10)
    top = ok[ab].groupby("crop").size().sort_values(ascending=False)
    out["abnormal_yield"] = dict(records=int(ab.sum()), share=round(float(ab.mean()), 4), rule="yield more than 10x above or below the crop's median",
                                 top_crops=[dict(crop=c, records=int(k)) for c, k in top.head(8).items()])
    # main season per state and crop, by area
    a = ok.groupby(["state", "crop", "year", "season"])["area_n"].sum().reset_index()
    main = a.loc[a.groupby(["state", "crop", "year"])["area_n"].idxmax()].sort_values(["state", "crop", "year"])
    main["prev"] = main.groupby(["state", "crop"])["season"].shift(1); main["prev_year"] = main.groupby(["state", "crop"])["year"].shift(1)
    ch = main[main["prev"].notna() & (main["season"] != main["prev"])]
    out["season_changes"] = dict(series=int(ch[["state", "crop"]].drop_duplicates().shape[0]), changes=int(len(ch)),
                                 rule="the season with the largest area differs from the year before",
                                 focus=[dict(state=r.state, year=int(r.year), from_season=r.prev, to_season=r.season)
                                        for r in ch[(ch.crop == focus_crop) & (ch.state.isin(focus_states) if focus_states else True)].itertuples()])
    # reporting districts per state and year
    d = ok.groupby(["state", "year"])["district"].nunique().reset_index().sort_values(["state", "year"])
    d["prev"] = d.groupby("state")["district"].shift(1)
    jump = d[d["prev"].notna() & ((d["district"] - d["prev"]).abs() >= 3) & ((d["district"] - d["prev"]).abs() >= 0.2 * d["prev"])]
    out["district_changes"] = dict(changes=int(len(jump)), rule="reporting districts change by at least 20% and at least 3 from the year before",
                                   rows=[dict(state=r.state, year=int(r.year), districts_before=int(r.prev), districts=int(r.district),
                                              network_state=bool(focus_states and r.state in focus_states)) for r in jump.itertuples()])
    out["records_by_year"] = {str(int(y)): int(k) for y, k in ok.groupby("year").size().items()}
    return out

def main():
    cfg = json.load(open(os.path.join(ROOT, "config.json")))["india"]
    files = [f for pat in cfg["files"] for f in glob.glob(os.path.join(ROOT, pat))]
    if not files: print("no UPAg files (data/raw); nothing written"); return
    states = [o["state"] for o in json.load(open(os.path.join(ROOT, "site", "data", "static", "network_inputs.json")))["origins"]]
    res = dict(generated_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               code_commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
               note=__doc__.split("\n\n")[0], inputs=[dict(file=os.path.relpath(f, ROOT).replace(os.sep, "/"), sha256_lf=sha_lf(f)) for f in files],
               **assess(read_raw(files, cfg["columns"]), "Rice", states))
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("records_by_year", "inputs", "note")}, indent=1)[:3500])

if __name__ == "__main__":
    main()
