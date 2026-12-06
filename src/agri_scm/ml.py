"""Stage 1: disruption-risk model, trained on the UPAg district crop panel (data/raw, Git LFS; ~101,600 labelled records).

Label: a record is a disruption when its yield is more than THR below the median of EARLIER years of the same series
(series = geography x crop x season). Only earlier years are used, so the label and every feature are leakage-safe.
Features: one-hot geography / crop / season, calendar year, log area, last year's yield relative to the baseline, and
(when data/derived/rain_district_season.csv exists) the season's observed IMD rainfall in that district: total departure,
wettest-3-days departure and dry-spell anomaly. Rain of the season itself is known by harvest, so with it the model is a
harvest-time nowcast, not a pre-season forecast.

Retrained by the weekly GitHub pipeline (scripts/run_all.py --steps ml). Validation it reports in risk_india.json:
random split (optimistic), a rolling-origin backtest from config temporal_from, the same backtest without rain,
naive baselines with state-year cluster-bootstrap intervals, and calibration (Brier skill, reliability, isotonic
recalibration fitted on earlier test years). metrics.provenance records the input file hashes, code commit and versions.

Final model (config.json india.final_model, default here "random_forest"): it produces the risk scores, the backtest, the
lookup, the calibration and the severity check ("model" in evaluate()). The other model is kept as a benchmark: both are
trained on the same features and scored on the same out-of-time records (ROC-AUC and PR-AUC with cluster-bootstrap
intervals, Brier score, calibration, grouped permutation importance). Neither is tuned on the test years; both use the
fixed settings in _model() and _rf().
Explanation: SHAP values of the final model, summed over feature groups (one-hot columns of a variable add up, because
SHAP values are additive), on the held-out records whose predictions feed the network. XGBoost: exact TreeSHAP
(pred_contribs). Random Forest: shap.TreeExplainer (interventional) on a state-stratified sample, see _shap_contribs()."""
import json, math
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

THR, MIN_HISTORY = 0.15, 3

def load_panel(paths, colmap):
    """Read one or more CSVs; colmap maps canonical names to your column names:
    state, district, crop, season, year, area, production (yield is computed)."""
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True).rename(columns={v: k for k, v in colmap.items()})
    for c in ("state", "district", "crop", "season"):
        df[c] = df[c].astype(str).str.strip().str.title()
    df["year"] = pd.to_numeric(df["year"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")  # "2013-2014" -> 2013
    df["area"] = pd.to_numeric(df["area"], errors="coerce"); df["production"] = pd.to_numeric(df["production"], errors="coerce")
    df = df.dropna(subset=["year", "area", "production"]); df = df[(df.area > 0) & (df.production >= 0)].copy()
    df["yield"] = df["production"] / df["area"]
    return df.drop_duplicates(["state", "district", "crop", "season", "year"]).reset_index(drop=True)

def add_labels(df, keys=("state", "district", "crop", "season"), thr=THR, min_history=MIN_HISTORY):
    df = df.sort_values(list(keys) + ["year"]).reset_index(drop=True)
    g = df.groupby(list(keys), sort=False)["yield"]
    prev = g.shift(1)
    # median of earlier years only: expanding median shifted by one
    df["baseline"] = g.transform(lambda s: s.expanding().median().shift(1))
    df["n_prev"] = g.cumcount()
    df["prev_ratio"] = prev / df["baseline"]
    df["disrupted"] = ((df["yield"] < (1 - thr) * df["baseline"]) & (df["n_prev"] >= min_history)).astype(int)
    df["shortfall_pct"] = 100 * (df["baseline"] - df["yield"]) / df["baseline"]
    df = add_history(df, keys)                      # on the full series, before short-history records are dropped
    return df[df["n_prev"] >= min_history].reset_index(drop=True)

# Longer yield history (adopted 5 Dec 2026 after the out-of-time test in scripts/feature_test.py: ROC-AUC 0.715 -> 0.724,
# +0.003 to +0.015). Every feature uses years before the record's own year only.
HIST = ["r2", "r3", "cv_past", "trend_past", "yrs_since_short", "share_short"]
HIST_FILL = dict(r2=1.0, r3=1.0, cv_past=0.0, trend_past=0.0, yrs_since_short=10.0, share_short=0.0)

def _past_slope(v, window=5):
    """Slope of up to `window` earlier yields, each scaled by their mean (relative trend per year); NaN with < 3 years."""
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        past = v[max(0, i - window):i]
        if len(past) >= 3 and np.nanmean(past) > 0: out[i] = np.polyfit(np.arange(len(past)), past / np.nanmean(past), 1)[0]
    return out

def add_history(df, keys=("state", "district", "crop", "season")):
    """Yield 2 and 3 years back against the earlier-year median, variability (CV) and trend of earlier yields, share of
    earlier seasons short and years since the last shortfall; df sorted by series and year (as add_labels leaves it)."""
    g = df.groupby(list(keys), sort=False); y = g["yield"]
    df["r2"] = y.shift(2) / df["baseline"]; df["r3"] = y.shift(3) / df["baseline"]
    df["cv_past"] = y.transform(lambda s: (s.expanding().std() / s.expanding().mean()).shift(1))
    df["trend_past"] = y.transform(lambda s: pd.Series(_past_slope(s.values), index=s.index))
    d = g["disrupted"]
    df["share_short"] = d.transform(lambda s: s.expanding().mean().shift(1))
    last = df["year"].where(df["disrupted"] == 1)
    prev_short = last.groupby([df[k] for k in keys], sort=False).transform(lambda s: s.ffill().shift(1))
    df["yrs_since_short"] = df["year"] - prev_short
    return df

CATS = ["state", "district", "crop", "season"]
RAIN = ["rain_dep_pct", "max3_dep_pct", "dry_spell_anom"]

def add_rain(df, path):
    """Join district seasonal rainfall (scripts/build_rain_features.py). Records without a match keep NaN (= missing)."""
    r = pd.read_csv(path)
    for c in ("state", "district", "season"):
        r[c] = r[c].astype(str).str.strip().str.title()
    r = r.drop_duplicates(["state", "district", "season", "year"])[["state", "district", "season", "year"] + RAIN]
    return df.drop(columns=[c for c in RAIN if c in df], errors="ignore").merge(r, on=["state", "district", "season", "year"], how="left")

# Feature groups for explanation. A group is read as one variable: its one-hot columns are summed (SHAP) or
# shuffled together (permutation), so place, for example, is state and district at once.
GROUPS = {"place": "Place (state, district)", "crop_season": "Crop and season", "year": "Year (trend)", "area": "Area sown",
          "last_year": "Last year's yield", "history": "Earlier yield history", "rain": "Season rainfall (IMD)"}
PERM_COLS = {"place": ["state", "district"], "crop_season": ["crop", "season"], "year": ["year"], "area": ["area"],
             "last_year": ["prev_ratio"], "history": HIST, "rain": RAIN}

def design(df, enc=None, rain=True, impute=False):
    """Sparse feature matrix. impute=True (Random Forest, which cannot take NaN) sets missing rain to 0 (= a normal season)
    and adds a 0/1 column marking that it was missing; XGBoost gets the NaN and learns a default branch."""
    if enc is None:
        enc = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(df[CATS])
    cols = [df["year"], np.log1p(df["area"]), df["prev_ratio"].fillna(1.0).clip(0, 5)]
    if all(c in df for c in HIST): cols += [df[c].fillna(HIST_FILL[c]).clip(-5, 10) for c in HIST]
    if rain and all(c in df for c in RAIN):
        if impute: cols += [df[c].fillna(0.0) for c in RAIN] + [df[RAIN[0]].isna().astype(float)]
        else: cols += [df[c] for c in RAIN]
    num = np.column_stack(cols).astype(np.float32)
    return sparse.hstack([enc.transform(df[CATS]), sparse.csr_matrix(num)]).tocsr(), enc

def column_groups(enc, n_cols):
    """Group name of every column design() makes: one-hot blocks first, then year, area, last year, rain columns."""
    g = []
    for name, cats in zip(CATS, enc.categories_): g += ["place" if name in ("state", "district") else "crop_season"] * len(cats)
    g += ["year", "area", "last_year"] + ["history"] * len(HIST); g += ["rain"] * (n_cols - len(g))
    return np.array(g)

def _perm_drop(scorers, b, seed):
    """Grouped permutation importance on one test year: ROC-AUC lost when a group's columns are shuffled across the
    year's records (rows keep their state-district and crop-season pairs). Year is constant within a test year, so its
    drop is 0 by construction: the trend shifts every record of a year alike and cannot rank records within it."""
    rng = np.random.default_rng(seed); y = b["disrupted"].values
    base = {k: roc_auc_score(y, f(b)) for k, f in scorers.items()}; out = {k: {} for k in scorers}
    for grp, cols in PERM_COLS.items():
        cols = [c for c in cols if c in b]
        if not cols: continue
        bp = b.copy(); bp[cols] = b[cols].values[rng.permutation(len(b))]
        for k, f in scorers.items(): out[k][grp] = base[k] - roc_auc_score(y, f(bp))
    return out

def backtest(df, from_year, seed=42, rain=True):
    """Rolling origin: for each year Y >= from_year, train on all years before Y and score year Y only."""
    out = {}
    for y in sorted(df.loc[df.year >= from_year, "year"].unique()):
        a, b = df[df.year < y], df[df.year == y]
        if not len(a) or b["disrupted"].nunique() < 2: continue
        Xa, e = _fdesign(a, rain=rain); m = _final(seed).fit(Xa, a["disrupted"]); Xb, _ = _fdesign(b, e, rain=rain)
        out[int(y)] = round(float(roc_auc_score(b["disrupted"], m.predict_proba(Xb)[:, 1])), 4)
    return out

BASELINES = {"last_year_fell_short": "Fell short last year", "last_year_yield": "Last year's yield vs normal", "history_rate": "Share of past seasons short"}

def add_baselines(df, keys=("state", "district", "crop", "season")):
    """Naive rules a farmer or officer could apply without a model. Each uses earlier years of the same series only.
    NaN (no earlier labelled year) is filled with the training base rate at evaluation time."""
    df = df.sort_values(list(keys) + ["year"]).copy(); g = df.groupby(list(keys), sort=False)["disrupted"]
    df["last_year_fell_short"] = g.shift(1)
    df["last_year_yield"] = -df["prev_ratio"].clip(0, 5)                        # lower yield last year -> higher risk; capped as in design()
    df["history_rate"] = g.transform(lambda s: s.expanding().mean().shift(1))
    return df.sort_index()

def _cluster_boot(y, scores, clusters, B=400, seed=7):
    """95% interval for ROC-AUC of each score and for the model-minus-baseline gaps, resampling whole state-years
    (a drought hits many districts at once, so records are not independent)."""
    g = np.random.default_rng(seed); ids, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(ids))]; res = {k: [] for k in scores}
    for _ in range(B):
        idx = np.concatenate([members[k] for k in g.integers(0, len(ids), len(ids))])
        if y[idx].min() == y[idx].max(): continue
        for k, s in scores.items(): res[k].append(roc_auc_score(y[idx], s[idx]))
    res = {k: np.array(v) for k, v in res.items()}
    ci = lambda a: [round(float(np.quantile(a, .025)), 4), round(float(np.quantile(a, .975)), 4)]
    return {k: ci(v) for k, v in res.items()}, {k: ci(res["model"] - v) for k, v in res.items() if k != "model"}

def reliability(y, p, bins=10):
    """Calibration on out-of-time predictions: equal-count bins of predicted risk vs the observed rate."""
    q = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1))); b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, len(q) - 2)
    rows = [dict(pred=round(float(p[b == k].mean()), 4), obs=round(float(y[b == k].mean()), 4), n=int((b == k).sum())) for k in range(len(q) - 1) if (b == k).any()]
    ece = float(sum(r["n"] * abs(r["pred"] - r["obs"]) for r in rows) / len(y))
    return rows, round(ece, 4)

def evaluate(df, from_year, seed=42, boot=400, compare=True):
    """Out-of-time check of the model against naive baselines and (compare=True) a Random Forest, plus calibration.
    Rolling origin as in backtest(); every score is computed for records of year Y from years before Y only.
    Recalibration: for year Y, an isotonic map is fitted on the out-of-time predictions of earlier test years."""
    import time
    from sklearn.isotonic import IsotonicRegression
    compare = compare or FINAL != "xgboost"          # the final model must be scored even without the comparison
    df = add_baselines(df); rows = []; perm = {"xgboost": [], "random_forest": []}; secs = {"xgboost": [], "random_forest": []}
    for y in sorted(df.loc[df.year >= from_year, "year"].unique()):
        a, b = df[df.year < y], df[df.year == y]
        if not len(a) or b["disrupted"].nunique() < 2: continue
        t = time.perf_counter(); Xa, e = design(a); m = _model(seed).fit(Xa, a["disrupted"]); secs["xgboost"].append(time.perf_counter() - t)
        Xb, _ = design(b, e); base = float(a["disrupted"].mean())
        r = pd.DataFrame(dict(year=int(y), state=b["state"].values, crop=b["crop"].values, shortfall=b["shortfall_pct"].values,
                              y=b["disrupted"].values, xgboost=m.predict_proba(Xb)[:, 1], climatology=base))
        if compare:
            t = time.perf_counter(); rf = _rf(seed).fit(design(a, e, impute=True)[0], a["disrupted"]); secs["random_forest"].append(time.perf_counter() - t)
            r["random_forest"] = rf.predict_proba(design(b, e, impute=True)[0])[:, 1]
            d = _perm_drop({"xgboost": lambda d: m.predict_proba(design(d, e)[0])[:, 1],
                            "random_forest": lambda d: rf.predict_proba(design(d, e, impute=True)[0])[:, 1]}, b, seed + int(y))
            for k in perm: perm[k].append(d[k])
        for k in BASELINES:
            r[k] = b[k].fillna(base if k != "last_year_yield" else -1.0).values
        rows.append(r)
    P = pd.concat(rows, ignore_index=True); yv = P["y"].values
    P["model"] = P[FINAL]; bench = "random_forest" if FINAL == "xgboost" else "xgboost"     # "model" is always the final model
    names = ["model"] + (["xgboost", "random_forest"] if compare else []) + list(BASELINES)   # both models by name, for the comparison
    per_year = {int(yr): {k: round(float(roc_auc_score(g["y"], g[k])), 4) for k in names} for yr, g in P.groupby("year")}
    pooled = {k: round(float(roc_auc_score(yv, P[k])), 4) for k in names}
    ci, gap_ci = _cluster_boot(yv, {k: P[k].values for k in names}, (P["state"] + "|" + P["year"].astype(str)).values, B=boot)
    years_won = {k: int(sum(per_year[yr]["model"] > per_year[yr][k] for yr in per_year)) for k in names[1:]}
    # calibration of the raw model and of a rolling isotonic recalibration (fitted on earlier test years only)
    P["recal"] = np.nan
    for yr in sorted(P["year"].unique())[1:]:
        past = P[P["year"] < yr]; iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(past["model"], past["y"])
        P.loc[P["year"] == yr, "recal"] = iso.predict(P.loc[P["year"] == yr, "model"])
    Q = P.dropna(subset=["recal"]); yq = Q["y"].values
    brier = lambda yy, pp: round(float(np.mean((pp - yy) ** 2)), 5)
    rel_raw, ece_raw = reliability(yv, P["model"].values); rel_cal, ece_cal = reliability(yq, Q["recal"].values)
    _, ece_raw_q = reliability(yq, Q["model"].values)
    cal = dict(brier_model=brier(yv, P["model"].values), brier_climatology=brier(yv, P["climatology"].values),
               mean_pred=round(float(P["model"].mean()), 4), observed_rate=round(float(yv.mean()), 4), ece=ece_raw, reliability=rel_raw,
               by_year={int(yr): dict(mean_pred=round(float(g["model"].mean()), 4), observed=round(float(g["y"].mean()), 4)) for yr, g in P.groupby("year")},
               recalibrated=dict(years=sorted(int(v) for v in Q["year"].unique()), brier_raw=brier(yq, Q["model"].values), brier_recal=brier(yq, Q["recal"].values),
                                 ece_raw=ece_raw_q, ece_recal=ece_cal, reliability=rel_cal))
    cal["brier_skill"] = round(1 - cal["brier_model"] / cal["brier_climatology"], 4)
    out = dict(from_year=int(from_year), n=int(len(P)), clusters="state-year", final_model=FINAL, labels=BASELINES, per_year=per_year, pooled=pooled, ci=ci,
               gap_ci=gap_ci, years_model_wins=years_won, n_years=len(per_year), calibration=cal)
    out["severity_check"] = severity_check(df, P)
    out["severity_check_wheat"] = severity_check(df, P, crop="Wheat")     # the wheat network's severity, checked the same way
    if compare:
        out["consistency"] = consistency(P, bench, cal["brier_climatology"], boot=boot)
        mods = {}
        for k in ("xgboost", "random_forest"):
            p = P[k].values
            mods[k] = dict(roc_auc=pooled[k], roc_auc_ci=ci[k], pr_auc=round(float(average_precision_score(yv, p)), 4),
                           brier=brier(yv, p), brier_skill=round(1 - brier(yv, p) / cal["brier_climatology"], 4), ece=reliability(yv, p)[1],
                           mean_pred=round(float(p.mean()), 4), fit_seconds=round(float(np.mean(secs[k])), 1),
                           perm_importance={g: round(float(np.mean([d[g] for d in perm[k]])), 4) for g in perm[k][0]})
        # do the two models rank states alike? (the network uses state means, so this is what matters downstream)
        sm = P.groupby("state").agg(n=("y", "size"), xgboost=("xgboost", "mean"), random_forest=("random_forest", "mean"))
        sm = sm[sm["n"] >= 100]
        out["models"] = dict(labels={"xgboost": "XGBoost", "random_forest": "Random Forest"}, final=FINAL, benchmark=bench, metrics=mods, groups=GROUPS,
                             pr_auc_base_rate=round(float(yv.mean()), 4), gap_ci=gap_ci[bench],            # final minus benchmark
                             years_final_wins=years_won[bench], n_years=len(per_year),
                             state_rank_spearman=round(float(sm["xgboost"].rank().corr(sm["random_forest"].rank())), 4) if len(sm) >= 3 else None, n_states=int(len(sm)),
                             settings=dict(model="XGBoost: 300 trees, depth 6, learning rate 0.1, row and column subsample 0.8",
                                           random_forest="Random Forest: 300 trees, min 5 records per leaf, sqrt(features) per split; missing rain set to 0 with a missing flag"))
    return out

EVAL_CROPS = ("Rice", "Wheat")          # the crops the supply networks use
FLAG_SHARES = (0.1, 0.2, 0.3)            # operating points: flag the riskiest 10%, 20%, 30% of records
FLAG_RULE, MIN_POSITIVES = 0.2, 30     # per-crop classification: flag the riskiest 20%; fewer than 30 of a class = too little data

def consistency(P, bench, brier_clim_all, boot=400):
    """Does the out-of-time result hold where it is used? For the network crops and all other crops: ROC-AUC of the
    final model, the benchmark and the best one-line rule with state-year cluster intervals, the final-minus-benchmark
    gap, years won, calibration (mean prediction vs observed, Brier skill against the crop's earlier-year rate, ECE)
    and year-by-year ROC-AUC. Operating points: flag the riskiest share of records (ranked within each test year) and
    report precision, recall and lift, and how many flags the final model and the benchmark share."""
    brier = lambda yy, pp: float(np.mean((pp - yy) ** 2))
    best_rule = max(BASELINES, key=lambda k: roc_auc_score(P["y"], P[k]))
    groups = {c: P[P["crop"].str.lower() == c.lower()] for c in EVAL_CROPS}
    groups["Other crops"] = P[~P["crop"].str.lower().isin([c.lower() for c in EVAL_CROPS])]
    by_crop = {}
    for name, g in groups.items():
        if len(g) < 200 or g["y"].nunique() < 2: continue
        yv = g["y"].values; ks = ["model", bench, best_rule]
        ci, gap = _cluster_boot(yv, {k: g[k].values for k in ks}, (g["state"] + "|" + g["year"].astype(str)).values, B=boot)
        py = {int(yr): {k: round(float(roc_auc_score(h["y"], h[k])), 4) for k in ks} for yr, h in g.groupby("year") if h["y"].nunique() == 2 and len(h) >= 50}
        clim = brier(yv, g["climatology"].values)
        by_crop[name] = dict(n=int(len(g)), observed_rate=round(float(yv.mean()), 4), mean_pred=round(float(g["model"].mean()), 4),
                             roc_auc={k: round(float(roc_auc_score(yv, g[k])), 4) for k in ks}, roc_auc_ci=ci,
                             gap_final_minus_benchmark=gap[bench], gap_final_minus_rule=gap[best_rule],
                             years_final_beats_benchmark=int(sum(v["model"] > v[bench] for v in py.values())), n_years=len(py), per_year=py,
                             brier_skill=round(1 - brier(yv, g["model"].values) / clim, 4) if clim > 0 else None, ece=reliability(yv, g["model"].values)[1])
    # classification metrics per crop and model, at one stated decision rule (flag the riskiest FLAG_RULE of each test
    # year); a 0.5 cut-off would flag almost nothing at a 15% base rate
    rk = {k: P.groupby("year")[k].rank(ascending=False, pct=True, method="first") for k in ("model", bench)}
    def cls(g, k):
        yv = g["y"].values.astype(bool); f = (rk[k].loc[g.index] <= FLAG_RULE).values; tp = int((f & yv).sum())
        pr = tp / f.sum() if f.sum() else None; rc = tp / yv.sum() if yv.sum() else None
        return dict(accuracy=round(float((f == yv).mean()), 4), precision=None if pr is None else round(pr, 4), recall=None if rc is None else round(rc, 4),
                    f1=None if not pr or not rc else round(2 * pr * rc / (pr + rc), 4), pr_auc=round(float(average_precision_score(yv, g[k])), 4),
                    roc_auc=round(float(roc_auc_score(yv, g[k])), 4), brier=round(brier(yv, g[k].values), 5))
    for name, g in groups.items():
        if name in by_crop:
            by_crop[name]["n_disrupted"] = int(g["y"].sum())
            by_crop[name]["classification"] = {"model": cls(g, "model"), bench: cls(g, bench)}
            by_crop[name]["enough_data"] = bool(g["y"].sum() >= MIN_POSITIVES and (len(g) - g["y"].sum()) >= MIN_POSITIVES)
    skipped = {name: dict(n=int(len(g)), n_disrupted=int(g["y"].sum())) for name, g in groups.items() if name not in by_crop}
    ops = []
    for s in FLAG_SHARES:
        f, fb = (rk["model"] <= s).values, (rk[bench] <= s).values; yv = P["y"].values.astype(bool)
        prec = float(yv[f].mean()); rec = float(yv[f].sum() / yv.sum())
        ops.append(dict(share_flagged=s, precision=round(prec, 4), recall=round(rec, 4), lift=round(prec / yv.mean(), 2),
                        benchmark_precision=round(float(yv[fb].mean()), 4), benchmark_recall=round(float(yv[fb].sum() / yv.sum()), 4),
                        flags_shared_with_benchmark=round(float((f & fb).sum() / f.sum()), 4)))
    yr = [v["model"] for v in {int(y): dict(model=roc_auc_score(g["y"], g["model"])) for y, g in P.groupby("year")}.values()]
    return dict(benchmark=bench, best_rule=best_rule, by_crop=by_crop, skipped=skipped, operating_points=ops, decision_rule=FLAG_RULE,
                test_years=sorted(int(y) for y in P["year"].unique()),
                year_spread=dict(min=round(float(min(yr)), 4), max=round(float(max(yr)), 4), sd=round(float(np.std(yr)), 4)),
                note="Out-of-time records only (each year scored by a model trained on earlier years). Flags are ranked within each test year; "
                     "Brier skill per crop is against the earlier-year disruption rate of all crops (the climatology column).")

SEV_CLIP, SEV_DEFAULT, SEV_MIN_N = (15, 60), 25.0, 5

def _sev_table(rec, by="state"):
    """Severity as the network uses it: median shortfall % of disrupted records, clipped to SEV_CLIP."""
    d = rec[rec["disrupted"] == 1]
    return d.groupby(by)["shortfall_pct"].median().clip(*SEV_CLIP)

def severity_check(df, P, crop="Rice"):
    """Out-of-time check of the severity step and of risk = probability x severity (the ABS input), for one crop.
    For each test year Y: severity per state is estimated from disrupted records of years before Y only (as
    risk_tables() does, median shortfall clipped to SEV_CLIP; fallback the pooled median of earlier years) and compared
    with the shortfall actually seen in year Y. Baselines: one pooled median for all states, and the fixed SEV_DEFAULT.
    Expected loss: out-of-time model probability x estimated severity, per state-year, against the observed mean loss
    (share of records disrupted x their mean shortfall); compared with the state's past disruption rate x severity."""
    from scipy.stats import spearmanr
    r = df[(df["crop"].str.lower() == crop.lower()) & np.isfinite(df["shortfall_pct"])]
    Pc = P[(P["crop"].str.lower() == crop.lower()) & np.isfinite(P["shortfall"])]
    rec, sy = [], []
    for yr in sorted(Pc["year"].unique()):
        past, now = r[r["year"] < yr], Pc[Pc["year"] == yr]
        pooled = float(np.clip(past.loc[past["disrupted"] == 1, "shortfall_pct"].median(), *SEV_CLIP)) if (past["disrupted"] == 1).any() else SEV_DEFAULT
        sev = _sev_table(past).reindex(now["state"].unique()).fillna(pooled)
        rate = past.groupby("state")["disrupted"].mean().reindex(now["state"].unique()).fillna(past["disrupted"].mean())
        d = now[now["y"] == 1]
        if len(d):
            rec.append(pd.DataFrame(dict(year=int(yr), state=d["state"].values, actual=d["shortfall"].values,
                                         state_est=sev.reindex(d["state"]).values, pooled=pooled, fixed=SEV_DEFAULT)))
        for st, g in now.groupby("state"):
            if len(g) < SEV_MIN_N: continue
            hit = g[g["y"] == 1]
            sy.append(dict(year=int(yr), state=st, n=int(len(g)), observed_loss=float(g["y"].mean() * (hit["shortfall"].mean() if len(hit) else 0.0)),
                           model_x_sev=float(g["model"].mean() * sev[st]), history_x_sev=float(rate[st] * sev[st]),
                           sev_est=float(sev[st]), sev_actual=float(np.clip(hit["shortfall"].median(), *SEV_CLIP)) if len(hit) >= SEV_MIN_N else None))
    R = pd.concat(rec, ignore_index=True) if rec else pd.DataFrame(); S = pd.DataFrame(sy)
    if R.empty or S.empty: return None
    mae = lambda e: round(float(np.mean(np.abs(e))), 2)
    sev_rec = {k: dict(mae=mae(R[k] - R["actual"]), bias=round(float(np.mean(R[k] - R["actual"])), 2)) for k in ("state_est", "pooled", "fixed")}
    T = S.dropna(subset=["sev_actual"])
    rho = lambda a, b: round(float(spearmanr(a, b)[0]), 3) if len(a) >= 5 and np.std(a) > 0 and np.std(b) > 0 else None
    sev_sy = dict(n_state_years=int(len(T)), mae=mae(T["sev_est"] - T["sev_actual"]), spearman=rho(T["sev_est"], T["sev_actual"]),
                  mae_pooled=mae(T["sev_actual"] - T["sev_actual"].median()))
    by_year = {int(y): dict(spearman=rho(g["sev_est"], g["sev_actual"]), n=int(len(g))) for y, g in T.groupby("year")}
    el = {k: dict(spearman=rho(S[k], S["observed_loss"]), mae_pct_points=mae(S[k] - S["observed_loss"]), mean=round(float(S[k].mean()), 3))
          for k in ("model_x_sev", "history_x_sev")}
    el_year = {int(y): dict(model_x_sev=rho(g["model_x_sev"], g["observed_loss"]), history_x_sev=rho(g["history_x_sev"], g["observed_loss"]), n=int(len(g)))
               for y, g in S.groupby("year")}
    ranks = S.groupby("state")[["model_x_sev", "observed_loss"]].mean()
    return _nan_none(dict(crop=crop, clip=list(SEV_CLIP), default=SEV_DEFAULT, min_records=SEV_MIN_N, n_disrupted_records=int(len(R)),
                records=dict(labels={"state_est": "State median of earlier years (used)", "pooled": "One median for all states", "fixed": f"Fixed {SEV_DEFAULT:g}%"}, **sev_rec),
                state_years=dict(**sev_sy, by_year=by_year),
                expected_loss=dict(n_state_years=int(len(S)), observed_mean=round(float(S["observed_loss"].mean()), 3), by_year=el_year,
                                   labels={"model_x_sev": "Model probability x severity (ABS input)", "history_x_sev": "Past disruption rate x severity"}, **el),
                state_rank_spearman=rho(ranks["model_x_sev"], ranks["observed_loss"]), n_states=int(len(ranks)),
                note="Severity is estimated from earlier years only; losses are % of the normal yield. The network itself uses severities from all years (risk_tables)."))

def _nan_none(o):
    """NaN (too few records for a statistic) -> None, so the JSON stays valid."""
    if isinstance(o, dict): return {k: _nan_none(v) for k, v in o.items()}
    if isinstance(o, list): return [_nan_none(v) for v in o]
    return None if isinstance(o, float) and not math.isfinite(o) else o

def _model(seed):
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="auc", random_state=seed, n_jobs=2)

def _rf(seed):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=seed)

FINAL_MODELS = {"xgboost": (_model, False), "random_forest": (_rf, True)}    # name -> (constructor, impute missing rain)
FINAL = "xgboost"     # set from config.json india.final_model by set_final_model() (the pipeline uses random_forest)

def set_final_model(name):
    """Choose the model behind the risk scores, backtest and lookup. Both are always compared in evaluate()."""
    global FINAL
    if name not in FINAL_MODELS: raise ValueError(f"final_model must be one of {sorted(FINAL_MODELS)}, not {name!r}")
    FINAL = name

def _final(seed):
    return FINAL_MODELS[FINAL][0](seed)

def _fdesign(df, enc=None, rain=True):
    return design(df, enc, rain=rain, impute=FINAL_MODELS[FINAL][1])

SHAP_RF_N, SHAP_RF_MIN_STATE, SHAP_RF_BG = 1200, 40, 100     # Random Forest: explained sample, per-state floor, background rows

def _shap_contribs(m, X, te, Xtr=None, seed=42):
    """Per-record SHAP values (n x columns), base value, model output, units, the explained rows and their weights.
    XGBoost: exact path-dependent TreeSHAP from the booster (pred_contribs), log-odds, every held-out record.
    Random Forest: shap.TreeExplainer, interventional, in probability units, against SHAP_RF_BG training rows. The
    forest's trees are about 100 levels deep, where the path-dependent algorithm is numerically unstable and takes
    seconds per record, so a state-stratified sample is explained (at least SHAP_RF_MIN_STATE records per state, about
    SHAP_RF_N in all) and weighted back to the held-out set. Interventional values are exact for the forest and add up
    to its probability minus the background mean."""
    if FINAL == "xgboost":
        from xgboost import DMatrix
        C = m.get_booster().predict(DMatrix(X), pred_contribs=True)
        return C[:, :-1], float(C[0, -1]), C.sum(1), "log-odds", np.arange(len(te)), np.ones(len(te)), \
            float(np.abs(C.sum(1) - m.predict(X, output_margin=True)).max())
    import shap
    rng = np.random.default_rng(seed); pos = np.arange(len(te)); idx, w = [], []
    for _, g in pd.Series(pos).groupby(te["state"].values):
        k = min(len(g), max(SHAP_RF_MIN_STATE, int(round(SHAP_RF_N * len(g) / len(te)))))
        idx += list(rng.choice(g.values, k, replace=False)); w += [len(g) / k] * k
    idx = np.array(idx); w = np.array(w) / np.sum(w) * len(idx)
    bg = Xtr[rng.choice(Xtr.shape[0], min(SHAP_RF_BG, Xtr.shape[0]), replace=False)]
    dense = lambda M: (M.toarray() if sparse.issparse(M) else np.asarray(M)).astype(np.float64)
    ex = shap.TreeExplainer(m, data=dense(bg), feature_perturbation="interventional", model_output="probability")
    Xs = dense(X[idx]); sv = np.asarray(ex.shap_values(Xs, check_additivity=False))
    sv = sv[..., 1] if sv.ndim == 3 else sv                       # class 1 = disrupted
    base = float(np.atleast_1d(ex.expected_value)[-1]); out = base + sv.sum(1)
    return sv, base, out, "probability", idx, w, float(np.abs(out - m.predict_proba(Xs)[:, 1]).max())

def shap_summary(m, enc, te, X, bins=8, Xtr=None, seed=42):
    """SHAP explanation of the final model on held-out records. Per record, the group values plus the base value add
    up to the model output (log-odds for XGBoost, probability for the Random Forest). Returns global importance (mean
    |SHAP| per group, weighted back to the held-out set), per-state mean SHAP per group (signed: positive pushes the
    state's risk above the average record) and binned dependence curves."""
    C, base, out, units, idx, w, err = _shap_contribs(m, X, te, Xtr, seed)
    te = te.iloc[idx]; grp = column_groups(enc, X.shape[1])
    G = pd.DataFrame({g: C[:, grp == g].sum(1) for g in GROUPS if (grp == g).any()}, index=te.index)
    imp = G.abs().mul(w, axis=0).sum() / w.sum(); share = imp / imp.sum()
    S = G.assign(state=te["state"].values, output=out).groupby("state")
    by_state = [dict(state=st, n=int(len(g)), mean_output=round(float(g["output"].mean()), 4), **{k: round(float(g[k].mean()), 4) for k in G})
                for st, g in S if len(g) >= 30]
    def dep(xcol, gcol, lo, hi):
        if gcol not in G or xcol not in te: return []
        x = te[xcol].clip(lo, hi); ok = x.notna()
        if ok.sum() < bins * 20: return []
        q = pd.qcut(x[ok], bins, duplicates="drop")
        d = pd.DataFrame(dict(x=x[ok], s=G.loc[ok, gcol])).groupby(q, observed=True).agg(x=("x", "median"), s=("s", "mean"), n=("s", "size"))
        return [dict(x=round(float(r.x), 3), shap=round(float(r.s), 4), n=int(r.n)) for r in d.itertuples()]
    method = ("exact TreeSHAP (XGBoost pred_contribs), every held-out record" if FINAL == "xgboost" else
              f"shap.TreeExplainer, interventional, {len(idx)} held-out records stratified by state and weighted back, {SHAP_RF_BG} background training records")
    return dict(model=FINAL, units=units, method=method, base_value=round(base, 4), n=int(len(idx)), n_heldout=int(X.shape[0]),
                groups=GROUPS, mean_abs={k: round(float(v), 4) for k, v in imp.items()}, share={k: round(float(v), 4) for k, v in share.items()},
                additivity_max_err=round(err, 6), by_state=sorted(by_state, key=lambda r: -r["mean_output"]),
                dependence=dict(last_year=dep("prev_ratio", "last_year", 0, 2), rain=dep("rain_dep_pct", "rain", -100, 200)))

def train(df, seed=42, temporal_from=None):
    """Random 80/20 split (the headline, optimistic) and, if temporal_from is set, train-on-past / test-on-future."""
    tr, te = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["disrupted"])
    X, enc = _fdesign(tr); m = _final(seed).fit(X, tr["disrupted"])
    Xt, _ = _fdesign(te, enc); p = m.predict_proba(Xt)[:, 1]
    out = dict(model=m, enc=enc, metrics=dict(n=len(df), disruption_rate=float(df["disrupted"].mean()), roc_auc_random_split=float(roc_auc_score(te["disrupted"], p)),
                                              final_model=FINAL))
    out["metrics"]["shap"] = shap_summary(m, enc, te, Xt, Xtr=X, seed=seed)      # explains the same held-out predictions the network uses
    preds = te.assign(pred=p)
    if temporal_from:
        a, b = df[df.year < temporal_from], df[df.year >= temporal_from]
        if len(a) and len(b) and b["disrupted"].nunique() == 2:
            Xa, e2 = _fdesign(a); mt = _final(seed).fit(Xa, a["disrupted"]); Xb, _ = _fdesign(b, e2)
            out["metrics"]["roc_auc_temporal"] = float(roc_auc_score(b["disrupted"], mt.predict_proba(Xb)[:, 1])); out["metrics"]["temporal_from"] = int(temporal_from)
        bt = backtest(df, temporal_from, seed)
        out["metrics"]["backtest_by_year"] = bt; out["metrics"]["backtest_mean"] = round(float(np.mean(list(bt.values()))), 4) if bt else None
        has_rain = all(c in df for c in RAIN) and df[RAIN[0]].notna().any()
        out["metrics"]["uses_rain"] = bool(has_rain)
        if has_rain:
            out["metrics"]["rain_coverage"] = round(float(df[RAIN[0]].notna().mean()), 4)
            b0 = backtest(df, temporal_from, seed, rain=False)
            out["metrics"]["backtest_by_year_no_rain"] = b0; out["metrics"]["backtest_mean_no_rain"] = round(float(np.mean(list(b0.values()))), 4) if b0 else None
        out["metrics"]["evaluation"] = evaluate(df, temporal_from, seed)     # naive baselines with CIs, and calibration
    out["preds"] = preds
    return out

def oof_predict(df, k=5, seed=42):
    """Out-of-fold probability for every record: each record is scored by a model that never saw it."""
    from sklearn.model_selection import StratifiedKFold
    p = np.zeros(len(df))
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(df, df["disrupted"]):
        a, b = df.iloc[tr], df.iloc[te]
        X, enc = _fdesign(a); m = _final(seed).fit(X, a["disrupted"]); Xt, _ = _fdesign(b, enc)
        p[te] = m.predict_proba(Xt)[:, 1]
    out = df.assign(pred=p)
    return out, float(roc_auc_score(out["disrupted"], out["pred"]))

def _slug(s):
    return "".join(c if c.isalnum() else "-" for c in str(s).lower()).strip("-")

def _num(x, nd):
    try: x = float(x)
    except (TypeError, ValueError): return None
    if not math.isfinite(x): return None
    return int(round(x)) if nd == 0 else round(x, nd)

def map_table(oof):
    """District map summary: for each UPAg district, mean out-of-fold probability and record count per
    crop-season series. The page weights these by n when a filter covers several series."""
    crops = sorted(oof["crop"].unique()); seasons = sorted(oof["season"].unique())
    ci = {c: i for i, c in enumerate(crops)}; si = {s: i for i, s in enumerate(seasons)}
    g = oof.groupby(["state", "district", "crop", "season"])["pred"].agg(["mean", "size"]).reset_index()
    d = {}
    for r in g.itertuples():
        d.setdefault(f"{r.state}|{r.district}", []).append([ci[r.crop], si[r.season], round(float(r.mean), 4), int(r.size)])
    return dict(crops=crops, seasons=seasons, mean_p=round(float(oof["pred"].mean()), 4), d=d)

def lookup_tables(oof, auc):
    """Risk lookup for the dashboard: an index of states plus one document per state
    (districts -> crop/season series -> yearly history). Every probability is out-of-fold."""
    def agg(g):
        return dict(n=int(len(g)), disruptions=int(g["disrupted"].sum()), mean_p=round(float(g["pred"].mean()), 4))
    docs, states = {}, []
    for st, g in oof.groupby("state"):
        dists = []
        for dname, gd in g.groupby("district"):
            crops = []
            for (cr, se), gc in gd.groupby(["crop", "season"]):
                gc = gc.sort_values("year"); dy = gc.loc[gc["disrupted"] == 1, "year"]
                crops.append(dict(crop=cr, season=se, **agg(gc), last_disrupted=int(dy.max()) if len(dy) else None,
                                  hist=[[int(r.year), _num(r.shortfall_pct, 1), int(r.disrupted), round(float(r.pred), 3),   # None: baseline yield is 0
                                         _num(getattr(r, "yld", None), 2), _num(r.production, 0), _num(getattr(r, "rain_dep_pct", None), 1)] for r in gc.rename(columns={"yield": "yld"}).itertuples()]))
                # hist row: year, shortfall %, disrupted, out-of-fold p, yield t/ha, production t, season rain departure %
            crops.sort(key=lambda c: -c["mean_p"])
            dists.append(dict(district=dname, **agg(gd), crops=crops))
        dists.sort(key=lambda d: -d["mean_p"])
        slug = _slug(st)
        docs[slug] = dict(state=st, **agg(g), districts=dists)
        states.append(dict(state=st, doc=slug, n_districts=len(dists), **agg(g)))
    states.sort(key=lambda s: -s["mean_p"])
    index = dict(states=states, n=int(len(oof)), mean_p=round(float(oof["pred"].mean()), 4), oof_roc_auc=round(auc, 4),
                 year_min=int(oof["year"].min()), year_max=int(oof["year"].max()))
    return index, docs

NETWORK_CROPS = ("Rice", "Wheat")     # crops with a supply network (rice: CFPP paddy; wheat: RMS procurement)

def _network_table(preds, crop):
    """Per state, for one crop: mean held-out probability and median shortfall in disruption years (the ABS inputs)."""
    r = preds[preds["crop"].str.lower() == crop.lower()]
    net = r.groupby("state").agg(p_disrupt=("pred", "mean"), n=("pred", "size"))
    sev = (_sev_table(r) / 100).rename("sev")
    net = net.join(sev); net["sev"] = net["sev"].fillna(SEV_DEFAULT / 100)
    return json.loads(net.round(4).reset_index().to_json(orient="records"))

def risk_tables(preds, crop_for_network="Rice"):
    """Dashboard tables from HELD-OUT predictions (records the model never trained on). Not forecasts.
    network = the rice table (kept for the rice network); network_by_crop has one table per crop in NETWORK_CROPS."""
    st = preds.groupby("state").agg(n=("pred", "size"), disruptions=("disrupted", "sum"), mean_p=("pred", "mean")).reset_index().sort_values("mean_p", ascending=False)
    by = {c: _network_table(preds, c) for c in dict.fromkeys((crop_for_network,) + NETWORK_CROPS)}
    return dict(states=json.loads(st.round(4).to_json(orient="records")), network=by[crop_for_network], network_by_crop=by,
                global_mean_p=float(preds["pred"].mean()))
