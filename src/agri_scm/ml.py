"""Stage 1: disruption-risk model (reference implementation of the documented method).

Label: a record is a disruption when its yield is more than THR below the median of EARLIER years of the same series
(series = geography x crop x season). Only earlier years are used, so the label and every feature are leakage-safe.
Features: one-hot geography / crop / season, calendar year, log area, last year's yield relative to the baseline.

NOTE: written from the project's documented method and tested on synthetic data. Compare its numbers with the figures in
your earlier package (India v4.1: ROC-AUC 0.886 random split, about 0.78-0.81 temporal) before relying on it."""
import json
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score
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
    return df[df["n_prev"] >= min_history].reset_index(drop=True)

CATS = ["state", "district", "crop", "season"]
def design(df, enc=None):
    if enc is None:
        enc = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(df[CATS])
    num = np.column_stack([df["year"], np.log1p(df["area"]), df["prev_ratio"].fillna(1.0).clip(0, 5)]).astype(np.float32)
    return sparse.hstack([enc.transform(df[CATS]), sparse.csr_matrix(num)]).tocsr(), enc

def _model(seed):
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="auc", random_state=seed, n_jobs=2)

def train(df, seed=42, temporal_from=None):
    """Random 80/20 split (the headline, optimistic) and, if temporal_from is set, train-on-past / test-on-future."""
    tr, te = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["disrupted"])
    X, enc = design(tr); m = _model(seed).fit(X, tr["disrupted"])
    Xt, _ = design(te, enc); p = m.predict_proba(Xt)[:, 1]
    out = dict(model=m, enc=enc, metrics=dict(n=len(df), disruption_rate=float(df["disrupted"].mean()), roc_auc_random_split=float(roc_auc_score(te["disrupted"], p))))
    preds = te.assign(pred=p)
    if temporal_from:
        a, b = df[df.year < temporal_from], df[df.year >= temporal_from]
        if len(a) and len(b) and b["disrupted"].nunique() == 2:
            Xa, e2 = design(a); mt = _model(seed).fit(Xa, a["disrupted"]); Xb, _ = design(b, e2)
            out["metrics"]["roc_auc_temporal"] = float(roc_auc_score(b["disrupted"], mt.predict_proba(Xb)[:, 1])); out["metrics"]["temporal_from"] = int(temporal_from)
    out["preds"] = preds
    return out

def risk_tables(preds, crop_for_network="Rice"):
    """Dashboard tables from HELD-OUT predictions (records the model never trained on). Not forecasts."""
    st = preds.groupby("state").agg(n=("pred", "size"), disruptions=("disrupted", "sum"), mean_p=("pred", "mean")).reset_index().sort_values("mean_p", ascending=False)
    r = preds[preds["crop"].str.lower() == crop_for_network.lower()]
    net = r.groupby("state").agg(p_disrupt=("pred", "mean"), n=("pred", "size"))
    sev = (r[r["disrupted"] == 1].groupby("state")["shortfall_pct"].median().clip(15, 60) / 100).rename("sev")
    net = net.join(sev); net["sev"] = net["sev"].fillna(0.25)
    return dict(states=json.loads(st.round(4).to_json(orient="records")), network=json.loads(net.round(4).reset_index().to_json(orient="records")),
                global_mean_p=float(preds["pred"].mean()))
