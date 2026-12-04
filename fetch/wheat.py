"""Wheat procurement, collected for a possible later wheat simulation. Nothing in the model reads these files yet.

Two public sources, no login:
  procurement  data.gov.in API (same DATA_GOV_IN_API_KEY as the mandi prices): state-wise wheat procured for the
               central pool, RMS 2020-21 to 2024-25, from Rajya Sabha answers. Government Open Data License - India.
  cfpp_d1      CFPP "Procurement of Rabi Cereals - D1 (Wheat)" table (https://cfpp.nic.in/cfppui/reports/reportsdata.html),
               current season only. Each run adds the day's figures to a kept history, so runs through April-June
               build the state procurement curve that no source publishes.

Output: site/data/wheat/<name>.json (committed with the other data, so the CFPP history survives between runs).
As with every source: a failure keeps the last good copy, marked stale; nothing is estimated or filled in.
"""
import html, re, time, urllib.request
from common import http_json, write_source, read, NotConfigured, UA
import os

KIND = "wheat"
API = "https://api.data.gov.in/resource/"
# resource id -> what it is (checked 4 Dec 2026)
RESOURCES = {
    "235a38be-4e75-43f0-9b50-3f5cca09d2ad": "State/UT-wise Details of Procurement of Wheat RMS 2020-21 to 2023-24 (Rajya Sabha)",
    "4a42ba79-7de9-4a74-87c1-be3aec555019": "State/UT-wise wheat procured by State agencies and FCI for Central Pool, RMS 2022-23 to 2024-25 (Rajya Sabha)",
}
CFPP_D1 = "https://cfpp.nic.in/cfppui/reports/reportsdata.html"
_SEASON = re.compile(r"^rms_(\d{4})_(\d{2})(?:___procurement__lmt_)?$")   # procurement columns only, not MSP value
_TOTAL = re.compile(r"total", re.I)
SPELLING = {"Uttrakhand": "Uttarakhand"}   # same state spelt two ways in the source tables

def _num(v):
    if v is None: return None
    s = str(v).replace(",", "").strip()
    if s in ("", "-", "NA", "N.A."): return None
    try: return float(s)
    except ValueError: return None

def long_rows(rid, recs):
    """A data.gov.in table (one column per season) as rows {state, rms, lmt, resource}. Totals are left out."""
    out = []
    for r in recs:
        st = (r.get("state_ut") or r.get("states_ut") or "").strip()
        if not st or _TOTAL.search(st): continue
        st = SPELLING.get(st, st)
        for k, v in r.items():
            m = _SEASON.match(k)
            if m and _num(v) is not None:
                out.append({"state": st, "rms": f"{m.group(1)}-{m.group(2)}", "lmt": _num(v), "resource": rid})
    return out

def merge(rows):
    """One value per state and season. Where two tables give the same state and season, both must agree (0.01 LMT);
    a disagreement is listed, not settled by choosing one."""
    by, conflicts = {}, []
    for r in rows:
        k = (r["state"], r["rms"])
        if k in by and round(abs(by[k]["lmt"] - r["lmt"]), 6) > 0.01:
            conflicts.append({"state": r["state"], "rms": r["rms"], "values": {by[k]["resource"]: by[k]["lmt"], r["resource"]: r["lmt"]}})
        by.setdefault(k, r)
    return [by[k] for k in sorted(by)], conflicts

def procurement():
    key = os.environ.get("DATA_GOV_IN_API_KEY")
    if not key:
        raise NotConfigured("DATA_GOV_IN_API_KEY is not set. Get a free key at data.gov.in and add it as a repository secret.")
    rows, srcs = [], []
    for rid, title in RESOURCES.items():
        d = http_json(API + rid, {"api-key": key, "format": "json", "limit": 500})
        recs = d.get("records") or []
        if not recs: raise RuntimeError(f"{rid}: API answered with no records ({d.get('message') or d.get('status')})")
        if int(d.get("total") or 0) > len(recs):
            raise RuntimeError(f"{rid}: got {len(recs)} of {d.get('total')} records (key limited?)")
        rows += long_rows(rid, recs)
        srcs.append({"resource": rid, "title": d.get("title") or title, "updated": d.get("updated_date"), "n_records": len(recs)})
    data, conflicts = merge(rows)
    if not data: raise RuntimeError("no state-season procurement values found in the tables")
    return {"unit": "LMT (lakh tonnes)", "sources": srcs, "licence": "Government Open Data License - India",
            "rows": data, "conflicts": conflicts}

# --- CFPP D1 (wheat) daily table ------------------------------------------------------------------------------------
def http_text(url, retries=3, timeout=60):
    last = None
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            last = e; time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"{url}: {last}")

def _cells(tr):
    return [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c))).strip()
            for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S | re.I)]

def _date(s):
    m = re.match(r"(\d{2})/(\d{2})/(\d{4})$", s or "")
    return f"{m.group(3)}-{m.group(2)}-{m.group(1)}" if m else None

def parse_d1(page):
    """Rows of the "D1 (Wheat)" table: S.No., State, Estimate (LMT), Day's procurement (t), Progressive (t), Position as on."""
    i = page.find("D1 (Wheat)")
    if i < 0: raise RuntimeError("D1 (Wheat) table not found on the page (layout changed?)")
    seg = page[i:]; j = seg.find("</table>"); seg = seg[: j if j > 0 else len(seg)]
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", seg, re.S | re.I):
        c = _cells(tr)
        if len(c) != 6 or not c[0].isdigit(): continue
        st = c[1].replace("*", "").strip()
        asof = _date(c[5])
        rows.append({"state": st, "estimate_lmt": _num(c[2]), "day_t": _num(c[3]), "progressive_t": _num(c[4]),
                     "as_on": asof, "rms": f"{asof[:4]}-{(int(asof[:4]) + 1) % 100:02d}" if asof else None,
                     "flag": "*" in c[1]})
    if not rows: raise RuntimeError("D1 (Wheat) table found but no state rows could be read")
    m = re.search(r"Last Updated:\s*(?:<[^>]+>\s*)*([0-9]{2}-[0-9]{2}-[0-9]{4}[^<]*)", page)
    return {"last_updated": m.group(1).strip() if m else None, "rows": rows}

def add_history(prev, snap):
    """Keep one row per (state, as_on): the CFPP table only shows today's position, so the history is the curve."""
    hist = {(r["state"], r["as_on"]): r for r in (prev or {}).get("history", [])}
    for r in snap["rows"]:
        if r["as_on"]: hist[(r["state"], r["as_on"])] = {k: r[k] for k in ("state", "rms", "as_on", "estimate_lmt", "progressive_t")}
    return {"unit": "tonnes (estimate in LMT)", "last_updated": snap["last_updated"], "latest": snap["rows"],
            "history": [hist[k] for k in sorted(hist)]}

def cfpp_d1():
    snap = parse_d1(http_text(CFPP_D1))
    return add_history((read(KIND, "cfpp_d1") or {}).get("data"), snap)

def run():
    for name, url, fn in (("procurement", API + "{" + ",".join(RESOURCES) + "}", procurement), ("cfpp_d1", CFPP_D1, cfpp_d1)):
        r = write_source(name, url, fn, kind=KIND)
        print(f"wheat/{name:11s} {r['status']:15s} {r['error'] or ''}")
