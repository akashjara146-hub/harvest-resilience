"""Live sources. Each function returns plain data or raises. No defaults, no fallbacks."""
import os, math, statistics
from common import http_json, NotConfigured

# Open-Meteo sometimes times out its TLS handshake for a minute or two from GitHub's runners: 5 attempts over about 2 minutes
SLOW_OK = dict(retries=5, timeout=60, backoff=12)

def weather(points):
    """Open-Meteo forecast: past 7 days + next 16 days of rain, max temperature, reference ET."""
    p = http_json("https://api.open-meteo.com/v1/forecast", {
        "latitude": ",".join(str(x["lat"]) for x in points), "longitude": ",".join(str(x["lon"]) for x in points),
        "daily": "precipitation_sum,temperature_2m_max,et0_fao_evapotranspiration", "past_days": 7, "forecast_days": 16,
        "timezone": "Asia/Kolkata"}, **SLOW_OK)
    p = p if isinstance(p, list) else [p]
    out = {}
    for pt, r in zip(points, p):
        d = r["daily"]; t = d["time"]
        out[pt["state"]] = {"dates": t, "rain_mm": d["precipitation_sum"], "tmax_c": d["temperature_2m_max"], "et0_mm": d["et0_fao_evapotranspiration"]}
    return out

def flood(points):
    """Open-Meteo flood API (GloFAS river discharge at the nearest river cell to the point)."""
    p = http_json("https://flood-api.open-meteo.com/v1/flood", {
        "latitude": ",".join(str(x["lat"]) for x in points), "longitude": ",".join(str(x["lon"]) for x in points),
        "daily": "river_discharge,river_discharge_max", "past_days": 7, "forecast_days": 16}, **SLOW_OK)
    p = p if isinstance(p, list) else [p]
    out = {}
    for pt, r in zip(points, p):
        d = r["daily"]
        out[pt["state"]] = {"dates": d["time"], "discharge": d["river_discharge"], "discharge_max": d.get("river_discharge_max")}
    return out

def routes(origins, hubs):
    """OSRM public demo server: driving distance and time for every origin -> hub pair, one table call."""
    coords = ";".join(f'{o["lon"]},{o["lat"]}' for o in origins + hubs)
    n = len(origins)
    url = "https://router.project-osrm.org/table/v1/driving/" + coords
    r = http_json(url, {"sources": ";".join(map(str, range(n))), "destinations": ";".join(str(n + j) for j in range(len(hubs))), "annotations": "distance,duration"})
    if r.get("code") != "Ok":
        raise RuntimeError("OSRM returned " + str(r.get("code")))
    return {"origins": [o["state"] for o in origins], "hubs": [h["hub"] for h in hubs],
            "km": [[None if v is None else round(v / 1000, 1) for v in row] for row in r["distances"]],
            "hours": [[None if v is None else round(v / 3600, 2) for v in row] for row in r["durations"]]}

AGMARK = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"
def mandi(commodities=("Paddy(Dhan)(Common)", "Rice", "Wheat"), pages=5):
    """Agmarknet daily mandi prices through data.gov.in (needs a free API key in DATA_GOV_IN_API_KEY).
    One row per state and commodity (median across markets); 'districts' holds the same per district, for the farmer panel."""
    key = os.environ.get("DATA_GOV_IN_API_KEY")
    if not key:
        raise NotConfigured("DATA_GOV_IN_API_KEY is not set. Get a free key at data.gov.in and add it as a repository secret.")
    rows, limit = [], 1000
    for c in commodities:
        for page in range(pages):                    # a busy day can have more than 1,000 rows for one commodity
            r = http_json(AGMARK, {"api-key": key, "format": "json", "limit": limit, "offset": page * limit, "filters[commodity]": c})
            recs = r.get("records", [])
            for x in recs:
                try:
                    rows.append({"state": x["state"], "district": x.get("district") or "", "market": x["market"], "commodity": c, "date": x["arrival_date"], "modal": float(x["modal_price"])})
                except (KeyError, ValueError, TypeError):
                    continue
            if len(recs) < limit: break
    if not rows:
        raise RuntimeError("API answered but returned no usable price rows")
    newest = lambda v: max((x["date"] for x in v), key=lambda d: d.split("/")[::-1])   # dates are dd/mm/yyyy: compare as yyyy, mm, dd
    agg = lambda v: {"n_markets": len({x["market"] for x in v}), "median_modal_rs_per_quintal": statistics.median(x["modal"] for x in v), "latest_date": newest(v)}
    out = {}
    for r in rows:
        out.setdefault((r["state"], r["commodity"]), []).append(r)
    res = []
    for (s, c), v in sorted(out.items()):
        dist = {}
        for x in v:
            if x["district"]: dist.setdefault(x["district"], []).append(x)
        res.append({"state": s, "commodity": c, **agg(v), "districts": [{"district": d, **agg(w)} for d, w in sorted(dist.items())]})
    return res

def reports():
    """Newest crop-situation reports: Agriculture Dept JSON index and the UPAg report catalogue (titles and dates only)."""
    a = http_json("https://agriwelfare.gov.in/api/cwwg/crop-situation")
    items = a if isinstance(a, list) else a.get("data", [])
    items = sorted(items, key=lambda x: x.get("publishDate", ""), reverse=True)[:5]
    return {"cwwg": [{"title": x.get("title"), "published": x.get("publishDate"), "file": x.get("fileUrl")} for x in items]}

def worldbank():
    """World Bank API: India logistics performance and road/rural indicators (latest non-empty value)."""
    ind = {"LP.LPI.OVRL.XQ": "Logistics Performance Index (1-5)", "LP.LPI.INFR.XQ": "LPI: infrastructure quality", "IS.ROD.PAVE.ZS": "Paved roads, % of roads", "SP.RUR.TOTL.ZS": "Rural population, % of total"}
    out = {}
    for code, label in ind.items():
        r = http_json(f"https://api.worldbank.org/v2/country/IND/indicator/{code}", {"format": "json", "per_page": 30, "mrnev": 1})
        rows = [x for x in (r[1] if len(r) > 1 and r[1] else []) if x.get("value") is not None]
        if rows:
            out[code] = {"label": label, "year": int(rows[0]["date"]), "value": rows[0]["value"]}
    if not out:
        raise RuntimeError("no indicators returned")
    return out
