"""Turn raw live files into what the dashboard needs. Thresholds are stated in the output."""
import math
from common import read, write_source, now, OUT
import json, os

HEAVY_MM, VERY_HEAVY_MM = 64.5, 115.6     # IMD 24-hour rainfall categories
SURGE_RATIO = 2.0                          # assumption: forecast river discharge >= 2x the past-week mean
DRIVE_HOURS_PER_DAY = 10                   # assumption for truck transit days

def _next7(a):  return [x for x in a[7:14] if x is not None]
def _past7(a):  return [x for x in a[:7] if x is not None]

def state_live(net):
    w = (read("live", "weather") or {}).get("data") or {}
    f = (read("live", "flood") or {}).get("data") or {}
    out = []
    for o in net["origins"]:
        s = o["state"]; row = {"state": s, "p_disrupt": o["p_disrupt"], "sev": o["sev"], "alerts": []}
        if s in w:
            r = w[s]["rain_mm"]; n7 = _next7(r)
            row.update(rain_past7_mm=round(sum(_past7(r)), 1), rain_next7_mm=round(sum(n7), 1), max_day_next7_mm=round(max(n7), 1) if n7 else None,
                       tmax_next7_c=round(max([x for x in w[s]["tmax_c"][7:14] if x is not None] or [0]), 1))
            if n7 and max(n7) >= HEAVY_MM:
                day = 7 + [i for i, x in enumerate(r[7:14]) if x is not None and x >= HEAVY_MM][0]
                row["alerts"].append({"type": "heavy_rain", "level": "very heavy" if max(n7) >= VERY_HEAVY_MM else "heavy",
                                      "days_ahead": day - 7, "detail": f"{max(n7):.0f} mm in one day forecast"})
        if s in f:
            q = f[s]["discharge"]; past = [x for x in q[:7] if x is not None]
            fut = [x for x in (f[s].get("discharge_max") or q)[7:] if x is not None]
            if past and fut and sum(past) > 0:
                ratio = max(fut) / (sum(past) / len(past)); row["river_surge_ratio"] = round(ratio, 2)
                if ratio >= SURGE_RATIO:
                    row["alerts"].append({"type": "river_surge", "level": "watch", "days_ahead": None, "detail": f"forecast river discharge {ratio:.1f}x the past-week mean"})
        out.append(row)
    return {"generated_at": now(), "thresholds": {"heavy_rain_mm_per_day": HEAVY_MM, "very_heavy_mm_per_day": VERY_HEAVY_MM, "river_surge_ratio": SURGE_RATIO,
            "note": "Rain categories follow IMD. The surge ratio and the way alerts map to scenarios are assumptions, not validated."}, "states": out}

def network_live(net, source="routes"):
    r = (read("live", source) or {}).get("data")
    if not r:
        return None
    if any(o["state"] not in r["origins"] for o in net["origins"]) or any(h["hub"] not in r["hubs"] for h in net["hubs"]):
        return None                       # routes fetched for another set of states or hubs
    oi = {s: i for i, s in enumerate(r["origins"])}; hi = {h: j for j, h in enumerate(r["hubs"])}
    km, lag, miss = [], [], 0
    for o in net["origins"]:
        rk, rl = [], []
        for h in net["hubs"]:
            k = r["km"][oi[o["state"]]][hi[h["hub"]]]; hrs = r["hours"][oi[o["state"]]][hi[h["hub"]]]
            if k is None or hrs is None: miss += 1; rk.append(None); rl.append(None); continue
            rk.append(k); rl.append(max(1, math.ceil(hrs / DRIVE_HOURS_PER_DAY)))
        km.append(rk); lag.append(rl)
    return {"generated_at": now(), "origins": [o["state"] for o in net["origins"]], "hubs": [h["hub"] for h in net["hubs"]], "km": km, "lag_days": lag,
            "missing_pairs": miss, "assumption": f"driving hours divided by {DRIVE_HOURS_PER_DAY} h per day, rounded up (minimum 1 day)"}

def run(net):
    for name, obj in (("state_live", state_live(net)), ("network_live", network_live(net))):
        if obj is None: continue
        os.makedirs(os.path.join(OUT, "derived"), exist_ok=True)
        json.dump(obj, open(os.path.join(OUT, "derived", name + ".json"), "w"), indent=1)
    wf = os.path.join(OUT, "static", "network_inputs_wheat.json")
    if os.path.exists(wf):
        w = network_live(json.load(open(wf)), "routes_wheat")
        if w is not None: json.dump(w, open(os.path.join(OUT, "derived", "network_live_wheat.json"), "w"), indent=1)
