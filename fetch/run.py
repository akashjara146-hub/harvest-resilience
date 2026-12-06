import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import write_source, OUT
import sources as S, derive

def main():
    net = json.load(open(os.path.join(OUT, "static", "network_inputs.json")))
    pts = [{"state": o["state"], "lat": o["lat"], "lon": o["lon"]} for o in net["origins"]]
    jobs = [("weather", "https://api.open-meteo.com/v1/forecast", lambda: S.weather(pts)),
            ("flood", "https://flood-api.open-meteo.com/v1/flood", lambda: S.flood(pts)),
            ("mandi", "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070", S.mandi),
            ("reports", "https://agriwelfare.gov.in/api/cwwg/crop-situation", S.reports),
            ("worldbank", "https://api.worldbank.org/v2/country/IND", S.worldbank)]
    only = set(sys.argv[1:])
    for name, url, fn in jobs:
        if only and name not in only: continue
        r = write_source(name, url, fn); print(f"{name:10s} {r['status']:15s} {r['error'] or ''}")
    # road routes change slowly: refetch only when asked or missing
    if not only or "routes" in only:
        r0 = os.path.exists(os.path.join(OUT, "live", "routes.json"))
        if not r0 or "routes" in only or os.environ.get("REFRESH_ROUTES"):
            r = write_source("routes", "https://router.project-osrm.org/table/v1/driving", lambda: S.routes(pts, [{"hub": h["hub"], "lat": h["lat"], "lon": h["lon"]} for h in net["hubs"]]))
            print(f"{'routes':10s} {r['status']:15s} {r['error'] or ''}")
    # wheat network: the same OSRM table for the wheat procuring states (written by the ML step)
    wf = os.path.join(OUT, "static", "network_inputs_wheat.json")
    if os.path.exists(wf) and (not only or "routes_wheat" in only):
        wnet = json.load(open(wf))
        if not os.path.exists(os.path.join(OUT, "live", "routes_wheat.json")) or "routes_wheat" in only or os.environ.get("REFRESH_ROUTES"):
            wp = [{"state": o["state"], "lat": o["lat"], "lon": o["lon"]} for o in wnet["origins"]]
            r = write_source("routes_wheat", "https://router.project-osrm.org/table/v1/driving", lambda: S.routes(wp, [{"hub": h["hub"], "lat": h["lat"], "lon": h["lon"]} for h in wnet["hubs"]]))
            print(f"{'routes_wheat':10s} {r['status']:15s} {r['error'] or ''}")
    # wheat procurement: collected only, not used by the model (see docs/wheat_data_requirements.md)
    if not only or "wheat" in only:
        import wheat; wheat.run()
    derive.run(net)
    # status index the dashboard reads first
    idx = {}
    for n in ("weather", "flood", "routes", "mandi", "reports", "worldbank", "imd", "cwc"):
        p = os.path.join(OUT, "live", n + ".json")
        if os.path.exists(p):
            d = json.load(open(p)); idx[n] = {k: d.get(k) for k in ("status", "fetched_at", "last_ok", "error", "url")}
    json.dump(idx, open(os.path.join(OUT, "live", "status.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
