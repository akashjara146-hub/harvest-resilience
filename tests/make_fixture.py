"""Builds a TEST-ONLY copy of the site with mocked API responses, to check the page renders. Never shipped."""
import os, sys, json, shutil, math
root = os.path.join(os.path.dirname(__file__), "..")
dst = sys.argv[1]; shutil.rmtree(dst, ignore_errors=True); shutil.copytree(os.path.join(root, "site"), dst)
os.environ["AGRI_LIVE_OUT"] = os.path.join(dst, "data"); os.environ["DATA_GOV_IN_API_KEY"] = "test"
sys.path.insert(0, os.path.join(root, "fetch"))
import common, sources, derive, run
net = json.load(open(os.path.join(dst, "data/static/network_inputs.json")))
O, H = net["origins"], net["hubs"]
def fake(url, params=None, **k):
    if "open-meteo.com/v1/forecast" in url:
        out = []
        for n, o in enumerate(O):
            rain = [0.0] * 7 + [2.0, 0, 80 if o["state"] == "Odisha" else 3, 0, 1, 0, 0] + [0] * 9
            out.append({"daily": {"time": list(range(23)), "precipitation_sum": rain, "temperature_2m_max": [31.0] * 23, "et0_fao_evapotranspiration": [4.0] * 23}})
        return out
    if "flood-api" in url:
        return [{"daily": {"time": list(range(23)), "river_discharge": [100.0] * 7 + [100, 150, 260] + [120] * 13, "river_discharge_max": [100.0] * 7 + [100, 150, 260] + [120] * 13}} if o["state"] == "Bihar" else {"daily": {"time": list(range(23)), "river_discharge": [50.0] * 23, "river_discharge_max": [55.0] * 23}} for o in O]
    if "osrm" in url:
        km = [[1.35 * 6371 * 0.0174533 * math.hypot(o["lat"] - h["lat"], o["lon"] - h["lon"]) * 1000 for h in H] for o in O]
        return {"code": "Ok", "distances": km, "durations": [[d / 1000 / 45 * 3600 for d in r] for r in km]}
    if "data.gov.in" in url:
        return {"records": [{"state": "Punjab", "market": "m1", "arrival_date": "01/12/2026", "modal_price": "2300"}]} if params["filters[commodity]"].startswith("Paddy") else {"records": []}
    if "agriwelfare" in url:
        return [{"title": "TEST report", "publishDate": "2026-11-30", "fileUrl": "/x.pdf"}]
    if "worldbank" in url:
        return [{}, [{"date": "2023", "value": 3.4}]]
for m in (sources, ):
    sources.http_json = fake
sys.argv = sys.argv[:1]; run.main()
print("fixture written to", dst)
