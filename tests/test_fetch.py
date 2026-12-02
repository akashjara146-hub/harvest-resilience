import json, os, sys, importlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "fetch"))

def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("AGRI_LIVE_OUT", str(tmp_path))
    for m in ("common", "sources", "derive", "run"):
        sys.modules.pop(m, None)
    import common, sources, derive
    return common, sources, derive

NET = {"origins": [{"state": "A", "lat": 1, "lon": 2, "p_disrupt": .1, "sev": .3, "est_lmt": 5}], "hubs": [{"hub": "H", "lat": 3, "lon": 4}]}

def test_weather_and_heavy_rain_alert(tmp_path, monkeypatch):
    c, s, d = setup(tmp_path, monkeypatch)
    rain = [0] * 7 + [0, 5, 70, 0, 0, 0, 0] + [0] * 9
    monkeypatch.setattr(s, "http_json", lambda url, params=None, **k: [{"daily": {"time": list(range(23)), "precipitation_sum": rain, "temperature_2m_max": [30] * 23, "et0_fao_evapotranspiration": [4] * 23}}])
    rec = c.write_source("weather", "u", lambda: s.weather([{"state": "A", "lat": 1, "lon": 2}]))
    assert rec["status"] == "ok"
    out = d.state_live(NET)["states"][0]
    assert out["rain_next7_mm"] == 75 and out["alerts"][0]["type"] == "heavy_rain" and out["alerts"][0]["days_ahead"] == 2

def test_failed_source_keeps_old_data_marked_stale(tmp_path, monkeypatch):
    c, s, d = setup(tmp_path, monkeypatch)
    c.write_source("x", "u", lambda: {"v": 1})
    def boom(): raise RuntimeError("down")
    rec = c.write_source("x", "u", boom)
    assert rec["status"] == "stale" and rec["data"] == {"v": 1} and rec["error"] == "down"

def test_failed_first_fetch_has_no_data(tmp_path, monkeypatch):
    c, s, d = setup(tmp_path, monkeypatch)
    def boom(): raise RuntimeError("down")
    rec = c.write_source("y", "u", boom)
    assert rec["status"] == "error" and rec["data"] is None

def test_mandi_needs_key_and_never_fakes(tmp_path, monkeypatch):
    c, s, d = setup(tmp_path, monkeypatch)
    monkeypatch.delenv("DATA_GOV_IN_API_KEY", raising=False)
    rec = c.write_source("mandi", "u", s.mandi)
    assert rec["status"] == "not_configured" and rec["data"] is None

def test_mandi_aggregates(tmp_path, monkeypatch):
    c, s, d = setup(tmp_path, monkeypatch)
    monkeypatch.setenv("DATA_GOV_IN_API_KEY", "k")
    recs = [{"state": "Punjab", "market": m, "arrival_date": "01/12/2026", "modal_price": str(p)} for m, p in (("a", 2200), ("b", 2400), ("c", 2300))]
    monkeypatch.setattr(s, "http_json", lambda url, params=None, **k: {"records": recs} if params["filters[commodity]"].startswith("Paddy") else {"records": []})
    out = s.mandi()
    assert out == [{"state": "Punjab", "commodity": "Paddy(Dhan)(Common)", "n_markets": 3, "median_modal_rs_per_quintal": 2300, "latest_date": "01/12/2026"}]

def test_routes_to_transit_days(tmp_path, monkeypatch):
    c, s, d = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(s, "http_json", lambda url, params=None, **k: {"code": "Ok", "distances": [[1234500.0]], "durations": [[36000 * 2.5]]})
    c.write_source("routes", "u", lambda: s.routes([{"state": "A", "lat": 1, "lon": 2}], [{"hub": "H", "lat": 3, "lon": 4}]))
    n = d.network_live(NET)
    assert n["km"] == [[1234.5]] and n["lag_days"] == [[3]]

def test_worldbank_latest_value(tmp_path, monkeypatch):
    c, s, d = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(s, "http_json", lambda url, params=None, **k: [{"page": 1}, [{"date": "2023", "value": 3.4}]])
    out = s.worldbank()
    assert out["LP.LPI.OVRL.XQ"]["value"] == 3.4 and out["LP.LPI.OVRL.XQ"]["year"] == 2023

def test_river_surge_flag(tmp_path, monkeypatch):
    c, s, d = setup(tmp_path, monkeypatch)
    q = [100] * 7 + [100, 150, 300] + [100] * 13
    monkeypatch.setattr(s, "http_json", lambda url, params=None, **k: [{"daily": {"time": list(range(23)), "river_discharge": q, "river_discharge_max": q}}])
    c.write_source("flood", "u", lambda: s.flood([{"state": "A", "lat": 1, "lon": 2}]))
    row = d.state_live(NET)["states"][0]
    assert row["river_surge_ratio"] == 3.0 and row["alerts"][0]["type"] == "river_surge"

def test_imd_departure_and_category():
    import imd_rain as m
    assert m.departure(50, 100) == -50.0 and m.category(-50.0) == "Deficient"
    assert m.departure(0, 40) == -100.0 and m.category(-100.0) == "No rain"
    assert m.departure(130, 100) == 30.0 and m.category(30.0) == "Excess"
    assert m.category(-10) == "Normal" and m.category(-60) == "Large deficient" and m.category(75) == "Large excess"
    assert m.departure(3, 2) is None and m.category(None) is None   # dry-season window: no % departure
    import datetime as dt
    assert m._shift(dt.date(2024, 2, 29), 1) == dt.date(2023, 2, 28)

def test_imd_not_configured_without_imdlib(tmp_path, monkeypatch):
    common, *_ = setup(tmp_path, monkeypatch)
    sys.modules.pop("imd_rain", None)
    monkeypatch.setitem(sys.modules, "imdlib", None)   # import fails
    import imd_rain
    r = common.write_source("imd", "u", imd_rain.fetch)
    assert r["status"] == "not_configured" and r["data"] is None
