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

# --- CWC reservoir bulletin -------------------------------------------------------------------------------------------
import datetime as _dt, pytest
import cwc

# rows as pdfplumber returns Table-01 of the 16-04-2026 bulletin (cut down)
CWC_T01 = [['Table-01 STATUS OF CURRENT STORAGE'] + [None] * 10, ['16.04.2026'] + [None] * 10,
           ['S.NO.', 'REGION/STATE', 'NO. OF\nRESERVOIRS\nMONITORED', 'LIVE\nCAPACITY\nAT FRL\n(BCM)', 'LIVE STORAGE (BCM)', None, None, 'STORAGE AS % OF LIVE\nCAPACITY AT FRL', None, None, '%\nDEPARTURE'],
           [None, None, None, None, 'CURRENT\nYEAR', 'LAST\nYEAR', 'NORMAL\nSTORAGE', 'CURRENT\nYEAR', 'LAST\nYEAR', 'NORMAL\nSTORAGE', ''],
           ['Northern Region'] + [None] * 10,
           ['1', 'Himachal\nPradesh', '3', '12.475', '4.740', '2.024', '3.386', '38.00', '16.22', '27.14', '39.99'],
           ['2', 'Punjab', '1', '2.344', '1.568', '0.545', '0.943', '66.89', '23.25', '40.23', '66.28'],
           ['', 'Sub Total', '4', '14.819', '6.308', '2.569', '4.329', '42.57', '17.34', '29.21', '45.72'],
           ['Western Region'] + [None] * 10,
           ['1', 'Gujrat', '17', '17.964', '10.146', '8.016', '6.180', '56.48', '44.62', '34.40', '64.17'],
           ['', 'COUNTRY AS\nWHOLE', '166', '183.565', '78.481', '67.509', '61.700', '42.75', '36.78', '33.61', '27.20']]

def test_cwc_table01_reads_states_total_and_date():
    r = cwc.table01(CWC_T01)
    assert r["bulletin_date"] == "2026-04-16"
    assert [s["state"] for s in r["states"]] == ["Himachal Pradesh", "Punjab", "Gujarat"]       # two-line names joined, spelling fixed, subtotals left out
    hp = r["states"][0]; assert hp["region"] == "Northern" and hp["n_reservoirs"] == 3 and hp["pct_capacity"] == 38.0 and hp["dep_normal_pct"] == 39.99
    assert r["states"][2]["region"] == "Western" and r["total"]["n_reservoirs"] == 166 and r["total"]["pct_capacity_normal"] == 33.61

def test_cwc_table01_refuses_a_table_it_cannot_read():
    with pytest.raises(RuntimeError): cwc.table01(CWC_T01[:4])

def test_cwc_candidates_newest_first_only_later_numbers():
    c = cwc.candidates(_dt.date(2026, 12, 3), _dt.date(2026, 11, 26), 131)
    assert c[0] == (_dt.date(2026, 12, 3), 132)                                  # this Thursday, next number first
    assert all(d > _dt.date(2026, 11, 26) and d.weekday() in (2, 3, 4) and nn > 131 for d, nn in c)
    assert [d for d, _ in c] == sorted([d for d, _ in c], reverse=True) and len(c) <= 30

def test_cwc_latest_finds_the_next_bulletin_and_keeps_the_last_one(monkeypatch):
    prev = {"bulletin_date": "2026-11-26", "nn": 131, "states": [], "total": {}}
    monkeypatch.setattr(cwc, "read", lambda k, n: {"data": prev})
    monkeypatch.setattr(cwc, "parse", lambda b: {"bulletin_date": "2026-12-03", "states": [1], "total": {}})
    monkeypatch.setattr(cwc, "get", lambda url, timeout=60: b"%PDF" if url.endswith("bulletin-03-12-2026-133.pdf") else None)
    r = cwc.latest(_dt.date(2026, 12, 4)); assert r["nn"] == 133 and r["file"].endswith("-133.pdf")
    monkeypatch.setattr(cwc, "get", lambda url, timeout=60: None)              # nothing newer yet: last bulletin stays current
    assert cwc.latest(_dt.date(2026, 12, 2)) is prev
    with pytest.raises(RuntimeError, match="numbering may have jumped"):       # too old and nothing newer answers: say so
        cwc.latest(_dt.date(2026, 12, 20))
